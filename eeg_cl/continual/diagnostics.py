"""Diagnostic reference set and state-drift measurement (proposal eq. 38-48).

D_ref anchors the internal states of OLD knowledge: it never enters any
gradient update (that is what distinguishes it from experience replay).
Paired measurements of the same D_ref windows before / after a learning
episode yield the multi-level drift descriptors D_r (on S_r) and D_n (on S_n):
  d_mu   centre displacement (eq. 42)
  d_sig  covariance-structure change (eq. 43)
  d_sub  principal-subspace direction change (eq. 44-45)
"""

from __future__ import annotations

import functools
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import EEGWindowDataset
from ..data.preprocess import build_window_index, split_patients, subset_index, take_indices
from ..state.recording import collect_representations
from .scenario import get_processed_dir


def make_dref_loader(a, seed=100, n_pos=1000, n_neg=1000, workers=2):
    """Fixed diagnostic reference set drawn from the OLD-knowledge patients."""
    index = build_window_index(get_processed_dir(a), a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"], test_ratio=a["test_ratio"],
                            seed=a["seed"], ordered=(a.get("split", "shuffle") == "ordered"))
    old = subset_index(index, np.isin(index["patients"], splits["train"]))
    rng = np.random.default_rng(seed)
    sel = np.concatenate([
        rng.choice(np.where(old["labels"] == 1)[0], n_pos, replace=False),
        rng.choice(np.where(old["labels"] == 0)[0], n_neg, replace=False),
    ])
    ds = EEGWindowDataset(take_indices(old, sel), get_processed_dir(a), a["window"])
    from ..data.collate import collate_fn
    collate = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])
    return DataLoader(ds, batch_size=128, shuffle=False, num_workers=workers,
                      pin_memory=True, collate_fn=collate)


def _stats(z, mask, sub_dim=5):
    zs = z[:, mask]
    mu = zs.mean(axis=0)
    zc = zs - mu
    cov = (zc.T @ zc) / max(1, len(zs) - 1)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    V = vt[:sub_dim].T  # (d, m)
    return {"mu": mu, "cov": cov, "V": V, "n": len(zs)}


def measure(model, dref_loader, device, sr_mask, sn_mask, seed=0):
    """Paired state measurement of D_ref under the current parameters."""
    torch.manual_seed(seed)  # fixed encoding draws -> paired across calls
    z, y, probs, _ = collect_representations(model, dref_loader, device)
    return {
        "z": z, "y": y, "probs": probs,
        "r": _stats(z, sr_mask),
        "n": _stats(z, sn_mask),
    }


def _d_metrics(a, b):
    d_mu = float(np.linalg.norm(b["mu"] - a["mu"]) / (np.linalg.norm(a["mu"]) + 1e-9))
    d_sig = float(np.linalg.norm(b["cov"] - a["cov"], "fro") / (np.linalg.norm(a["cov"], "fro") + 1e-9))
    m = min(a["V"].shape[1], b["V"].shape[1])
    overlap = np.linalg.norm(a["V"].T @ b["V"], "fro") ** 2 / m
    d_sub = float(1.0 - overlap)
    return {"d_mu": d_mu, "d_sig": d_sig, "d_sub": d_sub}


def drift(before, after):
    """D_r and D_n between two paired measurements (eq. 46-47)."""
    return {"r": _d_metrics(before["r"], after["r"]),
            "n": _d_metrics(before["n"], after["n"])}


def natural_variability(model, dref_loader, device, sr_mask, sn_mask, n_rep=2):
    """V_old: baseline fluctuation of each metric with no learning (eq. 48).

    Repeat measurements differ only in the stochastic encoding draws, giving
    the noise floor against which real drift is judged.
    """
    meas = [measure(model, dref_loader, device, sr_mask, sn_mask, seed=s)
            for s in range(n_rep)]
    diffs = [_d_metrics(meas[0][k], meas[1][k]) for k in ("r", "n")]
    return {k: diffs[i] for i, k in enumerate(("r", "n"))}
