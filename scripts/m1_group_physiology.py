# -*- coding: utf-8 -*-
"""M1: physiology of the high- vs low-contribution state-component groups.

Reviewer question: why does ablating the LOW-scoring group (S_n) hurt more
than ablating the high-scoring group (S_r)? This script characterises the two
groups on the champion checkpoint:

  * mean firing rate per neuron (z = per-window mean spike rate over the
    primary reference set, make_ref_loader seed=100, 1500 pos + 1500 neg);
  * recurrent weight norms per neuron: incoming = row of W_rec.weight
    (weights INTO the neuron), outgoing = column (weights it sends OUT);
  * membrane decay beta per neuron;
  * high vs low comparison: mean +/- std and Mann-Whitney U p-value;
  * recurrent connectivity blocks: mean |W_rec| within-high, within-low,
    high->low, low->high.

Groups are reconstructed exactly as in experiments/state_rc1.py:
R_comb = 0.5*(rankdata(R)+rankdata(R_geo)) from contrib_primary.npz;
high = R_comb >= quantile(.75) (65 neurons, incl. tie neuron 231),
low  = R_comb <= quantile(.25) (64 neurons).

Run from code/::

    python -X utf8 scripts/m1_group_physiology.py
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import (  # noqa: E402
    build_window_index, split_patients, subset_index, take_indices,
)
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.contribution import combined_rank  # noqa: E402
from eeg_cl.state.recording import collect_representations  # noqa: E402

RUN_DIR = os.path.join(ROOT, "outputs", "ordered_701515")
CONTRIB = os.path.join(ROOT, "outputs", "state_rc1", "contrib_primary.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "remediation_v2", "m1_group_physiology")
PAIR_SEED = 2024  # deterministic encoding draws (same convention as state_rc1_validate)


def log(m):
    print(f"[m1 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_champion(device):
    with open(os.path.join(RUN_DIR, "args.json"), encoding="utf-8") as f:
        a = json.load(f)
    model = RSNN(
        n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
        readout=a["readout"], use_layernorm=not a["no_layernorm"],
        learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=None,
        rec_scale=a["rec_scale"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(RUN_DIR, "model.pt"),
                                     map_location=device))
    model.eval()
    return model, a


def make_ref_loader(a, seed=100, n_pos=1500, n_neg=1500, workers=4):
    """Identical to experiments/state_rc1.make_ref_loader."""
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"], test_ratio=a["test_ratio"],
                            seed=a["seed"], ordered=(a.get("split", "shuffle") == "ordered"))
    train_full = subset_index(index, np.isin(index["patients"], splits["train"]))
    rng = np.random.default_rng(seed)
    pos = np.where(train_full["labels"] == 1)[0]
    neg = np.where(train_full["labels"] == 0)[0]
    sel = np.concatenate([
        rng.choice(pos, size=min(n_pos, len(pos)), replace=False),
        rng.choice(neg, size=min(n_neg, len(neg)), replace=False),
    ])
    rng.shuffle(sel)
    ref = take_indices(train_full, sel)
    ds = EEGWindowDataset(ref, PROCESSED_DIR, a["window"])
    collate = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])
    return DataLoader(ds, batch_size=128, shuffle=False, num_workers=workers,
                      pin_memory=True, collate_fn=collate)


def compare(name, x_hi, x_lo):
    u = mannwhitneyu(x_hi, x_lo, alternative="two-sided")
    return {
        "high_mean": float(np.mean(x_hi)), "high_std": float(np.std(x_hi)),
        "low_mean": float(np.mean(x_lo)), "low_std": float(np.std(x_lo)),
        "mannwhitney_p": float(u.pvalue),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, a = load_champion(device)
    log("champion loaded")

    d = np.load(CONTRIB)
    R_comb = combined_rank(d["R"], d["R_geo"])
    hi_mask = R_comb >= np.quantile(R_comb, 0.75)
    lo_mask = R_comb <= np.quantile(R_comb, 0.25)
    hi_idx, lo_idx = np.where(hi_mask)[0], np.where(lo_mask)[0]
    assert len(hi_idx) == 65 and len(lo_idx) == 64 and hi_mask[231]
    log(f"groups: high {len(hi_idx)} (incl. tie neuron 231), low {len(lo_idx)}")

    # ---- firing rates from the primary reference set ----
    ld = make_ref_loader(a)
    torch.manual_seed(PAIR_SEED)
    z, y, p, _ = collect_representations(model, ld, device)
    rate = z.mean(axis=0)                      # mean spike rate per neuron
    rate_pos = z[y == 1].mean(axis=0)
    rate_neg = z[y == 0].mean(axis=0)
    log(f"reference forward pass done: z {z.shape}")

    # ---- weight / parameter physiology ----
    W = model.W_rec.weight.detach().cpu().numpy()   # (out, in): W[i,j] = j -> i
    W_in = model.W_in.weight.detach().cpu().numpy()
    fc = model.fc_out.weight.detach().cpu().numpy()
    beta = model.beta.detach().cpu().numpy()
    in_norm = np.linalg.norm(W, axis=1)     # row i: all weights INTO neuron i
    out_norm = np.linalg.norm(W, axis=0)    # column j: all weights neuron j SENDS
    in_abs = np.abs(W).mean(axis=1)
    out_abs = np.abs(W).mean(axis=0)
    win_norm = np.linalg.norm(W_in, axis=1)
    readout_w = fc[1] - fc[0]               # seizure-vs-rest readout weight

    feats = {
        "firing_rate_mean": compare("rate", rate[hi_idx], rate[lo_idx]),
        "firing_rate_pos": compare("rate_pos", rate_pos[hi_idx], rate_pos[lo_idx]),
        "firing_rate_neg": compare("rate_neg", rate_neg[hi_idx], rate_neg[lo_idx]),
        "rec_in_weight_norm_row": compare("in_norm", in_norm[hi_idx], in_norm[lo_idx]),
        "rec_out_weight_norm_col": compare("out_norm", out_norm[hi_idx], out_norm[lo_idx]),
        "rec_in_absmean_row": compare("in_abs", in_abs[hi_idx], in_abs[lo_idx]),
        "rec_out_absmean_col": compare("out_abs", out_abs[hi_idx], out_abs[lo_idx]),
        "input_weight_norm": compare("win", win_norm[hi_idx], win_norm[lo_idx]),
        "readout_weight_diff": compare("fc", readout_w[hi_idx], readout_w[lo_idx]),
        "beta": compare("beta", beta[hi_idx], beta[lo_idx]),
    }

    # ---- connectivity blocks (rows = targets, cols = sources) ----
    blocks = {
        "within_high": float(np.abs(W[np.ix_(hi_idx, hi_idx)]).mean()),
        "within_low": float(np.abs(W[np.ix_(lo_idx, lo_idx)]).mean()),
        "high_to_low": float(np.abs(W[np.ix_(lo_idx, hi_idx)]).mean()),
        "low_to_high": float(np.abs(W[np.ix_(hi_idx, lo_idx)]).mean()),
        "global_mean_abs": float(np.abs(W).mean()),
    }

    res = {
        "task": "M1 group physiology (why does low-group ablation hurt?)",
        "model": "outputs/ordered_701515 (champion RSNN)",
        "groups": {
            "rule": "R_comb = 0.5*(rank(R)+rank(R_geo)) from contrib_primary.npz; "
                    "high = R_comb >= q0.75, low = R_comb <= q0.25",
            "n_high": int(len(hi_idx)), "n_low": int(len(lo_idx)),
            "high_idx": hi_idx.tolist(), "low_idx": lo_idx.tolist(),
        },
        "reference_set": {"seed": 100, "n_pos": 1500, "n_neg": 1500,
                          "encode_seed": PAIR_SEED,
                          "note": "make_ref_loader identical to experiments/state_rc1.py"},
        "per_neuron_features": {
            "definitions": {
                "firing_rate_mean": "mean over reference windows of z_j (per-window mean spike rate)",
                "rec_in_weight_norm_row": "L2 norm of W_rec.weight row j (weights INTO neuron j)",
                "rec_out_weight_norm_col": "L2 norm of W_rec.weight column j (weights j SENDS OUT)",
                "readout_weight_diff": "fc_out.weight[1,j] - fc_out.weight[0,j]",
                "beta": "membrane decay (fixed exp(-1/tau_mem), learn_beta=False)",
            },
            **feats,
        },
        "connectivity_blocks_mean_abs_W_rec": {
            "convention": "rows = postsynaptic (targets), cols = presynaptic (sources)",
            **blocks,
        },
        "raw_per_neuron_npz": "group_features.npz",
    }
    np.savez_compressed(
        os.path.join(OUT_DIR, "group_features.npz"),
        hi_idx=hi_idx, lo_idx=lo_idx, rate=rate, rate_pos=rate_pos, rate_neg=rate_neg,
        in_norm=in_norm, out_norm=out_norm, win_norm=win_norm,
        readout_w=readout_w, beta=beta, R_comb=R_comb,
    )
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---- readable summary ----
    lines = ["# M1 — high (S_r) vs low (S_n) group physiology", "",
             f"Groups: high n={len(hi_idx)} (incl. tie neuron 231), low n={len(lo_idx)}; "
             f"reference set seed 100 (1500 pos + 1500 neg train windows).", "",
             "| feature | high mean±std | low mean±std | Mann-Whitney p |",
             "|---|---|---|---|"]
    for k, v in feats.items():
        lines.append(f"| {k} | {v['high_mean']:.4f}±{v['high_std']:.4f} | "
                     f"{v['low_mean']:.4f}±{v['low_std']:.4f} | {v['mannwhitney_p']:.2e} |")
    lines += ["", "## Recurrent connectivity blocks (mean |W_rec|)", "",
              "| block | mean |W| |", "|---|---|"]
    for k, v in blocks.items():
        lines.append(f"| {k} | {v:.5f} |")
    lines += ["", "Convention: W_rec.weight[i, j] is the synapse j→i (row = target, "
                  "column = source). beta is fixed (learn_beta=False), so the beta row "
                  "is a sanity check, not a differentiator.", ""]
    with open(os.path.join(OUT_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"done -> {OUT_DIR}")


if __name__ == "__main__":
    main()
