"""Functional contribution of each state component by controlled perturbation.

Implements proposal eq. 33-35: ablate state component h_j (silence neuron j),
re-measure the old-task function J and the state-space geometry, and score

    R_j     = J      - J(-j)          (task-function drop)
    Rj_geo  = J_sep  - J_sep(-j)      (class-geometry drop)

The combined R_j ranks neurons for the S_r / S_n split (eq. 36-37).
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.metrics import roc_auc_score

from .geometry import class_geometry
from .recording import collect_representations


def task_auc(y, probs):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, probs))


def perturbation_contribution(model, loader, device, n_neurons=None, verbose=True,
                              resume_path=None):
    """Per-neuron ablation contribution on the reference set.

    Parameters
    ----------
    resume_path : str or None
        If given, contributions are saved to this .npz after every neuron and
        an existing file is resumed (NaN entries are recomputed) — a killed
        run keeps its progress.

    Returns
    -------
    dict with R (function drop per neuron), R_geo (geometry drop),
    plus the intact baselines.
    """
    if n_neurons is None:
        n_neurons = model.n_hidden

    R = R_geo = aucs = jseps = base_auc = base_jsep = None
    if resume_path and os.path.exists(resume_path):
        d = np.load(resume_path)
        R, R_geo, aucs, jseps = d["R"].copy(), d["R_geo"].copy(), d["aucs"].copy(), d["jseps"].copy()
        base_auc, base_jsep = float(d["base_auc"]), float(d["base_jsep"])
        if verbose:
            done = int(np.isfinite(R).sum())
            print(f"[contrib] resumed {done}/{n_neurons} from {resume_path}", flush=True)

    if R is None or not np.isfinite(R).all():
        z0, y, p0, _ = collect_representations(model, loader, device)
        base_auc = task_auc(y, p0)
        base_jsep = class_geometry(z0, y)["J_sep"]
        if verbose:
            print(f"[contrib] baseline AUC {base_auc:.4f} | J_sep {base_jsep:.4f}", flush=True)
        if R is None:
            R = np.full(n_neurons, np.nan)
            R_geo = np.full(n_neurons, np.nan)
            aucs = np.full(n_neurons, np.nan)
            jseps = np.full(n_neurons, np.nan)

        for j in range(n_neurons):
            if np.isfinite(R[j]):
                continue
            zj, _, pj, _ = collect_representations(model, loader, device, ablate=j)
            auc_j = task_auc(y, pj)
            jsep_j = class_geometry(zj, y)["J_sep"]
            R[j] = base_auc - auc_j
            R_geo[j] = base_jsep - jsep_j
            aucs[j], jseps[j] = auc_j, jsep_j
            if resume_path:
                np.savez_compressed(resume_path, R=R, R_geo=R_geo, aucs=aucs, jseps=jseps,
                                    base_auc=base_auc, base_jsep=base_jsep)
            if verbose and (j % 32 == 0 or j == n_neurons - 1):
                print(f"[contrib] neuron {j + 1}/{n_neurons} | dAUC {R[j]:+.4f} "
                      f"| dJsep {R_geo[j]:+.4f}", flush=True)

    return {
        "R": R, "R_geo": R_geo, "aucs": aucs, "jseps": jseps,
        "base_auc": base_auc, "base_jsep": base_jsep,
    }


def combined_rank(R, R_geo):
    """Rank-fused combined contribution (proposal eq. 35, no fixed weights:
    rank averaging makes the two evidence sources scale-free)."""
    from scipy.stats import rankdata
    r1 = rankdata(R)
    r2 = rankdata(R_geo)
    return 0.5 * (r1 + r2)
