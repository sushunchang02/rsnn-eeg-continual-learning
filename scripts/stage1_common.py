# -*- coding: utf-8 -*-
"""Stage-1 (fourth-review deep dig) shared utilities.

- champion_seed43/45 loading with their own masks/fisher/v_old/dref/eval sets
- percentile bootstrap AUC with 95% CI
- paired AUC-difference bootstrap CI
- snapshot/restore of params + full AdamW state
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

STAGE1 = os.path.join(ROOT, "outputs", "remediation_v2", "decisive", "stage1")
os.makedirs(STAGE1, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(tag, m):
    import time
    print(f"[{tag} {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_champion(seed):
    """champion_seed{43,45} with per-champion dref/masks/fisher/v_old/eval."""
    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability
    from eeg_cl.continual.plasticity import compute_fisher
    from eeg_cl.data.preprocess import build_window_index
    from eeg_cl.models.rsnn import RSNN
    from eeg_cl.state.contribution import combined_rank

    q1._setup()  # for OLD_PTS / NEW_TASKS / T2_EVAL + index patch
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *x, **k: index
    rc2.build_window_index = lambda *x, **k: index

    rd = os.path.join(ROOT, "outputs", f"champion_seed{seed}")
    a = json.load(open(os.path.join(rd, "args.json"), encoding="utf-8"))
    model = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
                 readout=a["readout"], use_layernorm=not a["no_layernorm"],
                 slope=a["slope"], bptt_chunk=16, rec_scale=a["rec_scale"]).to(DEVICE)
    sd = torch.load(os.path.join(rd, "model.pt"), map_location=DEVICE)
    model.load_state_dict(sd)
    model.eval()
    dref = make_dref_loader(a, seed=100, n_pos=1000, n_neg=1000)
    # per-champion masks: sr from the saved rc1; sn recomputed from the
    # saved contribution arrays (t2/t5 naming, same source protocol)
    rc1p = os.path.join(ROOT, "outputs", "q2", f"t2_rc1_seed{seed}.json")
    srm = np.zeros(256, bool)
    if os.path.exists(rc1p):
        srm[json.load(open(rc1p, encoding="utf-8"))["sr"]] = True
    else:
        srm = rc2.load_masks()[0]
    snm = None
    for nm_ in (f"t2_contrib_seed{seed}.npz", f"t5_contrib_seed{seed}.npz"):
        conp = os.path.join(ROOT, "outputs", "q2", nm_)
        if os.path.exists(conp):
            con = np.load(conp)
            Rc = combined_rank(con["R"], con["R_geo"])
            snm = Rc <= np.quantile(Rc, 0.25)
            break
    if snm is None:
        snm = rc2.load_masks()[1]
    fisher = compute_fisher(model, dref, DEVICE)
    v_old = natural_variability(model, dref, DEVICE, srm, snm)
    eval_ld = rc2.make_eval_loader(a, q1.OLD_PTS, seed=999)   # independent eval
    return {"model": model, "champ_sd": sd, "a": a, "dref": dref,
            "sr_mask": srm, "sn_mask": snm, "fisher": fisher, "v_old": v_old,
            "eval_ld": eval_ld, "OLD_PTS": q1.OLD_PTS,
            "NEW_TASKS": q1.NEW_TASKS, "T2_EVAL": q1.T2_EVAL}


def snapshot(model, opt):
    ps = {n: p.detach().clone() for n, p in model.named_parameters()}
    st = copy.deepcopy(opt.state_dict()) if opt is not None else None
    return ps, st


def restore(model, opt, ps, st):
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(ps[n])
    if opt is not None and st is not None:
        opt.load_state_dict(st)


@torch.no_grad()
def mean_loss(model, loader, device):
    import torch.nn as nn
    model.eval()
    tl, n = 0.0, 0
    for xb, yb, _ in loader:
        xb, yb = xb.to(device), yb.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = nn.functional.cross_entropy(model(xb), yb)
        tl += loss.item() * yb.size(0)
        n += yb.size(0)
    return tl / max(1, n)


def flat_cat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


class CachedLoader:
    """Materialised-batch iterable: kills per-pass collate/encoding cost.
    Yields (xb, yb, None) tuples like a DataLoader; GPU moves happen in the
    consumer (collect_representations / mean_loss / margin all do xb.to)."""

    def __init__(self, loader):
        self.batches = [(xb.clone(), yb.clone()) for xb, yb, _ in loader]

    def __iter__(self):
        for xb, yb in self.batches:
            yield xb, yb, []

    def __len__(self):
        return len(self.batches)


def bootstrap_auc(y, s, n_boot=10000, seed=0):
    """Percentile bootstrap for AUC; returns (auc, lo, hi) or (None,...)."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    s = np.asarray(s)
    pos = y == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return None, None, None
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    stats_ = []
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() == 0 or y[b].sum() == len(b):
            continue
        stats_.append(roc_auc_score(y[b], s[b]))
    if not stats_:
        return auc, None, None
    lo, hi = np.percentile(stats_, [2.5, 97.5])
    return auc, round(float(lo), 4), round(float(hi), 4)


def bootstrap_auc_diff(y, s1, s2, n_boot=10000, seed=0):
    """Bootstrap CI for AUC(s1) - AUC(s2) on the same cases. """
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    s1, s2 = np.asarray(s1), np.asarray(s2)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    ds = []
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() == 0 or y[b].sum() == len(b):
            continue
        ds.append(roc_auc_score(y[b], s1[b]) - roc_auc_score(y[b], s2[b]))
    if not ds:
        return None, None
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)
