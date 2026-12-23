# -*- coding: utf-8 -*-
"""Sleep-EDF multi-seed completion: 4 extra independent seeds of baseline+RC1.

Faithful copy of experiments/sleep_main.py phases p2 (baseline) and p3 (rc1)
— that file is never modified — with per-seed output under
outputs/remediation_v2/q1_package/sleep_multiseed/seed{S}/ (the original
outputs/sleep_main/ is only READ, for the 5-seed summary). Seeds {101..104};
torch.manual_seed(S) before model init/training drives the seed variation
(data-selection seeds stay protocol-fixed, same convention as the SEED reps).

Per seed saved: champion.pt, baseline.json, rc1.json (base_auc, R, R_geo,
R_comb, sr, d_sr, z, p), contrib.npz (R/R_geo/R_comb arrays), plus
fractions.json (continuous combined score = min-max normalised equal-weight
mean, tie-free -> S_r fraction at alpha=0.25; rank-average fraction for
comparison; tie counts).

Resume: a seed with rc1.json is skipped; a champion without rc1.json resumes
at RC1. OOM: --batch-divisor 2 halves the training/eval batch once.

    python -X utf8 scripts/q1c_sleep_multiseed.py [--seeds 101,102,103,104]
            [--batch-divisor 1] [--only-summary]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from eeg_cl.data import sleep as sleep_data  # noqa: E402
from eeg_cl.data.collate import collate_fn  # noqa: E402
from eeg_cl.models.rsnn import RSNN  # noqa: E402

BASE = os.path.join(ROOT, "outputs", "remediation_v2", "q1_package",
                    "sleep_multiseed")
PKG = os.path.join(ROOT, "outputs", "remediation_v2", "q1_package")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ALL = [f"SC{i:04d}" for i in range(4001, 4080)] + [f"ST{i:04d}" for i in range(7011, 7030)]
ALL = ALL[:80]
SEED_OLD = ALL[:30]
LABELS = [0, 1, 2, 3, 4]
COLL = functools.partial(collate_fn, encode="none", pool=1, delta=0.3, max_rate=0.5)


class TrialSet(Dataset):
    def __init__(self, index, n_per_class=400, seed=0):
        rng = np.random.default_rng(seed)
        sel = []
        for c in np.unique(index["labels"]):
            idx = np.where(index["labels"] == c)[0]
            sel.append(rng.choice(idx, min(n_per_class, len(idx)), replace=False))
        sel = np.concatenate(sel)
        rng.shuffle(sel)
        self.i = {k: v[sel] for k, v in index.items()}

    def __len__(self):
        return len(self.i["labels"])

    def __getitem__(self, k):
        x = torch.from_numpy(np.load(self.i["files"][k] + ".npy")).float()
        return {"x": x.reshape(1, -1) if x.dim() == 1 else x,
                "y": int(self.i["labels"][k]),
                "patient": str(self.i["patients"][k])}


def minmax(v):
    lo, hi = float(np.min(v)), float(np.max(v))
    return (v - lo) / (hi - lo + 1e-12)


def fractions(rc1):
    R = np.asarray(rc1["R"], dtype=np.float64)
    Rg = np.asarray(rc1["R_geo"], dtype=np.float64)
    cont = 0.5 * (minmax(R) + minmax(Rg))
    thr = np.quantile(cont, 0.75)
    n_cont = int((cont >= thr).sum())
    R_comb = np.asarray(rc1["R_comb"], dtype=np.float64)
    n_rank = len(rc1["sr"])
    return {"fraction_continuous": round(n_cont / 256, 4), "n_continuous": n_cont,
            "ties_continuous": int(len(cont) - len(np.unique(cont))),
            "fraction_rank_avg": round(n_rank / 256, 4), "n_rank": n_rank,
            "ties_rank_comb": int(len(R_comb) - len(np.unique(R_comb)))}


@torch.no_grad()
def ovr_auc(model, loader):
    model.eval()
    ys, ps = [], []
    for xb, yb, _ in loader:
        xb = xb.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(xb)
        ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
        ys.append(yb.numpy())
    return float(roc_auc_score(np.concatenate(ys), np.concatenate(ps),
                               multi_class="ovr", average="macro", labels=LABELS))


def train_epochs(model, loader, epochs, lr=8e-4, tag=""):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total,
                                                pct_start=0.3)
    model.train()
    losses = []
    for ep in range(1, epochs + 1):
        tl, n = 0.0, 0
        for xb, yb, _ in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() * yb.size(0)
            n += yb.size(0)
        losses.append(round(tl / max(1, n), 4))
        print(f"    [{tag}] ep{ep} loss {losses[-1]:.4f}", flush=True)
    return losses


def p2_baseline(seed, sdir, bs_div):
    model = RSNN(n_in=1, n_hidden=256, n_out=5, slope=10.0,
                 bptt_chunk=16).to(DEVICE)
    idx = sleep_data.epoch_index(subjects=SEED_OLD)
    tr = TrialSet(idx, n_per_class=150, seed=1)
    ld = DataLoader(tr, batch_size=max(8, 32 // bs_div), shuffle=True, num_workers=2,
                    pin_memory=True, collate_fn=COLL)
    losses = train_epochs(model, ld, epochs=8, lr=8e-4, tag=f"sleep-s{seed}")
    torch.save(model.state_dict(), os.path.join(sdir, "champion.pt"))
    json.dump({"n_train": len(tr), "epoch_loss": losses},
              open(os.path.join(sdir, "baseline.json"), "w"))
    return model


def p3_rc1(model, sdir, bs_div):
    from eeg_cl.state.contribution import combined_rank
    from eeg_cl.state.geometry import class_geometry
    model.eval()
    idx = sleep_data.epoch_index(subjects=SEED_OLD)
    ref = TrialSet(idx, n_per_class=100, seed=7)
    ld = DataLoader(ref, batch_size=max(8, 128 // bs_div), shuffle=False,
                    num_workers=2, pin_memory=True, collate_fn=COLL)
    y = None
    probs0, zs = [], []
    with torch.no_grad():
        for xb, yb, _ in ld:
            xb = xb.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits, st = model(xb, return_states=True)
            probs0.append(torch.softmax(logits.float(), 1).cpu().numpy())
            zs.append(st["spk"].float().mean(2).cpu())
            y = yb.numpy() if y is None else np.concatenate([y, yb.numpy()])
    P0 = np.concatenate(probs0)
    base = float(roc_auc_score(y, P0, multi_class="ovr", average="macro",
                               labels=LABELS))
    R = np.zeros(256)
    for j in range(256):
        mask = torch.ones(256, device=DEVICE)
        mask[j] = 0
        ps = []
        with torch.no_grad():
            for xb, _, _ in ld:
                xb = xb.to(DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DEVICE == "cuda"):
                    logits = model(xb, ablate_mask=mask)
                ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
        R[j] = base - float(roc_auc_score(y, np.concatenate(ps),
                                          multi_class="ovr", average="macro",
                                          labels=LABELS))
        if j % 64 == 0:
            print(f"    rc1 {j}/256", flush=True)
    z = torch.cat(zs).numpy()
    gj = np.zeros(256)
    g0 = class_geometry(z, y)["J_sep"]
    for j in range(256):
        m2 = np.ones(256, bool)
        m2[j] = False
        gj[j] = g0 - class_geometry(z[:, m2], y)["J_sep"]
    Rc = combined_rank(R, gj)
    sr = np.where(Rc >= np.quantile(Rc, 0.75))[0]
    W = model.fc_out.weight.detach().float()
    zz = torch.from_numpy(z).float().to(DEVICE)

    def auc_zero(cols):
        m = torch.ones(256, device=DEVICE)
        m[torch.as_tensor(cols, device=DEVICE).long()] = 0
        return float(roc_auc_score(y, torch.softmax((zz * m) @ W.T, 1).cpu().numpy(),
                                   multi_class="ovr", average="macro", labels=LABELS))

    d_sr = base - auc_zero(sr)
    rng = np.random.default_rng(7)
    null = np.array([base - auc_zero(rng.choice(256, len(sr), replace=False))
                     for _ in range(1000)])
    zscore = float((d_sr - null.mean()) / (null.std() + 1e-9))
    rc1 = {"base_auc": base, "R": R.tolist(), "R_geo": gj.tolist(),
           "R_comb": Rc.tolist(), "sr": sr.tolist(), "d_sr": d_sr,
           "z": zscore, "p": float((null >= d_sr).mean())}
    json.dump(rc1, open(os.path.join(sdir, "rc1.json"), "w"))
    np.savez_compressed(os.path.join(sdir, "contrib.npz"), R=R, R_geo=gj,
                        R_comb=Rc)
    return rc1


def run_seed(seed, bs_div):
    sdir = os.path.join(BASE, f"seed{seed}")
    os.makedirs(sdir, exist_ok=True)
    t0 = time.time()
    champ_p = os.path.join(sdir, "champion.pt")
    rc1_p = os.path.join(sdir, "rc1.json")
    if os.path.exists(rc1_p):
        print(f"[sleep-ms] seed{seed} skip (rc1 done)", flush=True)
        return json.load(open(rc1_p, encoding="utf-8")), 0.0
    if os.path.exists(champ_p):
        model = RSNN(n_in=1, n_hidden=256, n_out=5, slope=10.0).to(DEVICE)
        model.load_state_dict(torch.load(champ_p, map_location=DEVICE))
        t_base = 0.0
    else:
        torch.manual_seed(seed)
        t_base0 = time.time()
        model = p2_baseline(seed, sdir, bs_div)
        t_base = time.time() - t_base0
    t_rc0 = time.time()
    rc1 = p3_rc1(model, sdir, bs_div)
    t_rc = time.time() - t_rc0
    frac = fractions(rc1)
    json.dump({**frac, "seed": seed, "sec_baseline": round(t_base, 1),
               "sec_rc1": round(t_rc, 1)},
              open(os.path.join(sdir, "fractions.json"), "w"))
    print(f"[sleep-ms] seed{seed}: base_auc {rc1['base_auc']:.4f} | "
          f"S_r {len(rc1['sr'])} | z {rc1['z']:.2f} | base {t_base:.0f}s "
          f"rc1 {t_rc:.0f}s", flush=True)
    return rc1, time.time() - t0


def write_summary(seeds_new):
    rows = []
    main_rc1 = os.path.join(ROOT, "outputs", "sleep_main", "rc1.json")
    if os.path.exists(main_rc1):
        rc1 = json.load(open(main_rc1, encoding="utf-8"))
        rows.append({"seed": "sleep_main(original)",
                     "base_auc": rc1["base_auc"], **fractions(rc1)})
    for s in seeds_new:
        fp = os.path.join(BASE, f"seed{s}", "rc1.json")
        ff = os.path.join(BASE, f"seed{s}", "fractions.json")
        if os.path.exists(fp):
            rc1 = json.load(open(fp, encoding="utf-8"))
            extra = json.load(open(ff, encoding="utf-8")) if os.path.exists(ff) else {}
            rows.append({"seed": str(s), "base_auc": rc1["base_auc"],
                         **fractions(rc1), **extra})
    ba = [r["base_auc"] for r in rows]
    fc = [r["fraction_continuous"] for r in rows]
    fr = [r["fraction_rank_avg"] for r in rows]
    out = {"seeds": rows,
           "summary": {
               "base_auc_mean_std": [round(float(np.mean(ba)), 4),
                                     round(float(np.std(ba)), 4)],
               "fraction_continuous_mean_std": [round(float(np.mean(fc)), 4),
                                                round(float(np.std(fc)), 4)],
               "fraction_rank_mean_std": [round(float(np.mean(fr)), 4),
                                          round(float(np.std(fr)), 4)],
               "n_seeds": len(rows)},
           "note": "original sleep_main + 4 fresh seeds; continuous score = "
                   "0.5*(minmax(R)+minmax(R_geo)), tie-free (cf. R7c on SEED)."}
    json.dump(out, open(os.path.join(BASE, "summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"], ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101,102,103,104")
    ap.add_argument("--batch-divisor", type=int, default=1)
    ap.add_argument("--only-summary", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if not args.only_summary:
        for s in seeds:
            for div in {1, args.batch_divisor}:
                try:
                    run_seed(s, div)
                    break
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and div == 1:
                        print(f"[sleep-ms] seed{s} OOM -> halving batch",
                              flush=True)
                        torch.cuda.empty_cache()
                        continue
                    raise
    write_summary(seeds)
    print("[sleep-ms] done", flush=True)


if __name__ == "__main__":
    main()
