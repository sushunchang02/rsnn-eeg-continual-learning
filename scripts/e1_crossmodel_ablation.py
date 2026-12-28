# -*- coding: utf-8 -*-
"""E1 (revision): cross-model joint group ablation — real Table S1.

For each of the 5 independently trained champions (seeds 42-46):
  * high group = fixed top-64 neurons by combined_rank(R, R_geo) from that
    model's per-neuron contribution file (ties broken by lower neuron index;
    NOTE: fixed-64 rule, not the quantile rule that gave 65 for seed 42),
  * low group  = bottom 64 (same tie rule),
  * 40 random 64-neuron groups (rng default_rng(7), identical draws across
    models -> random null is paired across models),
evaluated by JOINT recurrent ablation (silence the group along the whole
spike trajectory and re-run the network) on that model's reference eval set
(same construction as experiments/state_rc1_validate.py: OLD patients
chb01-16, 1000 pos + 1000 neg windows, rng seed 100). Encoding noise is
paired (torch.manual_seed(2024) before every forward pass, as in
state_rc1_validate.py).

Output per model: outputs/remediation_v2/e1_crossmodel/result_seed<s>.json
with d_high, d_low, d_random_mean+-std; summary.json with the cross-model
mean of (d_low - d_high) + 95% CI and sign count.

    python -X utf8 scripts/e1_crossmodel_ablation.py [--seeds 42,43,44,45,46]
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
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "outputs", "remediation_v2", "e1_crossmodel")
os.makedirs(OUT, exist_ok=True)

N_GROUP, N_RANDOM = 64, 40
PAIR_SEED, RAND_SEED = 2024, 7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {42: os.path.join(ROOT, "outputs", "ordered_701515")}
MODELS.update({s: os.path.join(ROOT, "outputs", f"champion_seed{s}")
               for s in (43, 44, 45, 46)})
CONTRIB = {42: os.path.join(ROOT, "outputs", "state_rc1", "contrib_primary.npz")}
CONTRIB.update({s: os.path.join(ROOT, "outputs", "rc1_multiseed",
                                f"contrib_seed{s}.npz") for s in (43, 44, 45, 46)})


def log(m):
    print(f"[e1 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_champion(run_dir, device):
    from eeg_cl.models.rsnn import RSNN
    a = json.load(open(os.path.join(run_dir, "args.json"), encoding="utf-8"))
    model = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
                 readout=a["readout"], use_layernorm=not a["no_layernorm"],
                 learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=None,
                 rec_scale=a["rec_scale"]).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"),
                                     map_location=device))
    model.eval()
    return model, a


def make_ref_loader(a, seed=100, n_pos=1000, n_neg=1000, workers=2):
    """Same construction as state_rc1_validate.make_ref_loader."""
    from eeg_cl.data.collate import PROCESSED_DIR, collate_fn
    from eeg_cl.data.dataset import EEGWindowDataset
    from eeg_cl.data.preprocess import (build_window_index, split_patients,
                                        subset_index, take_indices)
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"],
                            test_ratio=a["test_ratio"], seed=a["seed"],
                            ordered=(a.get("split", "shuffle") == "ordered"))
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


def rank_groups(R_comb, n=N_GROUP):
    """Fixed-size top-n / bottom-n; ties broken by lower neuron index."""
    order_desc = np.argsort(-R_comb, kind="stable")
    order_asc = np.argsort(R_comb, kind="stable")
    return np.sort(order_desc[:n]), np.sort(order_asc[:n])


def run_model(seed):
    from eeg_cl.state.contribution import combined_rank, task_auc
    from eeg_cl.state.recording import collect_representations

    model, a = load_champion(MODELS[seed], DEVICE)
    ld = make_ref_loader(a)
    d = np.load(CONTRIB[seed])
    R_comb = combined_rank(d["R"], d["R_geo"])
    high_idx, low_idx = rank_groups(R_comb)
    log(f"seed {seed}: model loaded | contrib base_auc "
        f"{float(d['base_auc']):.4f} | high {high_idx[:5]}... low {low_idx[:5]}...")

    def collect_paired(ablate=None):
        torch.manual_seed(PAIR_SEED)
        return collect_representations(model, ld, DEVICE, ablate=ablate)

    _, y0, p0, _ = collect_paired()
    base_auc = task_auc(y0, p0)

    def d_of(idx):
        _, _, pg, _ = collect_paired(ablate=idx)
        return base_auc - task_auc(y0, pg)

    d_high = d_of(high_idx)
    d_low = d_of(low_idx)
    rng = np.random.default_rng(RAND_SEED)
    d_rand = np.zeros(N_RANDOM)
    for k in range(N_RANDOM):
        gi = rng.choice(model.n_hidden, size=N_GROUP, replace=False)
        d_rand[k] = d_of(gi)
        if k % 10 == 9:
            log(f"seed {seed}: random null {k + 1}/{N_RANDOM}")
    res = {
        "seed": seed, "n_group": N_GROUP, "pair_seed": PAIR_SEED,
        "rand_seed": RAND_SEED, "n_random": N_RANDOM,
        "base_auc": round(float(base_auc), 6),
        "contrib_file_base_auc": round(float(d["base_auc"]), 6),
        "high_idx": high_idx.tolist(), "low_idx": low_idx.tolist(),
        "d_high": round(float(d_high), 6), "d_low": round(float(d_low), 6),
        "d_random": [round(float(v), 6) for v in d_rand],
        "d_random_mean": round(float(d_rand.mean()), 6),
        "d_random_std": round(float(d_rand.std()), 6),
        "high_minus_low": round(float(d_high - d_low), 6),
    }
    json.dump(res, open(os.path.join(OUT, f"result_seed{seed}.json"), "w"),
              ensure_ascii=False, indent=1)
    log(f"seed {seed}: base {base_auc:.4f} | d_high {d_high:+.4f} | "
        f"d_low {d_low:+.4f} | d_rand {d_rand.mean():+.4f}+-{d_rand.std():.4f}")
    return res


def summarise(results):
    from scipy import stats
    dh = np.array([r["d_high"] for r in results])
    dl = np.array([r["d_low"] for r in results])
    dr_mean = np.array([r["d_random_mean"] for r in results])
    dr_std = np.array([r["d_random_std"] for r in results])
    diff_lh = dl - dh                      # requested: mean of (low - high)
    n = len(results)

    def ci(x):
        m = float(np.mean(x))
        s = float(np.std(x, ddof=1)) if n > 1 else 0.0
        h = float(stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)) if n > 1 else 0.0
        return {"mean": round(m, 6), "std": round(s, 6),
                "ci95": [round(m - h, 6), round(m + h, 6)]}

    t, p = stats.ttest_rel(dh, dl) if n > 1 else (float("nan"), float("nan"))
    summary = {
        "models": [r["seed"] for r in results],
        "n_models": n,
        "per_model": {str(r["seed"]): {
            "base_auc": r["base_auc"], "d_high": r["d_high"],
            "d_low": r["d_low"], "d_random_mean": r["d_random_mean"],
            "d_random_std": r["d_random_std"],
            "high_minus_low": r["high_minus_low"]} for r in results},
        "d_high_across_models": ci(dh),
        "d_low_across_models": ci(dl),
        "d_random_mean_across_models": ci(dr_mean),
        "d_random_std_mean": round(float(dr_std.mean()), 6),
        "low_minus_high": ci(diff_lh),
        "high_minus_low": ci(dh - dl),
        "sign_count_high_gt_low": int((dh > dl).sum()),
        "paired_t_high_vs_low": {"t": round(float(t), 3),
                                 "p": round(float(p), 6)},
        "note": ("fixed 64-neuron groups (ties by neuron index); joint "
                 "recurrent ablation; paired encoding seed 2024; random null "
                 "rng default_rng(7) identical across models; eval = old "
                 "patients 1000pos+1000neg rng seed 100 "
                 "(state_rc1_validate construction)."),
    }
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"),
              ensure_ascii=False, indent=1)
    log(f"summary: d_high {summary['d_high_across_models']['mean']:+.4f} | "
        f"d_low {summary['d_low_across_models']['mean']:+.4f} | "
        f"low-high {summary['low_minus_high']['mean']:+.4f} "
        f"CI {summary['low_minus_high']['ci95']} | "
        f"sign {summary['sign_count_high_gt_low']}/{n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    results = []
    for s in seeds:
        rp = os.path.join(OUT, f"result_seed{s}.json")
        if os.path.exists(rp):
            log(f"seed {s} skip (resume)")
            results.append(json.load(open(rp, encoding="utf-8")))
            continue
        t0 = time.time()
        results.append(run_model(s))
        log(f"seed {s} done in {(time.time() - t0) / 60:.1f} min")
    summarise(results)


if __name__ == "__main__":
    main()
