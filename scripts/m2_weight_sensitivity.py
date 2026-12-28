# -*- coding: utf-8 -*-
"""M2: sensitivity of the high/low group split (and of the ablation-damage
reversal) to the weighting of the two contribution-score components.

The combined contribution is a rank average
    R_w = w * rank(R) + (1 - w) * rank(R_geo)
with w = 0.5 in the paper. Here w is swept over {0, 0.25, 0.5, 0.75, 1.0}
(w=0: pure geometry R_geo; w=1: pure performance R). For each w we report
group membership (same quantile rule as state_rc1.py), Jaccard overlap with
the w=0.5 groups, and Spearman correlation with the w=0.5 ranking.

Then, for the extreme weights (w=0: pure geometry; w=1: pure performance),
the joint group-ablation damage evaluation of
experiments/state_rc1_validate.py is re-run (paired-seed mask-and-rerun
forward passes on the 1000+1000 reference loader, 40 size-matched random
groups per group) to test whether the "low group damage > high group
damage" reversal persists under different score weightings. The w=0.5 row
is taken from the finished state_rc1_validation run (identical protocol)
instead of being recomputed.

Stability footnote: contrib_rep0/rep1 (800+800 reference subsets, seeds
200/201) are used to rank-correlate their w=0.5 combined ranks with the
primary ones. contrib_rep2 is corrupt and skipped.

Run from code/::

    python -X utf8 scripts/m2_weight_sensitivity.py
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import (  # noqa: E402
    build_window_index, split_patients, subset_index, take_indices,
)
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.contribution import combined_rank, task_auc  # noqa: E402
from eeg_cl.state.geometry import class_geometry  # noqa: E402
from eeg_cl.state.recording import collect_representations  # noqa: E402

RUN_DIR = os.path.join(ROOT, "outputs", "ordered_701515")
CONTRIB = os.path.join(ROOT, "outputs", "state_rc1", "contrib_primary.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "remediation_v2", "m2_weight_sensitivity")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
ABLATION_WEIGHTS = (0.0, 1.0)  # w=0.5 reuses state_rc1_validation (identical protocol)
VALIDATION_JSON = os.path.join(ROOT, "outputs", "state_rc1_validation", "metrics.json")
PAIR_SEED = 2024
N_RAND = 40


def log(m):
    print(f"[m2 {time.strftime('%H:%M:%S')}] {m}", flush=True)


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


def make_ref_loader(a, seed=100, n_pos=1000, n_neg=1000, workers=4):
    """Identical to experiments/state_rc1_validate.make_ref_loader."""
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


def weighted_rank(R, R_geo, w):
    return w * rankdata(R) + (1.0 - w) * rankdata(R_geo)


def groups(Rc):
    hi = Rc >= np.quantile(Rc, 0.75)
    lo = Rc <= np.quantile(Rc, 0.25)
    return np.where(hi)[0], np.where(lo)[0]


def jaccard(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / max(1, len(a | b))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(CONTRIB)
    R, R_geo = d["R"], d["R_geo"]
    assert combined_rank(R, R_geo).shape == (256,)

    # ---- weight sweep ----
    Rc_ref = weighted_rank(R, R_geo, 0.5)
    hi_ref, lo_ref = groups(Rc_ref)
    sweep = {}
    for w in WEIGHTS:
        Rc = weighted_rank(R, R_geo, w)
        hi, lo = groups(Rc)
        rho, _ = spearmanr(Rc, Rc_ref)
        sweep[str(w)] = {
            "n_high": int(len(hi)), "n_low": int(len(lo)),
            "high_idx": hi.tolist(), "low_idx": lo.tolist(),
            "jaccard_high_vs_w0.5": float(jaccard(hi, hi_ref)),
            "jaccard_low_vs_w0.5": float(jaccard(lo, lo_ref)),
            "spearman_vs_w0.5": float(rho),
        }
        log(f"w={w}: n_hi {len(hi)} n_lo {len(lo)} "
            f"J_hi {sweep[str(w)]['jaccard_high_vs_w0.5']:.3f} "
            f"J_lo {sweep[str(w)]['jaccard_low_vs_w0.5']:.3f} rho {rho:.4f}")

    # ---- stability footnote (rep0/rep1; rep2 corrupt, skipped) ----
    stability = {}
    for rep in (0, 1):
        c = np.load(os.path.join(ROOT, "outputs", "state_rc1", f"contrib_rep{rep}.npz"))
        Rc_rep = combined_rank(c["R"], c["R_geo"])
        rho, _ = spearmanr(Rc_rep, Rc_ref)
        stability[f"rep{rep}"] = {"spearman_vs_primary_w0.5": float(rho)}
    log(f"stability: {stability}")

    # ---- group ablation damage for extreme weights ----
    model, a = load_champion(device)
    ld = make_ref_loader(a)
    log("champion + reference loader (seed 100, 1000+1000) ready")

    def collect_paired(ablate=None):
        torch.manual_seed(PAIR_SEED)
        return collect_representations(model, ld, device, ablate=ablate)

    z0, y0, p0, _ = collect_paired()
    base_auc = task_auc(y0, p0)
    base_jsep = class_geometry(z0, y0)["J_sep"]
    log(f"paired baseline AUC {base_auc:.4f} | J_sep {base_jsep:.4f}")

    prog_path = os.path.join(OUT_DIR, "ablation_progress.npz")
    effects = {}
    if os.path.exists(prog_path):
        with np.load(prog_path) as pd_:
            for k in pd_.files:
                effects[k] = float(pd_[k])

    def group_effect(key, idx):
        if key in effects:
            return effects[key], effects[key + "_j"]
        zg, _, pg, _ = collect_paired(ablate=idx)
        da = base_auc - task_auc(y0, pg)
        dj = base_jsep - class_geometry(zg, y0)["J_sep"]
        effects[key], effects[key + "_j"] = float(da), float(dj)
        np.savez_compressed(prog_path, **effects)
        return float(da), float(dj)

    rng = np.random.default_rng(7)
    ablation = {}
    for w in ABLATION_WEIGHTS:
        hi, lo = groups(weighted_rank(R, R_geo, w))
        da_hi, dj_hi = group_effect(f"w{w}_high", hi)
        da_lo, dj_lo = group_effect(f"w{w}_low", lo)
        rand_hi = np.array([group_effect(f"w{w}_rh{k}", rng.choice(256, size=len(hi),
                                                                 replace=False))[0]
                            for k in range(N_RAND)])
        rand_lo = np.array([group_effect(f"w{w}_rl{k}", rng.choice(256, size=len(lo),
                                                                 replace=False))[0]
                            for k in range(N_RAND)])
        ablation[str(w)] = {
            "n_high": int(len(hi)), "n_low": int(len(lo)),
            "d_auc_high": da_hi, "d_auc_low": da_lo,
            "d_jsep_high": dj_hi, "d_jsep_low": dj_lo,
            "random_sized_high_mean": float(rand_hi.mean()),
            "random_sized_high_std": float(rand_hi.std()),
            "random_sized_low_mean": float(rand_lo.mean()),
            "random_sized_low_std": float(rand_lo.std()),
            "p_high_vs_random": float((rand_hi >= da_hi).mean()),
            "p_low_vs_random": float((rand_lo >= da_lo).mean()),
            "low_damage_exceeds_high": bool(da_lo > da_hi),
        }
        log(f"w={w}: dAUC high {da_hi:+.4f} (rand {rand_hi.mean():+.4f}±{rand_hi.std():.4f}) | "
            f"low {da_lo:+.4f} (rand {rand_lo.mean():+.4f}±{rand_lo.std():.4f}) | "
            f"low>high: {da_lo > da_hi}")

    # w=0.5 row: reuse the finished state_rc1_validation run — identical
    # protocol (same loader seed/sizes, PAIR_SEED 2024, n_rand 40); its random
    # nulls were drawn with the S_r (high) size for both groups.
    with open(VALIDATION_JSON, encoding="utf-8") as f:
        v = json.load(f)["group_ablation"]
    ablation["0.5"] = {
        "source": "outputs/state_rc1_validation/metrics.json (identical paired protocol; "
                  "random nulls drawn at high-group size for both groups)",
        "n_high": int((Rc_ref >= np.quantile(Rc_ref, 0.75)).sum()),
        "n_low": int((Rc_ref <= np.quantile(Rc_ref, 0.25)).sum()),
        "d_auc_high": float(v["sr"]["d_auc"]), "d_auc_low": float(v["sn"]["d_auc"]),
        "d_jsep_high": float(v["sr"]["d_jsep"]), "d_jsep_low": float(v["sn"]["d_jsep"]),
        "random_sized_high_mean": float(v["random_mean_auc"]),
        "random_sized_high_std": float(v["random_std_auc"]),
        "random_sized_low_mean": float(v["random_mean_auc"]),
        "random_sized_low_std": float(v["random_std_auc"]),
        "p_high_vs_random": float(v["sr_p"]), "p_low_vs_random": float(v["sn_p"]),
        "low_damage_exceeds_high": bool(v["sn"]["d_auc"] > v["sr"]["d_auc"]),
    }
    log(f"w=0.5 (reused state_rc1_validation): dAUC high {v['sr']['d_auc']:+.4f} | "
        f"low {v['sn']['d_auc']:+.4f}")

    res = {
        "task": "M2 score-weight sensitivity",
        "model": "outputs/ordered_701515 (champion RSNN)",
        "score": "R_w = w*rank(R) + (1-w)*rank(R_geo); R, R_geo from contrib_primary.npz "
                 "(primary reference set, seed 100, 1500+1500)",
        "group_rule": "high = R_w >= q0.75; low = R_w <= q0.25 (same as state_rc1.py)",
        "weights": list(WEIGHTS),
        "sweep": sweep,
        "stability_repeats": {
            "note": "contrib_rep0/rep1 (800+800 subsets, seeds 200/201); contrib_rep2 corrupt, skipped",
            **stability,
        },
        "ablation": {
            "protocol": "paired-seed (2024) mask-and-rerun on the 1000+1000 reference loader "
                        "(state_rc1_validate.make_ref_loader); 40 size-matched random groups "
                        "per group; dAUC = base_auc - ablated_auc (positive = damage)",
            "base_auc": float(base_auc), "base_jsep": float(base_jsep),
            "n_random": N_RAND, "rng_seed": 7,
            "results": ablation,
        },
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---- readable summary ----
    lines = ["# M2 — score-weight sensitivity", "",
             "## Group membership vs w = 0.5", "",
             "| w (weight on R) | n_high | n_low | Jaccard high | Jaccard low | Spearman vs w=0.5 |",
             "|---|---|---|---|---|---|"]
    for w in WEIGHTS:
        s = sweep[str(w)]
        lines.append(f"| {w} | {s['n_high']} | {s['n_low']} | "
                     f"{s['jaccard_high_vs_w0.5']:.3f} | {s['jaccard_low_vs_w0.5']:.3f} | "
                     f"{s['spearman_vs_w0.5']:.4f} |")
    lines += ["", f"Stability of w=0.5 ranking vs repeat subsets: "
                  f"rep0 ρ={stability['rep0']['spearman_vs_primary_w0.5']:.4f}, "
                  f"rep1 ρ={stability['rep1']['spearman_vs_primary_w0.5']:.4f} "
                  f"(rep2 corrupt, skipped).", "",
              "## Group ablation damage (dAUC, paired seed 2024, 1000+1000 ref windows)", "",
              f"Base AUC {base_auc:.4f}. Random nulls are 40 size-matched groups.", "",
              "| w | dAUC high | rand(high-sized) | p | dAUC low | rand(low-sized) | p | low > high? |",
              "|---|---|---|---|---|---|---|---|"]
    for w in sorted(ablation, key=float):
        r = ablation[str(w)]
        src = " (from state_rc1_validation)" if "source" in r else ""
        lines.append(f"| {w}{src} | {r['d_auc_high']:+.4f} | "
                     f"{r['random_sized_high_mean']:+.4f}±{r['random_sized_high_std']:.4f} | "
                     f"{r['p_high_vs_random']:.3f} | {r['d_auc_low']:+.4f} | "
                     f"{r['random_sized_low_mean']:+.4f}±{r['random_sized_low_std']:.4f} | "
                     f"{r['p_low_vs_random']:.3f} | {r['low_damage_exceeds_high']} |")
    lines.append("")
    with open(os.path.join(OUT_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"done -> {OUT_DIR}")


if __name__ == "__main__":
    main()
