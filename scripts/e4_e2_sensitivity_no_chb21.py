"""Tasks 2 & 3 of the chb21 sensitivity package.

Task 2: E4 participant-level metrics recomputed with chb21 excluded, straight
from outputs/remediation_v2/e4_participant/results.json (no re-inference):
macro over chb22/23/24, pooled confusion counts, event-level 25/26.

Task 3: E2 conservative model-level paired statistics. The 25 adaptations per
arm (5 base models x 5 seeds) are dependent within a base model, so seeds are
averaged inside each model first and arms are compared across n=5 models with
a paired t-test (df=4): dynamic - lr_matched and dynamic - finetune, on
forgetting (F) and t2_auc.

Results merge into outputs/remediation_v2/sensitivity_no_chb21.json; the E2
table is also written to outputs/remediation_v2/e2_crossmodel/model_level_paired.json.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
E4_JSON = os.path.join(ROOT, "outputs", "remediation_v2", "e4_participant", "results.json")
E2_CELLS = os.path.join(ROOT, "outputs", "remediation_v2", "e2_crossmodel", "cells")
OUT_JSON = os.path.join(ROOT, "outputs", "remediation_v2", "sensitivity_no_chb21.json")
OUT_E2 = os.path.join(ROOT, "outputs", "remediation_v2", "e2_crossmodel", "model_level_paired.json")

KEPT = ["chb22", "chb23", "chb24"]
EXCLUDED = "chb21"


def task2():
    with open(E4_JSON, encoding="utf-8") as f:
        e4 = json.load(f)
    pp = e4["per_participant"]

    macro = {}
    for k in ("auc", "ap", "specificity", "sensitivity", "precision", "f1"):
        macro[k] = float(np.mean([pp[c][k] for c in KEPT]))

    tp = sum(pp[c]["tp"] for c in KEPT)
    fp = sum(pp[c]["fp"] for c in KEPT)
    fn = sum(pp[c]["fn"] for c in KEPT)
    tn = sum(pp[c]["tn"] for c in KEPT)
    n = sum(pp[c]["n"] for c in KEPT)
    n_pos = sum(pp[c]["n_pos"] for c in KEPT)
    sens = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    pooled = {
        "n": n, "n_pos": n_pos, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "specificity": tn / max(1, tn + fp),
        "sensitivity": sens,
        "precision": prec,
        "f1": 2 * prec * sens / max(1e-12, prec + sens),
        "acc": (tp + tn) / n,
        "auc": "N/A (pooled AUC requires window-level probabilities; "
               "task1 ensemble restricted AUC is the analogous quantity)",
        "ap": "N/A (requires window-level probabilities)",
    }

    ev = e4["event_level"]["per_participant"]
    n_seiz = sum(ev[c]["n_seizures"] for c in KEPT)
    det = sum(ev[c]["detected"] for c in KEPT)
    fpw = sum(ev[c]["fp_windows"] for c in KEPT)
    hours = sum(ev[c]["hours"] for c in KEPT)
    lat_mean = sum(ev[c]["latency_s_mean"] * ev[c]["detected"] for c in KEPT) / det
    event_level = {
        "n_seizures": n_seiz,
        "detected": det,
        "event_sensitivity": det / n_seiz,
        "latency_s_mean_detected_weighted": float(lat_mean),
        "latency_s_median": "N/A (per-event latencies not stored in results.json)",
        "fp_windows": fpw,
        "hours": hours,
        "fa_per_hour": fpw / hours,
    }

    return {
        "task2_e4_participant_no_chb21": {
            "source": "outputs/remediation_v2/e4_participant/results.json (counts only; no re-inference)",
            "excluded_patient": EXCLUDED,
            "kept_participants": KEPT,
            "macro_test_3participants": macro,
            "pooled_test": pooled,
            "event_level_pooled": event_level,
            "reference_with_chb21": {
                "macro_test_4participants": e4["macro_test_4participants"],
                "pooled_event_sensitivity": e4["event_level"]["pooled_test"]["event_sensitivity"],
            },
        }
    }


def paired(diff):
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    t, p = stats.ttest_1samp(diff, 0.0)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    half = tcrit * sd / np.sqrt(n)
    return {"n_models": n, "mean_diff": mean, "sd_diff": sd,
            "ci95": [mean - half, mean + half], "t": float(t), "df": n - 1, "p": float(p)}


def task3():
    cells = {}
    for f in glob.glob(os.path.join(E2_CELLS, "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        cells[(d["model_seed"], d["seed"], d["arm"])] = d
    model_seeds = sorted({k[0] for k in cells})
    seeds = sorted({k[1] for k in cells})
    arms = sorted({k[2] for k in cells})
    assert len(cells) == len(model_seeds) * len(seeds) * len(arms), "missing cells"

    # average over adaptation seeds within each base model -> one value per model per arm
    per_model = {}
    for ms in model_seeds:
        per_model[ms] = {}
        for arm in arms:
            vals_F = [cells[(ms, s, arm)]["forgetting"] for s in seeds]
            vals_T = [cells[(ms, s, arm)]["t2_auc"] for s in seeds]
            per_model[ms][arm] = {"F": float(np.mean(vals_F)), "t2_auc": float(np.mean(vals_T))}

    def diff_series(metric, a, b):
        return [per_model[ms][a][metric] - per_model[ms][b][metric] for ms in model_seeds]

    comparisons = {}
    for a, b in (("dynamic", "lr_matched"), ("dynamic", "finetune")):
        for metric, label in (("F", "forgetting"), ("t2_auc", "t2_auc")):
            d = diff_series(metric, a, b)
            comparisons[f"{a}_minus_{b}_{label}"] = {
                "per_model_diffs": {str(ms): float(v) for ms, v in zip(model_seeds, d)},
                **paired(d),
            }

    return {
        "task3_e2_model_level_paired": {
            "design": "conservative two-stage: average the 5 adaptation seeds within each "
                      "base model, then paired t-test across n=5 base models (df=4); "
                      "seeds 42-46, arms dynamic / lr_matched / finetune.",
            "per_model_arm_means": {str(ms): v for ms, v in per_model.items()},
            "comparisons": comparisons,
        }
    }


def main():
    t2 = task2()
    t3 = task3()

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    result = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            result = json.load(f)
    result.update(t2)
    result.update({"task3_e2_model_level_paired": t3["task3_e2_model_level_paired"]["comparisons"]})
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(OUT_E2, "w", encoding="utf-8") as f:
        json.dump(t3, f, ensure_ascii=False, indent=2)

    print("[task2] macro (chb22-24):", json.dumps({k: round(v, 4) for k, v in t2["task2_e4_participant_no_chb21"]["macro_test_3participants"].items()}))
    pooled = t2["task2_e4_participant_no_chb21"]["pooled_test"]
    print("[task2] pooled:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pooled.items()})
    print("[task2] events:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t2["task2_e4_participant_no_chb21"]["event_level_pooled"].items()}))
    for name, c in t3["task3_e2_model_level_paired"]["comparisons"].items():
        print(f"[task3] {name}: mean {c['mean_diff']:.4f} "
              f"CI95 [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}] p {c['p']:.4f}")
    print(f"[done] wrote {OUT_JSON} and {OUT_E2}")


if __name__ == "__main__":
    main()
