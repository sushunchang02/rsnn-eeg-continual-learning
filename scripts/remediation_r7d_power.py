# -*- coding: utf-8 -*-
"""R7d: powered 5v5 comparison at the hardest cell (CHB r=0.66, lr=2e-3).

Adds seeds {1,2,3,4} for both arms (seed-0 values already exist in R3's
rerun.json: state_feedback(gamma=2) 0.0439, er_true 0.0078):
  state_feedback(gamma=2, beta=0.3, p_min=0.05) x seeds {1,2,3,4}
  er_true (1024-window reservoir, 30% mix)            x seeds {1,2,3,4}
Training reuses scripts/remediation.py's run_train_cell (import-only; that
file is never modified) — same protocol, torch_seed=loader_seed=s.

Reports 5-seed mean+-std per arm and a Welch t-test (scipy).

Output: outputs/remediation_v2/powered_comparison.json

    python -X utf8 scripts/remediation_r7d_power.py [--batch-divisor 1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

OUT = os.path.join(ROOT, "outputs", "remediation_v2")
RATIO, LR = 0.66, 2e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-divisor", type=int, default=1)
    args = ap.parse_args()
    assert args.batch_divisor == 1, "run_train_cell has no batch hook; divisor unused"

    import remediation as rem  # read-only reuse of R3's cell machinery

    r3p = os.path.join(OUT, "rerun.json")
    r3 = json.load(open(r3p, encoding="utf-8"))
    sf0 = [c for c in r3["cells"]
           if c["ratio"] == RATIO and c["cond"] == "state_feedback"
           and c.get("torch_seed") == 0]
    er0 = [c for c in r3["cells"]
           if c["ratio"] == RATIO and c["cond"] == "er_true" and c.get("torch_seed") == 0]
    assert sf0 and er0, "rerun.json seed-0 cells missing"

    new_cells = []
    for s in (1, 2, 3, 4):
        new_cells.append(rem.run_train_cell(f"r7d_r{RATIO}_sf_s{s}", RATIO, LR,
                                            "state_feedback", torch_seed=s,
                                            loader_seed=s, gamma=2.0))
        new_cells.append(rem.run_train_cell(f"r7d_r{RATIO}_er_s{s}", RATIO, LR,
                                            "er_true", torch_seed=s, loader_seed=s,
                                            gamma=6.0, er=True))

    sf = [sf0[0]["forgetting"]] + [c["forgetting"] for c in new_cells
                                   if c["cond"] == "state_feedback"]
    er = [er0[0]["forgetting"]] + [c["forgetting"] for c in new_cells
                                   if c["cond"] == "er_true"]
    sf_a = [sf0[0]["t2_auc"]] + [c["t2_auc"] for c in new_cells
                                 if c["cond"] == "state_feedback"]
    er_a = [er0[0]["t2_auc"]] + [c["t2_auc"] for c in new_cells
                                 if c["cond"] == "er_true"]
    from scipy import stats
    t, p = stats.ttest_ind(sf, er, equal_var=False)
    t_a, p_a = stats.ttest_ind(sf_a, er_a, equal_var=False)

    res = {
        "cell": {"ratio": RATIO, "lr": LR},
        "state_feedback_gamma2": {
            "F_5seeds": [round(float(v), 4) for v in sf],
            "F_mean": round(float(np.mean(sf)), 4),
            "F_std": round(float(np.std(sf)), 4),
            "T2AUC_5seeds": [round(float(v), 4) for v in sf_a],
            "T2AUC_mean": round(float(np.mean(sf_a)), 4)},
        "er_true": {
            "F_5seeds": [round(float(v), 4) for v in er],
            "F_mean": round(float(np.mean(er)), 4),
            "F_std": round(float(np.std(er)), 4),
            "T2AUC_5seeds": [round(float(v), 4) for v in er_a],
            "T2AUC_mean": round(float(np.mean(er_a)), 4)},
        "welch_F": {"t": round(float(t), 3), "p": round(float(p), 4)},
        "welch_T2AUC": {"t": round(float(t_a), 3), "p": round(float(p_a), 4)},
        "seed0_source": r3p,
        "new_cells": [{k: c[k] for k in ("tag", "cond", "forgetting", "t2_auc",
                                         "torch_seed", "loss_nan", "loss_max")}
                      for c in new_cells],
        "note": "seed0 from R3 rerun.json; seeds1-4 trained here with "
                "run_train_cell (same protocol). One-sided expectation "
                "(sf F > er F) is NOT assumed by the two-sided Welch test.",
    }
    json.dump(res, open(os.path.join(OUT, "powered_comparison.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("state_feedback_gamma2", "er_true",
                                          "welch_F", "welch_T2AUC")},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
