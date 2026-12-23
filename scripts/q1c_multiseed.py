# -*- coding: utf-8 -*-
"""P0-1: hardest-cell (r=0.66, lr=2e-3) baseline multi-seed matrix.

Already available (referenced, NOT rerun):
  state_feedback(gamma=2) 5 seeds  -> outputs/remediation_v2/powered_comparison.json
  er_true                   5 seeds  -> same file
  finetune seeds 0-2               -> outputs/remediation_v2/rerun.json

New training (scripts/remediation.py run_train_cell, import-only reuse):
  finetune                    seeds {3,4}
  ewc(lambda=10)              seeds {0..4}
  fixed_protect(gamma=2)      seeds {0..4}
  owm                         seeds {0..4}   (aux per q2_completion.t4)
  lwf                         seeds {0..4}   (aux per q2_completion.t4)
= 22 runs, resumable via cells/q1c_*.json.

Output: outputs/remediation_v2/q1_package/baseline_multiseed.json with per-cell
F / T2 AUC / epoch loss and 5-seed mean+-std + Welch t vs the sf arm for every
method with >=3 seeds.

    python -X utf8 scripts/q1c_multiseed.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

REM = os.path.join(ROOT, "outputs", "remediation_v2")
PKG = os.path.join(REM, "q1_package")
os.makedirs(PKG, exist_ok=True)

RATIO, LR = 0.66, 2e-3
CELLS = {"finetune": [3, 4],
         "ewc": [0, 1, 2, 3, 4],
         "fixed_protect": [0, 1, 2, 3, 4],
         "owm": [0, 1, 2, 3, 4],
         "lwf": [0, 1, 2, 3, 4]}


def log(m):
    print(f"[p01 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    import torch
    import remediation as rem
    q1 = rem.setup()  # q1_batch globals + index monkey-patch

    from eeg_cl.state.recording import collect_representations

    # ---- aux for ewc / lwf / owm, copied from q2_completion.t4 ----
    theta_star = {n: p.detach().cpu().clone() for n, p in q1._model.named_parameters()}
    torch.manual_seed(2024)
    _, y_ref, _, _ = collect_representations(q1._model, q1._dref, q1.device)
    zs, xin = [], []
    for xb, _, _ in q1._dref:
        xb = xb.to(q1.device)
        with torch.no_grad():
            _, st = q1._model(xb, return_states=True)
        zs.append(st["spk"].float().mean(2).cpu())
        xin.append(xb.float().mean(1).cpu())
    Z = torch.cat(zs).numpy()
    Xin = torch.cat(xin).numpy()

    def proj(A, ridge=1e-3):
        A = A - A.mean(0)
        N, d = A.shape
        M = A @ A.T + ridge * np.eye(N)
        P = np.eye(d) - A.T @ np.linalg.solve(M, A)
        return torch.tensor(P, dtype=torch.float32)

    import copy
    old_model = copy.deepcopy(q1._model).eval()
    for p_ in old_model.parameters():
        p_.requires_grad_(False)
    aux_full = {"theta_star": theta_star, "ewc_lambda": 10.0,
                "si_omega": {n: torch.sqrt(f) for n, f in q1.FISHER.items()},
                "old_model": old_model, "lwf_alpha": 1.0, "lwf_T": 2.0,
                "projector_in": proj(Xin), "projector_hid": proj(Z)}
    log("setup ok | old0 %.4f" % q1.old_auc_global)

    new_cells = []
    for cond, seeds in CELLS.items():
        for s in seeds:
            tag = f"q1c_r{RATIO}_{cond}_s{s}"
            aux = None
            if cond in ("ewc", "lwf", "owm"):
                aux = dict(aux_full)
                if cond == "ewc":
                    aux = {"theta_star": theta_star, "ewc_lambda": 10.0,
                           "si_omega": aux_full["si_omega"]}
            r = rem.run_train_cell(tag, RATIO, LR, cond, torch_seed=s,
                                   loader_seed=s,
                                   gamma=2.0 if cond == "fixed_protect" else 6.0,
                                   aux=aux)
            new_cells.append({k: r[k] for k in
                              ("tag", "cond", "forgetting", "t2_auc", "torch_seed",
                               "epoch_loss", "loss_nan", "loss_max", "old0",
                               "old_after")})

    # ---- aggregate 5-seed stats ----
    pc = json.load(open(os.path.join(REM, "powered_comparison.json"), encoding="utf-8"))
    r3 = json.load(open(os.path.join(REM, "rerun.json"), encoding="utf-8"))
    sf = pc["state_feedback_gamma2"]["F_5seeds"]
    er = pc["er_true"]["F_5seeds"]
    ft = [c["forgetting"] for c in r3["cells"]
          if c["ratio"] == RATIO and c["cond"] == "finetune" and c.get("torch_seed") in (0, 1, 2)]
    ft += [c["forgetting"] for c in new_cells if c["cond"] == "finetune"]
    arms = {"state_feedback(g=2)": sf, "er_true": er, "finetune": sorted(ft)}
    for cond in ("ewc", "fixed_protect", "owm", "lwf"):
        arms[cond] = [c["forgetting"] for c in new_cells if c["cond"] == cond]

    from scipy import stats
    table = {}
    for name, vals in arms.items():
        v = [float(x) for x in vals]
        row = {"F_5seeds": [round(x, 4) for x in v],
               "F_mean": round(float(np.mean(v)), 4),
               "F_std": round(float(np.std(v)), 4), "n": len(v)}
        if len(v) == 5 and name != "state_feedback(g=2)":
            t, p = stats.ttest_ind(sf, v, equal_var=False)
            row["welch_vs_sf"] = {"t": round(float(t), 3), "p": round(float(p), 4)}
        table[name] = row

    res = {"cell": {"ratio": RATIO, "lr": LR},
           "references": {"sf_er_5seed": "powered_comparison.json",
                          "finetune_s0_2": "rerun.json"},
           "new_cells": new_cells, "methods": table,
           "note": "ewc lambda=10 (spec); fixed_protect at the unified working "
                   "point gamma=2; owm/lwf aux exactly as q2_completion.t4; "
                   "Welch t-test vs state_feedback(g=2) arm, two-sided."}
    json.dump(res, open(os.path.join(PKG, "baseline_multiseed.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    log("wrote baseline_multiseed.json")
    for k, v in table.items():
        log(f"{k}: F={v['F_mean']}+-{v['F_std']} {v.get('welch_vs_sf', '')}")


if __name__ == "__main__":
    main()
