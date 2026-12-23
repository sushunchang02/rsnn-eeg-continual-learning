# -*- coding: utf-8 -*-
"""Stage-3 E-B: coverage control (coverage_control.json).

Reviewer: "coverage is the reason gating fails" needs a direct intervention
test. aligned_sdir at r=0 with the lambda-gain multiplier x{1,3,5}
(equivalently gamma in {2,6,10} inside P = exp(-gamma*lambda*Ihat + beta*Ahat)),
20 adaptation seeds, CORRECT norm matching (D5 implementation: before-
snapshot strictly BEFORE optimizer.step(); rescale to the arm's own
ungated AdamW probe norm). Paired against the existing D6 ungated control
(stage2 cells, same batch construction).

Must-record per arm: F/T2, |delta| audit, activation (fraction of feedback
windows with lambda>0), coverage (element fraction P<1), P quantiles,
committed-vs-ungated cosine; then the activation-coverage-gain relation.

    python -X utf8 scripts/stage3_eb.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from stage1_common import DEVICE, CachedLoader, flat_cat, log, restore, snapshot

STAGE3 = os.path.join(ROOT, "outputs", "remediation_v2", "stage3")
CELLS = os.path.join(STAGE3, "cells_eb")
os.makedirs(CELLS, exist_ok=True)
LR = 2e-3
ARMS = {"x1_gamma2": 2.0, "x3_gamma6": 6.0, "x5_gamma10": 10.0}


def fnorm(delta):
    return float(torch.sqrt(sum((d ** 2).sum() for d in delta)))



def log(m):
    print(f'[eb ' + time.strftime('%H:%M:%S') + f'] {m}', flush=True)

def main():
    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.continual.diagnostics import measure
    from eeg_cl.continual.plasticity import apply_masked_step, plasticity_gain
    from eeg_cl.continual.trainer import evaluate_auc
    from eeg_cl.data.preprocess import build_window_index

    q1._setup()
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    old0 = q1.old_auc_global
    srm, snm, dref = q1.SR_MASK, q1.SN_MASK, CachedLoader(q1._dref)
    fisher = q1.FISHER

    def ref_grad():
        q1._model.zero_grad(set_to_none=True)
        for xb, yb, _ in dref:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                l = nn.functional.cross_entropy(q1._model(xb), yb)
            (l / len(dref)).backward()
        g = flat_cat([p.grad.detach().clone() for p in q1._model.parameters()
                      if p.grad is not None]).float()
        q1._model.zero_grad(set_to_none=True)
        return g

    def run_arm(gamma, batches, seed):
        q1._model.load_state_dict(q1.CHAMP_SD)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(q1._model.parameters(), lr=LR, weight_decay=2e-4)
        g_keys = {n for n, p in q1._model.named_parameters() if p.requires_grad}
        sdir_hist = []
        P = None
        lam_traj = []
        frac_lt1, cosines, achieved, ung = [], [], [], []
        Pq = []
        step = 0
        model = q1._model
        model.train()
        for xb, yb in batches:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb,
                                                   label_smoothing=0.05)
            loss.backward()
            # ungated probe (norm target + direction)
            psU, stU = snapshot(model, opt)
            opt.step()
            names = [n for n, _ in model.named_parameters()]
            delta_un = {n: p.detach() - psU[n] for n, p in
                        zip(names, model.parameters())}
            n_un = fnorm(list(delta_un.values()))
            ung.append(n_un)
            lam = None
            if step % 20 == 0:
                g_ref = ref_grad()
                d_sel = [delta_un[n] for n in names if n in g_keys]
                s = float(torch.dot(g_ref, flat_cat(d_sel)).item())
                sdir_hist.append(abs(s))
                run = float(np.mean(sdir_hist[-40:])) + 1e-12
                lam = float(np.clip(s / run, 0.0, 2.0))
                lam_traj.append(lam)
            restore(model, opt, psU, stU)
            if lam is not None:
                P = plasticity_gain(fisher, lam, gamma=gamma, p_min=0.05,
                                    A_new={n_: p_.grad.detach().abs()
                                           for n_, p_ in
                                           model.named_parameters()
                                           if p_.grad is not None},
                                    beta=0.3)
            if P is None:
                P = plasticity_gain(fisher, 0.0, gamma=gamma, p_min=0.05)
            before = {n_: p_.detach().clone()
                      for n_, p_ in model.named_parameters()}
            apply_masked_step(model, opt, P, clip_norm=1.0)
            dm = [p_.detach() - before[n_] for n_, p_ in
                  model.named_parameters()]
            n_m = fnorm(dm)
            scale = (n_un / (n_m + 1e-12)) if n_m > 0 else 0.0
            with torch.no_grad():
                for n_, p_ in model.named_parameters():
                    p_.copy_(before[n_] + (p_.detach() - before[n_]) * scale)
            achieved.append(fnorm([p_.detach() - before[n_]
                                   for n_, p_ in model.named_parameters()]))
            pf = torch.cat([p.reshape(-1) for p in P.values()])
            frac_lt1.append(float((pf < 1.0).float().mean()))
            if step % 20 == 0:
                Pq.append([round(float(np.quantile(pf.numpy(), qq)), 4)
                           for qq in (0.05, 0.25, 0.5, 0.75, 0.95)])
            du = torch.cat([x.reshape(-1) for x in delta_un.values()])
            dd = torch.cat([x.reshape(-1) for x in dm]) * scale
            cosines.append(float(torch.dot(du, dd) /
                                 (du.norm() * dd.norm() + 1e-12)))
            step += 1
        oa = evaluate_auc(model, q1.OLD_EVAL, q1.device)
        na = evaluate_auc(model, q1.T2_EVAL, q1.device)
        return {"old_after": round(oa, 4), "t2_auc": round(na, 4),
                "delta_norm_mean": round(float(np.mean(achieved)), 6),
                "diag": {"frac_windows_lambda_pos":
                             round(float(np.mean([x > 0 for x in lam_traj])), 3)
                             if lam_traj else None,
                         "frac_P_lt_1_mean":
                             round(float(np.mean(frac_lt1)), 4),
                         "P_quantiles_windows": Pq,
                         "cos": round(float(np.mean(cosines)), 4),
                         "ungated_norm_mean": round(float(np.mean(ung)), 6)}}

    cells = []
    for s in range(20):
        torch.manual_seed(s)
        ld = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                       0.0, seed=s)
        batches = [(xb, yb) for xb, yb, _ in ld if xb.size(0) == 64][:36]
        del ld
        for name, gamma in ARMS.items():
            cp = os.path.join(CELLS, f"eb_{name}_s{s}.json")
            if os.path.exists(cp):
                rec = json.load(open(cp, encoding="utf-8"))
            else:
                rec = run_arm(gamma, batches, s)
                rec.update({"arm": name, "gamma": gamma, "seed": s})
                rec["forgetting"] = round(old0 - rec["old_after"], 4)
                json.dump(rec, open(cp, "w"), ensure_ascii=False)
            cells.append(rec)
        log(f"seed {s} done ({time.time():.0f}s)")

    # D6 ungated control (same batch construction)
    ung = {}
    d6dir = os.path.join(ROOT, "outputs", "remediation_v2", "decisive",
                         "stage2", "cells")
    for s in range(20):
        p = os.path.join(d6dir, f"d6_ungated_s{s}.json")
        if os.path.exists(p):
            ung[s] = json.load(open(p, encoding="utf-8"))["forgetting"]

    from scipy import stats
    table = {}
    for name in ARMS:
        per = [c for c in cells if c["arm"] == name]
        F = [c["forgetting"] for c in per]
        common = sorted(set(c["seed"] for c in per) & set(ung))
        paired = None
        if len(common) >= 8:
            fv = [ung[s] for s in common]
            av = [c["forgetting"] for c in per if c["seed"] in common]
            av = [next(c["forgetting"] for c in per if c["seed"] == s)
                  for s in common]
            t, p = stats.ttest_rel(fv, av)
            try:
                _, wp = stats.wilcoxon(fv, av)
            except Exception:
                wp = None
            paired = {"n": len(common),
                      "mean_diff_ungated_minus_gated":
                          round(float(np.mean(np.array(fv) - np.array(av))), 4),
                      "paired_t_p": round(float(p), 4),
                      "wilcoxon_p": round(float(wp), 4) if wp is not None else None}
        table[name] = {
            "gamma": ARMS[name],
            "F_mean": round(float(np.mean(F)), 4),
            "F_std": round(float(np.std(F, ddof=1)), 4),
            "T2_mean": round(float(np.mean([c["t2_auc"] for c in per])), 4),
            "delta_norm_mean": round(float(np.mean([c["delta_norm_mean"]
                                                    for c in per])), 6),
            "activation": {"frac_windows_lambda_pos": round(float(np.mean(
                [c["diag"]["frac_windows_lambda_pos"] for c in per
                 if c["diag"]["frac_windows_lambda_pos"] is not None])), 3),
                "coverage_frac_P_lt_1": round(float(np.mean(
                    [c["diag"]["frac_P_lt_1_mean"] for c in per])), 4),
                "cos": round(float(np.mean([c["diag"]["cos"] for c in per])), 4),
                "P_quantiles_first_window": per[0]["diag"]["P_quantiles_windows"][:1]},
            "paired_vs_ungated": paired}
    out = {"cell": {"r": 0.0, "lr": LR},
           "control": {"source": "stage2/cells/d6_ungated_s*.json",
                       "F_mean": round(float(np.mean(list(ung.values()))), 4)
                       if ung else None, "n": len(ung)},
           "arms": table,
           "relation": "激活率-覆盖面-增益关系见 arms 表（lambda 增益 x1/x3/x5 "
                       "= gamma 2/6/10，覆盖 P<1 比例应随档上升）",
           "cells": cells}
    json.dump(out, open(os.path.join(STAGE3, "coverage_control.json"), "w"),
              ensure_ascii=False, indent=1)
    log("wrote coverage_control.json")
    for k, v in table.items():
        log(f"{k}: F={v['F_mean']}±{v['F_std']} cov={v['activation']['coverage_frac_P_lt_1']} "
            f"paired_p={v['paired_vs_ungated'] and v['paired_vs_ungated']['paired_t_p']}")


if __name__ == "__main__":
    main()
