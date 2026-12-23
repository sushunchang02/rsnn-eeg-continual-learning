# -*- coding: utf-8 -*-
"""Stage-2 D6: does gating ACTIVATE at the anchorless operating point (r=0)?

D5 found the aligned closed loop inert at the anchored point (r=0.66): the
feedback windows' updates almost always IMPROVE the old-task loss -> lambda
clipped to 0 -> P==1 (gating never fires). The operating-point explanation
predicts: at r=0 (pure new-patient stream), harmful updates exist (D3: ~38%
of steps), so gating should activate — and activation may come with a
retention benefit.

Protocol: aligned_sdir arm, identical to stage2_d5 (ungated AdamW tentative
displacement -> s_dir = <grad L_ref, delta_adamw> -> lambda =
clip(s/running|s_dir|, 0, 2) -> gate -> AdamW commit), at r=0, lr=2e-3,
20 adaptation seeds, same-seed same-batch replay (36-step V1-aligned
exposure). Norm matching: TRUE matching audited in D5 style — the committed
gated step is rescaled to the arm's OWN ungated AdamW probe norm at that
step (before-snapshot strictly BEFORE optimizer.step(); the D4a lesson).

Internal control arm "ungated": plain finetune on the identical batch
sequence (the matched-norm partner for "activation -> lower F?").

References (not rerun): noanchor.json r=0 lr=2e-3 (finetune 0.0192 s0,
fixed_protect 0.0524 s0, state_feedback(γ=2) 0.0168 s0 — single-seed
mechanism baselines) and matched_norm dynamic (anchored) 0.0254.

Must-record: F/T2, |delta| audit, gating activation stats (fraction of
windows with lambda>0, element fraction P<1, P quantiles, committed-vs-
ungated direction cosine).

Output: outputs/remediation_v2/decisive/stage2/d6_operating_point.json

    python -X utf8 scripts/stage2_d6.py [--seeds 0..19]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_common import DEVICE, flat_cat, log, restore, snapshot, CachedLoader

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REM = os.path.join(ROOT, "outputs", "remediation_v2")
DEC = os.path.join(REM, "decisive")
STAGE2 = os.path.join(DEC, "stage2")
CELLS = os.path.join(STAGE2, "cells")
os.makedirs(CELLS, exist_ok=True)

LR = 2e-3
GAMMA, BETA, P_MIN = 2.0, 0.3, 0.05
ARMS = ("aligned_sdir", "ungated")


def fnorm(delta):
    return float(torch.sqrt(sum((d ** 2).sum() for d in delta)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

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

    def run_arm(cond, batches, seed):
        q1._model.load_state_dict(q1.CHAMP_SD)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(q1._model.parameters(), lr=LR, weight_decay=2e-4)
        g_keys = {n for n, p in q1._model.named_parameters() if p.requires_grad}
        sdir_hist = []
        P = None
        lam_traj = []
        frac_1, frac_lt1, cosines, achieved, ung_norms = [], [], [], [], []
        Pq = []
        step = 0
        ep_loss = []
        n_eps = 6
        bpe = len(batches) // n_eps
        q1._model.train()
        for ep in range(n_eps):
            tl, n = 0.0, 0
            for xb, yb in batches[ep * bpe:(ep + 1) * bpe]:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DEVICE == "cuda"):
                    loss = nn.functional.cross_entropy(q1._model(xb), yb,
                                                       label_smoothing=0.05)
                loss.backward()
                g = {n_: p_.grad.detach().clone() for n_, p_ in
                     q1._model.named_parameters() if p_.grad is not None}
                # ---- ungated probe: displacement norm target + direction ref
                psU, stU = snapshot(q1._model, opt)
                opt.step()
                names = [n for n, _ in q1._model.named_parameters()]
                delta_un = {n: p.detach() - psU[n] for n, p in
                            zip(names, q1._model.parameters())}
                n_un = fnorm(list(delta_un.values()))
                ung_norms.append(n_un)
                lam = None
                s_dir = None
                if cond == "aligned_sdir" and step % 20 == 0:
                    g_ref = ref_grad()
                    d_sel = [delta_un[n] for n in names if n in g_keys]
                    s_dir = float(torch.dot(g_ref, flat_cat(d_sel)).item())
                    sdir_hist.append(abs(s_dir))
                    run = float(np.mean(sdir_hist[-40:])) + 1e-12
                    lam = float(np.clip(s_dir / run, 0.0, 2.0))
                    lam_traj.append(lam)
                restore(q1._model, opt, psU, stU)
                if cond == "aligned_sdir":
                    if lam is not None:
                        P = plasticity_gain(fisher, lam, gamma=GAMMA, p_min=P_MIN,
                                            A_new={n_: gg.abs()
                                                   for n_, gg in g.items()},
                                            beta=BETA)
                    if P is None:
                        P = plasticity_gain(fisher, 0.0, gamma=GAMMA, p_min=P_MIN)
                    # --- committed gated step (before-snapshot BEFORE step) ---
                    before = {n_: p_.detach().clone()
                              for n_, p_ in q1._model.named_parameters()}
                    apply_masked_step(q1._model, opt, P, clip_norm=1.0)
                    dm = [p_.detach() - before[n_] for n_, p_ in
                          q1._model.named_parameters()]
                    n_m = fnorm(dm)
                    scale = (n_un / (n_m + 1e-12)) if n_m > 0 else 0.0
                    with torch.no_grad():
                        for n_, p_ in q1._model.named_parameters():
                            p_.copy_(before[n_]
                                     + (p_.detach() - before[n_]) * scale)
                    ach = fnorm([p_.detach() - before[n_]
                                 for n_, p_ in q1._model.named_parameters()])
                    achieved.append(ach)
                    pf = torch.cat([p.reshape(-1) for p in P.values()])
                    frac_1.append(float((pf == 1.0).float().mean()))
                    frac_lt1.append(float((pf < 1.0).float().mean()))
                    if step % 20 == 0:
                        Pq.append([round(float(np.quantile(pf.numpy(), qq)), 4)
                                   for qq in (0.05, 0.25, 0.5, 0.75, 0.95)])
                    du = torch.cat([x.reshape(-1) for x in delta_un.values()])
                    dd = torch.cat([x.reshape(-1) for x in dm]) * scale
                    cosines.append(float(torch.dot(du, dd)
                                         / (du.norm() * dd.norm() + 1e-12)))
                else:  # ungated control: plain commit
                    torch.nn.utils.clip_grad_norm_(q1._model.parameters(), 1.0)
                    opt.step()
                    achieved.append(n_un)
                    cosines.append(1.0)
                    frac_1.append(0.0)
                    frac_lt1.append(0.0)
                step += 1
                tl += loss.item() * yb.size(0)
                n += yb.size(0)
            ep_loss.append(round(tl / max(1, n), 4))
        oa = evaluate_auc(q1._model, q1.OLD_EVAL, q1.device)
        na = evaluate_auc(q1._model, q1.T2_EVAL, q1.device)
        diag = {"lambda_traj": {"values": [round(x, 3) for x in lam_traj],
                                "frac_windows_lambda_pos":
                                    (round(float(np.mean([x > 0 for x in lam_traj])), 3)
                                     if lam_traj else None)},
                "frac_P_eq_1_mean": round(float(np.mean(frac_1)), 4) if frac_1 else None,
                "frac_P_lt_1_mean": round(float(np.mean(frac_lt1)), 4) if frac_lt1 else None,
                "P_quantiles_windows": Pq,
                "cos_committed_vs_ungated_mean": round(float(np.mean(cosines)), 4),
                "ungated_norm_mean": round(float(np.mean(ung_norms)), 6)}
        return {"cond": cond, "old_after": round(oa, 4), "t2_auc": round(na, 4),
                "delta_norm_mean": round(float(np.mean(achieved)), 6),
                "epoch_loss": ep_loss,
                "loss_nan": bool(not np.all(np.isfinite(ep_loss))),
                "diag": diag}

    cells = []
    for s in seeds:
        sc_cells = []
        missing = False
        for cond in ARMS:
            cp = os.path.join(CELLS, f"d6_{cond}_s{s}.json")
            if os.path.exists(cp):
                sc_cells.append(json.load(open(cp, encoding="utf-8")))
            else:
                missing = True
        if not missing:
            cells.extend(sc_cells)
            continue
        t0 = time.time()
        torch.manual_seed(s)
        ld = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                       0.0, seed=s)      # r=0: pure new stream
        batches = [(xb, yb) for xb, yb, _ in ld if xb.size(0) == 64]
        del ld
        assert len(batches) >= 36, f"seed {s}: {len(batches)} batches"
        for cond in ARMS:
            cp = os.path.join(CELLS, f"d6_{cond}_s{s}.json")
            if os.path.exists(cp):
                rec = json.load(open(cp, encoding="utf-8"))
            else:
                rec = run_arm(cond, batches, s)
                rec["seed"] = s
                rec["old0"] = old0
                rec["forgetting"] = round(old0 - rec["old_after"], 4)
                json.dump(rec, open(cp, "w"), ensure_ascii=False)
            sc_cells.append(rec)
            d = rec["diag"]
            log("d6", f"s{s} {cond}: F {rec['forgetting']:+.4f} | T2 "
                      f"{rec['t2_auc']:.4f} | lam+ {d['lambda_traj']['frac_windows_lambda_pos']} "
                      f"| P<1 {d['frac_P_lt_1_mean']}")
        cells.extend(sc_cells)
        log("d6", f"seed {s} done ({time.time()-t0:.0f}s)")

    from scipy import stats
    arms = {}
    for c in cells:
        arms.setdefault(c["cond"], {})[c["seed"]] = c
    table = {}
    paired_gating = None
    if len(arms) == 2:
        a = arms.get("aligned_sdir", {})
        u = arms.get("ungated", {})
        common = sorted(set(a) & set(u))
        if len(common) >= 8:
            fv = [u[s]["forgetting"] for s in common]
            av = [a[s]["forgetting"] for s in common]
            t, p = stats.ttest_rel(fv, av)
            try:
                _, wp = stats.wilcoxon(fv, av)
            except Exception:
                wp = None
            paired_gating = {"n": len(common),
                             "mean_diff_ungated_minus_gated": round(
                                 float(np.mean(np.array(fv) - np.array(av))), 4),
                             "paired_t": {"t": round(float(t), 3),
                                          "p": round(float(p), 4)},
                             "wilcoxon_p": round(float(wp), 4) if wp is not None else None}
    for cond, per in arms.items():
        table[cond] = {"F_mean": round(float(np.mean([per[s]["forgetting"]
                                                      for s in per])), 4),
                       "F_std": round(float(np.std([per[s]["forgetting"]
                                                    for s in per], ddof=1)), 4),
                       "T2_mean": round(float(np.mean([per[s]["t2_auc"]
                                                       for s in per])), 4),
                       "delta_norm_mean": round(float(np.mean(
                           [per[s]["delta_norm_mean"] for s in per])), 6),
                       "F_per_seed": {str(s): round(per[s]["forgetting"], 4)
                                      for s in sorted(per)},
                       "diag_mean": {
                           "frac_windows_lambda_pos": (
                               round(float(np.mean([
                                   per[s]["diag"]["lambda_traj"]["frac_windows_lambda_pos"]
                                   for s in per if per[s]["diag"]["lambda_traj"]["frac_windows_lambda_pos"] is not None])), 3)
                               if cond == "aligned_sdir" else None),
                           "frac_P_lt_1": (round(float(np.mean(
                               [per[s]["diag"]["frac_P_lt_1_mean"] for s in per])), 4)
                               if cond == "aligned_sdir" else None),
                           "cos": round(float(np.mean(
                               [per[s]["diag"]["cos_committed_vs_ungated_mean"]
                                for s in per])), 4),
                           "ungated_norm_mean": round(float(np.mean(
                               [per[s]["diag"]["ungated_norm_mean"] for s in per])), 6)}}
    lam_pos = table.get("aligned_sdir", {}).get("diag_mean", {}).get(
        "frac_windows_lambda_pos")
    verdict = ("成立：r=0 下门控激活且伴随更低 F"
               if (lam_pos is not None and lam_pos >= 0.5 and paired_gating
                   and paired_gating["mean_diff_ungated_minus_gated"] > 0
                   and paired_gating["paired_t"]["p"] < 0.05)
               else "部分成立/不成立：见门控统计与配对结果（判定规则：窗激活比例>=0.5 且 配对 p<0.05 且 方向为正）")
    out = {"cell": {"r": 0.0, "lr": LR},
           "references": {
               "noanchor_r0_lr2e-3": {"finetune_s0": 0.0192,
                                      "fixed_protect_s0": 0.0524,
                                      "state_feedback_g2_s0": 0.0168,
                                      "note": "单种子机制基线（R2），仅参照"},
               "matched_norm_dynamic_anchored": 0.0254},
           "arms": table,
           "paired_gating_ungated_vs_aligned_sdir": paired_gating,
           "activation_verdict": {"frac_windows_lambda_pos": lam_pos,
                                  "rule": "窗激活比例>=0.5 且 配对 p<0.05 且 "
                                          "ungated_minus_gated>0 -> 成立",
                                  "verdict": verdict},
           "cells": cells}
    json.dump(out, open(os.path.join(STAGE2, "d6_operating_point.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d6", f"wrote d6_operating_point.json | {verdict}")
    log("d6", f"paired gating: {paired_gating}")


if __name__ == "__main__":
    main()
