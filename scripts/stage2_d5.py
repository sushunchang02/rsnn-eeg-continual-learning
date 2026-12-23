# -*- coding: utf-8 -*-
"""Stage-2 D5: ALIGNED conversion experiment (d5_aligned.json) — top priority.

Reviewer point: the offline diagnostic s_dir uses the AdamW displacement,
but the closed-loop conversion variant (d4a) drove P from an SGD-tentative
score — the two signals are not equivalent, so the conversion result could
not be localised. D5 closes the loop with the SAME object for diagnosis and
control.

Cell (r=0.66, lr=2e-3), 20 adaptation seeds, same-seed same-batch replay,
per-step norm matching to the V1 dynamic displacement sequence.

Arms:
  aligned_sdir  : each feedback window — refresh grad L_ref on D_ref; take
                  one UNGATED AdamW tentative step (snapshot incl. full
                  momentum/buffers -> probe -> full restore); s_dir =
                  <grad L_ref, delta_adamw>; drift measured on the same
                  tentative; lambda = clip(s_dir / running mean|s_dir|, 0, 2)
                  (the d4a mapping, polarity: s_dir>0 = harmful); gate the
                  real batch gradient with P and commit a normal AdamW step.
  aligned_cprime: same AdamW tentative's drift -> C' (aligned path) drives
                  the loop (lambda = c_scalar).

References (not rerun): dynamic/full = 0.0254 (matched_norm), d4a sdir
(SGD tentative) = 0.0282.

Gating diagnostics per arm per seed: element fraction P==1 (no gating),
fraction P==p_min (saturation), P quantiles, cosine(committed delta,
ungated AdamW delta) per step, lambda trajectory stats, achieved |delta|.

Output: outputs/remediation_v2/decisive/stage2/d5_aligned.json

    python -X utf8 scripts/stage2_d5.py [--seeds 0..19]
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
ARMS = ("aligned_sdir", "aligned_cprime")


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
    from eeg_cl.continual.conflict import compute_C, compute_R_old_new
    from eeg_cl.continual.diagnostics import drift, measure
    from eeg_cl.continual.plasticity import apply_masked_step, plasticity_gain
    from eeg_cl.continual.trainer import evaluate_auc
    from eeg_cl.data.preprocess import build_window_index
    from eeg_cl.state.recording import collect_representations

    q1._setup()
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    old0 = q1.old_auc_global
    srm, snm, dref = q1.SR_MASK, q1.SN_MASK, CachedLoader(q1._dref)
    t2c = CachedLoader(q1.T2_EVAL)
    v_old, fisher = q1.V_OLD, q1.FISHER

    mn = json.load(open(os.path.join(DEC, "matched_norm.json"), encoding="utf-8"))
    dseqs, fullF = {}, {}
    for c in mn["cells"]:
        if c["cond"] == "dynamic":
            dseqs[c["seed"]] = c["dnorm_seq"]
            fullF[c["seed"]] = c["forgetting"]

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

    def run_arm(cond, batches, dseq, seed):
        q1._model.load_state_dict(q1.CHAMP_SD)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(q1._model.parameters(), lr=LR, weight_decay=2e-4)
        prev = measure(q1._model, dref, q1.device, srm, snm, seed=0)
        g_keys = {n for n, p in q1._model.named_parameters() if p.requires_grad}
        sdir_hist = []
        P = None
        lam_traj, dmu_r_traj, dmu_n_traj = [], [], []
        frac_1, frac_pmin, cosines, achieved = [], [], [], []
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
                lam = None
                if step % 20 == 0:
                    g_ref = ref_grad()
                    ps0, st0 = snapshot(q1._model, opt)
                    opt.step()                       # ungated AdamW tentative
                    names = [n for n, _ in q1._model.named_parameters()]
                    delta = {n: p.detach() - ps0[n] for n, p in
                             zip(names, q1._model.parameters())}
                    cur = measure(q1._model, dref, q1.device, srm, snm, seed=0)
                    d = drift(prev, cur)
                    prev = cur
                    if cond == "aligned_sdir":
                        d_sel = [delta[n] for n in names if n in g_keys]
                        s = float(torch.dot(g_ref, flat_cat(d_sel)).item())
                        sdir_hist.append(abs(s))
                        run = float(np.mean(sdir_hist[-40:])) + 1e-12
                        lam = float(np.clip(s / run, 0.0, 2.0))
                        dmu_r_traj.append(float(d["r"]["d_mu"]))
                        dmu_n_traj.append(float(d["n"]["d_mu"]))
                    else:
                        torch.manual_seed(0)
                        z_new, _, _, _ = collect_representations(
                            q1._model, t2c, DEVICE)
                        R = compute_R_old_new(z_new[:, srm], cur)
                        C = compute_C(d, R, v_old, tau=0.05)
                        lam = float(C["c_scalar"])
                    restore(q1._model, opt, ps0, st0)
                    lam_traj.append(lam)
                if lam is not None:
                    P = plasticity_gain(fisher, lam, gamma=GAMMA, p_min=P_MIN,
                                        A_new={n_: gg.abs() for n_, gg in g.items()},
                                        beta=BETA)
                if P is None:
                    P = plasticity_gain(fisher, 0.0, gamma=GAMMA, p_min=P_MIN)
                # --- diagnostics on P (CPU tensors) ---
                pf = torch.cat([p.reshape(-1) for p in P.values()])
                frac_1.append(float((pf == 1.0).float().mean()))
                frac_pmin.append(float((pf <= P_MIN + 1e-6).float().mean()))
                if step % 20 == 0:
                    Pq.append([round(float(np.quantile(pf.numpy(), qq)), 4)
                               for qq in (0.05, 0.25, 0.5, 0.75, 0.95)])
                # --- ungated direction probe (for cosine) ---
                psU, stU = snapshot(q1._model, opt)
                opt.step()
                un = [p.detach() - psU[n] for n, p in
                      zip([n for n, _ in q1._model.named_parameters()],
                          q1._model.parameters())]
                restore(q1._model, opt, psU, stU)
                # --- committed masked step + norm matching ---
                before = {n_: p_.detach().clone()
                          for n_, p_ in q1._model.named_parameters()}
                apply_masked_step(q1._model, opt, P, clip_norm=1.0)
                dm = [p_.detach() - before[n_] for n_, p_ in
                      q1._model.named_parameters()]
                n_m = fnorm(dm)
                scale = (dseq[step] / (n_m + 1e-12)) if n_m > 0 else 0.0
                with torch.no_grad():
                    for n_, p_ in q1._model.named_parameters():
                        p_.copy_(before[n_] + (p_.detach() - before[n_]) * scale)
                ach = fnorm([p_.detach() - before[n_]
                             for n_, p_ in q1._model.named_parameters()])
                achieved.append(ach)
                du = torch.cat([x.reshape(-1) for x in un])
                dd = torch.cat([x.reshape(-1) for x in dm]) * scale
                cos = float(torch.dot(du, dd) /
                            (du.norm() * dd.norm() + 1e-12))
                cosines.append(cos)
                step += 1
                tl += loss.item() * yb.size(0)
                n += yb.size(0)
            ep_loss.append(round(tl / max(1, n), 4))
        oa = evaluate_auc(q1._model, q1.OLD_EVAL, q1.device)
        na = evaluate_auc(q1._model, q1.T2_EVAL, q1.device)
        pf_last = torch.cat([p.reshape(-1) for p in P.values()])
        return {"cond": cond, "old_after": round(oa, 4), "t2_auc": round(na, 4),
                "delta_norm_mean": round(float(np.mean(achieved)), 6),
                "epoch_loss": ep_loss,
                "loss_nan": bool(not np.all(np.isfinite(ep_loss))),
                "diag": {
                    "frac_P_eq_1_mean": round(float(np.mean(frac_1)), 4),
                    "frac_P_eq_pmin_mean": round(float(np.mean(frac_pmin)), 4),
                    "P_quantiles_per_window": Pq,
                    "cos_committed_vs_ungated_mean": round(float(np.mean(cosines)), 4),
                    "lambda_traj": {"values": [round(x, 3) for x in lam_traj],
                                    "mean": round(float(np.mean(lam_traj)), 4),
                                    "std": round(float(np.std(lam_traj)), 4),
                                    "min": round(float(np.min(lam_traj)), 4),
                                    "max": round(float(np.max(lam_traj)), 4)},
                    "dmu_r_window_mean": round(float(np.mean(dmu_r_traj)), 5) if dmu_r_traj else None,
                    "dmu_n_window_mean": round(float(np.mean(dmu_n_traj)), 5) if dmu_n_traj else None,
                }}

    cells = []
    for s in seeds:
        if s not in dseqs:
            continue
        sc_cells = []
        missing = False
        for cond in ARMS:
            cp = os.path.join(CELLS, f"d5_{cond}_s{s}.json")
            if os.path.exists(cp):
                sc_cells.append(json.load(open(cp, encoding="utf-8")))
            else:
                missing = True
        if not missing:
            cells.extend(sc_cells)
            continue
        t0 = time.time()
        torch.manual_seed(s)
        # V1-identical stream: default n_total -> 37 batches, 6 x bpe=6 = 36
        # steps, matching the dynamic reference's exposure and dnorm_seq(36)
        ld = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                       0.66, seed=s)
        batches = [(xb, yb) for xb, yb, _ in ld if xb.size(0) == 64]
        del ld
        assert len(dseqs[s]) == 36, f"unexpected dseq len {len(dseqs[s])}"
        assert len(batches) >= 36, f"seed {s}: {len(batches)} batches"
        for cond in ARMS:
            cp = os.path.join(CELLS, f"d5_{cond}_s{s}.json")
            if os.path.exists(cp):
                rec = json.load(open(cp, encoding="utf-8"))
            else:
                rec = run_arm(cond, batches, dseqs[s], s)
                rec["seed"] = s
                rec["old0"] = old0
                rec["forgetting"] = round(old0 - rec["old_after"], 4)
                json.dump(rec, open(cp, "w"), ensure_ascii=False)
            sc_cells.append(rec)
            log("d5", f"s{s} {cond}: F {rec['forgetting']:+.4f} | T2 "
                      f"{rec['t2_auc']:.4f} | cos {rec['diag']['cos_committed_vs_ungated_mean']}")
        cells.extend(sc_cells)
        log("d5", f"seed {s} done ({time.time()-t0:.0f}s)")

    from scipy import stats
    arms = {}
    for c in cells:
        arms.setdefault(c["cond"], {})[c["seed"]] = c
    table = {}
    for cond, per in arms.items():
        common = sorted(set(per) & set(fullF))
        fv = [fullF[s] for s in common]
        av = [per[s]["forgetting"] for s in common]
        t, p = stats.ttest_rel(fv, av)
        try:
            _, wp = stats.wilcoxon(fv, av)
        except Exception:
            wp = None
        dg = per[common[0]]["diag"] if common else {}
        table[cond] = {"F_mean": round(float(np.mean(av)), 4),
                       "F_std": round(float(np.std(av)), 4),
                       "T2_mean": round(float(np.mean([per[s]["t2_auc"]
                                                       for s in per])), 4),
                       "delta_norm_mean": round(float(np.mean(
                           [per[s]["delta_norm_mean"] for s in per])), 6),
                       "diag_mean": {
                           "frac_P_eq_1": round(float(np.mean(
                               [per[s]["diag"]["frac_P_eq_1_mean"] for s in per])), 4),
                           "frac_P_eq_pmin": round(float(np.mean(
                               [per[s]["diag"]["frac_P_eq_pmin_mean"] for s in per])), 4),
                           "cos": round(float(np.mean(
                               [per[s]["diag"]["cos_committed_vs_ungated_mean"]
                                for s in per])), 4),
                           "lambda_mean": round(float(np.mean(
                               [per[s]["diag"]["lambda_traj"]["mean"] for s in per])), 4),
                           "lambda_max": round(float(np.max(
                               [per[s]["diag"]["lambda_traj"]["max"] for s in per])), 4)},
                       "paired_vs_dynamic": {"n": len(common),
                                             "t": round(float(t), 3),
                                             "p": round(float(p), 4),
                                             "wilcoxon_p": (round(float(wp), 4)
                                                            if wp is not None else None),
                                             "full_F_mean": round(float(np.mean(fv)), 4)}}
    out = {"references": {"dynamic_full": 0.0254,
                          "d4a_sdir_SGD_tentative": 0.0282,
                          "source": "matched_norm.json / d4a_closedloop.json"},
           "full_F_per_seed_reference": {str(k): round(v, 4)
                                         for k, v in fullF.items()},
           "arms": table, "cells": cells,
           "note": "反馈窗口=每 20 步；范数匹配=dynamic 逐步序列；lambda 映射同 d4a"
                   "（clip(s/滑动|s|,0,2)，极性：s_dir>0=有害→大 lambda 强保护）"}
    json.dump(out, open(os.path.join(STAGE2, "d5_aligned.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d5", f"wrote d5_aligned.json")
    for k, v in table.items():
        log("d5", f"{k}: F={v['F_mean']}±{v['F_std']} paired p="
                  f"{v['paired_vs_dynamic']['p']} diag={v['diag_mean']}")


if __name__ == "__main__":
    main()
