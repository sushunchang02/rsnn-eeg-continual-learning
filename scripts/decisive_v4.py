# -*- coding: utf-8 -*-
"""V4 (decisive): protection-LOCI discrimination — where must P act?

Cell (r=0.66, lr=2e-3), 20 seeds (0-19, matching V1). All three new arms run
on the state_feedback closed-loop skeleton (feedback every 20 steps, C, full
plasticity_gain P) and differ ONLY in where P is applied; every per-step
update is additionally rescaled so the TOTAL displacement norm equals the V1
dynamic arm's per-step norm for the same seed/batch (probe-based AdamW lr
scaling, identical mechanism to V1 lr_matched; dynamic itself is referenced
from matched_norm.json and NOT rerun).

Arms:
  readout_only : P on the readout weights of S_r units only
                 (fc_out.weight[:, S_r] — per-unit locus is the COLUMNS of
                 the (2,256) readout matrix; readout bias is per-class and
                 has no per-unit component)
  recur_only   : P on recurrent/input weights tied to S_r only
                 (W_rec[:, S_r] pre-synaptic columns + W_in[S_r, :] input
                 synapses onto S_r units — W_in is (256,44), its unit axis
                 is rows; the literal "W_in[:,S_r]" is undefined at this
                 shape and is realised row-wise, documented)
  neg_control  : P on readout S_n rows only (negative control)

Discrimination rule (pre-declared):
  A (info real, dynamics rerouted): readout_only ~= full AND recur_only &
     neg_control worse (paired p<0.05 and higher mean F)
  B (holographic): all ~= full (every paired p>0.05)
  C (need both):   readout_only clearly worse than full (p<0.05, higher mean F)
  otherwise: mixed/uncertain.

Output: outputs/remediation_v2/decisive/locus_discrimination.json

    python -X utf8 scripts/decisive_v4.py [--seeds 0..19 comma list]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

DEC = os.path.join(ROOT, "outputs", "remediation_v2", "decisive")
CELLS = os.path.join(DEC, "cells")
os.makedirs(CELLS, exist_ok=True)

RATIO, LR = 0.66, 2e-3
GAMMA, BETA, P_MIN = 2.0, 0.3, 0.05
ARMS = ("readout_only", "recur_only", "neg_control")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(m):
    print(f"[v4 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def flat_norm(delta):
    return float(torch.sqrt(sum((d ** 2).sum() for d in delta)).item())


def apply_locus(model, P, cond, SR, SN):
    # shape correction (recorded in output): fc_out.weight is (n_out=2, 256)
    # in this codebase, so the per-unit readout locus is COLUMNS, not rows;
    # the readout bias is per-class (2,) and has no per-unit component.
    with torch.no_grad():
        if cond == "readout_only":
            pw = P["fc_out.weight"].to(DEVICE)
            model.fc_out.weight.grad[:, SR] *= pw[:, SR]
        elif cond == "recur_only":
            # W_rec (256,256): S_r pre-synaptic columns; W_in (256,44): the
            # unit axis is ROWS -> input synapses onto S_r units (the spec's
            # "W_in[:,S_r]" is undefined at this shape; documented).
            pr = P["W_rec.weight"].to(DEVICE)
            pi = P["W_in.weight"].to(DEVICE)
            model.W_rec.weight.grad[:, SR] *= pr[:, SR]
            model.W_in.weight.grad[SR, :] *= pi[SR, :]
        else:  # neg_control
            pw = P["fc_out.weight"].to(DEVICE)
            model.fc_out.weight.grad[:, SN] *= pw[:, SN]


def run_arm(cond, model, champ_sd, batches, fisher, v_old, dref, sr_mask,
            sn_mask, old_eval, t2_eval, dseq):
    from eeg_cl.continual.conflict import compute_C, compute_R_old_new
    from eeg_cl.continual.diagnostics import drift, measure
    from eeg_cl.continual.plasticity import plasticity_gain
    from eeg_cl.continual.trainer import evaluate_auc
    from eeg_cl.state.recording import collect_representations

    SR = torch.as_tensor(np.where(sr_mask)[0], device=DEVICE)
    SN = torch.as_tensor(np.where(sn_mask)[0], device=DEVICE)
    model.load_state_dict(champ_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-4)
    prev = measure(model, dref, DEVICE, sr_mask, sn_mask, seed=0)
    P = None
    step = 0
    ep_loss, dnorms = [], []
    n_eps = 6
    bpe = len(batches) // n_eps
    model.train()
    for ep in range(n_eps):
        tl, n = 0.0, 0
        for xb, yb in batches[ep * bpe:(ep + 1) * bpe]:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            if step % 20 == 0:
                backup = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()}
                with torch.no_grad():
                    for n_, p_ in model.named_parameters():
                        if p_.grad is not None:
                            p_.add_(-LR * p_.grad)     # SGD-style probe (as in trainer)
                cur = measure(model, dref, DEVICE, sr_mask, sn_mask, seed=0)
                with torch.no_grad():
                    for n_, p_ in model.named_parameters():
                        p_.copy_(backup[n_])
                d = drift(prev, cur)
                torch.manual_seed(0)
                z_new, _, _, _ = collect_representations(model, t2_eval, DEVICE)
                R = compute_R_old_new(z_new[:, sr_mask], cur)
                C = compute_C(d, R, v_old, tau=0.05)
                P = plasticity_gain(fisher, C["c_scalar"], gamma=GAMMA, p_min=P_MIN,
                                    A_new={n_: p_.grad.detach().abs() for n_, p_ in
                                           model.named_parameters() if p_.grad is not None},
                                    beta=BETA)
                prev = cur
            if P is None:
                P = plasticity_gain(fisher, 0.0, gamma=GAMMA, p_min=P_MIN)
            apply_locus(model, P, cond, SR, SN)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # ---- norm matching to the V1 dynamic sequence ----
            before = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()}
            ps = {n: p.detach().clone() for n, p in model.named_parameters()}
            st = copy.deepcopy(opt.state_dict())
            opt.step()
            probe = flat_norm([p_.detach() - before[n_]
                               for n_, p_ in model.named_parameters()])
            with torch.no_grad():
                for n_, p_ in model.named_parameters():
                    p_.copy_(ps[n_])
            opt.load_state_dict(st)
            scale = (dseq[step] / (probe + 1e-12)) if probe > 0 else 0.0
            for g in opt.param_groups:
                g["lr"] = LR * scale
            opt.step()
            for g in opt.param_groups:
                g["lr"] = LR
            dnorms.append(flat_norm([p_.detach() - before[n_]
                                     for n_, p_ in model.named_parameters()]))
            step += 1
            tl += loss.item() * yb.size(0)
            n += yb.size(0)
        ep_loss.append(round(tl / max(1, n), 4))
    old_a = evaluate_auc(model, old_eval, DEVICE)
    new_a = evaluate_auc(model, t2_eval, DEVICE)
    return {"cond": cond, "old_after": round(old_a, 4),
            "t2_auc": round(new_a, 4),
            "delta_norm_mean": round(float(np.mean(dnorms)), 6),
            "epoch_loss": ep_loss,
            "loss_nan": bool(not np.all(np.isfinite(ep_loss)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.data.preprocess import build_window_index

    q1._setup()
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    old0 = q1.old_auc_global

    dref_seqs = {}
    mn = json.load(open(os.path.join(DEC, "matched_norm.json"), encoding="utf-8"))
    full_F = {}
    for c in mn["cells"]:
        if c["cond"] == "dynamic":
            dref_seqs[c["seed"]] = c["dnorm_seq"]
            full_F[c["seed"]] = c["forgetting"]
    log(f"dynamic reference loaded for seeds {sorted(dref_seqs)[:3]}... "
        f"n={len(dref_seqs)}")

    cells = []
    for s in seeds:
        if s not in dref_seqs:
            log(f"seed {s}: no dynamic reference, skipped")
            continue
        cp = os.path.join(CELLS, f"v4_all_s{s}.json")
        if os.path.exists(cp):
            cells.extend(json.load(open(cp, encoding="utf-8")))
            log(f"seed {s} skip (resume)")
            continue
        t0 = time.time()
        torch.manual_seed(s)
        loader = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                           RATIO, seed=s)
        batches = [(xb, yb) for xb, yb, _ in loader if xb.size(0) == 64]
        del loader
        seed_cells = []
        for cond in ARMS:
            cpath = os.path.join(CELLS, f"v4_{cond}_s{s}.json")
            if os.path.exists(cpath):
                rec = json.load(open(cpath, encoding="utf-8"))
            else:
                rec = run_arm(cond, q1._model, q1.CHAMP_SD, batches, q1.FISHER,
                              q1.V_OLD, q1._dref, q1.SR_MASK, q1.SN_MASK,
                              q1.OLD_EVAL, q1.T2_EVAL, dref_seqs[s])
                rec["seed"] = s
                rec["old0"] = old0
                rec["forgetting"] = round(old0 - rec["old_after"], 4)
                json.dump(rec, open(cpath, "w"), ensure_ascii=False)
            seed_cells.append(rec)
            log(f"s{s} {cond}: F {rec['forgetting']:+.4f} | T2 "
                f"{rec['t2_auc']:.4f} | |d| {rec['delta_norm_mean']:.5f}")
        json.dump(seed_cells, open(cp, "w"), ensure_ascii=False)
        cells.extend(seed_cells)
        log(f"seed {s} done in {(time.time()-t0)/60:.1f} min")

    # ---- aggregate + discrimination ----
    from scipy import stats
    arms = {}
    for c in cells:
        arms.setdefault(c["cond"], {})[c["seed"]] = c
    table = {}
    for cond, per in arms.items():
        F = [per[s]["forgetting"] for s in sorted(per)]
        T = [per[s]["t2_auc"] for s in sorted(per)]
        row = {"F_mean": round(float(np.mean(F)), 4),
               "F_std": round(float(np.std(F)), 4),
               "T2_mean": round(float(np.mean(T)), 4),
               "delta_norm_mean": round(float(np.mean([per[s]["delta_norm_mean"]
                                                       for s in per])), 6),
               "n": len(per), "F_per_seed": [round(f, 4) for f in F]}
        common = sorted(set(per) & set(full_F))
        if len(common) >= 8:
            fv = [full_F[s] for s in common]
            av = [per[s]["forgetting"] for s in common]
            t, p = stats.ttest_rel(fv, av)
            try:
                _, wp = stats.wilcoxon(fv, av)
            except Exception:
                wp = None
            row["paired_vs_full"] = {"n": len(common), "t": round(float(t), 3),
                                     "p": round(float(p), 4),
                                     "wilcoxon_p": (round(float(wp), 4)
                                                    if wp is not None else None),
                                     "full_F_mean": round(float(np.mean(fv)), 4)}
        table[cond] = row
    full_mean = float(np.mean(list(full_F.values())))
    def sig_worse(cond):
        pv = table.get(cond, {}).get("paired_vs_full", {})
        return pv.get("p") is not None and pv["p"] < 0.05 and \
            table[cond]["F_mean"] > full_mean
    ro_w = sig_worse("readout_only")
    rc_w = sig_worse("recur_only")
    ne_w = sig_worse("neg_control")
    ro_eq = (not ro_w) and abs(table["readout_only"]["F_mean"] - full_mean) < 0.01
    if ro_eq and rc_w and ne_w:
        verdict, expl = "阳性", "A（读出信息真实，递归动力学改道）"
    elif not (ro_w or rc_w or ne_w):
        verdict, expl = "不确定", "B（全息/位点无关，全部≈full）"
    elif ro_w:
        verdict, expl = "阳性", "C（仅读出不保护明显差于 full，需同时覆盖递归与读出）"
    else:
        verdict, expl = "混合", "部分位点有差异，见配对表"
    out = {"cell": {"ratio": RATIO, "lr": LR}, "old0": old0,
           "full_reference": {"source": "matched_norm.json (dynamic)",
                              "F_mean": round(full_mean, 4),
                              "n_seeds": len(full_F)},
           "arms": table,
           "discrimination_rule": "A: readout_only≈full 且 recur/neg 显著更差；"
                                  "B: 全部≈full；C: readout_only 显著差于 full",
           "verdict": verdict, "explanation": expl,
           "cells": cells}
    json.dump(out, open(os.path.join(DEC, "locus_discrimination.json"), "w"),
              ensure_ascii=False, indent=1)
    log(f"wrote locus_discrimination.json | verdict={verdict} ({expl})")
    for k, v in table.items():
        log(f"{k}: F={v['F_mean']}+-{v['F_std']} {v.get('paired_vs_full', '')}")


if __name__ == "__main__":
    main()
