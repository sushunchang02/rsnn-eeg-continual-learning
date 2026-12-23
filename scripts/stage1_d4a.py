# -*- coding: utf-8 -*-
"""Stage-1 D4a (only when gate = D4a): wire the established signal into the
closed loop and test for a retention gain at (r=0.66, lr=2e-3), 20 seeds,
norm-matched to the V1 dynamic per-step displacement sequence.

Arms (paired against the V1 `dynamic` reference in matched_norm.json):
  dynamic_cprime : feedback conflict = C' measured under the UNGATED AdamW
                   tentative step (probe -> measure -> restore), P built as
                   usual (gamma=2, beta=0.3, p_min=0.05)
  dynamic_sdir   : P exponent from the directional risk score,
                   c = clip(-s_dir / mean|running|s_dir|, 0, 2) with
                   s_dir = <grad L_ref, delta_sgd> (per feedback window;
                   reference gradient refreshed at each feedback step)

Both arms are rescaled so their per-step total displacement equals the
dynamic arm's d_t for the same seed and batch sequence (V1/V4 mechanism).

Output: outputs/remediation_v2/decisive/stage1/d4a_closedloop.json

    python -X utf8 scripts/stage1_d4a.py [--seeds 0..19]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_common import (DEVICE, STAGE1, flat_cat, load_champion, log,
                           restore, snapshot)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LR = 2e-3
GAMMA, BETA, P_MIN = 2.0, 0.3, 0.05
ARMS = ("dynamic_cprime", "dynamic_sdir")
MAIN_SEED = 42  # main champion for the CL runs


def flat_norm(delta):
    return float(torch.sqrt(sum((d ** 2).sum() for d in delta)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    # NOTE: runs on the MAIN champion (q1) — same setup as V1.
    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.continual.conflict import compute_C, compute_R_old_new
    from eeg_cl.continual.diagnostics import drift, measure
    from eeg_cl.continual.plasticity import plasticity_gain
    from eeg_cl.continual.trainer import evaluate_auc
    from eeg_cl.data.preprocess import build_window_index
    from eeg_cl.state.recording import collect_representations

    q1._setup()
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    old0 = q1.old_auc_global
    srm, snm, dref = q1.SR_MASK, q1.SN_MASK, q1._dref

    mn = json.load(open(os.path.join(
        ROOT, "outputs", "remediation_v2", "decisive", "matched_norm.json"),
        encoding="utf-8"))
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
        g_ref = ref_grad()
        sdir_hist = []
        P = None
        step = 0
        ep_loss, dnorms = [], []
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
                c_exp = None
                if cond == "dynamic_cprime":
                    if step % 20 == 0:
                        ps0, st0 = snapshot(q1._model, opt)
                        opt.step()
                        cur = measure(q1._model, dref, q1.device, srm, snm, seed=0)
                        restore(q1._model, opt, ps0, st0)
                        d = drift(prev, cur)
                        torch.manual_seed(0)
                        z_new, _, _, _ = collect_representations(
                            q1._model, q1.T2_EVAL, DEVICE)
                        R = compute_R_old_new(z_new[:, srm], cur)
                        C = compute_C(d, R, q1.V_OLD, tau=0.05)
                        c_exp = float(C["c_scalar"])
                        prev = cur
                else:  # dynamic_sdir
                    if step % 20 == 0:
                        g_ref = ref_grad()
                    delta = [-LR * gg for gg in g.values()]
                    s = float(torch.dot(g_ref, flat_cat(delta)).item())
                    sdir_hist.append(abs(s))
                    run = float(np.mean(sdir_hist[-40:])) + 1e-12
                    # polarity: s_dir > 0 <=> the candidate step ASCENDS the
                    # old-task loss (harmful) -> harmful steps must get a
                    # LARGE conflict exponent (strong protection). An
                    # earlier run used -s (inverted) — see d4a rerun note.
                    c_exp = float(np.clip(s / run, 0.0, 2.0))
                if c_exp is not None:
                    P = plasticity_gain(q1.FISHER, c_exp, gamma=GAMMA, p_min=P_MIN,
                                        A_new={n_: gg.abs() for n_, gg in g.items()},
                                        beta=BETA)
                if P is None:
                    P = plasticity_gain(q1.FISHER, 0.0, gamma=GAMMA, p_min=P_MIN)
                from eeg_cl.continual.plasticity import apply_masked_step
                apply_masked_step(q1._model, opt, P, clip_norm=1.0)
                # norm matching to the dynamic sequence
                before = {n_: p_.detach().clone()
                          for n_, p_ in q1._model.named_parameters()}
                delta_now = [p_.detach() - before[n_]
                             for n_, p_ in q1._model.named_parameters()]
                n_now = flat_norm(delta_now)
                scale = (dseq[step] / (n_now + 1e-12)) if n_now > 0 else 0.0
                with torch.no_grad():
                    for n_, p_ in q1._model.named_parameters():
                        p_.copy_(before[n_] + (p_.detach() - before[n_]) * scale)
                dnorms.append(flat_norm([p_.detach() - before[n_]
                                         for n_, p_ in q1._model.named_parameters()]))
                step += 1
                tl += loss.item() * yb.size(0)
                n += yb.size(0)
            ep_loss.append(round(tl / max(1, n), 4))
        oa = evaluate_auc(q1._model, q1.OLD_EVAL, q1.device)
        na = evaluate_auc(q1._model, q1.T2_EVAL, q1.device)
        return {"cond": cond, "old_after": round(oa, 4), "t2_auc": round(na, 4),
                "delta_norm_mean": round(float(np.mean(dnorms)), 6),
                "epoch_loss": ep_loss,
                "loss_nan": bool(not np.all(np.isfinite(ep_loss)))}

    CELLS = os.path.join(STAGE1, "cells")
    os.makedirs(CELLS, exist_ok=True)
    cells = []
    for s in seeds:
        if s not in dseqs:
            continue
        sc_cells = []
        missing = False
        for cond in ARMS:
            cp = os.path.join(CELLS, f"d4a_{cond}_s{s}.json")
            if os.path.exists(cp):
                sc_cells.append(json.load(open(cp, encoding="utf-8")))
            else:
                missing = True
        if not missing and len(sc_cells) == len(ARMS):
            cells.extend(sc_cells)
            continue
        t0 = time.time()
        torch.manual_seed(s)
        ld = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                       0.66, seed=s, n_total=14400)
        batches = [(xb, yb) for xb, yb, _ in ld if xb.size(0) == 64]
        assert len(batches) >= 222, f"seed {s}: {len(batches)} batches"
        del ld
        sc_cells = []
        for cond in ARMS:
            cp = os.path.join(CELLS, f"d4a_{cond}_s{s}.json")
            if os.path.exists(cp):
                rec = json.load(open(cp, encoding="utf-8"))
            else:
                rec = run_arm(cond, batches, dseqs[s], s)
                rec["seed"] = s
                rec["old0"] = old0
                rec["forgetting"] = round(old0 - rec["old_after"], 4)
                json.dump(rec, open(cp, "w"), ensure_ascii=False)
            sc_cells.append(rec)
            log("d4a", f"s{s} {cond}: F {rec['forgetting']:+.4f}")
        cells.extend(sc_cells)
        log("d4a", f"seed {s} done ({time.time()-t0:.0f}s)")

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
        table[cond] = {"F_mean": round(float(np.mean(av)), 4),
                       "F_std": round(float(np.std(av)), 4),
                       "T2_mean": round(float(np.mean([per[s]["t2_auc"]
                                                       for s in per])), 4),
                       "delta_norm_mean": round(float(np.mean(
                           [per[s]["delta_norm_mean"] for s in per])), 6),
                       "paired_vs_dynamic": {"n": len(common), "t": round(float(t), 3),
                                             "p": round(float(p), 4),
                                             "full_F_mean": round(float(np.mean(fv)), 4)}}
    out = {"full_reference": {"F_mean": round(float(np.mean(list(fullF.values()))), 4),
                              "n_seeds": len(fullF)},
           "arms": table,
           "verdict": ("阳性（接入信号转化为保持增益）" if any(
               v["paired_vs_dynamic"]["p"] < 0.05 and
               v["F_mean"] < v["paired_vs_dynamic"]["full_F_mean"]
               for v in table.values()) else "未转化为增益"),
           "cells": cells}
    json.dump(out, open(os.path.join(STAGE1, "d4a_closedloop.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d4a", f"wrote d4a_closedloop.json | verdict {out['verdict']}")


if __name__ == "__main__":
    main()
