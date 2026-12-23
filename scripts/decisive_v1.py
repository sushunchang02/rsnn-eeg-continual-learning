# -*- coding: utf-8 -*-
"""V1 (decisive): exclude "it's just smaller updates" — matched-norm bake-off.

Cell (r=0.66, lr=2e-3), 5 seeds, five conditions on the SAME anchored mixed
stream (batch sequences materialised once per seed and replayed bit-exactly):
  1. dynamic   — the full closed loop at the working point (gamma=2, beta=0.3)
  2. fixed     — fixed mask, no feedback (P from fisher, c==1)
  3. random_fb — closed loop with S_r/S_n masks AND the C signal randomised
                 (one mask permutation per seed; c ~ U(0,1) per feedback step)
  4. lr_matched— plain finetune whose per-step displacement norm ||delta_t||
                 equals the dynamic arm's measured ||delta_t|| (probe-based
                 AdamW lr rescaling; achieved norms logged for verification)
  5. hop       — minimal HLOP-style baseline: gradient projected orthogonal
                 to the old-task hidden-activity principal subspace (95%
                 variance), applied to W_rec and fc_out (written here; eeg_cl
                 untouched)

Tuning budget: one scalar each (gamma for dynamic/fixed/random_fb = 2 shared
working point; projection variance threshold 95% for hop; nothing for
lr_matched). Per cell: F, T2 AUC, epoch losses, mean step norm. Aggregate:
mean+-std per condition + paired t-tests (dynamic vs each).

Output: outputs/remediation_v2/decisive/matched_norm.json

    python -X utf8 scripts/decisive_v1.py [--seeds 0,1,2,3,4] [--batch-divisor 1]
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
CONDS = ("dynamic", "fixed", "random_fb", "lr_matched", "hop")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(m):
    print(f"[v1 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def flat_norm(delta):
    return float(torch.sqrt(sum((d ** 2).sum() for d in delta)).item())


def snapshot(model, opt):
    ps = {n: p.detach().clone() for n, p in model.named_parameters()}
    st = copy.deepcopy(opt.state_dict())
    return ps, st


def restore(model, opt, ps, st):
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(ps[n])
    opt.load_state_dict(st)


@torch.no_grad()
def evaluate(model, loader):
    from eeg_cl.continual.trainer import evaluate_auc
    return evaluate_auc(model, loader, DEVICE)


def run_condition(cond, model, champ_sd, batches, fisher, v_old, dref,
                  sr_mask, sn_mask, old_eval, t2_eval, dseq, P_hop, seed):
    model.load_state_dict(champ_sd)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-4)
    prev = None
    if cond in ("dynamic", "random_fb"):
        from eeg_cl.continual.diagnostics import measure
        prev = measure(model, dref, DEVICE, sr_mask, sn_mask, seed=0)
    P = None
    step = 0
    ep_loss, dnorms = [], []
    rng = np.random.default_rng(1000 + seed)
    perm = rng.permutation(len(sr_mask))
    srm_p, snm_p = sr_mask[perm], sn_mask[perm]
    model.train()
    n_eps = 6
    bpe = len(batches) // n_eps
    for ep in range(n_eps):
        tl, n = 0.0, 0
        for xb, yb in batches[ep * bpe:(ep + 1) * bpe]:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            before = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()}
            if cond == "hop":
                with torch.no_grad():
                    model.W_rec.weight.grad.copy_(
                        model.W_rec.weight.grad @ P_hop)
                    model.fc_out.weight.grad.copy_(
                        model.fc_out.weight.grad @ P_hop)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            elif cond == "lr_matched":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ps, st = snapshot(model, opt)
                opt.step()
                probe = flat_norm([p_.detach() - before[n_]
                                   for n_, p_ in model.named_parameters()])
                restore(model, opt, ps, st)
                scale = (dseq[step] / (probe + 1e-12)) if probe > 0 else 0.0
                for g in opt.param_groups:
                    g["lr"] = LR * scale
                opt.step()
                for g in opt.param_groups:
                    g["lr"] = LR
            else:  # dynamic / fixed / random_fb
                if cond == "dynamic" and step % 20 == 0:
                    from eeg_cl.continual.conflict import compute_C
                    from eeg_cl.continual.diagnostics import drift, measure
                    from eeg_cl.state.recording import collect_representations
                    backup = {n_: p_.detach().clone()
                              for n_, p_ in model.named_parameters()}
                    with torch.no_grad():
                        for n_, p_ in model.named_parameters():
                            if p_.grad is not None:
                                p_.add_(-LR * p_.grad)
                    cur = measure(model, dref, DEVICE, sr_mask, sn_mask, seed=0)
                    with torch.no_grad():
                        for n_, p_ in model.named_parameters():
                            p_.copy_(backup[n_])
                    d = drift(prev, cur)
                    torch.manual_seed(0)
                    z_new, _, _, _ = collect_representations(model, t2_eval, DEVICE)
                    from eeg_cl.continual.conflict import compute_R_old_new
                    R = compute_R_old_new(z_new[:, sr_mask], cur)
                    C = compute_C(d, R, v_old, tau=0.05)
                    from eeg_cl.continual.plasticity import plasticity_gain
                    P = plasticity_gain(fisher, C["c_scalar"], gamma=GAMMA,
                                        p_min=P_MIN,
                                        A_new={n_: p_.grad.detach().abs()
                                               for n_, p_ in model.named_parameters()
                                               if p_.grad is not None},
                                        beta=BETA)
                    prev = cur
                elif cond == "random_fb" and step % 20 == 0:
                    from eeg_cl.continual.plasticity import plasticity_gain
                    P = plasticity_gain(fisher, float(rng.uniform(0, 1)),
                                        gamma=GAMMA, p_min=P_MIN,
                                        A_new={n_: p_.grad.detach().abs()
                                               for n_, p_ in model.named_parameters()
                                               if p_.grad is not None},
                                        beta=BETA)
                elif cond == "fixed" and P is None:
                    from eeg_cl.continual.plasticity import plasticity_gain
                    P = plasticity_gain(fisher, 1.0, gamma=GAMMA, p_min=P_MIN)
                if P is None:
                    from eeg_cl.continual.plasticity import plasticity_gain
                    P = plasticity_gain(fisher, 0.0, gamma=GAMMA, p_min=P_MIN)
                from eeg_cl.continual.plasticity import apply_masked_step
                apply_masked_step(model, opt, P, clip_norm=1.0)
            delta = [p_.detach() - before[n_] for n_, p_ in model.named_parameters()]
            dnorms.append(flat_norm(delta))
            step += 1
            tl += loss.item() * yb.size(0)
            n += yb.size(0)
        ep_loss.append(round(tl / max(1, n), 4))
    old_a = evaluate(model, old_eval)
    new_a = evaluate(model, t2_eval)
    return {"cond": cond, "seed": seed, "old_after": round(old_a, 4),
            "t2_auc": round(new_a, 4),
            "delta_norm_mean": round(float(np.mean(dnorms)), 6),
            "delta_norm_std": round(float(np.std(dnorms)), 6),
            "dnorm_seq": [round(d, 6) for d in dnorms],
            "epoch_loss": ep_loss,
            "loss_nan": bool(not np.all(np.isfinite(ep_loss)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--batch-divisor", type=int, default=1)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.continual.diagnostics import make_dref_loader  # noqa
    from eeg_cl.data.preprocess import build_window_index
    from eeg_cl.state.recording import collect_representations

    q1._setup()
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    old0 = q1.old_auc_global
    log(f"setup ok | old0 {old0:.4f} | S_r {int(q1.SR_MASK.sum())}")

    # ---- HLOP projection from old-task activity principal subspace ----
    zs = []
    for xb, _, _ in q1._dref:
        xb = xb.to(q1.device)
        with torch.no_grad():
            _, st = q1._model(xb, return_states=True)
        zs.append(st["spk"].float().mean(2).cpu())
    Z = torch.cat(zs).numpy()
    Zc = Z - Z.mean(0)
    _, sv, vt = np.linalg.svd(Zc, full_matrices=False)
    var = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    k95 = int(np.searchsorted(var, 0.95) + 1)
    U = torch.tensor(vt[:k95].T, dtype=torch.float32)          # (256, k)
    P_hop = torch.eye(256) - U @ U.T                            # (256, 256)
    P_hop = P_hop.to(DEVICE)
    log(f"hop projection: k95={k95} dims cover 95% activity variance")

    cells = []
    for s in seeds:
        cp = os.path.join(CELLS, f"v1_all_s{s}.json")
        if os.path.exists(cp):
            cells.extend(json.load(open(cp, encoding="utf-8")))
            log(f"seed {s} skip (resume)")
            continue
        t0 = time.time()
        # materialise the anchored stream once; replay for every condition
        torch.manual_seed(s)
        loader = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                           RATIO, seed=s)
        bs = max(8, 64 // args.batch_divisor)
        batches = []
        for xb, yb, _ in loader:
            if xb.size(0) != bs:
                continue
            batches.append((xb, yb))
        del loader
        log(f"seed {s}: {len(batches)} batches cached")
        seed_cells = []
        dseq = None
        for cond in CONDS:
            cpath = os.path.join(CELLS, f"v1_{cond}_s{s}.json")
            if os.path.exists(cpath):
                rec = json.load(open(cpath, encoding="utf-8"))
            else:
                rec = run_condition(cond, q1._model, q1.CHAMP_SD, batches,
                                    q1.FISHER, q1.V_OLD, q1._dref, q1.SR_MASK,
                                    q1.SN_MASK, q1.OLD_EVAL, q1.T2_EVAL,
                                    dseq, P_hop, s)
                rec["old0"] = old0
                rec["forgetting"] = round(old0 - rec["old_after"], 4)
                json.dump(rec, open(cpath, "w"), ensure_ascii=False)
            seed_cells.append(rec)
            if cond == "dynamic":
                dseq = rec["dnorm_seq"]   # consumed by lr_matched
            log(f"s{s} {cond}: F {rec['forgetting']:+.4f} | T2 "
                f"{rec['t2_auc']:.4f} | |d| {rec['delta_norm_mean']:.5f}")
        json.dump(seed_cells, open(cp, "w"), ensure_ascii=False)
        cells.extend(seed_cells)
        log(f"seed {s} done in {(time.time()-t0)/60:.1f} min")

    # ---- aggregate ----
    from scipy import stats
    agg = {}
    dyn = None
    for c in cells:
        agg.setdefault(c["cond"], []).append(c)
    dyn = agg["dynamic"]
    table = {}
    for cond, cs in agg.items():
        F = [c["forgetting"] for c in cs]
        T = [c["t2_auc"] for c in cs]
        D = [c["delta_norm_mean"] for c in cs]
        row = {"F_mean": round(float(np.mean(F)), 4),
               "F_std": round(float(np.std(F)), 4),
               "T2_mean": round(float(np.mean(T)), 4),
               "T2_std": round(float(np.std(T)), 4),
               "delta_norm_mean": round(float(np.mean(D)), 6),
               "n": len(cs),
               "F_per_seed": [round(f, 4) for f in F]}
        if cond != "dynamic" and len(cs) == len(dyn):
            t, p = stats.ttest_rel([d["forgetting"] for d in dyn], F)
            try:
                w, wp = stats.wilcoxon([d["forgetting"] for d in dyn], F)
            except Exception:
                w, wp = None, None
            row["paired_vs_dynamic"] = {"t": round(float(t), 3),
                                        "p": round(float(p), 4),
                                        "wilcoxon_p": (round(float(wp), 4)
                                                       if wp is not None else None)}
        table[cond] = row
    out = {"cell": {"ratio": RATIO, "lr": LR}, "old0": old0,
           "hop_projection_dims_k95": int(k95),
           "conditions": table, "cells": cells,
           "note": "same anchored stream replayed per seed for all five "
                   "conditions; lr_matched consumes the dynamic arm's "
                   "per-step displacement norms (delta_norm_mean verifies the "
                   "match); random_fb = permuted masks + U(0,1) conflict; "
                   "hop = 95%-variance activity-subspace projection on "
                   "W_rec/fc_out gradients."}
    json.dump(out, open(os.path.join(DEC, "matched_norm.json"), "w"),
              ensure_ascii=False, indent=1)
    log("wrote matched_norm.json")
    for k, v in table.items():
        log(f"{k}: F={v['F_mean']}+-{v['F_std']} T2={v['T2_mean']} "
            f"|d|={v['delta_norm_mean']} {v.get('paired_vs_dynamic', '')}")


if __name__ == "__main__":
    main()
