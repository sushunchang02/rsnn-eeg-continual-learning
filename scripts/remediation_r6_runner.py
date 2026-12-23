# -*- coding: utf-8 -*-
"""R6: ablation-strengthening shuffle controls on the CHB-MIT mechanism cell.

Grid: ratios {0.66, 0.33} x lr 2e-3 x seeds {0, 1} x two controls = 8 cells.
Both controls run the FULL closed loop (condition="state_feedback",
gamma=6.0, beta=0.3, p_min=0.05) — the same protocol as q2_completion t3/t4:

  shuffled_I     : the Fisher importance values of q1_batch.FISHER are
                   randomly permuted across parameter keys (same-shape key
                   groups swapped; unique-shape tensors get an intra-tensor
                   value permutation) BEFORE train_task — the protection
                   targets synapses with wrong importance.
  shuffled_mask  : SR_MASK / SN_MASK index sets are randomly permuted (one
                   permutation applied to both) before train_task — the
                   drift/conflict signal is measured on the wrong neurons,
                   so protection objects are entirely wrong.

train_task / evaluate_auc come from eeg_cl.continual.trainer; q1_batch._setup()
provides every global (champion, masks, fisher, loaders). Comparators
(finetune / state_feedback / er_true at the same ratios) are copied from
rerun.json produced by R3 — nothing is recomputed here.

Resume: one JSON per cell in outputs/remediation_v2/cells/.
OOM retry: --batch-divisor 2 halves the task-loader batch once.

    python -X utf8 scripts/remediation_r6_runner.py [--batch-divisor 1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

OUT = os.path.join(ROOT, "outputs", "remediation_v2")
CELLS = os.path.join(OUT, "cells")
os.makedirs(CELLS, exist_ok=True)

RATIOS = (0.66, 0.33)
SEEDS = (0, 1)
ABLATIONS = ("shuffled_I", "shuffled_mask")
LR = 2e-3


def log(msg):
    print(f"[R6 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def shuffle_fisher(fisher: dict, rng: np.random.Generator) -> dict:
    """Permute Fisher VALUES across parameter keys (same-shape groups);
    unique-shape tensors get an intra-tensor flat permutation."""
    out = {}
    groups = {}
    for k, v in fisher.items():
        groups.setdefault(tuple(v.shape), []).append(k)
    for shape, keys in groups.items():
        if len(keys) > 1:
            perm = rng.permutation(len(keys))
            for i, k in enumerate(keys):
                out[k] = fisher[keys[perm[i]]].clone()
            log(f"  shuffle_I: swapped {len(keys)} keys of shape {shape}")
        else:
            k = keys[0]
            flat = fisher[k].reshape(-1)
            out[k] = flat[rng.permutation(flat.numel())].reshape(fisher[k].shape).clone()
            log(f"  shuffle_I: intra-tensor permutation for {k} {tuple(shape)}")
    return out


def shuffle_masks(sr_mask, sn_mask, rng: np.random.Generator):
    p = rng.permutation(len(sr_mask))
    return sr_mask[p].copy(), sn_mask[p].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-divisor", type=int, default=1)
    args = ap.parse_args()

    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.continual.trainer import evaluate_auc, train_task
    from eeg_cl.data.preprocess import build_window_index

    q1._setup()
    # reuse one window index across loader factories (they would otherwise
    # re-scan ~1291 recordings per loader)
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    log(f"setup ok | old0 AUC {q1.old_auc_global:.4f} | "
        f"S_r {int(q1.SR_MASK.sum())} S_n {int(q1.SN_MASK.sum())}")

    cells = []
    for ratio in RATIOS:
        for s in SEEDS:
            for ab in ABLATIONS:
                tag = f"r6_r{ratio}_{ab}_s{s}"
                cp = os.path.join(CELLS, f"{tag}.json")
                if os.path.exists(cp):
                    cells.append(json.load(open(cp, encoding="utf-8")))
                    log(f"skip {tag} (resume)")
                    continue
                rng = np.random.default_rng(9000 + int(round(ratio * 100))
                                            + s * 10 + (0 if ab == "shuffled_I" else 1))
                fisher = q1.FISHER
                srm, snm = q1.SR_MASK, q1.SN_MASK
                if ab == "shuffled_I":
                    fisher = shuffle_fisher(q1.FISHER, rng)
                else:
                    srm, snm = shuffle_masks(q1.SR_MASK, q1.SN_MASK, rng)
                q1._model.load_state_dict(q1.CHAMP_SD)
                torch.manual_seed(s)
                loader = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                                   ratio, seed=s)
                if args.batch_divisor > 1:
                    loader = DataLoader(loader.dataset,
                                        batch_size=max(8, 64 // args.batch_divisor),
                                        shuffle=True, num_workers=2, pin_memory=True,
                                        collate_fn=loader.collate_fn)
                logn = {"windows": [], "epochs": []}
                t0 = time.time()
                train_task(q1._model, loader, q1._dref, q1.device, srm, snm, fisher, q1.V_OLD,
                   epochs=6, lr=LR, condition="state_feedback", diag_every=20,
                   gamma=6.0, p_min=0.05, c_tau=0.05, a_new_beta=0.3,
                   new_loader_for_R=q1.T2_EVAL, log=logn, task_name="T2")
                losses = [float(e["loss"]) for e in logn["epochs"]]
                res = {"tag": tag, "ratio": ratio, "lr": LR, "ablation": ab,
                       "seed": s, "gamma": 6.0, "beta": 0.3, "p_min": 0.05,
                       "condition": "state_feedback",
                       "old0": q1.old_auc_global,
                       "old_after": evaluate_auc(q1._model, q1.OLD_EVAL, q1.device),
                       "t2_auc": evaluate_auc(q1._model, q1.T2_EVAL, q1.device),
                       "epoch_loss": losses,
                       "loss_nan": bool(not np.all(np.isfinite(losses))),
                       "loss_max": float(np.max(losses)) if losses else None,
                       "sec": round(time.time() - t0, 1)}
                res["forgetting"] = res["old0"] - res["old_after"]
                json.dump(res, open(cp, "w"), ensure_ascii=False, default=str)
                cells.append(res)
                log(f"done {tag} F={res['forgetting']:+.4f} "
                    f"T2={res['t2_auc']:.4f} loss_max={res['loss_max']:.3f}")

    # ---- comparators straight from R3's rerun.json (read-only) ----
    comp = {}
    rp = os.path.join(OUT, "rerun.json")
    if os.path.exists(rp):
        r3 = json.load(open(rp, encoding="utf-8"))
        for c in r3.get("cells", []):
            if c["ratio"] in RATIOS and c.get("cond") in ("finetune", "state_feedback", "er_true"):
                comp.setdefault(f"r{c['ratio']}_{c['cond']}_s{c.get('torch_seed', 0)}", {
                    "ratio": c["ratio"], "cond": c["cond"], "seed": c.get("torch_seed", 0),
                    "forgetting": c["forgetting"], "t2_auc": c["t2_auc"], "source": rp})
    else:
        log("WARNING rerun.json not found — comparators empty")

    out = {"cells": cells, "comparators": comp,
           "note": "full closed loop (state_feedback, gamma=6, beta=0.3) with one "
                   "ingredient shuffled per cell; grid 2 ratios x 2 seeds x 2 controls. "
                   "Comparators are R3 rerun cells at the same ratios (read from "
                   "rerun.json, not recomputed)."}
    json.dump(out, open(os.path.join(OUT, "ablation_shuffled.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    log(f"wrote ablation_shuffled.json ({len(cells)} cells, {len(comp)} comparators)")


if __name__ == "__main__":
    main()
