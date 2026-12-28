# -*- coding: utf-8 -*-
"""E3 (revision): endpoint forgetting under both gating positions — real
Table S3 answer.

Reviewer question: is the limited retention benefit of the closed loop due
to AdamW preconditioning attenuating the gate? Two arms of the SAME
dynamic-arm protocol as E2 (scripts/e2_crossmodel_retention.py), paired per
(model, adaptation seed) via champion reload + bit-exact replayed stream:

  * rawgrad — gate P multiplies the raw gradients before AdamW
              (eeg_cl.continual.plasticity.apply_masked_step; the paper's
              eq. 57). REUSED from the E2 'dynamic' cells (identical
              protocol, seeds and streams -> exactly paired; not re-run).
  * post    — gate P multiplies AdamW's preconditioned update direction
              (new plasticity.apply_masked_step_post; bias corrections,
               decoupled weight decay and state updates mirror
               torch.optim.AdamW; verified to 1.5e-8 against AdamW at P=1).

Per post run also logs the proposal-level displacement statistics of
Table S3: per-step gated/ungated norm ratio ||P (*) u|| / ||u|| and cosine
similarity of the preconditioned update u.

5 models x 5 adaptation seeds = 25 new runs (+25 reused raw cells).

Output: outputs/remediation_v2/e3_gating_position/cells/e3_seed<M>_s<S>_post.json
        outputs/remediation_v2/e3_gating_position/summary.json
        (per-model mean F per position; paired diff rawgrad - post with
         95% CI over the 25 model x seed pairs)

    python -X utf8 scripts/e3_gating_position.py [--models 42,43,44,45,46]
                                                 [--seeds 0,1,2,3,4] [--probe]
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

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import e2_crossmodel_retention as e2  # shared per-model setup / protocol

OUT = os.path.join(ROOT, "outputs", "remediation_v2", "e3_gating_position")
CELLS = os.path.join(OUT, "cells")
os.makedirs(CELLS, exist_ok=True)

LR = e2.LR
DEVICE = e2.DEVICE
E2_CELLS = os.path.join(e2.OUT, "cells")


def log(m):
    print(f"[e3 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def run_post(ctx, batches, seed):
    """Dynamic closed-loop arm with post-preconditioning gating + Table S3
    displacement statistics (norm ratio, cosine) per step."""
    from eeg_cl.continual.diagnostics import measure
    from eeg_cl.continual.plasticity import (apply_masked_step_post,
                                             plasticity_gain)

    model = ctx["model"]
    model.load_state_dict(ctx["champ_sd"])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-4)
    prev = measure(model, ctx["dref"], DEVICE, ctx["sr_mask"], ctx["sn_mask"],
                   seed=0)
    P = None
    step = 0
    ep_loss, dnorms, ratios, cosines = [], [], [], []
    rng = np.random.default_rng(1000 + seed)
    model.train()
    n_eps = 6
    bpe = len(batches) // n_eps
    for ep in range(n_eps):
        tl, n = 0.0, 0
        for xb, yb in batches[ep * bpe:(ep + 1) * bpe]:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb,
                                                   label_smoothing=0.05)
            loss.backward()
            before = {n_: p_.detach().clone()
                      for n_, p_ in model.named_parameters()}
            if step % 20 == 0:
                P, prev = e2.feedback_update_P("dynamic", ctx, model, step,
                                               prev, P, rng)
            if P is None:
                P = plasticity_gain(ctx["fisher"], 0.0, gamma=e2.GAMMA,
                                    p_min=e2.P_MIN)
            stats = apply_masked_step_post(model, opt, P, clip_norm=1.0,
                                           collect_stats=True)
            ratios.append(stats["norm_ratio"])
            cosines.append(stats["cosine"])
            delta = [p_.detach() - before[n_]
                     for n_, p_ in model.named_parameters()]
            dnorms.append(e2.flat_norm(delta))
            step += 1
            tl += loss.item() * yb.size(0)
            n += yb.size(0)
        ep_loss.append(round(tl / max(1, n), 4))
    old_a = e2.evaluate(model, ctx["old_eval"])
    new_a = e2.evaluate(model, ctx["t2_eval"])
    return {"arm": "post", "seed": seed, "old_after": round(old_a, 4),
            "t2_auc": round(new_a, 4),
            "delta_norm_mean": round(float(np.mean(dnorms)), 6),
            "delta_norm_std": round(float(np.std(dnorms)), 6),
            "dnorm_seq": [round(d, 6) for d in dnorms],
            "epoch_loss": ep_loss,
            "loss_nan": bool(not np.all(np.isfinite(ep_loss))),
            "norm_ratio_mean": round(float(np.mean(ratios)), 6),
            "norm_ratio_std": round(float(np.std(ratios)), 6),
            "cosine_mean": round(float(np.mean(cosines)), 6),
            "cosine_std": round(float(np.std(cosines)), 6)}


def summarise():
    from scipy import stats
    pairs = {}
    post_cells = []
    for f in sorted(os.listdir(CELLS)):
        if f.startswith("e3_") and f.endswith(".json"):
            c = json.load(open(os.path.join(CELLS, f), encoding="utf-8"))
            post_cells.append(c)
            pairs.setdefault((c["model_seed"], c["seed"]), {})["post"] = c
    for f in sorted(os.listdir(E2_CELLS)):
        if f.startswith("e2_") and f.endswith("_dynamic.json"):
            c = json.load(open(os.path.join(E2_CELLS, f), encoding="utf-8"))
            key = (c["model_seed"], c["seed"])
            if key in pairs:
                pairs[key]["rawgrad"] = c

    def msd(x):
        return {"mean": round(float(np.mean(x)), 4),
                "std": round(float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, 4),
                "n": len(x)}

    per_model = {}
    for (ms, s), d in sorted(pairs.items()):
        if "post" in d:
            per_model.setdefault(str(ms), {}).setdefault("post_F", []).append(
                d["post"]["forgetting"])
            if "rawgrad" in d:
                per_model[str(ms)].setdefault("rawgrad_F", []).append(
                    d["rawgrad"]["forgetting"])
    per_model_out = {}
    for ms, d in per_model.items():
        per_model_out[ms] = {k: msd(v) for k, v in d.items()}
        if len(d.get("post_F", [])) == len(d.get("rawgrad_F", [])) and d.get("post_F"):
            dif = np.array(d["rawgrad_F"]) - np.array(d["post_F"])
            per_model_out[ms]["paired_rawgrad_minus_post"] = msd(dif)

    keys = [k for k in sorted(pairs) if "rawgrad" in pairs[k] and "post" in pairs[k]]
    diffs = np.array([pairs[k]["rawgrad"]["forgetting"]
                      - pairs[k]["post"]["forgetting"] for k in keys])
    t2_diffs = np.array([pairs[k]["rawgrad"]["t2_auc"]
                         - pairs[k]["post"]["t2_auc"] for k in keys])
    n = len(diffs)
    h = float(stats.t.ppf(0.975, n - 1) * diffs.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if n > 1:
        t, p = stats.ttest_rel([pairs[k]["rawgrad"]["forgetting"] for k in keys],
                               [pairs[k]["post"]["forgetting"] for k in keys])
    else:
        t, p = float("nan"), float("nan")
    out = {
        "cell": {"ratio": e2.RATIO, "lr": LR, "gamma": e2.GAMMA,
                 "beta": e2.BETA, "p_min": e2.P_MIN, "epochs": 6},
        "gating_positions": ["rawgrad", "post"],
        "per_model": per_model_out,
        "paired_rawgrad_minus_post": {
            "mean": round(float(diffs.mean()), 4) if n else None,
            "std": round(float(diffs.std(ddof=1)), 4) if n > 1 else None,
            "ci95": [round(float(diffs.mean()) - h, 4),
                     round(float(diffs.mean()) + h, 4)] if n > 1 else None,
            "n_pairs": n, "t": round(float(t), 3), "p": round(float(p), 6)},
        "paired_rawgrad_minus_post_T2": {
            "mean": round(float(t2_diffs.mean()), 4) if n else None},
        "displacement_stats_post": {
            "norm_ratio": msd([c["norm_ratio_mean"] for c in post_cells]),
            "cosine": msd([c["cosine_mean"] for c in post_cells])},
        "note": ("rawgrad arm = E2 dynamic cells (identical protocol/seeds/"
                 "streams, exactly paired, not re-run); post arm = gate on "
                 "AdamW preconditioned update (apply_masked_step_post, "
                 "verified to 1.5e-8 vs AdamW at P=1); norm_ratio/cosine = "
                 "per-step gated/ungated preconditioned-update statistics, "
                 "averaged over steps and runs."),
    }
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"),
              ensure_ascii=False, indent=1)
    log(f"summary: paired dF(raw-post) {out['paired_rawgrad_minus_post']}")
    log(f"displacement: {out['displacement_stats_post']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="42,43,44,45,46")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    models = [int(x) for x in args.models.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.probe:
        models, seeds = models[:1], seeds[:1]

    for ms in models:
        ctx = None
        for s in seeds:
            cpath = os.path.join(CELLS, f"e3_seed{ms}_s{s}_post.json")
            if os.path.exists(cpath):
                log(f"seed{ms} s{s} skip (resume)")
                continue
            # pairing requires the E2 dynamic cell (rawgrad arm)
            if not os.path.exists(os.path.join(
                    E2_CELLS, f"e2_seed{ms}_s{s}_dynamic.json")):
                raise RuntimeError(f"E2 dynamic cell missing for {ms}/s{s}; "
                                   "run e2_crossmodel_retention.py first")
            if ctx is None:
                t0 = time.time()
                ctx = e2.setup_model(ms)
            batches = e2.materialize_batches(ctx, s)
            ta = time.time()
            rec = run_post(ctx, batches, s)
            rec["model_seed"] = ms
            rec["old0"] = round(ctx["old0"], 4)
            rec["forgetting"] = round(ctx["old0"] - rec["old_after"], 4)
            json.dump(rec, open(cpath, "w"), ensure_ascii=False)
            log(f"seed{ms} s{s} post: F {rec['forgetting']:+.4f} | T2 "
                f"{rec['t2_auc']:.4f} | ratio {rec['norm_ratio_mean']:.3f} "
                f"cos {rec['cosine_mean']:.3f} | {time.time() - ta:.0f}s")
            del batches
        if ctx is not None:
            log(f"model seed{ms} done in {(time.time() - t0) / 60:.1f} min")
            del ctx
    if not args.probe:
        summarise()
    log("E3 done")


if __name__ == "__main__":
    main()
