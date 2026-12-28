# -*- coding: utf-8 -*-
"""E2 (revision): cross-model norm-matched retention — real Table S2.

Reproduces the decisive_v1 matched-norm protocol independently on each of the
5 champions (seeds 42-46), 3 arms x 5 adaptation seeds per model = 75 runs:
  * dynamic    — the closed-loop state-feedback arm (paper's controller,
                 gamma=2, beta=0.3, diag every 20 steps) — verbatim the
                 'dynamic' condition of scripts/decisive_v1.py;
  * lr_matched — ungated finetune whose per-step displacement norm equals the
                 dynamic arm's measured ||delta_t|| (probe-based AdamW lr
                 rescaling) — verbatim 'lr_matched' of decisive_v1.py, i.e.
                 "same update norm, no gating";
  * finetune   — plain ungated mixed-stream finetune (clip 1.0 + AdamW step).
                 NOTE/deviation: decisive_v1's 'fixed' condition is a GATED
                 fixed-protection arm (P from fisher, c==1), not an ungated
                 finetune; the genuinely ungated finetune baseline is
                 implemented here directly (cheapest arm in the same infra).

Cell: ratio=0.66, lr=2e-3, 6 epochs over the anchored mixed stream
(materialised once per (model, seed) and replayed bit-exactly for all arms,
so arms are paired per seed). Per model: own S_r/S_n masks (quantile rule on
that model's combined_rank, as rc2.load_masks), own D_ref (seed 100,
1000/1000), own V_old, own Fisher (cached), own OLD_EVAL (old patients,
seed 500, 400pos/1200neg) and T2_EVAL (chb17-20, seed 400); old0 = champion
AUC on OLD_EVAL; F = old0 - old_after.

Output: outputs/remediation_v2/e2_crossmodel/cells/e2_seed<M>_s<S>_<arm>.json
        outputs/remediation_v2/e2_crossmodel/summary.json
        (per-model mean F per arm; cross-model paired difference
         dynamic - lr_matched with 95% CI over the 25 model x seed pairs)

    python -X utf8 scripts/e2_crossmodel_retention.py [--models 42,43,44,45,46]
                                                      [--seeds 0,1,2,3,4]
                                                      [--probe]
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
sys.path.insert(0, os.path.join(ROOT, "experiments"))

OUT = os.path.join(ROOT, "outputs", "remediation_v2", "e2_crossmodel")
CELLS = os.path.join(OUT, "cells")
os.makedirs(CELLS, exist_ok=True)

RATIO, LR = 0.66, 2e-3
GAMMA, BETA, P_MIN = 2.0, 0.3, 0.05
ARMS = ("dynamic", "lr_matched", "finetune")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {42: os.path.join(ROOT, "outputs", "ordered_701515")}
MODELS.update({s: os.path.join(ROOT, "outputs", f"champion_seed{s}")
               for s in (43, 44, 45, 46)})
CONTRIB = {42: os.path.join(ROOT, "outputs", "state_rc1", "contrib_primary.npz")}
CONTRIB.update({s: os.path.join(ROOT, "outputs", "rc1_multiseed",
                                f"contrib_seed{s}.npz") for s in (43, 44, 45, 46)})

_INDEX_CACHE = {}


def log(m):
    print(f"[e2 {time.strftime('%H:%M:%S')}] {m}", flush=True)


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


def load_champion(run_dir, device):
    """Same constructor as experiments/cl_rc2.load_champion (bptt_chunk=16)."""
    from eeg_cl.models.rsnn import RSNN
    a = json.load(open(os.path.join(run_dir, "args.json"), encoding="utf-8"))
    model = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
                 readout=a["readout"], use_layernorm=not a["no_layernorm"],
                 learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=16,
                 rec_scale=a["rec_scale"]).to(device)
    sd = torch.load(os.path.join(run_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model, a, sd


def load_masks(ms_seed):
    """Quantile rule on that model's combined_rank (rc2.load_masks semantics)."""
    from eeg_cl.state.contribution import combined_rank
    d = np.load(CONTRIB[ms_seed])
    R_comb = combined_rank(d["R"], d["R_geo"])
    return (R_comb >= np.quantile(R_comb, 0.75),
            R_comb <= np.quantile(R_comb, 0.25))


def get_index(a):
    key = (a["window"], a["stride"], a["threshold"])
    if key not in _INDEX_CACHE:
        from eeg_cl.data.collate import PROCESSED_DIR
        from eeg_cl.data.preprocess import build_window_index
        _INDEX_CACHE[key] = build_window_index(PROCESSED_DIR, a["window"],
                                               a["stride"], a["threshold"])
    return _INDEX_CACHE[key]


def setup_model(ms_seed):
    """Full per-model context; mirrors q1_batch._setup but per champion."""
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    import eeg_cl.continual.diagnostics as diag
    import eeg_cl.continual.scenario as scen
    from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability
    from eeg_cl.continual.plasticity import compute_fisher
    from eeg_cl.continual.trainer import evaluate_auc

    model, a, champ_sd = load_champion(MODELS[ms_seed], DEVICE)
    index = get_index(a)
    # share the one window-index scan with every helper module
    rc2.build_window_index = lambda *aa, **kk: index
    sc.build_window_index = lambda *aa, **kk: index
    diag.build_window_index = lambda *aa, **kk: index
    scen.build_window_index = lambda *aa, **kk: index

    sr_mask, sn_mask = load_masks(ms_seed)
    dref = make_dref_loader(a, seed=100, n_pos=1000, n_neg=1000)
    v_old = natural_variability(model, dref, DEVICE, sr_mask, sn_mask)
    fpath = os.path.join(OUT, f"fisher_seed{ms_seed}.npz")
    if os.path.exists(fpath):
        fisher = {k: torch.from_numpy(v) for k, v in np.load(fpath).items()}
    else:
        fisher = compute_fisher(model, dref, DEVICE)
        np.savez_compressed(fpath, **{k: v.numpy() for k, v in fisher.items()})
    old_pts, new_tasks = scen.scenario_patients(a)
    old_eval = rc2.make_eval_loader(a, old_pts, seed=500)      # 400pos/1200neg
    t2_eval = rc2.make_eval_loader(a, new_tasks[0], seed=400)  # 400pos/1200neg
    old0 = evaluate_auc(model, old_eval, DEVICE)
    log(f"seed {ms_seed}: setup ok | old0 {old0:.4f} | "
        f"S_r {int(sr_mask.sum())} S_n {int(sn_mask.sum())} | "
        f"old pts {len(old_pts)} T2 pts {new_tasks[0]}")
    return {"model": model, "a": a, "champ_sd": champ_sd,
            "sr_mask": sr_mask, "sn_mask": sn_mask, "dref": dref,
            "v_old": v_old, "fisher": fisher, "old_pts": old_pts,
            "new_tasks": new_tasks, "old_eval": old_eval, "t2_eval": t2_eval,
            "old0": old0}


def materialize_batches(ctx, seed, batch_divisor=1):
    """Anchored mixed stream, materialised once per (model, seed)."""
    import cl_rc3_scan as sc
    torch.manual_seed(seed)
    loader = sc.make_mixed_task_loader(ctx["a"], ctx["old_pts"],
                                       ctx["new_tasks"][0], RATIO, seed=seed)
    bs = max(8, 64 // batch_divisor)
    batches = [(xb, yb) for xb, yb, _ in loader if xb.size(0) == bs]
    del loader
    return batches


@torch.no_grad()
def evaluate(model, loader):
    from eeg_cl.continual.trainer import evaluate_auc
    return evaluate_auc(model, loader, DEVICE)


def feedback_update_P(cond, ctx, model, step, prev, P, rng):
    """Closed-loop measurement + P recompute (verbatim decisive_v1 dynamic)."""
    from eeg_cl.continual.conflict import compute_C, compute_R_old_new
    from eeg_cl.continual.diagnostics import drift, measure
    from eeg_cl.continual.plasticity import plasticity_gain
    from eeg_cl.state.recording import collect_representations
    backup = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()}
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            if p_.grad is not None:
                p_.add_(-LR * p_.grad)
    cur = measure(model, ctx["dref"], DEVICE, ctx["sr_mask"], ctx["sn_mask"], seed=0)
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            p_.copy_(backup[n_])
    d = drift(prev, cur)
    torch.manual_seed(0)
    z_new, _, _, _ = collect_representations(model, ctx["t2_eval"], DEVICE)
    R = compute_R_old_new(z_new[:, ctx["sr_mask"]], cur)
    C = compute_C(d, R, ctx["v_old"], tau=0.05)
    P = plasticity_gain(ctx["fisher"], C["c_scalar"], gamma=GAMMA, p_min=P_MIN,
                        A_new={n_: p_.grad.detach().abs()
                               for n_, p_ in model.named_parameters()
                               if p_.grad is not None},
                        beta=BETA)
    return P, cur


def run_arm(arm, ctx, batches, dseq, seed):
    """One adaptation run; returns the cell record. Arms paired per seed via
    champion reload + identical replayed batches."""
    from eeg_cl.continual.diagnostics import measure
    from eeg_cl.continual.plasticity import apply_masked_step, plasticity_gain

    model = ctx["model"]
    model.load_state_dict(ctx["champ_sd"])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-4)
    prev = None
    if arm == "dynamic":
        prev = measure(model, ctx["dref"], DEVICE, ctx["sr_mask"],
                       ctx["sn_mask"], seed=0)
    P = None
    step = 0
    ep_loss, dnorms = [], []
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
            if arm == "lr_matched":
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
            elif arm == "finetune":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            else:  # dynamic
                if step % 20 == 0:
                    P, prev = feedback_update_P(arm, ctx, model, step, prev, P, rng)
                if P is None:
                    P = plasticity_gain(ctx["fisher"], 0.0, gamma=GAMMA,
                                        p_min=P_MIN)
                apply_masked_step(model, opt, P, clip_norm=1.0)
            delta = [p_.detach() - before[n_]
                     for n_, p_ in model.named_parameters()]
            dnorms.append(flat_norm(delta))
            step += 1
            tl += loss.item() * yb.size(0)
            n += yb.size(0)
        ep_loss.append(round(tl / max(1, n), 4))
    old_a = evaluate(model, ctx["old_eval"])
    new_a = evaluate(model, ctx["t2_eval"])
    return {"arm": arm, "seed": seed, "old_after": round(old_a, 4),
            "t2_auc": round(new_a, 4),
            "delta_norm_mean": round(float(np.mean(dnorms)), 6),
            "delta_norm_std": round(float(np.std(dnorms)), 6),
            "dnorm_seq": [round(d, 6) for d in dnorms],
            "epoch_loss": ep_loss,
            "loss_nan": bool(not np.all(np.isfinite(ep_loss)))}


def summarise():
    from scipy import stats
    cells = []
    for f in sorted(os.listdir(CELLS)):
        if f.startswith("e2_") and f.endswith(".json"):
            cells.append(json.load(open(os.path.join(CELLS, f),
                                        encoding="utf-8")))
    by = {}
    for c in cells:
        by.setdefault((c["model_seed"], c["arm"]), []).append(c)

    def msd(x):
        return {"mean": round(float(np.mean(x)), 4),
                "std": round(float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, 4),
                "n": len(x)}

    per_model = {}
    for (ms, arm), cs in sorted(by.items()):
        per_model.setdefault(str(ms), {})[arm] = {
            "F": msd([c["forgetting"] for c in cs]),
            "T2": msd([c["t2_auc"] for c in cs]),
            "dnorm": msd([c["delta_norm_mean"] for c in cs]),
            "F_per_seed": {str(c["seed"]): c["forgetting"] for c in cs},
        }
    # cross-model paired diff: dynamic - lr_matched over model x seed pairs
    pairs = {}
    for c in cells:
        if c["arm"] in ("dynamic", "lr_matched"):
            pairs.setdefault((c["model_seed"], c["seed"]), {})[c["arm"]] = c
    diffs, t2_diffs = [], []
    for k, d in sorted(pairs.items()):
        if "dynamic" in d and "lr_matched" in d:
            diffs.append(d["dynamic"]["forgetting"] - d["lr_matched"]["forgetting"])
            t2_diffs.append(d["dynamic"]["t2_auc"] - d["lr_matched"]["t2_auc"])
    diffs = np.array(diffs)
    n = len(diffs)
    h = float(stats.t.ppf(0.975, n - 1) * diffs.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    t, p = stats.ttest_rel(
        [pairs[k]["dynamic"]["forgetting"] for k in sorted(pairs)
         if "dynamic" in pairs[k] and "lr_matched" in pairs[k]],
        [pairs[k]["lr_matched"]["forgetting"] for k in sorted(pairs)
         if "dynamic" in pairs[k] and "lr_matched" in pairs[k]]) if n > 1 else (float("nan"),) * 2
    out = {
        "cell": {"ratio": RATIO, "lr": LR, "gamma": GAMMA, "beta": BETA,
                 "p_min": P_MIN, "epochs": 6},
        "arms": list(ARMS),
        "old0_per_model": {},
        "per_model": per_model,
        "paired_dynamic_minus_lr_matched": {
            "mean": round(float(diffs.mean()), 4) if n else None,
            "std": round(float(diffs.std(ddof=1)), 4) if n > 1 else None,
            "ci95": [round(float(diffs.mean()) - h, 4),
                     round(float(diffs.mean()) + h, 4)] if n > 1 else None,
            "n_pairs": n, "t": round(float(t), 3), "p": round(float(p), 6),
        },
        "paired_dynamic_minus_lr_matched_T2": {
            "mean": round(float(np.mean(t2_diffs)), 4) if t2_diffs else None,
        },
        "note": ("decisive_v1 protocol per champion; arms paired per "
                 "(model, seed) via champion reload + bit-exact replayed "
                 "stream; lr_matched consumes the same model+seed dynamic "
                 "arm's dnorm_seq; finetune = plain ungated mixed-stream "
                 "finetune (decisive_v1 'fixed' is gated, hence not used)."),
    }
    for ms in sorted(MODELS):
        f0 = os.path.join(CELLS, f"e2_seed{ms}_s0_dynamic.json")
        if os.path.exists(f0):
            out["old0_per_model"][str(ms)] = json.load(
                open(f0, encoding="utf-8"))["old0"]
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"),
              ensure_ascii=False, indent=1)
    log(f"summary: paired dF(dyn-lrm) {out['paired_dynamic_minus_lr_matched']}")
    for ms, arms in per_model.items():
        for arm, r in arms.items():
            log(f"  seed{ms} {arm}: F {r['F']['mean']:+.4f}+-{r['F']['std']} "
                f"T2 {r['T2']['mean']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="42,43,44,45,46")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--batch-divisor", type=int, default=1)
    ap.add_argument("--probe", action="store_true",
                    help="one model, one seed, all arms (timing probe)")
    args = ap.parse_args()
    models = [int(x) for x in args.models.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.probe:
        models, seeds = models[:1], seeds[:1]

    for ms in models:
        t0 = time.time()
        ctx = setup_model(ms)
        for s in seeds:
            todo = [a for a in ARMS if not os.path.exists(
                os.path.join(CELLS, f"e2_seed{ms}_s{s}_{a}.json"))]
            if not todo:
                log(f"seed{ms} s{s} skip (resume)")
                continue
            batches = materialize_batches(ctx, s, args.batch_divisor)
            dseq = None
            dp = os.path.join(CELLS, f"e2_seed{ms}_s{s}_dynamic.json")
            if os.path.exists(dp):
                dseq = json.load(open(dp, encoding="utf-8"))["dnorm_seq"]
            for arm in ARMS:
                cpath = os.path.join(CELLS, f"e2_seed{ms}_s{s}_{arm}.json")
                if os.path.exists(cpath):
                    continue
                if arm == "lr_matched" and dseq is None:
                    raise RuntimeError("dynamic arm must run before lr_matched")
                ta = time.time()
                rec = run_arm(arm, ctx, batches, dseq, s)
                rec["model_seed"] = ms
                rec["old0"] = round(ctx["old0"], 4)
                rec["forgetting"] = round(ctx["old0"] - rec["old_after"], 4)
                json.dump(rec, open(cpath, "w"), ensure_ascii=False)
                if arm == "dynamic":
                    dseq = rec["dnorm_seq"]
                log(f"seed{ms} s{s} {arm}: F {rec['forgetting']:+.4f} | T2 "
                    f"{rec['t2_auc']:.4f} | |d| {rec['delta_norm_mean']:.5f} "
                    f"| {time.time() - ta:.0f}s")
            del batches
        log(f"model seed{ms} done in {(time.time() - t0) / 60:.1f} min")
        del ctx
    if not args.probe:
        summarise()
    log("E2 done")


if __name__ == "__main__":
    main()
