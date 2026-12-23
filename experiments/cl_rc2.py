"""Continual-learning mechanism evaluation (state drift feedback).

The CHB-MIT champion (old knowledge = chb01-16) sequentially learns new
patient groups (T2 = chb17-20, T3 = chb21-24) under three conditions:
finetune / fixed_protect / state_feedback. Reports drift trajectories,
conflict-vs-retention coupling, and forgetting / BWT / FWT metrics.

    python -X utf8 experiments/cl_rc2.py [--epochs 3] [--conditions finetune fixed_protect state_feedback]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import train_baseline as tb  # noqa: E402
from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability  # noqa: E402
from eeg_cl.continual.plasticity import compute_fisher  # noqa: E402
from eeg_cl.continual.scenario import make_task_loader, scenario_patients  # noqa: E402
from eeg_cl.continual.trainer import evaluate_auc, train_task  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import build_window_index, split_patients, subset_index, take_indices  # noqa: E402
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.contribution import combined_rank  # noqa: E402

RUN_DIR = os.path.join(CODE, "outputs", "ordered_701515")
OUT = os.path.join(CODE, "outputs", "cl_rc2")
CONDITIONS = ["finetune", "fixed_protect", "state_feedback"]


def load_champion(device):
    a = json.load(open(os.path.join(RUN_DIR, "args.json"), encoding="utf-8"))
    model = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
                 readout=a["readout"], use_layernorm=not a["no_layernorm"],
                 learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=16,
                 rec_scale=a["rec_scale"]).to(device)
    sd = torch.load(os.path.join(RUN_DIR, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model, a, sd


def load_masks():
    d = np.load(os.path.join(CODE, "outputs", "state_rc1", "contrib_primary.npz"))
    R_comb = combined_rank(d["R"], d["R_geo"])
    return (R_comb >= np.quantile(R_comb, 0.75),
            R_comb <= np.quantile(R_comb, 0.25))


def make_eval_loader(a, patients, seed, n_pos=400, n_neg=1200):
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    mask = np.isin(index["patients"], np.array(patients))
    sub = subset_index(index, mask)
    rng = np.random.default_rng(seed)
    sel = np.concatenate([
        rng.choice(np.where(sub["labels"] == 1)[0], min(n_pos, int((sub["labels"] == 1).sum())), replace=False),
        rng.choice(np.where(sub["labels"] == 0)[0], n_neg, replace=False),
    ])
    ds = EEGWindowDataset(take_indices(sub, sel), PROCESSED_DIR, a["window"])
    collate = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])
    return DataLoader(ds, batch_size=128, shuffle=False, num_workers=2,
                      pin_memory=True, collate_fn=collate)


def _json_default(o):
    import numpy as np_
    if isinstance(o, (np_.floating, np_.integer)):
        return o.item()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--gamma", type=float, default=6.0)
    ap.add_argument("--p-min", type=float, default=0.05)
    ap.add_argument("--c-tau", type=float, default=0.05,
                    help="drift scale for c_scalar = tanh(d_mu_r / tau)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, a, champion_sd = load_champion(device)
    sr_mask, sn_mask = load_masks()
    print(f"[cl] champion loaded | S_r={sr_mask.sum()} S_n={sn_mask.sum()}", flush=True)

    dref = make_dref_loader(a, seed=100, n_pos=1000, n_neg=1000)
    v_old = natural_variability(model, dref, device, sr_mask, sn_mask)
    print(f"[cl] V_old floors: r.d_mu={v_old['r']['d_mu']:.5f} n.d_mu={v_old['n']['d_mu']:.5f}", flush=True)

    fisher_path = os.path.join(OUT, "fisher.npz")
    if os.path.exists(fisher_path):
        fisher = {k: torch.from_numpy(v) for k, v in np.load(fisher_path).items()}
        print("[cl] fisher loaded from cache", flush=True)
    else:
        fisher = compute_fisher(model, dref, device)
        np.savez_compressed(fisher_path, **{k: v.numpy() for k, v in fisher.items()})
        print("[cl] fisher computed and cached", flush=True)

    old_patients, new_tasks = scenario_patients(a)
    task_loaders, eval_loaders = [], []
    for i, pts in enumerate(new_tasks):
        task_loaders.append(make_task_loader(a, pts, seed=300 + i))
        eval_loaders.append(make_eval_loader(a, pts, seed=400 + i))
    old_eval_loader = make_eval_loader(a, old_patients, seed=500)
    print(f"[cl] scenario: old={len(old_patients)} patients | new tasks={[len(t) for t in new_tasks]}", flush=True)

    old_auc0 = evaluate_auc(model, old_eval_loader, device)
    print(f"[cl] old-task AUC before CL: {old_auc0:.4f}", flush=True)

    results = {}
    for cond in args.conditions:
        print(f"[cl] === condition: {cond} ===", flush=True)
        model.load_state_dict(champion_sd)  # fresh old-knowledge network
        log = {"windows": [], "epochs": []}
        aucs = {"old_after_init": old_auc0}
        for ti, pts in enumerate(new_tasks):
            train_task(model, task_loaders[ti], dref, device, sr_mask, sn_mask,
                       fisher, v_old, epochs=args.epochs, lr=args.lr, condition=cond,
                       diag_every=20, gamma=args.gamma, p_min=args.p_min, c_tau=args.c_tau,
                       new_loader_for_R=eval_loaders[ti], log=log,
                       task_name=f"T{ti + 2}")
            aucs[f"T{ti + 2}"] = evaluate_auc(model, eval_loaders[ti], device)
            aucs[f"old_after_T{ti + 2}"] = evaluate_auc(model, old_eval_loader, device)
            print(f"    [{cond}] after T{ti + 2}: T{ti + 2} AUC {aucs[f'T{ti + 2}']:.4f} | "
                  f"old AUC {aucs[f'old_after_T{ti + 2}']:.4f}", flush=True)
        results[cond] = {"aucs": aucs, "log": log}
        # incremental per-condition save: a later crash never loses a condition
        with open(os.path.join(OUT, f"result_{cond}.json"), "w", encoding="utf-8") as f:
            json.dump({"aucs": aucs, "log": log}, f, ensure_ascii=False,
                      default=_json_default)

    # ---------- aggregate metrics (proposal eq. 64-66) ----------
    def forgetting(r):
        drops = [r["old_after_init"] - r["old_after_T2"],
                 r["old_after_init"] - r["old_after_T3"]]
        return float(np.mean(drops))

    def bwt(r):
        return float((r["old_after_T3"] - r["T2"]) )  # AUC drop on T2 after T3

    summary = {}
    for cond, r in results.items():
        a_ = r["aucs"]
        summary[cond] = {
            "aucs": a_,
            "forgetting": forgetting(a_),
            "bwt": bwt(a_),
            "avg_old": float(np.mean([a_["old_after_T2"], a_["old_after_T3"]])),
        }

    # C -> old-AUC external validation on state_feedback windows
    ext_val = {}
    for cond, r in results.items():
        w = r["log"]["windows"]
        if not w:
            continue
        c = np.array([x["c_scalar"] for x in w])
        oa = np.array([x["old_auc"] for x in w])
        dr = np.array([x["d_mu_r"] for x in w])
        dn = np.array([x["d_mu_n"] for x in w])
        with np.errstate(invalid="ignore"):
            rho_c, p_c = spearmanr(c, oa)
            rho_d, p_d = spearmanr(dr - dn, oa)
        ext_val[cond] = {
            "spearman_c_oldauc": [float(rho_c), float(p_c)],
            "spearman_drift_diff_oldauc": [float(rho_d), float(p_d)],
            "d_mu_r_mean": float(dr.mean()), "d_mu_n_mean": float(dn.mean()),
        }

    # ---------- figures ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    x = np.arange(len(args.conditions))
    width = 0.27
    old_vals = [summary[c]["aucs"]["old_after_T3"] for c in args.conditions]
    t2_vals = [summary[c]["aucs"]["T2"] for c in args.conditions]
    t3_vals = [summary[c]["aucs"]["T3"] for c in args.conditions]
    ax.bar(x - width, old_vals, width, label="old (chb01-16)")
    ax.bar(x, t2_vals, width, label="T2 (chb17-20)")
    ax.bar(x + width, t3_vals, width, label="T3 (chb21-24)")
    ax.axhline(old_auc0, ls="--", c="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(args.conditions, rotation=15)
    ax.set_ylabel("AUC")
    ax.set_title("retention after sequential learning")
    ax.legend(fontsize=8)
    ax = axes[1]
    if "state_feedback" in results:
        w = results["state_feedback"]["log"]["windows"]
        steps = np.arange(len(w))
        ax.plot(steps, [x["d_mu_r"] for x in w], "-o", ms=3, label="D_r (S_r)")
        ax.plot(steps, [x["d_mu_n"] for x in w], "-s", ms=3, label="D_n (S_n)")
        ax.axhline(v_old["r"]["d_mu"], ls="--", c="tab:blue", lw=1, label="V_old floor")
        ax.set_xlabel("diagnostic window")
        ax.set_ylabel("centre drift d_mu")
        ax.set_title("state drift during new learning")
        ax.legend(fontsize=8)
    ax = axes[2]
    if "state_feedback" in results:
        w = results["state_feedback"]["log"]["windows"]
        ax.scatter([x["c_scalar"] for x in w], [x["old_auc"] for x in w], s=25)
        rho, p = ext_val["state_feedback"]["spearman_c_oldauc"]
        ax.set_xlabel("conflict c_scalar")
        ax.set_ylabel("old-task AUC (independent)")
        ax.set_title(f"external validation: C vs F (rho={rho:.2f}, p={p:.3f})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cl_rc2.png"), dpi=120)
    plt.close(fig)

    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"old_auc0": old_auc0, "summary": summary, "external_validation": ext_val,
                   "windows": {c: results[c]["log"]["windows"] for c in results}},
                  f, ensure_ascii=False, indent=2, default=_json_default)
    print(f"[cl] done -> {OUT}", flush=True)
    for cond in args.conditions:
        s = summary[cond]
        print(f"  {cond:15s} | old(T3) {s['aucs']['old_after_T3']:.4f} | "
              f"T2 {s['aucs']['T2']:.4f} | T3 {s['aucs']['T3']:.4f} | "
              f"F {s['forgetting']:+.4f} | BWT {s['bwt']:+.4f}", flush=True)


if __name__ == "__main__":
    main()
