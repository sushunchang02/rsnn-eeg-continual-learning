"""Primary test 1: composite state-importance scoring of the champion RSNN.

Scores every recurrent neuron from single-neuron recurrent ablations
(history/recurrence contribution, functional organisation, perturbation
sensitivity) and identifies the S_r (task-relevant) and S_n (reorganisable)
state groups.

Run from the repository root:

    python -X utf8 experiments/state_rc1.py --run-dir outputs/ordered_701515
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.data.dataset import EEGWindowDataset
from eeg_cl.data.preprocess import (
    balance_index,
    build_window_index,
    split_patients,
    subset_index,
    take_indices,
)
from eeg_cl.models.rsnn import RSNN
from eeg_cl.state.contribution import combined_rank, perturbation_contribution, task_auc
from eeg_cl.state.geometry import class_geometry, pca
from eeg_cl.state.recording import collect_representations

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(CODE, "experiments"))
import train_baseline as tb  # noqa: E402
from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402


def load_champion(run_dir, device):
    with open(os.path.join(run_dir, "args.json"), encoding="utf-8") as f:
        a = json.load(f)
    model = RSNN(
        n_in=44, n_hidden=a["n_hidden"], n_out=2,
        tau_mem=a["tau_mem"], readout=a["readout"],
        use_layernorm=not a["no_layernorm"], learn_beta=a["learn_beta"], slope=a["slope"],
        bptt_chunk=None, rec_scale=a["rec_scale"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    model.eval()
    return model, a


def make_ref_loader(a, seed, n_pos, n_neg, workers=4):
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"], test_ratio=a["test_ratio"],
                            seed=a["seed"], ordered=(a.get("split", "shuffle") == "ordered"))
    train_full = subset_index(index, np.isin(index["patients"], splits["train"]))
    rng = np.random.default_rng(seed)
    pos = np.where(train_full["labels"] == 1)[0]
    neg = np.where(train_full["labels"] == 0)[0]
    sel = np.concatenate([
        rng.choice(pos, size=min(n_pos, len(pos)), replace=False),
        rng.choice(neg, size=min(n_neg, len(neg)), replace=False),
    ])
    rng.shuffle(sel)
    ref = take_indices(train_full, sel)
    ds = EEGWindowDataset(ref, PROCESSED_DIR, a["window"])
    collate = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])
    ld = DataLoader(ds, batch_size=128, shuffle=False, num_workers=workers,
                    pin_memory=True, collate_fn=collate)
    return ld


def plot_sorted_contrib(R_comb, sr_mask, sn_mask, out_path):
    order = np.argsort(R_comb)
    x = np.arange(len(R_comb))
    plt.figure(figsize=(9, 4))
    plt.plot(x, R_comb[order], "-", color="gray", lw=1)
    plt.scatter(x[sr_mask[order]], R_comb[order][sr_mask[order]], c="crimson", s=12,
                label=f"S_r (key, n={sr_mask.sum()})")
    plt.scatter(x[sn_mask[order]], R_comb[order][sn_mask[order]], c="steelblue", s=12,
                label=f"S_n (reorganisable, n={sn_mask.sum()})")
    plt.xlabel("state component (sorted by combined contribution)")
    plt.ylabel("combined R_j (rank mean)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()


def plot_pca(z, y, color_by, title, out_path, cmap="coolwarm"):
    scores, evr = pca(z, 2)
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(scores[:, 0], scores[:, 1], c=color_by, s=6, cmap=cmap, alpha=0.6)
    plt.colorbar(sc)
    plt.xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    plt.ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()
    return scores, evr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(CODE, "outputs", "ordered_701515"))
    ap.add_argument("--out", default=os.path.join(CODE, "outputs", "state_rc1"))
    ap.add_argument("--n-pos", type=int, default=1500)
    ap.add_argument("--n-neg", type=int, default=1500)
    ap.add_argument("--rep-n-pos", type=int, default=800, help="stability-repeat subset size")
    ap.add_argument("--rep-n-neg", type=int, default=800)
    ap.add_argument("--sr-frac", type=float, default=0.25, help="top fraction of R -> S_r")
    ap.add_argument("--sn-frac", type=float, default=0.25, help="bottom fraction -> S_n")
    ap.add_argument("--stability-repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, a = load_champion(args.run_dir, device)
    print(f"[rc1] champion loaded from {args.run_dir}", flush=True)

    # ---------- (3) S_r / S_n identification on the primary reference set ----------
    ld = make_ref_loader(a, seed=100, n_pos=args.n_pos, n_neg=args.n_neg,
                         workers=args.workers)
    contrib = perturbation_contribution(
        model, ld, device, resume_path=os.path.join(args.out, "contrib_primary.npz"))
    R_comb = combined_rank(contrib["R"], contrib["R_geo"])
    n = len(R_comb)
    sr_thresh = np.quantile(R_comb, 1 - args.sr_frac)
    sn_thresh = np.quantile(R_comb, args.sn_frac)
    sr_mask = R_comb >= sr_thresh
    sn_mask = R_comb <= sn_thresh
    print(f"[rc1] S_r: {sr_mask.sum()} neurons | S_n: {sn_mask.sum()} neurons", flush=True)

    # stability across different reference subsets (repeatability validation)
    stab_R = []
    for rep in range(args.stability_repeats):
        ld_rep = make_ref_loader(a, seed=200 + rep, n_pos=args.rep_n_pos, n_neg=args.rep_n_neg,
                                 workers=args.workers)
        c_rep = perturbation_contribution(
            model, ld_rep, device, verbose=False,
            resume_path=os.path.join(args.out, f"contrib_rep{rep}.npz"))
        stab_R.append(combined_rank(c_rep["R"], c_rep["R_geo"]))
        print(f"[rc1] stability repeat {rep + 1}/{args.stability_repeats} done", flush=True)
    stab_corr = []
    for i in range(len(stab_R)):
        for j in range(i + 1, len(stab_R)):
            rho, _ = spearmanr(stab_R[i], stab_R[j])
            stab_corr.append(float(rho))
    stab_mean = float(np.mean(stab_corr)) if stab_corr else None
    print(f"[rc1] stability Spearman mean {stab_mean:.4f}", flush=True)

    # ---------- (2) state-space geometry figure ----------
    z0, y0, p0, _ = collect_representations(model, ld, device)
    geo = class_geometry(z0, y0)
    plot_pca(z0, y0, y0, "state space coloured by class", os.path.join(args.out, "pca_class.png"),
             cmap="bwr")
    plot_pca(z0, y0, R_comb.astype(float), "state components coloured by contribution R_j",
             os.path.join(args.out, "pca_contrib.png"), cmap="viridis")
    plot_sorted_contrib(R_comb, sr_mask, sn_mask, os.path.join(args.out, "sorted_contrib.png"))

    # stability scatter between first two repeats
    plt.figure(figsize=(5, 5))
    plt.scatter(stab_R[0], stab_R[1], s=10, alpha=0.5)
    rho01, _ = spearmanr(stab_R[0], stab_R[1])
    plt.xlabel("R (subset 1)")
    plt.ylabel("R (subset 2)")
    plt.title(f"stability across reference subsets (Spearman {rho01:.3f})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "stability.png"), dpi=110)
    plt.close()

    # ---------- (1) history truncation G(tau) + recurrence ablation ----------
    history = []
    for k in (8, 16, 32, 64, 128):
        def trunc_collate(batch, keep=k):
            x = torch.stack([b["x"] for b in batch])[:, :, -keep * a["pool"]:]
            B, C, W = x.shape
            wt = W // a["pool"]
            x = x[:, :, : wt * a["pool"]].reshape(B, C, wt, a["pool"]).amax(dim=3)
            from eeg_cl.data.encoding import encode_batch
            spk = encode_batch(x, method=a["encode"], delta=a["delta"], max_rate=a["max_rate"])
            return spk, torch.tensor([b["y"] for b in batch]), [b["patient"] for b in batch]
        ld_k = DataLoader(ld.dataset, batch_size=128, shuffle=False, num_workers=args.workers,
                          pin_memory=True, collate_fn=trunc_collate)
        _, yk, pk, _ = collect_representations(model, ld_k, device)
        history.append({"steps": k, "auc": task_auc(yk, pk)})
        print(f"[rc1] history {k:3d} steps -> AUC {history[-1]['auc']:.4f}", flush=True)

    model_norec = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
                       readout=a["readout"], use_layernorm=not a["no_layernorm"],
                       learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=None,
                       rec_scale=a["rec_scale"]).to(device)
    model_norec.load_state_dict(torch.load(os.path.join(args.run_dir, "model.pt"),
                                           map_location=device))
    with torch.no_grad():
        model_norec.W_rec.weight.zero_()
    model_norec.eval()
    _, yr, pr_, _ = collect_representations(model_norec, ld, device)
    rec_auc = task_auc(yr, pr_)

    # ---------- save ----------
    np.savez_compressed(
        os.path.join(args.out, "sr_sn.npz"),
        R=contrib["R"], R_geo=contrib["R_geo"], R_comb=R_comb,
        sr_mask=sr_mask, sn_mask=sn_mask,
        stability_R=np.stack(stab_R), base_auc=contrib["base_auc"], base_jsep=contrib["base_jsep"],
    )
    metrics = {
        "run_dir": args.run_dir,
        "base_auc": contrib["base_auc"], "base_jsep": contrib["base_jsep"],
        "n_sr": int(sr_mask.sum()), "n_sn": int(sn_mask.sum()),
        "sr_thresh": float(sr_thresh), "sn_thresh": float(sn_thresh),
        "stability_spearman_mean": stab_mean,
        "R_stats": {"mean": float(R_comb.mean()), "std": float(R_comb.std()),
                    "max": float(R_comb.max()), "min": float(R_comb.min())},
        "history_truncation": history,
        "recurrence_ablation_auc": rec_auc,
        "recurrence_delta_auc": contrib["base_auc"] - rec_auc,
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[rc1] done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
