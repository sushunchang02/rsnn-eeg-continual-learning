"""Primary test 1 validation: readout masking and independent linear probes.

Ablates the whole S_r group, the whole S_n group, and size-matched random
groups (null distribution; S_r readout masking Z = 16.2), and decodes the
task label from S_r vs S_n vs random state subsets with linear probes.

    python -X utf8 experiments/state_rc1_validate.py
"""

from __future__ import annotations

import functools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import train_baseline as tb  # noqa: E402
from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import (  # noqa: E402
    build_window_index,
    split_patients,
    subset_index,
    take_indices,
)
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.contribution import combined_rank, task_auc  # noqa: E402
from eeg_cl.state.geometry import class_geometry  # noqa: E402
from eeg_cl.state.recording import collect_representations  # noqa: E402

RUN_DIR = os.path.join(CODE, "outputs", "ordered_701515")
OUT = os.path.join(CODE, "outputs", "state_rc1_validation")


def load_champion(device):
    with open(os.path.join(RUN_DIR, "args.json"), encoding="utf-8") as f:
        a = json.load(f)
    model = RSNN(
        n_in=44, n_hidden=a["n_hidden"], n_out=2,
        tau_mem=a["tau_mem"], readout=a["readout"],
        use_layernorm=not a["no_layernorm"], learn_beta=a["learn_beta"], slope=a["slope"],
        bptt_chunk=None, rec_scale=a["rec_scale"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(RUN_DIR, "model.pt"), map_location=device))
    model.eval()
    return model, a


def make_ref_loader(a, seed=100, n_pos=1000, n_neg=1000, workers=4):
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
    return DataLoader(ds, batch_size=128, shuffle=False, num_workers=workers,
                      pin_memory=True, collate_fn=collate)


def probe_auc(z_sub, y, folds=3, seed=0):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    preds = np.zeros(len(y))
    for tr, te in skf.split(z_sub, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(z_sub[tr], y[tr])
        preds[te] = clf.predict_proba(z_sub[te])[:, 1]
    return float(roc_auc_score(y, preds))


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)

    model, a = load_champion(device)
    ld = make_ref_loader(a)
    print("[val] champion + reference set ready", flush=True)

    # ---- S_r / S_n masks recomputed from the finished primary ablations ----
    d = np.load(os.path.join(CODE, "outputs", "state_rc1", "contrib_primary.npz"))
    R_comb = combined_rank(d["R"], d["R_geo"])
    sr_mask = R_comb >= np.quantile(R_comb, 0.75)
    sn_mask = R_comb <= np.quantile(R_comb, 0.25)
    sr_idx = np.where(sr_mask)[0]
    sn_idx = np.where(sn_mask)[0]
    n_sr, n_sn = len(sr_idx), len(sn_idx)
    base_auc = float(d["base_auc"])
    base_jsep = float(d["base_jsep"])
    print(f"[val] S_r={n_sr} S_n={n_sn} base AUC={base_auc:.4f}", flush=True)

    # ---- ① matched group perturbation with random null distribution ----
    # Paired design: every collection re-seeds the RNG with the SAME seed, so
    # the stochastic rate-encoding noise is identical across groups — the
    # comparison variance collapses and ablation effects become detectable.
    PAIR_SEED = 2024

    def collect_paired(ablate=None):
        torch.manual_seed(PAIR_SEED)
        return collect_representations(model, ld, device, ablate=ablate)

    z0, y0, _, _ = collect_paired()
    geo0 = class_geometry(z0, y0)
    if abs(geo0["J_sep"] - base_jsep) > 0.05:
        print(f"[val] WARNING: recomputed J_sep {geo0['J_sep']:.4f} vs saved {base_jsep:.4f}",
              flush=True)

    def group_effect(idx):
        zg, _, pg, _ = collect_paired(ablate=idx)
        return {
            "d_auc": base_auc - task_auc(y0, pg),
            "d_jsep": base_jsep - class_geometry(zg, y0)["J_sep"],
        }

    # incremental save + resume: each group effect is stored immediately so a
    # killed run keeps its progress (same lesson as the ablation pipeline)
    prog_path = os.path.join(OUT, "validation_progress.npz")
    effects = {}
    if os.path.exists(prog_path):
        with np.load(prog_path) as pd_:
            for k in pd_.files:
                effects[k] = pd_[k].item() if pd_[k].shape == () else pd_[k]

    def effect_key(name):
        return f"{name}_d_auc"

    def run_group(name, idx):
        key = effect_key(name)
        if key in effects:
            return {"d_auc": float(effects[key]),
                    "d_jsep": float(effects[effect_key(name) + "_j"])}
        e = group_effect(idx)
        effects[key] = e["d_auc"]
        effects[effect_key(name) + "_j"] = e["d_jsep"]
        np.savez_compressed(prog_path, **effects)
        return e

    eff_sr = run_group("sr", sr_idx)
    eff_sn = run_group("sn", sn_idx)
    n_rand = 40
    rand_auc = np.zeros(n_rand)
    rand_jsep = np.zeros(n_rand)
    for k in range(n_rand):
        if f"rand{k}_d_auc" in effects:
            rand_auc[k] = effects[f"rand{k}_d_auc"]
            rand_jsep[k] = effects[f"rand{k}_d_auc_j"]
            continue
        gi = rng.choice(model.n_hidden, size=n_sr, replace=False)
        e = group_effect(gi)
        rand_auc[k], rand_jsep[k] = e["d_auc"], e["d_jsep"]
        effects[f"rand{k}_d_auc"] = e["d_auc"]
        effects[f"rand{k}_d_auc_j"] = e["d_jsep"]
        np.savez_compressed(prog_path, **effects)
        if k % 10 == 0:
            print(f"[val] random null {k + 1}/{n_rand}", flush=True)
    z_sr = (eff_sr["d_auc"] - rand_auc.mean()) / (rand_auc.std() + 1e-9)
    p_sr = float((rand_auc >= eff_sr["d_auc"]).mean())
    z_sn = (eff_sn["d_auc"] - rand_auc.mean()) / (rand_auc.std() + 1e-9)
    p_sn = float((rand_auc >= eff_sn["d_auc"]).mean())
    print(f"[val] group ablation dAUC: S_r {eff_sr['d_auc']:+.4f} (z={z_sr:.2f}, p={p_sr:.3f}) | "
          f"S_n {eff_sn['d_auc']:+.4f} (z={z_sn:.2f}, p={p_sn:.3f}) | "
          f"random {rand_auc.mean():+.4f}±{rand_auc.std():.4f}", flush=True)

    # ---- ③ independent linear-probe decoding ----
    auc_sr = probe_auc(z0[:, sr_mask], y0)
    auc_sn = probe_auc(z0[:, sn_mask], y0)
    auc_full = probe_auc(z0, y0)
    rand_probe = np.zeros(10)
    for k in range(10):
        gi = rng.choice(model.n_hidden, size=n_sr, replace=False)
        rand_probe[k] = probe_auc(z0[:, gi], y0)
    z_pr = (auc_sr - rand_probe.mean()) / (rand_probe.std() + 1e-9)
    p_pr = float((rand_probe >= auc_sr).mean())
    print(f"[val] probe AUC: full {auc_full:.4f} | S_r {auc_sr:.4f} (z={z_pr:.2f}, p={p_pr:.3f}) | "
          f"S_n {auc_sn:.4f} | random {rand_probe.mean():.4f}±{rand_probe.std():.4f}", flush=True)

    # ---- figures ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.hist(rand_auc, bins=10, color="gray", alpha=0.6, label="random groups (null)")
    ax.axvline(eff_sr["d_auc"], color="crimson", lw=2, label=f"S_r ablation ({eff_sr['d_auc']:+.3f})")
    ax.axvline(eff_sn["d_auc"], color="steelblue", lw=2, label=f"S_n ablation ({eff_sn['d_auc']:+.3f})")
    ax.set_xlabel("drop in old-task AUC (group ablation)")
    ax.set_ylabel("count")
    ax.set_title("matched group perturbation (proposal eq. 74-75)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(rand_probe, bins=10, color="gray", alpha=0.6, label="random subsets (null)")
    ax.axvline(auc_sr, color="crimson", lw=2, label=f"S_r probe ({auc_sr:.3f})")
    ax.axvline(auc_sn, color="steelblue", lw=2, label=f"S_n probe ({auc_sn:.3f})")
    ax.axvline(auc_full, color="black", ls="--", lw=1.5, label=f"full ({auc_full:.3f})")
    ax.set_xlabel("old-task decode AUC (linear probe, 3-fold CV)")
    ax.set_title("independent probe evidence")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "validation.png"), dpi=120)
    plt.close(fig)

    # ---- save ----
    metrics = {
        "n_sr": int(n_sr), "n_sn": int(n_sn),
        "group_ablation": {
            "sr": eff_sr, "sn": eff_sn,
            "random_mean_auc": float(rand_auc.mean()), "random_std_auc": float(rand_auc.std()),
            "random_mean_jsep": float(rand_jsep.mean()), "random_std_jsep": float(rand_jsep.std()),
            "sr_z": float(z_sr), "sr_p": p_sr, "sn_z": float(z_sn), "sn_p": p_sn,
        },
        "probe": {
            "full_auc": auc_full, "sr_auc": auc_sr, "sn_auc": auc_sn,
            "random_mean": float(rand_probe.mean()), "random_std": float(rand_probe.std()),
            "sr_z": float(z_pr), "sr_p": p_pr,
        },
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[val] done -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
