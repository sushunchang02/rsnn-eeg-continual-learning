"""RC1 multi-seed model repeats: does S_r/S_n identification replicate across
random initialisations (same ordered patient split, different seed)?

Per extra seed: train champion -> per-neuron ablation -> group-level linear
-readout validation (z vs 1000 random groups) -> S_r overlap with seed 42.
Incremental: finished seeds are skipped on rerun.

    python -X utf8 experiments/rc1_multiseed.py [--seeds 43 44]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import train_baseline as tb  # noqa: E402
from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import build_window_index, split_patients, subset_index, take_indices  # noqa: E402
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.contribution import combined_rank, perturbation_contribution  # noqa: E402
from eeg_cl.state.recording import collect_representations  # noqa: E402

OUT = os.path.join(CODE, "outputs", "rc1_multiseed")


def load_champion(run_dir, device):
    a = json.load(open(os.path.join(run_dir, "args.json"), encoding="utf-8"))
    m = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
             readout=a["readout"], use_layernorm=not a["no_layernorm"],
             slope=a["slope"], bptt_chunk=None, rec_scale=a["rec_scale"]).to(device)
    m.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    m.eval()
    return m, a


def ref_loader(a, seed=100):
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"], test_ratio=a["test_ratio"],
                            seed=a["seed"], ordered=True)
    old = subset_index(index, np.isin(index["patients"], splits["train"]))
    rng = np.random.default_rng(seed)
    sel = np.concatenate([rng.choice(np.where(old["labels"] == 1)[0], 1000, replace=False),
                          rng.choice(np.where(old["labels"] == 0)[0], 1000, replace=False)])
    ds = EEGWindowDataset(take_indices(old, sel), PROCESSED_DIR, a["window"])
    col = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                            delta=a["delta"], max_rate=a["max_rate"])
    return DataLoader(ds, batch_size=128, shuffle=False, num_workers=2,
                      pin_memory=True, collate_fn=col)


def linear_validation(model, a, ld, device, sr_idx, n_null=1000, seed=7):
    torch.manual_seed(2024)
    z, y, _, _ = collect_representations(model, ld, device)
    z = torch.from_numpy(z).float().to(device)
    y = np.asarray(y)
    W = model.fc_out.weight.detach().float()
    b = model.fc_out.bias.detach().float()
    base = roc_auc_score(y, torch.softmax(z @ W.T + b, 1)[:, 1].cpu().numpy())
    zz = z.clone(); zz[:, sr_idx] = 0.0
    d_sr = base - roc_auc_score(y, torch.softmax(zz @ W.T + b, 1)[:, 1].cpu().numpy())
    rng = np.random.default_rng(seed)
    null = np.zeros(n_null)
    for k in range(n_null):
        gi = rng.choice(256, len(sr_idx), replace=False)
        zm = z.clone(); zm[:, gi] = 0.0
        null[k] = base - roc_auc_score(y, torch.softmax(zm @ W.T + b, 1)[:, 1].cpu().numpy())
    return {"d_sr": float(d_sr), "z": float((d_sr - null.mean()) / (null.std() + 1e-9)),
            "p": float((null >= d_sr).mean()), "base_auc": float(base)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # seed-42 reference (existing)
    ref = np.load(os.path.join(CODE, "outputs", "state_rc1", "contrib_primary.npz"))
    R42 = combined_rank(ref["R"], ref["R_geo"])
    sr42 = set(np.where(R42 >= np.quantile(R42, 0.75))[0].tolist())

    summary = {"seed42_sr_size": len(sr42)}
    for seed in args.seeds:
        tag = f"seed{seed}"
        run_dir = os.path.join(CODE, "outputs", f"champion_{tag}")
        res_path = os.path.join(OUT, f"result_{tag}.json")
        if not os.path.exists(os.path.join(run_dir, "model.pt")):
            print(f"[ms] training champion seed {seed} ...", flush=True)
            subprocess.run([sys.executable, "-X", "utf8", "-u",
                            os.path.join(CODE, "experiments", "train_baseline.py"),
                            "--tag", f"champion_{tag}", "--split", "ordered",
                            "--val-ratio", "0.15", "--test-ratio", "0.15",
                            "--pos-ratio", "0.15", "--epochs", "40", "--patience", "10",
                            "--lr", "8e-4", "--seed", str(seed)],
                           cwd=CODE, check=True)
        if os.path.exists(res_path):
            print(f"[ms] skip {tag} (done)", flush=True)
            d = json.load(open(res_path, encoding="utf-8"))
        else:
            model, a = load_champion(run_dir, device)
            ld = ref_loader(a)
            contrib = perturbation_contribution(
                model, ld, device, resume_path=os.path.join(OUT, f"contrib_{tag}.npz"))
            R = combined_rank(contrib["R"], contrib["R_geo"])
            sr = np.where(R >= np.quantile(R, 0.75))[0]
            val = linear_validation(model, a, ld, device, sr)
            jacc = len(sr42 & set(sr.tolist())) / len(sr42 | set(sr.tolist()))
            d = {"seed": seed, "n_sr": len(sr), "val": val, "sr_jaccard_vs_42": jacc,
                 "base_auc": contrib["base_auc"]}
            json.dump(d, open(res_path, "w", encoding="utf-8"))
        print(f"[ms] {tag}: base {d['base_auc']:.4f} | val z {d['val']['z']:.2f} "
              f"(p {d['val']['p']:.4f}) | S_r Jaccard vs seed42 {d['sr_jaccard_vs_42']:.3f}",
              flush=True)
        summary[tag] = d
    json.dump(summary, open(os.path.join(OUT, "multiseed_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[ms] done", flush=True)


if __name__ == "__main__":
    main()
