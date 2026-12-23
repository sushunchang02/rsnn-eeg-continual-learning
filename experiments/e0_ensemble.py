"""Seed-ensemble evaluation for k-fold champions (E0b).

For each fold with all 3 seed models present: evaluate each model and the
probability-averaged ensemble on the fold's test patients (natural
prevalence). Ensembling is the primary variance-reduction mechanism.

    python -X utf8 experiments/e0_ensemble.py
"""

from __future__ import annotations

import functools
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import build_window_index, subset_index, take_indices  # noqa: E402
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.recording import collect_representations  # noqa: E402

SEEDS = (42, 43, 44)
NFOLDS = 5
OUT = os.path.join(CODE, "outputs", "q1", "e0_ensemble.json")


def load_model(run_dir, device):
    a = json.load(open(os.path.join(run_dir, "args.json"), encoding="utf-8"))
    m = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
             readout=a["readout"], use_layernorm=not a["no_layernorm"],
             slope=a["slope"], bptt_chunk=None, rec_scale=a["rec_scale"]).to(device)
    m.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    m.eval()
    return m, a


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_a = json.load(open(os.path.join(CODE, "outputs", "ordered_701515", "args.json"),
                           encoding="utf-8"))
    index = build_window_index(PROCESSED_DIR, ref_a["window"], ref_a["stride"], ref_a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    chunk = int(np.ceil(len(patients) / NFOLDS))
    col = functools.partial(collate_fn, encode=ref_a["encode"], pool=ref_a["pool"],
                            delta=ref_a["delta"], max_rate=ref_a["max_rate"], seed=2024)
    rows = json.load(open(OUT)) if os.path.exists(OUT) else []
    have = {r["fold"] for r in rows}
    for fold in range(NFOLDS):
        if fold in have:
            continue
        dirs = [os.path.join(CODE, "outputs", f"q1_f{fold}_s{s}") for s in SEEDS]
        if not all(os.path.exists(os.path.join(d, "model.pt")) for d in dirs):
            continue
        test_ids = patients[fold * chunk:(fold + 1) * chunk]
        sub = subset_index(index, np.isin(index["patients"], test_ids))
        rng = np.random.default_rng(600 + fold)
        n = min(40000, len(sub["labels"]))
        sub = take_indices(sub, np.sort(rng.choice(len(sub["labels"]), n, replace=False)))
        ds = EEGWindowDataset(sub, PROCESSED_DIR, ref_a["window"])
        ld = DataLoader(ds, batch_size=128, shuffle=False, num_workers=2,
                        pin_memory=True, collate_fn=col)
        probs_all, aucs = [], {}
        for s, d in zip(SEEDS, dirs):
            m, _ = load_model(d, device)
            _, y, p, _ = collect_representations(m, ld, device)
            probs_all.append(p)
            aucs[f"s{s}"] = float(roc_auc_score(y, p))
        ens = np.mean(probs_all, axis=0)
        row = {"fold": fold, "test_patients": [str(x) for x in test_ids],
               **aucs, "ensemble_auc": float(roc_auc_score(y, ens)),
               "single_mean": float(np.mean(list(aucs.values()))),
               "single_std": float(np.std(list(aucs.values())))}
        rows.append(row)
        json.dump(rows, open(OUT, "w"))
        print(f"[ens] fold{fold}: single {row['single_mean']:.3f}±{row['single_std']:.3f} "
              f"-> ensemble {row['ensemble_auc']:.3f}", flush=True)
    print("[ens] done", flush=True)


if __name__ == "__main__":
    main()
