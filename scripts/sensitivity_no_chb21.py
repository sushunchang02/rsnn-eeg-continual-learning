"""Sensitivity re-evaluation: fold-4 (kfold) with chb21 excluded from test.

chb01 and chb21 are the same patient; the reviewer asked to re-score fold 4
(test = chb21-24) on chb22/23/24 only, using the already-trained models
(outputs/q1_f4_s{42,43,44}/model.pt). The data pipeline mirrors
experiments/train_baseline.py exactly: same window index, same kfold split,
same collate/encoding (hybrid_sd_rate, pool=4), same RSNN architecture, same
per-seed test subsample (max_test_windows=200000, np.random.default_rng(seed)).

Each model is run once over the FULL fold-4 test index (368525 windows); all
reported sets are then index slices of that single inference:
  - "subsample" = the exact 200k windows the training run tested on
    (seed-specific), used to reproduce metrics.json test_argmax.auc
    (0.9092 / 0.8929 / 0.9120, tolerance +-0.002; encoding is stochastic);
  - "restricted" = chb22/23/24 windows only, either within the seed's
    subsample (same-protocol variant) or over all windows (deterministic,
    seed-aligned variant used for the 3-seed ensemble).

Writes outputs/remediation_v2/sensitivity_no_chb21.json.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from eeg_cl.data.collate import PROCESSED_DIR, collate_fn
from eeg_cl.data.dataset import EEGWindowDataset
from eeg_cl.data.preprocess import build_window_index, subset_index
from eeg_cl.models.rsnn import RSNN

OUT_DIR = os.path.join(HERE, "..", "outputs")
MODEL_DIRS = {42: "q1_f4_s42", 43: "q1_f4_s43", 44: "q1_f4_s44"}
REFERENCE_FULL_AUC = {42: 0.9092028090464268, 43: 0.8928889871383061, 44: 0.9119862800489971}
MAX_TEST_WINDOWS = 200_000
EXCLUDE = "chb21"
OUT_JSON = os.path.join(OUT_DIR, "remediation_v2", "sensitivity_no_chb21.json")


def subsample_sel(n, cap, seed):
    """Replicates train_baseline.subsample: returns sorted selected indices."""
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=cap, replace=False))


@torch.no_grad()
def infer_probs(model, loader, device, amp):
    model.eval()
    probs = []
    for xb, yb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(xb)
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def auc(ys, probs):
    return float(roc_auc_score(ys, probs)) if len(np.unique(ys)) > 1 else None


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"

    # identical to train_baseline.py with the saved args (window 512, stride 256, thr 0.5)
    index = build_window_index(PROCESSED_DIR, 512, 256, 0.5)
    patients = np.array(sorted(set(index["patients"])))
    nfolds, fold = 5, 4
    chunk = int(np.ceil(len(patients) / nfolds))
    test_ids = patients[fold * chunk:(fold + 1) * chunk]
    print(f"[split] fold {fold} test ids: {[str(p) for p in test_ids]}", flush=True)

    mask = np.isin(index["patients"], test_ids)
    test_index = subset_index(index, mask)
    n_test = len(test_index["labels"])
    print(f"[data] full fold-4 test windows: {n_test} "
          f"(seizure {test_index['labels'].mean():.4f})", flush=True)

    collate = functools.partial(collate_fn, encode="hybrid_sd_rate", pool=4,
                                delta=0.3, max_rate=1.0)
    ds = EEGWindowDataset(test_index, PROCESSED_DIR, 512)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4,
                        pin_memory=True, persistent_workers=True, collate_fn=collate)

    x0, _, _ = next(iter(loader))
    n_in = x0.shape[-1]
    ys = test_index["labels"].astype(int)
    pats = test_index["patients"].astype(str)
    keep_full = pats != EXCLUDE            # all chb22-24 windows
    kept_cases = sorted(set(pats[keep_full]))

    per_model = {}
    ens_probs_restricted = []
    for seed, tag in MODEL_DIRS.items():
        mdir = os.path.join(OUT_DIR, tag)
        with open(os.path.join(mdir, "args.json"), encoding="utf-8") as f:
            margs = json.load(f)
        model = RSNN(
            n_in=n_in, n_hidden=margs["n_hidden"], n_out=2,
            tau_mem=margs["tau_mem"], readout=margs["readout"],
            use_layernorm=not margs["no_layernorm"], learn_beta=margs["learn_beta"],
            slope=margs["slope"],
            bptt_chunk=margs["bptt_chunk"] if margs["bptt_chunk"] > 0 else None,
            rec_scale=margs["rec_scale"],
        ).to(device)
        model.load_state_dict(torch.load(os.path.join(mdir, "model.pt"),
                                         map_location=device, weights_only=True))
        probs = infer_probs(model, loader, device, amp)

        sel = subsample_sel(n_test, MAX_TEST_WINDOWS, seed)     # exact training-time subset
        full_auc = auc(ys[sel], probs[sel])
        diff = full_auc - REFERENCE_FULL_AUC[seed]
        print(f"[{tag}] subsample(chb21-24) pooled AUC {full_auc:.4f} "
              f"(reference {REFERENCE_FULL_AUC[seed]:.4f}, diff {diff:+.4f})", flush=True)

        keep_sub = keep_full[sel]                                # chb22-24 within that subset
        per_case = {}
        for case in sorted(set(pats)):
            m_sub = (pats[sel] == case)
            m_all = (pats == case)
            per_case[case] = {
                "auc_subsample": auc(ys[sel][m_sub], probs[sel][m_sub]),
                "auc_all_windows": auc(ys[m_all], probs[m_all]),
                "n_subsample": int(m_sub.sum()),
                "n_all": int(m_all.sum()),
                "n_pos_all": int(ys[m_all].sum()),
            }
        per_model[f"seed{seed}"] = {
            "subsample_full_auc": full_auc,
            "reference_full_auc": REFERENCE_FULL_AUC[seed],
            "reproduction_abs_diff": abs(diff),
            "restricted_chb22_24_auc_within_subsample": auc(ys[sel][keep_sub], probs[sel][keep_sub]),
            "restricted_chb22_24_auc_all_windows": auc(ys[keep_full], probs[keep_full]),
            "per_case": per_case,
        }
        ens_probs_restricted.append(probs[keep_full])
        del model
        torch.cuda.empty_cache()

    ens = np.mean(np.stack(ens_probs_restricted), axis=0)
    ys_r, pats_r = ys[keep_full], pats[keep_full]
    ensemble = {
        "definition": "mean of the 3 seed probabilities over ALL chb22-24 windows "
                      "(no subsampling; identical window set across seeds)",
        "restricted_chb22_24_pooled_auc": auc(ys_r, ens),
        "per_case": {case: auc(ys_r[pats_r == case], ens[pats_r == case]) for case in kept_cases},
    }
    print(f"[ensemble] restricted chb22-24 pooled AUC "
          f"{ensemble['restricted_chb22_24_pooled_auc']:.4f}", flush=True)

    result = {
        "task1_fold4_no_chb21": {
            "rationale": "chb01 and chb21 are the same patient; fold-4 (kfold) test "
                         "set chb21-24 re-scored on chb22/23/24 only.",
            "models": {f"seed{s}": os.path.join("outputs", t, "model.pt")
                       for s, t in MODEL_DIRS.items()},
            "pipeline": "identical to experiments/train_baseline.py: window 512 (2 s), "
                        "stride 256, label threshold 0.5, hybrid_sd_rate encoding "
                        "(delta 0.3, max_rate 1.0) after 4x time max-pool, bf16 AMP, "
                        "test subsample max_test_windows=200000 via "
                        "np.random.default_rng(seed).choice (exactly reproduced).",
            "excluded_patient": EXCLUDE,
            "n_windows_full_index": int(len(ys)),
            "n_windows_restricted_all": int(keep_full.sum()),
            "per_model": per_model,
            "ensemble_3seed_mean_prob": ensemble,
        }
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            existing = json.load(f)
        existing.update(result)
        result = existing
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[done] wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
