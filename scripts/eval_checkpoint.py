"""Evaluate a (possibly salvaged) run checkpoint on the test set.

Loads ``<run_dir>/args.json`` + ``model.pt``, rebuilds the same
subject-independent split, picks the decision threshold on the validation
patients, then evaluates on the test patients and writes ``test_argmax``,
``test_thresholded`` and ``per_patient`` into ``<run_dir>/metrics.json``.

    python -X utf8 scripts/eval_checkpoint.py --run-dir outputs/arch_p2_lif
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import train_baseline as tb  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import (  # noqa: E402
    build_window_index,
    split_patients,
    subset_index,
    take_indices,
)
from eeg_cl.models.rsnn import RSNN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default=tb.PROCESSED_DIR)
    ap.add_argument("--max-val", type=int, default=30_000)
    ap.add_argument("--max-test", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with open(os.path.join(args.run_dir, "args.json"), encoding="utf-8") as f:
        a = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    index = build_window_index(args.data_dir, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a.get("val_ratio", 0.2),
                            test_ratio=a.get("test_ratio", 0.2), seed=a["seed"],
                            ordered=(a.get("split", "shuffle") == "ordered"))
    masks = {k: np.isin(index["patients"], v) for k, v in splits.items()}
    val_index = tb.subsample(subset_index(index, masks["val"]), args.max_val, a["seed"])
    test_index = tb.subsample(subset_index(index, masks["test"]), args.max_test, a["seed"])

    collate = functools.partial(
        tb.collate_fn, encode=a["encode"], pool=a["pool"], delta=a["delta"], max_rate=a["max_rate"]
    )
    val_ds = EEGWindowDataset(val_index, args.data_dir, a["window"])
    test_ds = EEGWindowDataset(test_index, args.data_dir, a["window"])
    val_ld = DataLoader(val_ds, batch_size=a["batch_size"], shuffle=False,
                        num_workers=args.workers, pin_memory=True, collate_fn=collate)
    test_ld = DataLoader(test_ds, batch_size=a["batch_size"], shuffle=False,
                         num_workers=args.workers, pin_memory=True, collate_fn=collate)

    x0, _, _ = next(iter(val_ld))
    model = RSNN(
        n_in=x0.shape[-1], n_hidden=a["n_hidden"], n_out=2,
        tau_mem=a["tau_mem"], readout=a["readout"],
        use_layernorm=not a["no_layernorm"], learn_beta=a["learn_beta"], slope=a["slope"],
        bptt_chunk=None, rec_scale=a["rec_scale"],
        neuron=a["neuron"], tau_syn=a["tau_syn"] if a["synaptic"] else None,
        lateral_inhib=a["lateral_inhib"], inhib_density=a["inhib_density"],
        n_hidden2=a["n_hidden2"], tau_mem2=a["tau_mem2"], seed=a["seed"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "model.pt"), map_location=device))
    model.eval()

    ys, _, probs = tb.evaluate(model, val_ld, device, amp=device == "cuda")
    thr, vm_best = tb.best_f1_threshold(ys, probs)

    ys, preds, probs = tb.evaluate(model, test_ld, device, amp=device == "cuda")
    tm = tb.metrics(ys, preds, probs)
    tm_thr = tb.metrics(ys, (probs >= thr).astype(int), probs)

    per_patient = defaultdict(lambda: [[], []])
    for i in range(len(ys)):
        p = test_index["patients"][i]
        per_patient[p][0].append(ys[i])
        per_patient[p][1].append(int(probs[i] >= thr))
    pp = {p: tb.metrics(np.array(v[0]), np.array(v[1])) for p, v in sorted(per_patient.items())}

    mp = os.path.join(args.run_dir, "metrics.json")
    with open(mp, encoding="utf-8") as f:
        m = json.load(f)
    m.update({"complete": True, "val_threshold": thr,
              "test_argmax": tm, "test_thresholded": tm_thr, "per_patient": pp})
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)

    print(f"[eval {os.path.basename(args.run_dir)}] thr={thr:.2f} | "
          f"test argmax F1 {tm['f1']:.4f} AUC {tm.get('auc', float('nan')):.4f} | "
          f"thr F1 {tm_thr['f1']:.4f} (P {tm_thr['precision']:.4f} R {tm_thr['recall']:.4f})",
          flush=True)


if __name__ == "__main__":
    main()
