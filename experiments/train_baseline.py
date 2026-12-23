"""Train the RSNN baseline on CHB-MIT with a subject-independent split.

Pipeline: window index -> patient-wise train/val/test -> balance train ->
collate encodes windows to spike trains (optionally time-pooled) -> RSNN
(surrogate-gradient BPTT) -> per-epoch validation, early stopping, final
patient-stratified test evaluation.

Example (from ``code/``)::

    python -X utf8 experiments/train_baseline.py --tag baseline_v1
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.data.dataset import EEGWindowDataset
from eeg_cl.data.encoding import encode_batch
from eeg_cl.data.preprocess import (
    balance_index,
    build_window_index,
    split_patients,
    subset_index,
    take_indices,
)
from eeg_cl.models.rsnn import RSNN

from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # canonical (package-level)
OUT_ROOT = os.path.join(os.path.dirname(__file__), "..", "outputs")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, default="baseline")
    p.add_argument("--data-dir", type=str, default=PROCESSED_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", type=str, default="shuffle", choices=["shuffle", "ordered", "kfold"],
                   help="shuffle: seed-randomised patient split; ordered: sequential by patient id;"
                        " kfold: rotate test/val chunks across folds")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--nfolds", type=int, default=5)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--test-ratio", type=float, default=0.2)
    # windows
    p.add_argument("--window", type=int, default=512, help="window length in samples (2 s @256 Hz)")
    p.add_argument("--stride", type=int, default=256, help="window stride in samples")
    p.add_argument("--threshold", type=float, default=0.5, help="seizure overlap fraction for label=1")
    p.add_argument("--pos-ratio", type=float, default=0.25, help="target seizure ratio in balanced train")
    p.add_argument("--max-train-windows", type=int, default=300_000)
    p.add_argument("--max-val-windows", type=int, default=30_000)
    p.add_argument("--max-test-windows", type=int, default=200_000)
    # encoding
    p.add_argument("--encode", type=str, default="hybrid_sd_rate")
    p.add_argument("--pool", type=int, default=4, help="time max-pool before encoding (512 -> 128 steps)")
    p.add_argument("--delta", type=float, default=0.3)
    p.add_argument("--max-rate", type=float, default=1.0)
    # model
    p.add_argument("--n-hidden", type=int, default=256)
    p.add_argument("--tau-mem", type=float, default=20.0)
    p.add_argument("--readout", type=str, default="mean")
    p.add_argument("--no-layernorm", action="store_true")
    p.add_argument("--learn-beta", action="store_true")
    p.add_argument("--slope", type=float, default=10.0)
    p.add_argument("--bptt-chunk", type=int, default=16, help="TBPTT truncation length (0 = full BPTT)")
    p.add_argument("--rec-scale", type=float, default=1.0)
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--no-label-smoothing", action="store_true")
    # optimisation
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=2e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)




@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    ys, preds, probs = [], [], []
    for xb, yb, _ in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(xb)
        p = torch.softmax(logits.float(), dim=1)[:, 1]
        probs.extend(p.cpu().numpy().tolist())
        preds.extend(logits.argmax(1).cpu().numpy().tolist())
        ys.extend(yb.cpu().numpy().tolist())
    return np.array(ys), np.array(preds), np.array(probs)


def metrics(ys, preds, probs=None):
    tp = int(((preds == 1) & (ys == 1)).sum())
    fp = int(((preds == 1) & (ys == 0)).sum())
    fn = int(((preds == 0) & (ys == 1)).sum())
    tn = int(((preds == 0) & (ys == 0)).sum())
    acc = (tp + tn) / max(1, len(ys))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    out = {"n": len(ys), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "acc": acc, "precision": prec, "recall": rec, "f1": f1}
    if probs is not None and len(np.unique(ys)) > 1:
        out["auc"] = float(roc_auc_score(ys, probs))
    return out


def best_f1_threshold(ys, probs):
    """Sweep thresholds on (ys, probs); return (threshold, metrics)."""
    best_t, best = 0.5, None
    for t in np.linspace(0.02, 0.98, 97):
        m = metrics(ys, (probs >= t).astype(int))
        if best is None or m["f1"] > best["f1"]:
            best_t, best = float(t), m
    return best_t, best


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, amp, clip_norm):
    model.train()
    total_loss, n_seen = 0.0, 0
    t0 = time.time()
    for step, (xb, yb, _) in enumerate(loader):
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(xb)
            loss = criterion(logits, yb)
        loss.backward()
        if clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * yb.size(0)
        n_seen += yb.size(0)
        if step % 200 == 0:
            print(f"    step {step}/{len(loader)} loss {loss.item():.4f} "
                  f"({(time.time() - t0):.0f}s)", flush=True)
    return total_loss / max(1, n_seen)


def subsample(index, cap, seed):
    n = len(index["labels"])
    if n <= cap:
        return index
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(n, size=cap, replace=False))
    return take_indices(index, sel)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (device == "cuda") and (not args.no_amp)

    out_dir = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[data] building window index (window={args.window}, stride={args.stride}) ...", flush=True)
    index = build_window_index(args.data_dir, args.window, args.stride, args.threshold)
    patients = np.array(sorted(set(index["patients"])))
    if args.split == "kfold":
        ids = patients
        n = len(ids)
        chunk = int(np.ceil(n / args.nfolds))
        test_ids = ids[args.fold * chunk:(args.fold + 1) * chunk]
        val_fold = (args.fold + 1) % args.nfolds
        val_ids = ids[val_fold * chunk:(val_fold + 1) * chunk]
        train_ids = np.array([i for i in ids if i not in set(test_ids) | set(val_ids)])
        splits = {"train": train_ids, "val": val_ids, "test": test_ids}
    else:
        splits = split_patients(patients, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
                                seed=args.seed, ordered=(args.split == "ordered"))
    print(f"[data] {len(index['labels'])} windows | train {splits['train']} | "
          f"val {splits['val']} | test {splits['test']}", flush=True)

    masks = {k: np.isin(index["patients"], v) for k, v in splits.items()}
    train_full = subset_index(index, masks["train"])
    sel = balance_index(train_full, target_pos_ratio=args.pos_ratio, seed=args.seed)
    train_index = take_indices(train_full, sel)
    train_index = subsample(train_index, args.max_train_windows, args.seed)
    val_index = subsample(subset_index(index, masks["val"]), args.max_val_windows, args.seed)
    test_index = subsample(subset_index(index, masks["test"]), args.max_test_windows, args.seed)
    print(f"[data] train {len(train_index['labels'])} (seizure {train_index['labels'].mean():.3f}) | "
          f"val {len(val_index['labels'])} | test {len(test_index['labels'])}", flush=True)

    collate = functools.partial(
        collate_fn, encode=args.encode, pool=args.pool, delta=args.delta, max_rate=args.max_rate
    )
    train_ds = EEGWindowDataset(train_index, args.data_dir, args.window)
    val_ds = EEGWindowDataset(val_index, args.data_dir, args.window)
    test_ds = EEGWindowDataset(test_index, args.data_dir, args.window)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          pin_memory=True, persistent_workers=args.workers > 0, collate_fn=collate)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0, collate_fn=collate)
    test_ld = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                         pin_memory=True, persistent_workers=args.workers > 0, collate_fn=collate)

    x0, _, _ = next(iter(val_ld))
    n_in = x0.shape[-1]
    print(f"[model] RSNN n_in={n_in} n_hidden={args.n_hidden} steps={x0.shape[1]} "
          f"device={device} amp={amp}", flush=True)

    model = RSNN(
        n_in=n_in, n_hidden=args.n_hidden, n_out=2,
        tau_mem=args.tau_mem, readout=args.readout,
        use_layernorm=not args.no_layernorm, learn_beta=args.learn_beta, slope=args.slope,
        bptt_chunk=args.bptt_chunk if args.bptt_chunk > 0 else None,
        rec_scale=args.rec_scale,
    ).to(device)

    counts = np.bincount(train_index["labels"], minlength=2)
    if args.no_class_weights:
        class_weights = None
        print(f"[model] no class weights (counts {counts.tolist()})", flush=True)
    else:
        weights = counts.max() / np.maximum(counts, 1)
        weights = weights * np.array([1.0, 1.2])
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"[model] class weights {weights.tolist()} (counts {counts.tolist()})", flush=True)

    ls = 0.0 if args.no_label_smoothing else args.label_smoothing
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=ls)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_ld), pct_start=0.3
    )

    best_f1, best_state, no_improve = -1.0, None, 0
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_ld, criterion, optimizer, scheduler,
                                  device, amp, args.clip_norm)
        ys, preds, probs = evaluate(model, val_ld, device, amp)
        vm = metrics(ys, preds, probs)
        thr_ep, vm_thr = best_f1_threshold(ys, probs)
        history.append({"epoch": ep, "train_loss": tr_loss,
                        **{f"val_{k}": v for k, v in vm.items()},
                        "val_thr": thr_ep, "val_thr_f1": vm_thr["f1"]})
        print(f"[epoch {ep:02d}] loss {tr_loss:.4f} | val acc {vm['acc']:.4f} "
              f"P {vm['precision']:.4f} R {vm['recall']:.4f} F1 {vm['f1']:.4f} "
              f"AUC {vm.get('auc', float('nan')):.4f} | thrF1 {vm_thr['f1']:.4f}@{thr_ep:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        score = vm_thr["f1"]
        if score > best_f1:
            best_f1, no_improve = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # save best checkpoint immediately so an external watchdog can
            # salvage it even if this run is killed mid-schedule
            torch.save(best_state, os.path.join(out_dir, "model.pt"))
            with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump({"args": vars(args), "complete": False,
                           "val_threshold": thr_ep, "best_val_thr_f1": best_f1,
                           "val_latest": vm, "history": history}, f,
                          ensure_ascii=False, indent=2)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[early stop] epoch {ep}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))

    # decision threshold selected on validation, then applied to test
    ys, preds, probs = evaluate(model, val_ld, device, amp)
    thr, vm_best = best_f1_threshold(ys, probs)
    print(f"[val] best threshold {thr:.2f} -> F1 {vm_best['f1']:.4f} "
          f"(P {vm_best['precision']:.4f} R {vm_best['recall']:.4f})", flush=True)

    ys, preds, probs = evaluate(model, test_ld, device, amp)
    tm = metrics(ys, preds, probs)
    tm_thresh = metrics(ys, (probs >= thr).astype(int), probs)
    print(f"[test] argmax {json.dumps(tm)}", flush=True)
    print(f"[test] thr={thr:.2f} {json.dumps(tm_thresh)}", flush=True)

    # per-patient test breakdown (thresholded)
    per_patient = defaultdict(lambda: [[], []])
    for i in range(len(ys)):
        p = test_index["patients"][i]
        per_patient[p][0].append(ys[i])
        per_patient[p][1].append((probs[i] >= thr).astype(int))
    pp = {p: metrics(np.array(v[0]), np.array(v[1])) for p, v in sorted(per_patient.items())}

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "val_threshold": thr,
                   "test_argmax": tm, "test_thresholded": tm_thresh,
                   "per_patient": pp, "history": history}, f, ensure_ascii=False, indent=2)
    print(f"[done] outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
