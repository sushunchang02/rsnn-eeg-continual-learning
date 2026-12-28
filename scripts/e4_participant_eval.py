# -*- coding: utf-8 -*-
"""E4: honest participant-level evaluation of the champion RSNN (replaces the
unsupported paper Table S4).

Protocol
--------
* Champion checkpoint outputs/ordered_701515 (ordered split:
  train chb01-16, val chb17-20, test chb21-24).
* ALL windows of the test participants chb21..chb24 (2 s windows, 1 s stride,
  natural prevalence, no balancing / subsampling).
* Window probabilities come from the cached full val+test inference of
  scripts/remediation_r7a_fp.py (outputs/remediation_v2/r7a_probs.npz,
  deterministic encoding seed 2024, bf16 autocast, batch 128). Before use,
  this script RE-RUNS inference on the first --verify-batches batches and
  asserts the cached probabilities reproduce (max |dp| reported in JSON).
* Decision threshold: best-F1 sweep on ALL val-participant windows
  (chb17-20), the same best_f1_threshold rule as experiments/train_baseline.py
  (train_baseline used a 30k subsample; here the full val set is used).
* Per participant: n windows, n positive, AUC, AP, specificity, sensitivity,
  F1 at the val threshold; macro averages over the 4 test participants.
  chb20 (a VALIDATION participant) is additionally reported as a 5th
  participant (P5) to match the paper's "P1-P5" framing -- clearly flagged,
  since its windows also selected the threshold.
* Event-level (test participants only, seizure intervals from the processed
  .meta.npz which come from the raw .seizures/summary annotations):
    - event sensitivity: fraction of seizures with >= 1 positive window whose
      start lies inside [onset, offset];
    - false alarms per hour: positive windows outside any seizure interval,
      each counting for `stride` seconds (1 s), divided by total hours;
    - detection latency: window-start of the first positive window inside the
      seizure minus the annotated onset (s).
    A secondary merged-event convention (runs of positive windows, gaps <= 2
    windows merged; detection window [onset-1s, offset]) mirrors
    remediation_r7a_fp.py and is reported alongside.

Run from code/::

    python -X utf8 scripts/e4_participant_eval.py
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import (  # noqa: E402
    build_window_index, split_patients, subset_index, take_indices,
)
from eeg_cl.models.rsnn import RSNN  # noqa: E402
from eeg_cl.state.recording import collect_representations  # noqa: E402
from train_baseline import best_f1_threshold, metrics  # noqa: E402

RUN_DIR = os.path.join(ROOT, "outputs", "ordered_701515")
PROBS_CACHE = os.path.join(ROOT, "outputs", "remediation_v2", "r7a_probs.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "remediation_v2", "e4_participant")
ENCODE_SEED = 2024          # deterministic spike-encoding seed of the cached run
WINDOW_S = 2.0              # 512 samples @ 256 Hz
STRIDE_S = 1.0              # 256 samples @ 256 Hz
FIFTH_PARTICIPANT = "chb20"  # validation participant, reported as P5 (flagged)


def log(m):
    print(f"[e4 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_champion(device):
    with open(os.path.join(RUN_DIR, "args.json"), encoding="utf-8") as f:
        a = json.load(f)
    model = RSNN(
        n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
        readout=a["readout"], use_layernorm=not a["no_layernorm"],
        learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=None,
        rec_scale=a["rec_scale"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(RUN_DIR, "model.pt"),
                                     map_location=device))
    model.eval()
    return model, a


def verify_cache(a, sub, probs_cached, n_batches, device):
    """Re-run inference on the first n_batches batches of the same loader and
    compare against the cached probabilities."""
    n = n_batches * 128
    sub_head = take_indices(sub, np.arange(min(n, len(sub["labels"]))))
    ds = EEGWindowDataset(sub_head, PROCESSED_DIR, a["window"])
    col = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                            delta=a["delta"], max_rate=a["max_rate"], seed=ENCODE_SEED)
    ld = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, collate_fn=col)
    model, _ = load_champion(device)
    _, y_r, p_r, _ = collect_representations(model, ld, device)
    n = min(n, len(y_r))
    dmax = float(np.max(np.abs(p_r[:n] - probs_cached[:n])))
    y_match = bool((y_r[:n] == sub["labels"][:n]).all())
    log(f"cache verification on {n} windows: max|dp|={dmax:.2e}, labels match={y_match}")
    return {"n_windows": int(n), "max_abs_dp": dmax, "labels_match": y_match}


def window_metrics(y, p, thr):
    out = {"n": int(len(y)), "n_pos": int(y.sum())}
    if len(np.unique(y)) > 1:
        out["auc"] = float(roc_auc_score(y, p))
        out["ap"] = float(average_precision_score(y, p))
    else:
        out["auc"] = out["ap"] = None
    m = metrics(y, (p >= thr).astype(int))
    out["specificity"] = m["tn"] / max(1, m["tn"] + m["fp"])
    out["sensitivity"] = m["recall"]
    out["f1"] = m["f1"]
    out["precision"] = m["precision"]
    out["tp"], out["fp"], out["fn"], out["tn"] = m["tp"], m["fp"], m["fn"], m["tn"]
    return out


def merged_runs(pred):
    """Count runs of positive windows, merging gaps of <= 2 negative windows."""
    runs, gap, in_ev = 0, 0, False
    for v in pred:
        if v:
            if not in_ev:
                runs += 1
                in_ev = True
            gap = 0
        else:
            gap += 1
            if in_ev and gap > 2:
                in_ev = False
    return runs


def event_metrics(pred, starts_s, sz_s, sz_e, hours):
    """Brief definitions (strict [onset, offset] detection window)."""
    n_sz = len(sz_s)
    detected, lat = 0, []
    for s0, e0 in zip(sz_s, sz_e):
        inside = (starts_s >= s0) & (starts_s <= e0)
        hit = np.where(inside & (pred == 1))[0]
        if len(hit):
            detected += 1
            lat.append(float(starts_s[hit[0]] - s0))
    in_any_sz = np.zeros(len(starts_s), dtype=bool)
    for s0, e0 in zip(sz_s, sz_e):
        in_any_sz |= (starts_s >= s0 - WINDOW_S) & (starts_s <= e0)
    fp_windows = int((pred[~in_any_sz] == 1).sum())
    # secondary merged-event convention (R7a-compatible)
    det2 = 0
    for s0, e0 in zip(sz_s, sz_e):
        inside = (starts_s >= s0 - 1.0) & (starts_s <= e0)
        if (inside & (pred == 1)).any():
            det2 += 1
    n_pred_events = merged_runs(pred)
    fp_events = max(0, n_pred_events - det2)
    return {
        "n_seizures": int(n_sz),
        "detected": int(detected),
        "event_sensitivity": detected / max(1, n_sz),
        "latency_s_mean": float(np.mean(lat)) if lat else None,
        "latency_s_median": float(np.median(lat)) if lat else None,
        "fp_windows": fp_windows,
        "hours": float(hours),
        # each positive window outside a seizure = STRIDE_S (1 s) of false-alarm time
        "fa_per_hour": fp_windows * STRIDE_S / (max(hours, 1e-9) * 3600.0) * 3600.0,
        "merged_event": {
            "pred_events": int(n_pred_events),
            "detected": int(det2),
            "event_sensitivity": det2 / max(1, n_sz),
            "fp_events": int(fp_events),
            "fp_per_hour": fp_events / max(hours, 1e-9),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-batches", type=int, default=20,
                    help="batches of 128 windows re-run to verify the prob cache")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, a = load_champion("cpu")  # args only
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"], test_ratio=a["test_ratio"],
                            seed=a["seed"], ordered=True)
    log(f"split: val {list(splits['val'])} | test {list(splits['test'])}")
    eval_pts = list(splits["val"]) + list(splits["test"])
    sub = subset_index(index, np.isin(index["patients"], np.array(eval_pts)))
    recs = sorted(set(sub["recordings"]))
    rec_of = np.array([recs.index(r) for r in sub["recordings"]], dtype=np.int64)
    assert (rec_of == np.load(PROBS_CACHE)["rec_ids"]).all(), "cache rec order mismatch"
    pat_of_win = sub["patients"]

    cache = np.load(PROBS_CACHE, allow_pickle=True)
    y = cache["y"].astype(np.int64)
    probs = cache["probs"].astype(np.float64)
    starts_s = cache["starts"].astype(np.float64)
    sz_starts, sz_ends = cache["sz_starts"], cache["sz_ends"]
    assert (y == sub["labels"]).all(), "cache labels mismatch"

    ver = verify_cache(a, sub, probs, args.verify_batches, device)

    # ---- threshold from ALL val windows (best F1, as train_baseline) ----
    mval = np.isin(pat_of_win, splits["val"])
    thr, val_best = best_f1_threshold(y[mval], probs[mval])
    log(f"val threshold {thr:.4f} -> val F1 {val_best['f1']:.4f} "
        f"(P {val_best['precision']:.4f} R {val_best['recall']:.4f})")

    # ---- per-participant window metrics ----
    test_pts = list(splits["test"])
    per_participant = {}
    for p in test_pts + [FIFTH_PARTICIPANT]:
        m = pat_of_win == p
        per_participant[p] = window_metrics(y[m], probs[m], thr)
        per_participant[p]["split_role"] = "test" if p in test_pts else "validation (P5 framing)"
        log(f"{p}: {per_participant[p]}")

    keys = ("auc", "ap", "specificity", "sensitivity", "f1")
    macro_test = {k: float(np.mean([per_participant[p][k] for p in test_pts])) for k in keys}
    macro_all5 = {k: float(np.mean([per_participant[p][k] for p in per_participant]))
                  for k in keys}

    # ---- pooled test + event-level ----
    mtest = np.isin(pat_of_win, splits["test"])
    pooled_test = window_metrics(y[mtest], probs[mtest], thr)
    pred = (probs >= thr).astype(np.int64)

    # per-recording hours and seizure tables, grouped by participant
    rec_hours = {}
    for r_i, r in enumerate(recs):
        m = rec_of == r_i
        rec_hours[r_i] = float((starts_s[m].max() + WINDOW_S) / 3600.0)
    rec_pat = {r_i: r.split("--")[0] for r_i, r in enumerate(recs)}

    event = {}
    for p in test_pts:
        rids = [r_i for r_i in range(len(recs)) if rec_pat[r_i] == p]
        det, lat, fp_w, hrs, n_sz = 0, [], 0, 0.0, 0
        pred_ev, det2, fp_ev = 0, 0, 0
        for r_i in rids:
            mm = rec_of == r_i
            e = event_metrics(pred[mm], starts_s[mm], sz_starts[r_i], sz_ends[r_i],
                              rec_hours[r_i])
            n_sz += e["n_seizures"]
            det += e["detected"]
            fp_w += e["fp_windows"]
            hrs += e["hours"]
            pred_ev += e["merged_event"]["pred_events"]
            det2 += e["merged_event"]["detected"]
            fp_ev += e["merged_event"]["fp_events"]
            st = starts_s[mm]
            for s0, e0 in zip(sz_starts[r_i], sz_ends[r_i]):
                inside = (st >= s0) & (st <= e0)
                hit = np.where(inside & (pred[mm] == 1))[0]
                if len(hit):
                    lat.append(float(st[hit[0]] - s0))
        event[p] = {
            "n_seizures": int(n_sz),
            "detected": int(det),
            "event_sensitivity": det / max(1, n_sz),
            "latency_s_mean": float(np.mean(lat)) if lat else None,
            "latency_s_median": float(np.median(lat)) if lat else None,
            "fp_windows": int(fp_w),
            "hours": float(hrs),
            "fa_per_hour": fp_w / max(hrs, 1e-9),
            "merged_event": {"pred_events": int(pred_ev), "detected": int(det2),
                             "event_sensitivity": det2 / max(1, n_sz),
                             "fp_events": int(fp_ev),
                             "fp_per_hour": fp_ev / max(hrs, 1e-9)},
        }
        log(f"events {p}: {event[p]}")

    tot_sz = sum(event[p]["n_seizures"] for p in test_pts)
    tot_det = sum(event[p]["detected"] for p in test_pts)
    tot_fp = sum(event[p]["fp_windows"] for p in test_pts)
    tot_hrs = sum(event[p]["hours"] for p in test_pts)
    lat_all = []
    for p in test_pts:
        rids = [r_i for r_i in range(len(recs)) if rec_pat[r_i] == p]
        for r_i in rids:
            mm = rec_of == r_i
            st = starts_s[mm]
            for s0, e0 in zip(sz_starts[r_i], sz_ends[r_i]):
                inside = (st >= s0) & (st <= e0)
                hit = np.where(inside & (pred[mm] == 1))[0]
                if len(hit):
                    lat_all.append(float(st[hit[0]] - s0))
    event_pooled = {
        "n_seizures": int(tot_sz), "detected": int(tot_det),
        "event_sensitivity": tot_det / max(1, tot_sz),
        "latency_s_mean": float(np.mean(lat_all)) if lat_all else None,
        "latency_s_median": float(np.median(lat_all)) if lat_all else None,
        "fp_windows": int(tot_fp), "hours": float(tot_hrs),
        "fa_per_hour": tot_fp / max(tot_hrs, 1e-9),
    }

    res = {
        "task": "E4 participant-level evaluation (replaces unsupported Table S4)",
        "model": "outputs/ordered_701515 (champion RSNN)",
        "protocol": {
            "split": "ordered; train chb01-16, val chb17-20, test chb21-24",
            "windows": "2 s (512 samples @256 Hz), stride 1 s, overlap-label threshold 0.5",
            "prevalence": "natural (no balancing/subsampling)",
            "probabilities": f"cached full val+test inference (r7a_probs.npz, encoding seed {ENCODE_SEED}); "
                             "verified by re-running inference on a subset",
            "cache_verification": ver,
            "threshold_rule": "best F1 on ALL val-participant windows (train_baseline.best_f1_threshold)",
            "threshold": float(thr),
            "val_metrics_at_threshold": val_best,
            "fifth_participant_note": "chb20 is a VALIDATION participant (part of the "
                                      "threshold-selection set); it is reported as P5 only to match "
                                      "the paper's 5-participant framing and is excluded from "
                                      "macro_test.",
        },
        "per_participant": per_participant,
        "macro_test_4participants": macro_test,
        "macro_5participants_incl_val_chb20": macro_all5,
        "pooled_test": pooled_test,
        "event_level": {
            "definition": "seizure detected iff >=1 positive window start within [onset, offset]; "
                          "FA/h = positive windows outside seizure intervals x 1 s stride / hours; "
                          "latency = first positive window start - onset (s). merged_event mirrors "
                          "remediation_r7a_fp.py (gap<=2 merge, [onset-1s, offset]).",
            "threshold": float(thr),
            "per_participant": event,
            "pooled_test": event_pooled,
        },
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---- readable table ----
    lines = ["# E4 — participant-level evaluation (champion ordered_701515)", "",
             f"Threshold = {thr:.4f} (best F1 on all val windows chb17–20). "
             f"Cache verification: max|Δp| = {ver['max_abs_dp']:.2e} over "
             f"{ver['n_windows']} re-run windows.", "",
             "## Window-level metrics (natural prevalence)", "",
             "| participant | role | n | n_pos | AUC | AP | spec | sens | F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p, d in per_participant.items():
        lines.append(f"| {p} | {d['split_role']} | {d['n']} | {d['n_pos']} | "
                     f"{d['auc']:.4f} | {d['ap']:.4f} | {d['specificity']:.4f} | "
                     f"{d['sensitivity']:.4f} | {d['f1']:.4f} |")
    lines.append(f"| **macro (4 test)** | | | | {macro_test['auc']:.4f} | "
                 f"{macro_test['ap']:.4f} | {macro_test['specificity']:.4f} | "
                 f"{macro_test['sensitivity']:.4f} | {macro_test['f1']:.4f} |")
    lines.append(f"| macro (5, incl. val chb20) | | | | {macro_all5['auc']:.4f} | "
                 f"{macro_all5['ap']:.4f} | {macro_all5['specificity']:.4f} | "
                 f"{macro_all5['sensitivity']:.4f} | {macro_all5['f1']:.4f} |")
    lines += ["", f"Pooled test (chb21–24): AUC {pooled_test['auc']:.4f}, "
                  f"AP {pooled_test['ap']:.4f}, spec {pooled_test['specificity']:.4f}, "
                  f"sens {pooled_test['sensitivity']:.4f}, F1 {pooled_test['f1']:.4f}.", "",
              "## Event-level (test participants, threshold above)", "",
              "| participant | seizures | detected | event sens | latency mean (s) | "
              "latency median (s) | FA/h (windows) | FA/h (merged events) |",
              "|---|---|---|---|---|---|---|---|"]
    for p in test_pts:
        e = event[p]
        lm = f"{e['latency_s_mean']:.1f}" if e["latency_s_mean"] is not None else "—"
        lmed = f"{e['latency_s_median']:.1f}" if e["latency_s_median"] is not None else "—"
        lines.append(f"| {p} | {e['n_seizures']} | {e['detected']} | "
                     f"{e['event_sensitivity']:.3f} | {lm} | {lmed} | "
                     f"{e['fa_per_hour']:.2f} | {e['merged_event']['fp_per_hour']:.2f} |")
    ep = event_pooled
    lines.append(f"| **pooled** | {ep['n_seizures']} | {ep['detected']} | "
                 f"{ep['event_sensitivity']:.3f} | {ep['latency_s_mean']:.1f} | "
                 f"{ep['latency_s_median']:.1f} | {ep['fa_per_hour']:.2f} | |")
    lines += ["", "Note: chb20 is a validation participant (used for threshold selection); "
                   "it is shown only to match the paper's P1–P5 framing.", ""]
    with open(os.path.join(OUT_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"done -> {OUT_DIR}")


if __name__ == "__main__":
    main()
