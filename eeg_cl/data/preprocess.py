"""Preprocessing pipeline for CHB-MIT.

Reads EDF files with MNE, removes non-EEG / empty / duplicate channels,
z-scores each channel, saves per-recording NPZ caches (float16 to halve disk),
and builds a window-level index with per-window provenance (patient +
recording) so that subject-independent splits are leakage-free. Adapted in
part from the EEG_Seizure_detection repository (BSD-3-Clause, Copyright
(c) 2025, Ali Mehrabi); the in-memory window materialisation there is
replaced by an on-disk index + lazy loading so all subjects fit in memory.
"""

from __future__ import annotations

import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

EXCLUDE_KEYWORDS = ("ECG", "EMG", "PHOT", "VNS", "A1", "A2")
ZERO_TOL = 1e-8
VAR_TOL = 1e-12

# Standard CHB-MIT bipolar scalp montage (22 channels). Recording-specific
# extras (referential CP*/FC* in chb15, unlabeled ".-" in chb20, duplicated
# T8-P8-0/1) are ignored; T8-P8 is taken once. Files missing any of the 22
# canonical channels (e.g. the 18-channel recordings of chb18/chb19) are skipped.
CANONICAL_CHANNELS = (
    "C3-P3", "C4-P4", "CZ-PZ",
    "F3-C3", "F4-C4", "F7-T7", "F8-T8",
    "FP1-F3", "FP1-F7", "FP2-F4", "FP2-F8",
    "FT10-T8", "FT9-FT10",
    "FZ-CZ",
    "P3-O1", "P4-O2", "P7-O1", "P7-T7",
    "T7-FT9", "T7-P7",
    "T8-P8",
    "P8-O2",
)


def canonicalize_name(ch):
    ch = ch.strip().upper()
    # strip duplicate suffixes added by the dataset authors or rename_duplicates
    ch = re.sub(r"[-_](\d+)$", "", ch)
    return ch


def is_nonempty_channel(x, zero_tol=ZERO_TOL, var_tol=VAR_TOL):
    x = np.asarray(x)
    if x.ndim != 1:
        x = x.ravel()
    if not np.all(np.isfinite(x)):
        x = x[np.isfinite(x)]
        if x.size == 0:
            return False
    if np.all(np.isclose(x, 0.0, atol=zero_tol)):
        return False
    return float(np.var(x)) > var_tol


def drop_non_eeg_channels(raw):
    junk = [ch for ch in raw.ch_names if ch.strip() in ("-", "--0", "--1", "--2", "--3", "--4")]
    if junk:
        raw.drop_channels(junk)
    bad = [ch for ch in raw.ch_names if any(k in ch.upper() for k in EXCLUDE_KEYWORDS)]
    if bad:
        raw.drop_channels(bad)


def rename_duplicates(raw):
    seen = {}
    for ch in raw.ch_names:
        seen[ch] = seen.get(ch, 0) + 1
    if not any(v > 1 for v in seen.values()):
        return
    counts = {}
    for ch in raw.ch_names:
        counts[ch] = counts.get(ch, 0) + 1
        if seen[ch] > 1:
            raw.rename_channels({ch: f"{ch}_{counts[ch] - 1}"})


def normalize_seizure_intervals(sz_list):
    """Accept flat ``[s, e, s, e, ...]`` or ``[[s, e], ...]`` -> list of ``(s, e)``."""
    if not sz_list:
        return []
    if all(isinstance(x, (int, float)) for x in sz_list):
        pairs = [(sz_list[i], sz_list[i + 1]) for i in range(0, len(sz_list) - 1, 2)]
    else:
        pairs = [(p[0], p[1]) for p in sz_list if len(p) >= 2]
    out = []
    for s, e in pairs:
        s, e = float(s), float(e)
        if e < s:
            s, e = e, s
        if e > s >= 0:
            out.append((s, e))
    return out


def _recording_good_channels(edf_path):
    """Worker: non-empty canonical EEG channel names of one recording."""
    raw = _read_raw(edf_path)
    if raw is None:
        return None
    drop_non_eeg_channels(raw)
    rename_duplicates(raw)
    canon = {}
    for idx, ch in enumerate(raw.ch_names):
        canon.setdefault(canonicalize_name(ch), []).append(idx)
    data = raw.get_data()
    return {
        name for name, idxs in canon.items()
        if any(is_nonempty_channel(data[ii, :]) for ii in idxs)
    }


def discover_common_channels(patients, locator, max_workers=1, verbose=True):
    """Intersect non-empty EEG channel names across all recordings of all patients."""
    tasks = []
    for pname, pdata in patients.items():
        for edf_file in pdata["edf"]:
            edf_path = locator.get(edf_file)
            if edf_path and os.path.exists(edf_path):
                tasks.append((pname, edf_path))

    per_file = []
    if max_workers and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_recording_good_channels, [t[1] for t in tasks], chunksize=4))
        per_file = [(pname, good) for (pname, _), good in zip(tasks, results)]
    else:
        for pname, edf_path in tasks:
            per_file.append((pname, _recording_good_channels(edf_path)))

    per_patient = []
    for pname in patients:
        sets = [g for p, g in per_file if p == pname and g]
        if sets:
            acc = sets[0]
            for s in sets[1:]:
                acc = acc & s
            per_patient.append(acc)
    if not per_patient:
        raise RuntimeError("No non-empty EEG channels discovered; check data path.")
    common = sorted(set.intersection(*per_patient))
    if verbose:
        print(f"Common non-empty EEG channels ({len(common)}): {common}")
    return common


def _read_raw(edf_path):
    try:
        import mne

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    except Exception as e:
        print(f"  Error reading {os.path.basename(edf_path)}: {e}")
        return None


def _preprocess_one(task):
    """Worker: slice one recording to common channels, z-score, save NPZ (float16)."""
    pname, edf_file, edf_path, intervals, out_dir, common_channels = task
    raw = _read_raw(edf_path)
    if raw is None:
        return (pname, edf_file, "read_error")
    drop_non_eeg_channels(raw)
    rename_duplicates(raw)
    canon = {}
    for idx, ch in enumerate(raw.ch_names):
        canon.setdefault(canonicalize_name(ch), []).append(idx)
    data = raw.get_data()

    chosen, missing = [], []
    for name in common_channels:
        pick = next(
            (ii for ii in canon.get(name, []) if is_nonempty_channel(data[ii, :])),
            None,
        )
        if pick is None:
            missing.append(name)
        else:
            chosen.append(pick)
    if missing:
        return (pname, edf_file, f"missing:{missing}")

    sel = data[chosen, :]
    sel = (sel - sel.mean(axis=1, keepdims=True)) / (sel.std(axis=1, keepdims=True) + 1e-6)

    base = os.path.splitext(edf_file)[0]
    stem = os.path.join(out_dir, f"{pname}--{base}")
    # data as uncompressed .npy (memory-mappable for fast random window access);
    # small metadata alongside in a .meta.npz
    np.save(stem + ".npy", np.ascontiguousarray(sel.astype(np.float16)))
    np.savez_compressed(
        stem + ".meta.npz",
        sfreq=int(raw.info["sfreq"]),
        sz_starts=np.array([s for s, _ in intervals], dtype=np.float64),
        sz_ends=np.array([e for _, e in intervals], dtype=np.float64),
        channel_names=np.array(common_channels, dtype="U16"),
        patient=pname,
    )
    return (pname, edf_file, "ok")


def preprocess_and_save(patients, locator, out_dir, common_channels, max_workers=1):
    """Slice each recording to ``common_channels``, z-score, save NPZ.

    Each NPZ contains: ``data`` (C, T) float16 (z-scored), ``sfreq`` int,
    ``sz_starts`` / ``sz_ends`` (seconds), ``channel_names``, ``patient``.
    """
    os.makedirs(out_dir, exist_ok=True)
    tasks = []
    for pname, pdata in patients.items():
        for edf_file, sz_raw in zip(pdata["edf"], pdata["seizures"]):
            edf_path = locator.get(edf_file)
            if edf_path is None or not os.path.exists(edf_path):
                print(f"  Missing EDF, skipped: {edf_file}")
                continue
            intervals = normalize_seizure_intervals(sz_raw)
            tasks.append((pname, edf_file, edf_path, intervals, out_dir, tuple(common_channels)))

    if max_workers and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_preprocess_one, tasks, chunksize=2))
    else:
        results = [_preprocess_one(t) for t in tasks]

    ok = sum(1 for _, _, status in results if status == "ok")
    for pname, edf_file, status in results:
        if status != "ok":
            print(f"  {pname}/{edf_file}: {status}")
    print(f"Preprocessing done. Saved {ok}/{len(tasks)} recordings to {out_dir}")
    return ok


def label_window(start_sample, sz_starts, sz_ends, sfreq, win_size, threshold):
    """1 if the window overlaps annotated seizure time by >= ``threshold`` fraction."""
    win_start = start_sample / float(sfreq)
    win_end = (start_sample + win_size) / float(sfreq)
    total = 0.0
    for s, e in zip(sz_starts, sz_ends):
        total += max(0.0, min(win_end, float(e)) - max(win_start, float(s)))
    frac = total / (win_size / float(sfreq))
    return int(frac >= threshold)


def build_window_index(npz_dir, window_size, overlap, threshold):
    """Build a window-level index over all recordings (lazy, no copies).

    Expects ``<name>.npy`` arrays + ``<name>.meta.npz`` metadata produced by
    ``preprocess_and_save``. Returns a dict of numpy arrays with keys
    ``file_names`` (recording stems), ``files`` (recording index per window),
    ``starts`` (sample index), ``labels``, ``patients``, ``recordings``.
    """
    files, starts, labels, patients, recordings = [], [], [], [], []
    stems = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(npz_dir)
        if f.endswith(".npy")
    )
    step = max(1, int(window_size - overlap))

    for fidx, stem in enumerate(stems):
        data = np.load(os.path.join(npz_dir, stem + ".npy"), mmap_mode="r")
        obj = np.load(os.path.join(npz_dir, stem + ".meta.npz"), allow_pickle=False)
        n_samples = data.shape[1]
        sfreq = int(obj["sfreq"])
        sz_starts, sz_ends = obj["sz_starts"], obj["sz_ends"]
        patient = str(obj["patient"])
        del data, obj

        for start in range(0, n_samples - window_size + 1, step):
            files.append(fidx)
            starts.append(start)
            labels.append(label_window(start, sz_starts, sz_ends, sfreq, window_size, threshold))
            patients.append(patient)
            recordings.append(stem)

    return {
        "file_names": np.array(stems, dtype=object),
        "files": np.asarray(files, dtype=np.int64),
        "starts": np.asarray(starts, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int64),
        "patients": np.array(patients, dtype=object),
        "recordings": np.array(recordings, dtype=object),
    }


def split_patients(patients, val_ratio=0.2, test_ratio=0.2, seed=42, ordered=False):
    """Patient-disjoint train/val/test assignment.

    ``ordered=False``: patients are shuffled with ``seed`` (random split).
    ``ordered=True``: sorted patient ids are split sequentially —
    first ``1 - val - test`` fraction -> train, then val, then test.
    """
    ids = np.array(sorted(set(patients)))
    n = len(ids)
    n_val = int(round(n * val_ratio))
    n_test = int(round(n * test_ratio))
    if ordered:
        # sequential: earliest patients -> train, then val, then test
        n_train = n - n_val - n_test
        train_ids = ids[:n_train]
        val_ids = ids[n_train:n_train + n_val]
        test_ids = ids[n_train + n_val:]
    else:
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        val_ids = ids[:n_val]
        test_ids = ids[n_val:n_val + n_test]
        train_ids = ids[n_val + n_test:]
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def subset_index(index, mask):
    return {k: (v if k == "file_names" else v[mask]) for k, v in index.items()}


def take_indices(index, sel):
    """Select an arbitrary subset of window indices (e.g. after balancing)."""
    sel = np.asarray(sel)
    return {k: (v if k == "file_names" else v[sel]) for k, v in index.items()}


def balance_index(index, target_pos_ratio=0.25, seed=42):
    """Over/undersample window indices to reach a target positive ratio (train only)."""
    rng = np.random.default_rng(seed)
    labels = index["labels"]
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    if len(pos) == 0:
        raise ValueError("No positive windows in index; cannot balance.")
    n_pos, n_neg = len(pos), len(neg)
    t_max_by_neg = int(np.floor(n_neg / (1.0 - target_pos_ratio)))
    total = min(max(int(np.ceil(n_pos / target_pos_ratio)), 1), t_max_by_neg)
    n_pos_need = int(round(target_pos_ratio * total))
    n_neg_need = total - n_pos_need

    if n_pos_need <= n_pos:
        pos_sel = rng.choice(pos, size=n_pos_need, replace=False)
    else:
        extra = n_pos_need - n_pos
        pos_sel = np.concatenate([pos, rng.choice(pos, size=extra, replace=True)])
    neg_sel = rng.choice(neg, size=min(n_neg_need, n_neg), replace=False)

    sel = np.concatenate([pos_sel, neg_sel])
    rng.shuffle(sel)
    return sel
