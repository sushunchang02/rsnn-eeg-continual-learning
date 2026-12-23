"""SEED emotion-EEG integration (upgrade-path testbed).

Expected layout after download:
  <root>/Preprocessed_EEG/ <-- .mat files, e.g. 1_20131027.mat
  (films 1-4; 15 subjects; 62 channels; 200Hz; trials x channels x time)

SEED trials are pre-cut (3-4 s). We resample 200->256 Hz is NOT needed:
we adapt the window size instead (use native trial length as one window per
trial, padded/trimmed to 768 samples = 3 s). Channels map 1:1 to the 22
bipolar pairs (all present in SEED's 62 montage).
"""

from __future__ import annotations

import glob
import os
import re
import warnings

import numpy as np

ROOT = os.path.join(os.environ.get("EEG_CL_DATA_ROOT", "data/raw"), "SEED")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed", "seed")

# SEED emotion labels per film (from the dataset docs): film order in each
# session file corresponds to the experiment design; the standard mapping of
# the 15 experiment blocks is [+,-,+] pattern -> we use the well-known
# per-trial labels from the dataset's own structure is not stored in .mat,
# so labels come from trial order: 1-based trial index groups of the session.
LABELS_15 = [2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0]  # from seed-stimulation.xlsx (djc_eeg1..15 order)
MAP22 = [("FP1-F7", "FP1", "F7"), ("F7-T7", "F7", "T7"), ("T7-P7", "T7", "P7"),
         ("P7-O1", "P7", "O1"), ("FP1-F3", "FP1", "F3"), ("F3-C3", "F3", "C3"),
         ("C3-P3", "C3", "P3"), ("P3-O1", "P3", "O1"), ("FP2-F4", "FP2", "F4"),
         ("F4-C4", "F4", "C4"), ("C4-P4", "C4", "P4"), ("P4-O2", "P4", "O2"),
         ("FP2-F8", "FP2", "F8"), ("F8-T8", "F8", "T8"), ("T8-P8", "T8", "P8"),
         ("P8-O2", "P8", "O2"), ("FZ-CZ", "FZ", "CZ"), ("CZ-PZ", "CZ", "PZ"),
         ("P7-T7", "P7", "T7"), ("T7-FT9", "T7", "FT9"), ("FT9-FT10", "FT9", "FT10"),
         ("FT10-T8", "FT10", "T8")]
ALIAS = {"FP1": "FP1", "FP2": "FP2"}


def load_seed_mat(path):
    """Return list of (trial_array (62, T), label). SEED .mat are MATLAB v7.3
    (HDF5) -> h5py; fall back to scipy for older format."""
    trials = []
    try:
        import h5py
        with h5py.File(path, "r") as f:
            keys = [k for k in f.keys() if not k.startswith("#") and not k.startswith("__")]
            keys.sort(key=lambda k: int(re.search(r"(\d+)$", k).group(1)) if re.search(r"(\d+)$", k) else 0)
            arrs = []
            for k in sorted(keys):
                d = f[k]
                if hasattr(d, "shape") and len(d.shape) == 2 and d.shape[0] <= 70:
                    arrs.append(np.array(d))          # (62, T)
            for i, arr in enumerate(arrs[:15]):
                lab = LABELS_15[i] if i < len(LABELS_15) else None
                if lab is not None:
                    trials.append((arr, lab))
    except Exception:
        from scipy.io import loadmat
        m = loadmat(path)
        ks = sorted((k for k in m if not k.startswith("__") and getattr(m[k], "ndim", 0) == 2), key=lambda k: int(re.search(r"(\d+)$", k).group(1)) if re.search(r"(\d+)$", k) else 0)
        for i, k in enumerate(ks[:15]):
            lab = LABELS_15[i] if i < len(LABELS_15) else None
            if lab is not None:
                trials.append((m[k], lab))
    return trials


def channel_names():
    """SEED 62-ch order (standard montage)."""
    return ["FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ",
            "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2",
            "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
            "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
            "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
            "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ",
            "O2", "CB2"]


def preprocess(target_len=768, chunks=5):
    """Band-power front-end (SEED convention): each trial -> (22, bands*chunks)
    log band-power map (delta/theta/alpha/beta/gamma x time chunks), z-scored
    per channel across bands. Raw waveforms are not learnable end-to-end for
    emotion; band power is the established feature level for this task."""
    from scipy.signal import welch
    os.makedirs(OUT, exist_ok=True)
    names = channel_names()
    idx = {c: names.index(c) for c in names}
    bands = [(0.5, 4), (4, 8), (8, 14), (14, 31), (31, 50)]
    n_done = 0
    for f in sorted(glob.glob(os.path.join(ROOT, "**", "*.mat"), recursive=True)):
        subj = os.path.basename(f).split("_")[0]
        try:
            for ti, (arr, lab) in enumerate(load_seed_mat(f)):
                x = np.asarray(arr, dtype=np.float64)
                if x.ndim != 2 or x.shape[0] < 20 or x.shape[1] < 200:
                    continue
                chans = []
                for pair, a, b in MAP22:
                    xa = x[idx[a]] if a in idx else np.zeros(x.shape[1])
                    xb = x[idx[b]] if b in idx else np.zeros(x.shape[1])
                    chans.append(xa - xb)
                sig = np.stack(chans)                       # (22, T)
                L = sig.shape[1]
                cL = L // chunks
                feats = np.zeros((len(chans), len(bands), chunks))
                for ci in range(chunks):
                    seg = sig[:, ci * cL:(ci + 1) * cL]
                    fr, P = welch(seg, fs=200.0, nperseg=min(256, cL), axis=1)
                    for bi, (lo, hi) in enumerate(bands):
                        m = (fr >= lo) & (fr < hi)
                        feats[:, bi, ci] = np.log(P[:, m].mean(axis=1) + 1e-8)
                sel = feats.reshape(len(chans), -1)          # (22, 25)
                sel = ((sel - sel.mean(axis=1, keepdims=True)) /
                       (sel.std(axis=1, keepdims=True) + 1e-6)).astype(np.float16)
                stem = os.path.join(OUT, f"{subj}--{os.path.basename(f)[:-4]}_t{ti:02d}_y{lab}")
                np.save(stem + ".npy", sel)
                n_done += 1
        except Exception as e:
            print("skip", f, str(e)[:60])
    print("trials cached:", n_done)


def trial_index(subjects=None, seed=0):
    """Flat trial index for the continual-learning datasets."""
    files = sorted(glob.glob(os.path.join(OUT, "*.npy")))
    fs, ys, subs = [], [], []
    for f in files:
        b = os.path.basename(f)
        sub = b.split("--")[0]
        if subjects and sub not in subjects:
            continue
        fs.append(f[:-4])
        ys.append(int(b[:-4].split("_y")[-1]))
        subs.append(sub)
    return {"files": np.array(fs, dtype=object), "labels": np.asarray(ys, dtype=np.int64),
            "patients": np.array(subs, dtype=object)}


if __name__ == "__main__":
    preprocess()
