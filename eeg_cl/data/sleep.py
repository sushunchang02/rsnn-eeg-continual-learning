"""Sleep-EDF-Expanded integration: PSG + Hypnogram -> per-epoch cache.
5-class staging (W/N1/N2/N3/REM). EEG montage is 2 channels (Fpz-Cz, Pz-Oz)
-> rows 0-1 of a 22-row array (rest zero; encoder guards silence). 100 Hz
resampled to 256; each 30 s annotation epoch = one window (7680 samples).
"""

from __future__ import annotations

import glob
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.join(os.environ.get("EEG_CL_DATA_ROOT", "data/raw"), "sleep-edf")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed", "sleep")

STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage N1": 1,
          "Sleep stage 2": 2, "Sleep stage N2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage N3": 3,
          "Sleep stage R": 4, "Sleep stage REM": 4}
SKIP = ("Movement time", "Sleep stage ?")


def pair_hypno(psg):
    base = os.path.basename(psg).replace("-PSG.edf", "")
    subj = base[:6]
    cands = sorted(glob.glob(os.path.join(os.path.dirname(psg), subj + "*Hypnogram.edf")))
    return cands[0] if cands else None


def _one(task):
    from scipy.signal import welch
    psg, subject = task["psg"], task["subject"]
    hyp = pair_hypno(psg)
    if hyp is None:
        return (subject, "nohyp", 0)
    BANDS = [(0.5, 4), (4, 8), (8, 14), (14, 30), (30, 48)]
    try:
        import mne
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_edf(psg, preload=True, verbose=False)
            raw.resample(256, npad="auto")
        chans = {}
        for ch in raw.ch_names:
            c = re.sub(r"^EEG\s+", "", ch.strip().upper())
            c = re.sub(r"[-_](REF|LE)$", "", c).replace(" ", "-")
            chans[c] = ch
        data = raw.get_data()
        pick = []
        for want in ("FPZ-CZ", "PZ-OZ"):
            nm = chans.get(want)
            pick.append(raw.ch_names.index(nm) if nm else None)
        ann = mne.read_annotations(hyp)
        os.makedirs(OUT, exist_ok=True)
        stem0 = os.path.join(OUT, f"{subject}--{os.path.basename(psg)[:-4]}")
        saved = 0
        ei = 0
        for on, du, desc in zip(ann.onset, ann.duration, ann.description):
            desc = desc.strip()
            if desc in SKIP:
                continue
            lab = STAGES.get(desc)
            if lab is None:
                continue
            n_ep = int(round(du / 30.0))
            for k in range(n_ep):
                t0 = on + 30.0 * k
                s = int(round(t0 * 256))
                seg = data[:, s:s + 7680]
                if seg.shape[1] < 7680:
                    continue
                rows = []
                for ci in range(2):
                    if pick[ci] is not None:
                        x = seg[pick[ci]]
                        fr, P = welch(x, fs=256.0, nperseg=1024)
                        bp = [np.log(P[(fr >= lo) & (fr < hi)].mean() + 1e-8)
                              for lo, hi in BANDS]
                    else:
                        bp = [0.0] * 5
                    rows.extend(bp)
                f = np.array(rows, dtype=np.float32)      # (10,) per 30 s epoch
                f = (f - f.mean()) / (f.std() + 1e-6)
                np.save(f"{stem0}_e{ei:05d}_y{lab}.npy", f)
                ei += 1
                saved += 1
        return (subject, "ok", saved)
    except Exception as e:
        return (subject, f"err:{str(e)[:60]}", 0)


def scan(max_subjects=80):
    recs = []
    seen = set()
    for psg in sorted(glob.glob(os.path.join(ROOT, "*", "*-PSG.edf"))):
        subj = os.path.basename(psg)[:6]
        if subj in seen:
            continue
        seen.add(subj)
        recs.append({"psg": psg, "subject": subj})
        if len(recs) >= max_subjects:
            break
    return recs


def preprocess(max_subjects=80, workers=10):
    recs = scan(max_subjects)
    print(f"subjects: {len(recs)}")
    todo = [r for r in recs if not glob.glob(
        os.path.join(OUT, f"{r['subject']}--*_y*.npy"))]
    print(f"to preprocess: {len(todo)}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(_one, todo, chunksize=1)):
            if i % 10 == 0:
                print(f"  {i}/{len(todo)} {res[1]} {res[2]}", flush=True)
    print("done")


def epoch_index(subjects=None, seed=0):
    fs = sorted(glob.glob(os.path.join(OUT, "*.npy")))
    sel_f, sel_y, sel_s = [], [], []
    for f in fs:
        b = os.path.basename(f)
        sub = b.split("--")[0]
        if subjects and sub not in subjects:
            continue
        sel_f.append(f[:-4])
        sel_y.append(int(b[:-4].split("_y")[-1]))
        sel_s.append(sub)
    return {"files": np.array(sel_f, dtype=object), "labels": np.asarray(sel_y, dtype=np.int64),
            "patients": np.array(sel_s, dtype=object)}


if __name__ == "__main__":
    preprocess()
