"""Preprocess the full CHB-MIT database into z-scored NPZ caches.

Uses the fixed 22-channel canonical bipolar montage (see
``eeg_cl.data.preprocess.CANONICAL_CHANNELS``). Files missing any canonical
channel are skipped and reported.

Run from the ``code`` directory:

    python scripts/preprocess_chbmit.py [--workers 10]

Output: ``data/processed/chb-mit/*.npz`` (one per recording, float16) plus
``channels.json`` with the channel list and per-patient stats.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.data import chbmit
from eeg_cl.data.preprocess import CANONICAL_CHANNELS, preprocess_and_save

DATA_DIR = os.environ.get("EEG_CL_DATA_ROOT", os.path.join("data", "raw", "chb-mit"))
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "chb-mit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    print("Loading metadata from summary files ...")
    patients = chbmit.load_metadata(DATA_DIR)
    locator = chbmit.locate_edf_files(DATA_DIR)
    n_files = sum(len(p["edf"]) for p in patients.values())
    n_sz = sum(len(s) for p in patients.values() for s in p["seizures"])
    print(f"  {len(patients)} patients, {n_files} recordings, {n_sz} seizure events")
    print(f"  canonical montage: {len(CANONICAL_CHANNELS)} channels")

    print(f"Preprocessing and saving to {os.path.abspath(OUT_DIR)} ...")
    ok = preprocess_and_save(patients, locator, OUT_DIR, CANONICAL_CHANNELS,
                             max_workers=args.workers)

    per_patient = defaultdict(lambda: [0, 0])
    for fname in os.listdir(OUT_DIR):
        if fname.endswith(".npy"):
            per_patient[fname.split("--")[0]][0] += 1
    for pname, pdata in patients.items():
        per_patient[pname][1] = len(pdata["edf"])

    meta = {
        "data_dir": DATA_DIR,
        "out_dir": os.path.abspath(OUT_DIR),
        "n_patients": len(patients),
        "n_recordings": n_files,
        "n_seizures": n_sz,
        "n_saved": ok,
        "channels": list(CANONICAL_CHANNELS),
        "per_patient": {k: {"saved": v[0], "total": v[1]} for k, v in sorted(per_patient.items())},
    }
    with open(os.path.join(OUT_DIR, "channels.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\nPer-patient saved/total:")
    for k, v in sorted(per_patient.items()):
        flag = "" if v[0] == v[1] else f"  <- {v[1] - v[0]} skipped"
        print(f"  {k}: {v[0]}/{v[1]}{flag}")
    print("Done. Metadata written to channels.json")


if __name__ == "__main__":
    main()
