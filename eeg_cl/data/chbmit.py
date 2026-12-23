"""CHB-MIT metadata loading.

Seizure annotations are parsed from the dataset's own summary files
(``chb*-summary*.txt``) so that all 23 subjects are covered instead of a
hand-maintained subset. Adapted in part from the EEG_Seizure_detection
repository (BSD-3-Clause, Copyright (c) 2025, Ali Mehrabi).
"""

from __future__ import annotations

import glob
import os
import re

_PATIENT_RE = re.compile(r"^Patient\s*:?\s*(\d+)", re.IGNORECASE)
_FILE_RE = re.compile(r"^File\s+Name\s*:\s*(\S+\.edf)\s*$", re.IGNORECASE)
# Real CHB-MIT summaries use "Seizure Start Time:" for single-seizure files and
# "Seizure N Start Time:" for multi-seizure files, so the index is optional.
_SZ_START_RE = re.compile(r"^Seizure\s*(?:\d+)?\s+Start\s+Time\s*:\s*(\d+)", re.IGNORECASE)
_SZ_END_RE = re.compile(r"^Seizure\s*(?:\d+)?\s+End\s+Time\s*:\s*(\d+)", re.IGNORECASE)


def parse_summary_file(path):
    """Parse one summary file.

    Returns
    -------
    dict
        ``{edf_name: {"patient": str, "seizures": [(start_sec, end_sec), ...]}}``
    """
    records = {}
    current_patient = None
    current_file = None

    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()

            m = _PATIENT_RE.match(line)
            if m:
                current_patient = int(m.group(1))
                continue

            m = _FILE_RE.match(line)
            if m:
                current_file = m.group(1)
                records[current_file] = {
                    "patient": current_patient,
                    "starts": [],
                    "ends": [],
                }
                continue

            # Seizure lines always appear in start/end order within a file,
            # so pairing by position is safe for both single and multi formats.
            m = _SZ_START_RE.match(line)
            if m and current_file is not None:
                records[current_file]["starts"].append(int(m.group(1)))
                continue

            m = _SZ_END_RE.match(line)
            if m and current_file is not None:
                records[current_file]["ends"].append(int(m.group(1)))
                continue

    out = {}
    for fname, rec in records.items():
        starts, ends = rec["starts"], rec["ends"]
        n = min(len(starts), len(ends))
        sz = [
            (float(starts[i]), float(ends[i]))
            for i in range(n)
            if ends[i] > starts[i] >= 0
        ]
        out[fname] = {"patient": rec["patient"], "seizures": sz}
    return out


def locate_edf_files(data_dir):
    """Map every ``*.edf`` file name in the dataset to its full path.

    CHB-MIT nests some subjects in sub-folders (e.g. ``chb17a/``), so a flat
    listing of ``data_dir`` is not enough.
    """
    locator = {}
    for root, _dirs, files in os.walk(data_dir):
        for fname in files:
            if fname.lower().endswith(".edf"):
                locator[fname] = os.path.join(root, fname)
    return locator


def load_metadata(data_dir):
    """Parse all summary files under ``data_dir``.

    Returns
    -------
    dict
        ``{"chbXX": {"edf": [file names...], "seizures": [[(s,e),...], ...]}}``
        where ``seizures[i]`` are the seizure intervals of ``edf[i]``.
    """
    summaries = sorted(glob.glob(os.path.join(data_dir, "**", "*summary*.txt"), recursive=True))
    if not summaries:
        raise FileNotFoundError(
            f"No CHB-MIT summary files (*summary*.txt) found under {data_dir}. "
            "Is the dataset downloaded and extracted there?"
        )

    records = {}
    for path in summaries:
        for fname, rec in parse_summary_file(path).items():
            if fname in records and records[fname]["seizures"] and not rec["seizures"]:
                continue
            records[fname] = rec

    locator = locate_edf_files(data_dir)

    patients = {}
    for fname in sorted(records):
        rec = records[fname]
        patient_no = rec["patient"]
        if patient_no is None:
            m = re.match(r"chb(\d+)", fname)
            patient_no = int(m.group(1)) if m else None
        if patient_no is None or fname not in locator:
            continue
        key = f"chb{patient_no:02d}"
        patients.setdefault(key, {"edf": [], "seizures": []})
        patients[key]["edf"].append(fname)
        patients[key]["seizures"].append(list(rec["seizures"]))

    for key in patients:
        order = sorted(range(len(patients[key]["edf"])), key=lambda i: patients[key]["edf"][i])
        patients[key]["edf"] = [patients[key]["edf"][i] for i in order]
        patients[key]["seizures"] = [patients[key]["seizures"][i] for i in order]

    return patients
