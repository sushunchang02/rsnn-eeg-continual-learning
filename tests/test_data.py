"""Unit tests for the data pipeline (synthetic data, no real CHB-MIT needed)."""

import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.data import chbmit
from eeg_cl.data.encoding import encode_window, latency_encode, rate_encode, sigma_delta_encode
from eeg_cl.data.preprocess import (
    balance_index,
    build_window_index,
    label_window,
    normalize_seizure_intervals,
    split_patients,
    subset_index,
)
from eeg_cl.data.dataset import EEGWindowDataset

SFREQ = 256


def make_recording(path, n_channels=4, n_seconds=20, seizures=(), patient="chb01"):
    n_samples = n_seconds * SFREQ
    rng = np.random.default_rng(0)
    data = rng.normal(size=(n_channels, n_samples)).astype(np.float32)
    np.save(path + ".npy", data.astype(np.float16))
    np.savez_compressed(
        path + ".meta.npz",
        sfreq=SFREQ,
        sz_starts=np.array([s for s, _ in seizures], dtype=np.float64),
        sz_ends=np.array([e for _, e in seizures], dtype=np.float64),
        channel_names=np.array([f"FP{i}" for i in range(n_channels)], dtype="U16"),
        patient=patient,
    )
    return data


def test_parse_summary(tmp_path):
    summary = """
Patient 1
File Name: chb01_01.edf
File Start Time: 11:42:54
Number of Seizures in File: 0

File Name: chb01_02.edf
File Start Time: 12:42:54
Number of Seizures in File: 1
Seizure 1 Start Time: 2996 seconds
Seizure 1 End Time: 3036 seconds

Patient 17
File Name: chb17a_03.edf
File Start Time: 12:42:54
Number of Seizures in File: 2
Seizure 1 Start Time: 2282 seconds
Seizure 1 End Time: 2372 seconds
Seizure 2 Start Time: 2400 seconds
Seizure 2 End Time: 2450 seconds

Patient 2
File Name: chb02_01.edf
File Start Time: 09:00:00
Number of Seizures in File: 1
Seizure Start Time: 130 seconds
Seizure End Time: 200 seconds
"""
    path = os.path.join(tmp_path, "chb-mit-summary.txt")
    with open(path, "w", encoding="latin-1") as f:
        f.write(summary)
    recs = chbmit.parse_summary_file(path)
    assert set(recs) == {"chb01_01.edf", "chb01_02.edf", "chb17a_03.edf", "chb02_01.edf"}
    assert recs["chb01_01.edf"]["patient"] == 1
    assert recs["chb01_01.edf"]["seizures"] == []
    assert recs["chb01_02.edf"]["seizures"] == [(2996.0, 3036.0)]
    assert recs["chb17a_03.edf"]["patient"] == 17
    assert recs["chb17a_03.edf"]["seizures"] == [(2282.0, 2372.0), (2400.0, 2450.0)]
    assert recs["chb02_01.edf"]["patient"] == 2
    assert recs["chb02_01.edf"]["seizures"] == [(130.0, 200.0)]
    print("OK test_parse_summary")


def test_label_window():
    sz = ([10], [20])  # 10s..20s
    assert label_window(0, *sz, SFREQ, win_size=SFREQ, threshold=0.5) == 0       # 0..1s
    assert label_window(9 * SFREQ, *sz, SFREQ, win_size=SFREQ, threshold=0.5) == 0  # 9..10s touches boundary only
    assert label_window(10 * SFREQ, *sz, SFREQ, win_size=SFREQ, threshold=0.5) == 1  # fully inside
    assert label_window(19 * SFREQ, *sz, SFREQ, win_size=SFREQ, threshold=0.5) == 1  # 19..20s
    assert label_window(20 * SFREQ, *sz, SFREQ, win_size=SFREQ, threshold=0.5) == 0  # starts at end
    # 60% inside -> label 1 at threshold 0.5, label 0 at threshold 0.8
    assert label_window(9 * SFREQ + SFREQ // 2, *sz, SFREQ, win_size=SFREQ, threshold=0.5) == 1
    assert label_window(9 * SFREQ + SFREQ // 2, *sz, SFREQ, win_size=SFREQ, threshold=0.8) == 0
    assert label_window(0, [], [], SFREQ, win_size=SFREQ, threshold=0.5) == 0
    print("OK test_label_window")


def test_normalize_intervals():
    assert normalize_seizure_intervals([1, 5, 7, 9]) == [(1.0, 5.0), (7.0, 9.0)]
    assert normalize_seizure_intervals([[5, 1], [0, 0], [2, 8]]) == [(1.0, 5.0), (2.0, 8.0)]
    assert normalize_seizure_intervals(None) == []
    print("OK test_normalize_intervals")


def test_encoders():
    x = torch.randn(6, 128)
    for method in ("sigma_delta", "rate", "latency", "hybrid_sd_rate"):
        out = encode_window(x, method=method, n_bins=40)
        assert out.dim() == 2
        assert set(torch.unique(out).tolist()) <= {0.0, 1.0}
    assert encode_window(x, method="latency", n_bins=40).shape == (6, 40)
    assert encode_window(x, method="hybrid_sd_rate").shape == (12, 128)
    # latency: exactly one spike per channel
    lat = latency_encode(x, n_bins=40)
    assert int(lat.sum().item()) == 6
    # sigma_delta deterministic given delta
    sd1 = sigma_delta_encode(torch.tensor([[0.0, 1.0, 0.5, 2.0]]), delta=0.3)
    assert sd1.shape == (1, 4)
    # rate respects max_rate bound (seeded generator -> deterministic)
    big = torch.full((3, 50), 10.0)
    gen = torch.Generator().manual_seed(0)
    assert rate_encode(big, max_rate=0.1, generator=gen).float().mean().item() <= 0.15
    print("OK test_encoders")


def test_index_dataset_and_provenance(tmp_path):
    d = os.path.join(tmp_path, "npz")
    os.makedirs(d)
    make_recording(os.path.join(d, "chb01--rec1"), seizures=[(5, 8)], patient="chb01")
    make_recording(os.path.join(d, "chb02--rec1"), seizures=[], patient="chb02")

    win, step = SFREQ, SFREQ  # 1s windows, no overlap
    index = build_window_index(d, win, overlap=0, threshold=0.5)

    n_win_file1 = 20 - 1 + 1  # floor((20*256 - 256)/256) + 1 = 20
    assert len(index["labels"]) == 40
    # file1 windows covering 5s..8s: starts 5,6,7 -> label 1
    f1_labels = index["labels"][index["files"] == 0]
    assert f1_labels.sum() == 3, f1_labels
    f2_labels = index["labels"][index["files"] == 1]
    assert f2_labels.sum() == 0

    ds = EEGWindowDataset(index, d, window_size=win)
    s = ds[5]
    assert s["x"].shape == (4, SFREQ)
    assert s["y"] == 1 and s["patient"] == "chb01"
    s2 = ds[25]
    assert s2["patient"] == "chb02" and s2["y"] == 0
    # window content matches raw data slice
    raw = np.load(os.path.join(d, "chb01--rec1.npy"), mmap_mode="r")
    assert np.allclose(s["x"].numpy(), raw[:, 5 * SFREQ:6 * SFREQ], atol=1e-3)

    # encoded variant
    ds_enc = EEGWindowDataset(index, d, window_size=win, encode="latency", n_bins=16)
    se = ds_enc[0]
    assert se["x"].shape == (4, 16) and set(torch.unique(se["x"]).tolist()) <= {0.0, 1.0}
    print("OK test_index_dataset_and_provenance")


def test_split_and_balance():
    rng = np.random.default_rng(0)
    patients = np.array([f"chb{i:02d}" for i in range(20)])
    labels = rng.integers(0, 2, size=400)
    splits = split_patients(patients, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert len(splits["train"]) == 12 and len(splits["val"]) == 4 and len(splits["test"]) == 4
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["val"]).isdisjoint(splits["test"])

    # imbalance + balance
    labels = np.zeros(1000, dtype=int)
    labels[:40] = 1
    pids = np.array(["a"] * 500 + ["b"] * 500, dtype=object)
    index = {"file_names": np.array(["f"], dtype=object), "files": np.zeros(1000, int),
             "starts": np.zeros(1000, int), "labels": labels, "patients": pids,
             "recordings": np.array(["r"] * 1000, dtype=object)}
    sel = balance_index(index, target_pos_ratio=0.25, seed=1)
    bal = labels[sel]
    ratio = bal.mean()
    assert 0.20 <= ratio <= 0.30, ratio

    mask = np.isin(pids, splits["train"])
    sub = subset_index(index, mask)
    assert len(sub["labels"]) == mask.sum()

    # ordered split: sequential by sorted patient id — earliest -> train
    ids20 = np.array([f"p{i:02d}" for i in range(20)])
    sp = split_patients(ids20, val_ratio=0.15, test_ratio=0.15, ordered=True)
    assert len(sp["train"]) == 14 and sp["train"][0] == "p00" and sp["train"][-1] == "p13"
    assert list(sp["val"]) == ["p14", "p15", "p16"]
    assert list(sp["test"]) == ["p17", "p18", "p19"]
    print("OK test_split_and_balance")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_parse_summary(tmp)
        test_label_window()
        test_normalize_intervals()
        test_encoders()
        test_index_dataset_and_provenance(tmp)
        test_split_and_balance()
    print("\nALL DATA PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
