"""Unit tests for state geometry / drift / selective plasticity / collate."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.continual.diagnostics import _d_metrics, _stats, drift
from eeg_cl.continual.plasticity import apply_masked_step, plasticity_gain
from eeg_cl.data.collate import collate_fn
from eeg_cl.state.geometry import class_geometry


def blobs(n=200, h=20, seed=0):
    rng = np.random.default_rng(seed)
    z = np.vstack([rng.normal(0, 1, (n, h)), rng.normal(3, 1, (n, h))])
    y = np.array([0] * n + [1] * n)
    return z, y


def test_geometry():
    z, y = blobs()
    g = class_geometry(z, y)
    assert g["J_sep"] > 1.0, g["J_sep"]
    # subset with both classes preserved still separates
    idx = np.concatenate([np.arange(0, 150), np.arange(200, 350)])
    g_sub = class_geometry(z[idx], y[idx])
    assert g_sub["J_sep"] > 1.0
    # higher class separation -> higher J_sep
    z2, y2 = blobs()
    z2[200:] += 3
    assert class_geometry(z2, y2)["J_sep"] > g["J_sep"]
    print("OK test_geometry")


def test_drift_zero_and_shift():
    z, _ = blobs()
    a = _stats(z, np.ones(z.shape[1], bool))
    d0 = _d_metrics(a, a)
    assert d0["d_mu"] < 1e-9 and d0["d_sig"] < 1e-9 and abs(d0["d_sub"]) < 1e-9
    z_shift = z.copy(); z_shift[:, 0] += 2.0
    b = _stats(z_shift, np.ones(z.shape[1], bool))
    d1 = _d_metrics(a, b)
    assert d1["d_mu"] > 0.1
    assert drift({"r": a, "n": a}, {"r": b, "n": a})["r"]["d_mu"] == d1["d_mu"]
    print("OK test_drift_zero_and_shift")


def test_plasticity_monotonicity():
    fisher = {"w": torch.tensor([0.01, 0.5, 1.0])}
    P_low_c = plasticity_gain(fisher, 0.0, gamma=6.0)
    P_high_c = plasticity_gain(fisher, 0.8, gamma=6.0)
    assert torch.all(P_high_c["w"] <= P_low_c["w"] + 1e-9)      # dP/dc <= 0
    assert P_high_c["w"][2] < P_high_c["w"][0]                  # dP/dI_old < 0
    A = {"w": torch.tensor([0.0, 0.8, 0.0])}
    P_a = plasticity_gain(fisher, 0.8, gamma=6.0, A_new=A, beta=0.5)
    assert P_a["w"][1] > P_high_c["w"][1]                       # dP/dA_new > 0 (above floor)
    assert P_a["w"][0] == P_high_c["w"][0]
    assert P_a["w"][2] == P_high_c["w"][2]                      # floor clamps the boost
    print("OK test_plasticity_monotonicity")


def test_masked_step():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = torch.optim.SGD([p], lr=1.0)
    p.grad = torch.tensor([0.5, 0.5])
    P = {"weight": torch.tensor([0.0, 1.0])}
    # emulate apply_masked_step's parameter-name mapping via direct call on named params
    model = torch.nn.Module()
    model.weight = p
    apply_masked_step(model, opt, P)
    assert abs(p.data[0].item() - 1.0) < 1e-6       # P=0 -> no update
    assert abs(p.data[1].item() - 1.5) < 1e-6       # P=1 -> full update
    print("OK test_masked_step")


def test_collate_seed_reproducible():
    batch = [{"x": torch.randn(4, 64), "y": i % 2, "patient": f"p{i}"} for i in range(8)]
    s1, y1, _ = collate_fn(batch, encode="hybrid_sd_rate", pool=2, delta=0.3, max_rate=1.0, seed=7)
    s2, y2, _ = collate_fn(batch, encode="hybrid_sd_rate", pool=2, delta=0.3, max_rate=1.0, seed=7)
    assert torch.equal(s1, s2) and torch.equal(y1, y2)
    s3, _, _ = collate_fn(batch, encode="hybrid_sd_rate", pool=2, delta=0.3, max_rate=1.0, seed=8)
    assert not torch.equal(s1, s3)
    assert s1.shape == (8, 32, 8)  # (B, T/2, 2C)
    print("OK test_collate_seed_reproducible")


def main():
    test_geometry()
    test_drift_zero_and_shift()
    test_plasticity_monotonicity()
    test_masked_step()
    test_collate_seed_reproducible()
    print("\nALL STATE/CONTINUAL TESTS PASSED")


if __name__ == "__main__":
    main()
