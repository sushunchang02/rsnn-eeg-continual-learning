"""Unit tests for the RSNN model (synthetic data)."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.models.rsnn import RSNN


def make_batch(b=5, t=50, f=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(b, t, f, generator=g) < 0.3).float()


def test_forward_shapes():
    for readout in ("mean", "last", "max"):
        m = RSNN(16, 32, 3, readout=readout)
        logits = m(make_batch())
        assert logits.shape == (5, 3), logits.shape
    print("OK test_forward_shapes")


def test_state_recording():
    m = RSNN(16, 32, 3)
    logits, states = m(make_batch(), return_states=True)
    for key in ("mem", "spk", "syn"):
        assert states[key].shape == (5, 32, 50), (key, states[key].shape)
        assert not states[key].requires_grad
    assert set(torch.unique(states["spk"]).tolist()) <= {0.0, 1.0}
    print("OK test_state_recording")


def test_gradient_flow():
    torch.manual_seed(0)
    m = RSNN(16, 32, 3)
    logits = m(make_batch())
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 1, 0]))
    loss.backward()
    for name, p in m.named_parameters():
        if name == "beta" and not p.requires_grad:
            continue
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    print("OK test_gradient_flow")


def test_spike_activity():
    """With layernorm + random inputs the hidden population should be neither silent nor saturated."""
    torch.manual_seed(1)
    m = RSNN(16, 64, 3)
    _, states = m(make_batch(b=4, t=100), return_states=True)
    rate = states["spk"].mean().item()
    assert 0.001 < rate < 0.9, f"spike rate {rate} out of plausible range"
    print(f"OK test_spike_activity (rate={rate:.3f})")


def test_reset_modes():
    for mode in ("subtract", "zero"):
        m = RSNN(16, 16, 2, reset=mode)
        logits, states = m(make_batch(), return_states=True)
        # after a spike, subtract-reset keeps residual below threshold mostly
        assert torch.isfinite(states["mem"]).all()
    print("OK test_reset_modes")


def test_eval_determinism():
    torch.manual_seed(2)
    m = RSNN(16, 32, 3).eval()
    x = make_batch()
    l1, s1 = m.record_states(x)
    l2, s2 = m.record_states(x)
    assert torch.equal(l1, l2)
    assert torch.equal(s1["mem"], s2["mem"])
    assert torch.equal(s1["spk"], s2["spk"])
    print("OK test_eval_determinism")


def test_learnable_beta():
    m = RSNN(16, 16, 2, learn_beta=True)
    logits = m(make_batch())
    loss = logits.sum()
    loss.backward()
    assert m.beta.grad is not None
    print("OK test_learnable_beta")


def main():
    test_forward_shapes()
    test_state_recording()
    test_gradient_flow()
    test_spike_activity()
    test_reset_modes()
    test_eval_determinism()
    test_learnable_beta()
    print("\nALL MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
