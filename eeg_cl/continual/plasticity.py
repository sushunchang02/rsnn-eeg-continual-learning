"""Synapse functional contribution and state-guided selective plasticity.

Implements proposal eq. 52-57:
  I_theta_old : per-synapse importance to OLD task function — diagonal
                empirical Fisher on the old-task diagnostic set (batched
                squared-gradient proxy, rank-preserving for the mask use)
  A_theta_new : new-task gradient magnitude (logged; v1 feedback uses I_old)
  P = exp(-gamma * c_scalar * I_hat), clipped to [p_min, 1]   (eq. 54-56)
  theta <- theta - eta * P (*) grad                              (eq. 57)

Monotonicity per the proposal: higher old-importance -> stronger constraint
when conflict is high; low-importance synapses stay plastic.
"""

from __future__ import annotations

import numpy as np
import torch


def compute_fisher(model, loader, device, max_batches=None, bptt_chunk=16):
    """Diagonal empirical Fisher of the old task on the diagnostic set."""
    was_training = model.training
    prev_chunk = model.bptt_chunk
    model.eval()
    model.bptt_chunk = bptt_chunk
    acc = {n: torch.zeros_like(p, dtype=torch.float64)
           for n, p in model.named_parameters() if p.requires_grad}
    n_batches = 0
    for xb, yb, _ in loader:
        xb, yb = xb.to(device), yb.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(xb)
        # empirical Fisher: log-prob of the model's own prediction (per-sample)
        loss = -torch.log_softmax(logits.float(), dim=1).max(dim=1).values.sum()
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                acc[n] += p.grad.detach().double() ** 2
        n_batches += 1
        if max_batches and n_batches >= max_batches:
            break
    model.zero_grad(set_to_none=True)
    model.bptt_chunk = prev_chunk
    if was_training:
        model.train()
    return {n: (v / max(1, n_batches)).float().cpu() for n, v in acc.items()}


def plasticity_gain(fisher, c_scalar, gamma=6.0, p_min=0.05, A_new=None, beta=0.5):
    """P tensors per parameter (eq. 54-56): P = exp(-gamma*c*I_hat + beta*A_hat).

    Monotonicity per the proposal: dP/dI_old < 0 (more old-important -> more
    constrained when conflict high) and dP/dA_new > 0 (synapses the new task
    needs stay plastic). ``A_new`` is a dict of |grad| tensors, optional.
    """
    f_max = max(v.max().item() for v in fisher.values())
    P = {}
    for n, f in fisher.items():
        f_hat = (f / (f_max + 1e-12)).to(torch.float32)
        logit = -float(gamma) * float(c_scalar) * f_hat
        if A_new is not None and n in A_new and A_new[n] is not None:
            a = A_new[n].float()
            a_hat = (a / (a.max() + 1e-12)).to(logit.device)
            logit = logit + float(beta) * a_hat
        P[n] = torch.exp(logit).clamp(float(p_min), 1.0)
    return P


def apply_masked_step(model, optimizer, P, clip_norm=None):
    """theta <- theta - eta * P (*) grad (eq. 57)."""
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        p.grad.mul_(P[n].to(p.grad.device))
    if clip_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
    optimizer.step()
