"""Spike encoders (torch).

All encoders take a continuous tensor ``x`` of shape ``(C, T)`` (one window)
and return binary spikes of the same shape, except ``latency_encode`` which
returns ``(C, n_bins)``.
"""

from __future__ import annotations

import torch


def sigma_delta_encode(x, delta=0.3):
    """Change-based encoding: spike when the signal exceeds a running reference."""
    C, T = x.shape
    s = torch.zeros(C, device=x.device, dtype=x.dtype)
    out = torch.zeros(C, T, device=x.device, dtype=torch.float32)
    for t in range(T):
        spk = (x[:, t] > s).to(x.dtype)
        out[:, t] = spk
        s = s + spk - float(delta)
    return out


def rate_encode(x, max_rate=1.0, generator=None):
    """Stochastic rate coding: firing probability follows a sigmoid of the signal."""
    p = torch.sigmoid(x) * float(max_rate)
    p = p.clamp(0.0, 1.0)
    u = torch.rand(p.shape, device=x.device, generator=generator)
    return (u < p).to(torch.float32)


def latency_encode(x, n_bins):
    """Time-to-first-spike encoding.

    Larger values spike earlier. Returns ``(C, n_bins)`` with at most one
    spike per channel.
    """
    C, T = x.shape
    xmax = x.max(dim=1, keepdim=True).values
    xmin = x.min(dim=1, keepdim=True).values
    rng = (xmax - xmin).clamp_min(1e-6)
    norm = (x - xmin) / rng  # in [0, 1], high = early spike
    spike_time = ((1.0 - norm) * (n_bins - 1)).round().long()  # (C, T) per-sample bin
    out = torch.zeros(C, n_bins, device=x.device, dtype=torch.float32)

    # earliest spike wins per channel: for each channel take argmax value position
    best_t = x.argmax(dim=1)  # (C,)
    bins = spike_time.gather(1, best_t.unsqueeze(1)).squeeze(1)  # (C,)
    out[torch.arange(C, device=x.device), bins] = 1.0
    return out


def encode_window(x, method="latency", n_bins=40, delta=0.3, max_rate=1.0, generator=None):
    """Encode one window ``(C, T)`` -> ``(C, T_enc)`` binary spikes."""
    if method == "latency":
        return latency_encode(x, n_bins=n_bins)
    if method == "sigma_delta":
        return sigma_delta_encode(x, delta=delta)
    if method == "rate":
        return rate_encode(x, max_rate=max_rate, generator=generator)
    if method == "hybrid_sd_rate":
        sd = sigma_delta_encode(x, delta=delta)
        rt = rate_encode(x, max_rate=max_rate, generator=generator)
        return torch.cat([sd, rt], dim=0)
    raise ValueError(f"Unknown encoding method: {method}")


def sigma_delta_encode_batch(x, delta=0.3):
    """Batched change-based encoding. ``x``: (B, C, T) -> (B, C, T) spikes."""
    B, C, T = x.shape
    s = torch.zeros(B, C, device=x.device, dtype=x.dtype)
    out = torch.empty(B, C, T, device=x.device, dtype=torch.float32)
    for t in range(T):
        spk = (x[:, :, t] > s).to(x.dtype)
        out[:, :, t] = spk
        s = s + spk - float(delta)
    return out


def rate_encode_batch(x, max_rate=1.0, generator=None):
    """Batched stochastic rate coding. ``x``: (B, C, T) -> (B, C, T) spikes."""
    p = torch.sigmoid(x) * float(max_rate)
    p = p.clamp(0.0, 1.0)
    u = torch.rand(p.shape, device=x.device, generator=generator)
    return (u < p).to(torch.float32)


def encode_batch(x, method="hybrid_sd_rate", delta=0.3, max_rate=1.0, generator=None):
    """Encode a batch of windows ``(B, C, T)`` -> ``(B, T, C_enc)`` spikes.

    Output is transposed to batch-first time-major, ready for the RSNN.
    Channels with zero variance (e.g. missing montage positions) are forced
    to all-zero spikes so silent inputs stay silent. ``method="none"`` passes
    the (pooled) continuous values straight through — used for low-SNR
    feature-level testbeds where stochastic encoding noise would dominate.
    """
    silent = x.var(dim=-1, keepdim=True) <= 1e-12          # (B, C, 1)
    if method == "none":
        spk = x
        sil = silent
    elif method == "hybrid_sd_rate":
        sd = sigma_delta_encode_batch(x, delta=delta)
        rt = rate_encode_batch(x, max_rate=max_rate, generator=generator)
        spk = torch.cat([sd, rt], dim=1)          # (B, 2C, T)
        sil = torch.cat([silent, silent], dim=1)
    elif method == "sigma_delta":
        spk = sigma_delta_encode_batch(x, delta=delta)
        sil = silent
    elif method == "rate":
        spk = rate_encode_batch(x, max_rate=max_rate, generator=generator)
        sil = silent
    else:
        raise ValueError(f"Unknown batch encoding method: {method}")
    spk = spk * (~sil).to(spk.dtype)
    return spk.permute(0, 2, 1).contiguous()
