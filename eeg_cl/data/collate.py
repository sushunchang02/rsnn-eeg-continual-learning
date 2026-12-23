"""Shared batch collate with spike encoding + global processed-dir path.

Moved down from experiments/ so the eeg_cl package does not depend on
experiment scripts. ``seed`` gives the encoding randomness an explicit
generator channel (audit item P1-2).
"""

import functools
import os

import torch

from .encoding import encode_batch

PROCESSED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "chb-mit"))


def collate_fn(batch, encode, pool, delta, max_rate, seed=None):
    x = torch.stack([b["x"] for b in batch])            # (B, C, W)
    y = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    if pool > 1:
        B, C, W = x.shape
        wt = W // pool
        x = x[:, :, : wt * pool].reshape(B, C, wt, pool).amax(dim=3)
    if seed is not None:
        torch.manual_seed(int(seed))                    # deterministic encoding draws
    spikes = encode_batch(x, method=encode, delta=delta, max_rate=max_rate)
    return spikes, y, [b["patient"] for b in batch]


def make_collate(encode, pool, delta, max_rate, seed=None):
    return functools.partial(collate_fn, encode=encode, pool=pool, delta=delta,
                             max_rate=max_rate, seed=seed)
