"""Lazy window-level dataset built on the preprocessed recording caches."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .encoding import encode_window


class EEGWindowDataset(Dataset):
    """Windowed EEG dataset with per-window provenance.

    Expects ``<name>.npy`` (C, T) float16 arrays memory-mapped on demand and
    ``<name>.meta.npz`` sidecars, so the full-subject window set never
    materialises in RAM and random access stays fast.

    Each item is a dict: ``x`` (C, W) float32 window, ``y`` label,
    ``patient`` / ``recording`` / ``start`` provenance. If ``encode`` is set,
    ``x`` is replaced by binary spikes of shape (C_enc, W_enc).
    """

    def __init__(
        self,
        index,
        npz_dir,
        window_size,
        encode=None,
        n_bins=40,
        delta=0.3,
        max_rate=1.0,
        transform=None,
        cache_size=8,
    ):
        self.index = index
        self.npz_dir = npz_dir
        self.window_size = int(window_size)
        self.encode = encode
        self.n_bins = int(n_bins)
        self.delta = float(delta)
        self.max_rate = float(max_rate)
        self.transform = transform
        self.cache_size = int(cache_size)
        self._cache = {}

    def __len__(self):
        return len(self.index["labels"])

    def _recording(self, fidx):
        if fidx not in self._cache:
            stem = self.index["file_names"][fidx]
            data = np.load(os.path.join(self.npz_dir, stem + ".npy"), mmap_mode="r")
            if len(self._cache) >= self.cache_size:
                self._cache.clear()
            self._cache[fidx] = data
        return self._cache[fidx]

    def __getitem__(self, i):
        fidx = int(self.index["files"][i])
        start = int(self.index["starts"][i])
        data = self._recording(fidx)
        win = np.ascontiguousarray(data[:, start:start + self.window_size])
        x = torch.from_numpy(win).float()

        if self.encode is not None:
            x = encode_window(
                x, method=self.encode, n_bins=self.n_bins,
                delta=self.delta, max_rate=self.max_rate,
            )

        sample = {
            "x": x,
            "y": int(self.index["labels"][i]),
            "patient": str(self.index["patients"][i]),
            "recording": str(self.index["recordings"][i]),
            "start": start,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
