"""Continual-learning scenario construction (cross-subject domain-incremental).

Old knowledge = the patients the champion was trained on; new knowledge
arrives as additional patient groups (tasks) whose data the network has
never seen. All task data are subject-independent by construction.
"""

from __future__ import annotations

import functools
import os

import numpy as np
from torch.utils.data import DataLoader

from ..data.dataset import EEGWindowDataset
from ..data.preprocess import (
    build_window_index,
    split_patients,
    subset_index,
    take_indices,
)

from ..data.collate import PROCESSED_DIR


def get_processed_dir(_a=None):
    return PROCESSED_DIR


def make_task_loader(a, patients, seed, n_pos=800, n_neg=2400, workers=4, shuffle=True):
    """Balanced training loader for one continual-learning task (a patient group)."""
    index = build_window_index(get_processed_dir(a), a["window"], a["stride"], a["threshold"])
    mask = np.isin(index["patients"], np.array(patients))
    sub = subset_index(index, mask)
    rng = np.random.default_rng(seed)
    pos = np.where(sub["labels"] == 1)[0]
    neg = np.where(sub["labels"] == 0)[0]
    n_pos = min(n_pos, len(pos))
    n_neg = min(n_neg, len(neg))
    sel = np.concatenate([
        rng.choice(pos, n_pos, replace=(n_pos > len(pos))),
        rng.choice(neg, n_neg, replace=False),
    ])
    rng.shuffle(sel)
    task = take_indices(sub, sel)
    ds = EEGWindowDataset(task, get_processed_dir(a), a["window"])
    from ..data.collate import collate_fn
    collate = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])
    return DataLoader(ds, batch_size=64, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, collate_fn=collate)


def scenario_patients(a):
    """Task sequence implied by the ordered champion protocol.

    returns (old_patients, [new_task_1, new_task_2, ...]) as patient-id arrays.
    """
    index = build_window_index(get_processed_dir(a), a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"], test_ratio=a["test_ratio"],
                            seed=a["seed"], ordered=(a.get("split", "shuffle") == "ordered"))
    new_tasks = [list(splits["val"]), list(splits["test"])]
    return list(splits["train"]), new_tasks
