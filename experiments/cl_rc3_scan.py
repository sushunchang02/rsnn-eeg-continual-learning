"""Interference-regime scan of the state-feedback mechanism.

Mixes old- and new-patient windows at controlled ratios crossed with
learning rate and the three CL conditions to map the stability-plasticity
transition zone; each finished cell writes result_<tag>.json and reruns
skip completed cells.

    python -X utf8 experiments/cl_rc3_scan.py
"""

from __future__ import annotations

import functools
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import cl_rc2 as rc2  # noqa: E402  (helpers: load_champion, load_masks, make_eval_loader)
import train_baseline as tb  # noqa: E402
from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability  # noqa: E402
from eeg_cl.continual.plasticity import compute_fisher  # noqa: E402
from eeg_cl.continual.scenario import scenario_patients  # noqa: E402
from eeg_cl.continual.trainer import evaluate_auc, train_task  # noqa: E402
from eeg_cl.data.dataset import EEGWindowDataset  # noqa: E402
from eeg_cl.data.preprocess import build_window_index, subset_index, take_indices  # noqa: E402

OUT = os.path.join(CODE, "outputs", "cl_rc3_scan")
RATIOS = [0.0, 0.33, 0.66, 1.0]
LRS = [8e-4, 2e-3]
CONDITIONS = ["finetune", "fixed_protect", "state_feedback"]
EPOCHS = 6


def _json_default(o):
    import numpy as np_
    if isinstance(o, (np_.floating, np_.integer)):
        return o.item()
    return str(o)


def make_mixed_task_loader(a, old_pts, new_pts, ratio, seed, n_total=2400, workers=2):
    """New-task stream: `ratio` fraction of OLD-patient windows + (1-ratio) new."""
    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    rng = np.random.default_rng(seed)
    n_new = int(round(n_total * (1 - ratio)))
    n_old = n_total - n_new
    parts = []
    for pts, n_lab, tag in ((new_pts, True, "new"), (old_pts, False, "old")):
        n = n_new if tag == "new" else n_old
        if n <= 0:
            continue
        sub = subset_index(index, np.isin(index["patients"], np.array(pts)))
        pos = np.where(sub["labels"] == 1)[0]
        neg = np.where(sub["labels"] == 0)[0]
        n_pos = max(1, int(round(n * 0.25)))
        n_neg = n - n_pos
        sel = np.concatenate([
            rng.choice(pos, min(n_pos, len(pos)), replace=False),
            rng.choice(neg, min(n_neg, len(neg)), replace=False),
        ])
        parts.append(take_indices(sub, sel))
    # all parts index the same recordings (same processed dir) -> direct concat
    merged = {
        "file_names": parts[0]["file_names"],
        "files": np.concatenate([p["files"] for p in parts]),
        "starts": np.concatenate([p["starts"] for p in parts]),
        "labels": np.concatenate([p["labels"] for p in parts]),
        "patients": np.concatenate([p["patients"] for p in parts]),
        "recordings": np.concatenate([p["recordings"] for p in parts]),
    }
    ds = EEGWindowDataset(merged, PROCESSED_DIR, a["window"])
    collate = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])
    return DataLoader(ds, batch_size=64, shuffle=True, num_workers=workers,
                      pin_memory=True, collate_fn=collate)


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, a, champion_sd = rc2.load_champion(device)
    sr_mask, sn_mask = rc2.load_masks()
    dref = make_dref_loader(a, seed=100, n_pos=1000, n_neg=1000)
    v_old = natural_variability(model, dref, device, sr_mask, sn_mask)
    fisher_path = os.environ.get("FISHER_PATH") or os.path.join(CODE, "outputs", "cl_rc2", "fisher.npz")
    fisher = {k: torch.from_numpy(v) for k, v in np.load(fisher_path).items()}
    old_pts, new_tasks = scenario_patients(a)
    t2_eval = rc2.make_eval_loader(a, new_tasks[0], seed=400)
    old_eval = rc2.make_eval_loader(a, old_pts, seed=500)
    old_auc0 = evaluate_auc(model, old_eval, device)
    print(f"[scan] ready | old0 {old_auc0:.4f}", flush=True)

    for ratio in RATIOS:
        for lr in LRS:
            for cond in CONDITIONS:
                tag = f"r{ratio}_lr{lr}_{cond}".replace(".", "p")
                out_path = os.path.join(OUT, f"result_{tag}.json")
                if os.path.exists(out_path):
                    print(f"[scan] skip {tag}", flush=True)
                    continue
                model.load_state_dict(champion_sd)
                loader = make_mixed_task_loader(a, old_pts, new_tasks[0], ratio, seed=300)
                log = {"windows": [], "epochs": []}
                train_task(model, loader, dref, device, sr_mask, sn_mask, fisher, v_old,
                           epochs=EPOCHS, lr=lr, condition=cond, diag_every=20,
                           gamma=6.0, p_min=0.05, c_tau=0.05,
                           new_loader_for_R=t2_eval, log=log, task_name="T2")
                res = {
                    "ratio": ratio, "lr": lr, "condition": cond,
                    "old_auc0": old_auc0,
                    "old_after": evaluate_auc(model, old_eval, device),
                    "t2_auc": evaluate_auc(model, t2_eval, device),
                    "windows": log["windows"],
                }
                res["forgetting"] = res["old_auc0"] - res["old_after"]
                w = res["windows"]
                if w and cond == "state_feedback":
                    c = np.array([x["c_scalar"] for x in w])
                    oa = np.array([x["old_auc"] for x in w])
                    if len(np.unique(oa)) > 1:
                        rho, p = spearmanr(c, oa)
                        res["cf_rho"], res["cf_p"] = float(rho), float(p)
                    res["d_mu_r_mean"] = float(np.mean([x["d_mu_r"] for x in w]))
                    res["d_mu_n_mean"] = float(np.mean([x["d_mu_n"] for x in w]))
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(res, f, ensure_ascii=False, default=_json_default)
                print(f"[scan] {tag} | F {res['forgetting']:+.4f} | old {res['old_after']:.4f} "
                      f"| T2 {res['t2_auc']:.4f}", flush=True)
    print("[scan] ALL CELLS DONE", flush=True)


if __name__ == "__main__":
    main()
