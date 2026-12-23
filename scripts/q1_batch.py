"""Q1-grade batch: k-fold x seeds, RC1 seed completion, beta scan, RC3 fine
grid, event-level clinical metrics. Every task writes results/q1/<tag>.json and
is skipped on rerun -> crash-safe, daemon-supervised.

    python -X utf8 scripts/q1_batch.py [--only e0,e2]
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "outputs", "q1")
os.makedirs(OUT, exist_ok=True)
JOURNAL = os.path.join(OUT, "batch_journal.jsonl")

import cl_rc2 as rc2  # noqa: E402
import cl_rc3_scan as sc  # noqa: E402
import train_baseline as tb  # noqa: E402
from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability  # noqa: E402
from eeg_cl.continual.scenario import scenario_patients  # noqa: E402
from eeg_cl.continual.trainer import evaluate_auc, train_task  # noqa: E402
from eeg_cl.data.collate import PROCESSED_DIR, collate_fn  # noqa: E402
from eeg_cl.models.rsnn import RSNN  # noqa: E402


def journal(event, **kw):
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "event": event, **kw}
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[q1 {rec['ts']}] {event} {kw}", flush=True)


def done(tag):
    return os.path.exists(os.path.join(OUT, f"{tag}.done"))


def mark(tag):
    open(os.path.join(OUT, f"{tag}.done"), "w").write("ok")


# ---------------- E0: k-fold x seeds ----------------
def e0():
    res_path = os.path.join(OUT, "e0_kfold.json")
    rows = json.load(open(res_path)) if os.path.exists(res_path) else []
    have = {(r["fold"], r["seed"]) for r in rows}
    for fold in range(5):
        for seed in (42, 43, 44):
            if (fold, seed) in have:
                continue
            tag = f"q1_f{fold}_s{seed}"
            mpath = os.path.join(ROOT, "outputs", tag, "metrics.json")
            if not os.path.exists(mpath):
                journal("e0_train", fold=fold, seed=seed)
                subprocess.run([sys.executable, "-X", "utf8", "-u",
                                os.path.join(ROOT, "experiments", "train_baseline.py"),
                                "--tag", tag, "--split", "kfold", "--fold", str(fold),
                                "--nfolds", "5", "--seed", str(seed), "--pos-ratio", "0.15",
                                "--epochs", "40", "--patience", "10", "--lr", "8e-4"],
                               cwd=ROOT, check=True)
            m = json.load(open(mpath, encoding="utf-8"))
            rows.append({"fold": fold, "seed": seed,
                         "test_auc": m["test_argmax"]["auc"],
                         "test_f1": m["test_thresholded"]["f1"],
                         "test_p": m["test_thresholded"]["precision"],
                         "test_r": m["test_thresholded"]["recall"]})
            json.dump(rows, open(res_path, "w"))
            journal("e0_done", fold=fold, seed=seed, auc=m["test_argmax"]["auc"])
    mark("e0")


# ---------------- E1: RC1 seeds 45/46 ----------------
def e1():
    subprocess.run([sys.executable, "-X", "utf8", "-u",
                    os.path.join(ROOT, "experiments", "rc1_multiseed.py"),
                    "--seeds", "45", "46"], cwd=ROOT, check=True)
    mark("e1")


# ---------------- shared cell runner (E2/E3) ----------------
def run_cell(model, champion_sd, a, fisher, v_old, dref, sr_mask, sn_mask,
             old_pts, new_pts, t2_eval, old_eval, ratio, lr, cond, beta, tag):
    res_path = os.path.join(OUT, f"{tag}.json")
    if os.path.exists(res_path):
        return json.load(open(res_path, encoding="utf-8"))
    model.load_state_dict(champion_sd)
    loader = sc.make_mixed_task_loader(a, old_pts, new_pts, ratio, seed=300)
    log = {"windows": [], "epochs": []}
    train_task(model, loader, dref, device, sr_mask, sn_mask, fisher, v_old,
               epochs=6, lr=lr, condition=cond, diag_every=20, gamma=6.0,
               p_min=0.05, c_tau=0.05, a_new_beta=beta,
               new_loader_for_R=t2_eval, log=log, task_name="T2")
    res = {"ratio": ratio, "lr": lr, "condition": cond, "beta": beta,
           "old_after": evaluate_auc(model, old_eval, device),
           "t2_auc": evaluate_auc(model, t2_eval, device),
           "old_auc0": old_auc_global, "windows": log["windows"]}
    res["forgetting"] = res["old_auc0"] - res["old_after"]
    json.dump(res, open(res_path, "w"), ensure_ascii=False, default=str)
    journal("cell_done", tag=tag, F=round(res["forgetting"], 4))
    return res


device, A, CHAMP_SD = None, None, None
SR_MASK = SN_MASK = V_OLD = FISHER = None
OLD_PTS = NEW_TASKS = T2_EVAL = OLD_EVAL = None
old_auc_global = None
_model = None
_dref = None


def _setup():
    """Lazy global init; must run inside main() so spawned DataLoader workers
    can re-import this module without side effects (Windows spawn)."""
    global device, A, CHAMP_SD, SR_MASK, SN_MASK, V_OLD, FISHER
    global OLD_PTS, NEW_TASKS, T2_EVAL, OLD_EVAL, old_auc_global, _model, _dref
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _model, A, CHAMP_SD = rc2.load_champion(device)
    SR_MASK, SN_MASK = rc2.load_masks()
    _dref = make_dref_loader(A, seed=100, n_pos=1000, n_neg=1000)
    V_OLD = natural_variability(_model, _dref, device, SR_MASK, SN_MASK)
    FISHER = {k: torch.from_numpy(v) for k, v in
              np.load(os.path.join(ROOT, "outputs", "cl_rc2", "fisher.npz")).items()}
    OLD_PTS, NEW_TASKS = scenario_patients(A)
    T2_EVAL = rc2.make_eval_loader(A, NEW_TASKS[0], seed=400)
    OLD_EVAL = rc2.make_eval_loader(A, OLD_PTS, seed=500)
    old_auc_global = evaluate_auc(_model, OLD_EVAL, device)


def e2():
    for ratio in (0.33, 0.66):
        for beta in (0.1, 0.2, 0.3):
            run_cell(_model, CHAMP_SD, A, FISHER, V_OLD, _dref, SR_MASK, SN_MASK,
                     OLD_PTS, NEW_TASKS[0], T2_EVAL, OLD_EVAL, ratio, 2e-3,
                     "state_feedback", beta, f"e2_r{ratio}_b{beta}")
    mark("e2")


def e3():
    for ratio in (0.2, 0.33, 0.5, 0.66, 0.8):
        for lr in (1e-3, 1.5e-3, 2e-3, 3e-3):
            for cond in ("finetune", "fixed_protect", "state_feedback"):
                run_cell(_model, CHAMP_SD, A, FISHER, V_OLD, _dref, SR_MASK, SN_MASK,
                         OLD_PTS, NEW_TASKS[0], T2_EVAL, OLD_EVAL, ratio, lr, cond, 0.2,
                         f"e3_r{ratio}_lr{lr}_{cond}")
    mark("e3")


# ---------------- E5: event-level clinical metrics ----------------
def e5():
    from eeg_cl.data.preprocess import build_window_index, subset_index
    from eeg_cl.state.recording import collect_representations
    res_path = os.path.join(OUT, "e5_events.json")
    if os.path.exists(res_path):
        mark("e5"); return
    index = build_window_index(PROCESSED_DIR, A["window"], A["stride"], A["threshold"])
    test_mask = np.isin(index["patients"], np.array(NEW_TASKS[0] + NEW_TASKS[1]))
    sub = subset_index(index, test_mask)
    from eeg_cl.data.dataset import EEGWindowDataset
    ds = EEGWindowDataset(sub, PROCESSED_DIR, A["window"])
    col = functools.partial(collate_fn, encode=A["encode"], pool=A["pool"],
                            delta=A["delta"], max_rate=A["max_rate"], seed=2024)
    ld = DataLoader(ds, batch_size=128, shuffle=False, num_workers=2, collate_fn=col)
    _, y, probs, pats = collect_representations(_model, ld, device)
    thr = 0.93
    pred = (probs >= thr).astype(int)
    results = []
    for rec in sorted(set(sub["recordings"])):
        m = sub["recordings"] == rec
        ym, pm = y[m], pred[m]
        # load seizure intervals for this recording
        import glob as g
        stem = os.path.join(PROCESSED_DIR, rec)
        meta = np.load(stem + ".meta.npz")
        sz_s, sz_e = meta["sz_starts"], meta["sz_ends"]
        hours = sub["starts"][m][-1] / 256.0 / 3600.0
        # events: runs of predicted positives (merge gaps <=2 windows)
        runs, gap = [], 0
        in_ev = False
        for v in pm:
            if v:
                if not in_ev:
                    runs.append(1); in_ev = True
                gap = 0
            else:
                gap += 1
                if in_ev and gap > 2:
                    in_ev = False
        n_pred_ev = len(runs)
        # true seizure events from annotations
        n_true_ev = len(sz_s)
        # detection delay per annotated seizure
        delays = []
        starts = sub["starts"][m] / 256.0
        for s0, e0 in zip(sz_s, sz_e):
            inside = (starts >= s0 - 1) & (starts <= e0)
            det = np.where(inside & (pm == 1))[0]
            if len(det):
                delays.append(float(starts[det[0]] - s0))
        fp_events = max(0, n_pred_ev - sum(1 for s0, e0 in zip(sz_s, sz_e)
                                           if ((starts >= s0 - 1) & (starts <= e0) & (pm == 1)).any()))
        results.append({"recording": rec, "hours": round(float(hours), 3),
                        "true_events": int(n_true_ev), "pred_events": int(n_pred_ev),
                        "fp_per_24h": round(fp_events / max(hours, 1e-9) * 24, 2),
                        "detection_delays_s": delays,
                        "sensitivity": float((ym[ym == 1] == pm[ym == 1]).mean()) if (ym == 1).any() else None})
    json.dump(results, open(res_path, "w"), ensure_ascii=False, indent=1)
    mark("e5")


def e0b():
    subprocess.run([sys.executable, "-X", "utf8", "-u",
                    os.path.join(ROOT, "experiments", "e0_ensemble.py")],
                   cwd=ROOT, check=True)
    mark("e0b")


TASKS = {"e0": e0, "e0b": e0b, "e1": e1, "e2": e2, "e3": e3, "e5": e5}


def main():
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(TASKS)
    if any(not done(n) for n in only):
        _setup()
    for name in only:
        if done(name):
            print(f"[q1] skip {name}", flush=True)
            continue
        t0 = time.time()
        try:
            TASKS[name]()
        except Exception as e:
            journal("task_failed", task=name, error=str(e)[:400])
            print(f"[q1] TASK {name} FAILED (continuing): {e}", flush=True)
            continue
        journal("task_done", task=name, sec=round(time.time() - t0, 1))
    print("ALL Q1 TASKS DONE", flush=True)


if __name__ == "__main__":
    main()
