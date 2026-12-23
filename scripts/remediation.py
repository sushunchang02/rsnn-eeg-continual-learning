"""Consolidation experiments: S_r fraction (alpha) sweep, anchorless-regime
comparison, degraded-cell reruns, and event-level detection metrics.

All outputs go to outputs/remediation_v2/; each subtask writes a DONE
marker and is resumable.

    python -X utf8 scripts/remediation.py [--only R4,R1,R2,R3]
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

OUT = os.path.join(ROOT, "outputs", "remediation_v2")
CELLS = os.path.join(OUT, "cells")
os.makedirs(CELLS, exist_ok=True)
JOURNAL = os.path.join(OUT, "journal.jsonl")

ALPHA_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
N_NULL = 1000
EVENT_THRESHOLD = 0.93  # e5 / paper 5.1 节使用的窗级阈值


def journal(event, **kw):
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "event": event, **kw}
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[rem {rec['ts']}] {event} {kw}", flush=True)


def done(name):
    return os.path.exists(os.path.join(OUT, f"{name}.done"))


def mark(name):
    open(os.path.join(OUT, f"{name}.done"), "w").write("ok")


def _jdefault(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


# ---------------------------------------------------------------- setup
_q1 = None
_INDEX = None


def setup():
    """Load q1_batch globals (champion, masks, fisher, eval loaders, ...)."""
    global _q1, _INDEX
    if _q1 is not None:
        return _q1
    import q1_batch as q1
    import cl_rc3_scan as sc
    import cl_rc2 as rc2
    from eeg_cl.data.preprocess import build_window_index

    q1._setup()
    _q1 = q1
    # build the window index once and monkey-patch the loader factories to
    # reuse it (they would otherwise re-scan 1291 recordings per loader)
    _INDEX = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                                q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: _INDEX
    rc2.build_window_index = lambda *a, **k: _INDEX
    journal("setup_done", old_auc0=round(q1.old_auc_global, 4),
            n_sr=int(q1.SR_MASK.sum()), n_sn=int(q1.SN_MASK.sum()))
    return q1


# ---------------------------------------------------------------- R4
def _load_champion(device):
    from eeg_cl.models.rsnn import RSNN
    run_dir = os.path.join(ROOT, "outputs", "ordered_701515")
    a = json.load(open(os.path.join(run_dir, "args.json"), encoding="utf-8"))
    model = RSNN(n_in=44, n_hidden=a["n_hidden"], n_out=2, tau_mem=a["tau_mem"],
                 readout=a["readout"], use_layernorm=not a["no_layernorm"],
                 learn_beta=a["learn_beta"], slope=a["slope"], bptt_chunk=None,
                 rec_scale=a["rec_scale"]).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"),
                                     map_location=device))
    model.eval()
    return model, a


def event_eval(model, a, device, workers=4):
    """Event-level metrics over the ordered-protocol val+test recordings
    (same protocol as q1_batch.e5: all windows, thr=0.93, merge gaps <=2)."""
    from eeg_cl.data.collate import PROCESSED_DIR, collate_fn
    from eeg_cl.data.dataset import EEGWindowDataset
    from eeg_cl.data.preprocess import (build_window_index, split_patients,
                                        subset_index)
    from eeg_cl.state.recording import collect_representations
    from torch.utils.data import DataLoader

    index = build_window_index(PROCESSED_DIR, a["window"], a["stride"], a["threshold"])
    patients = np.array(sorted(set(index["patients"])))
    splits = split_patients(patients, val_ratio=a["val_ratio"],
                            test_ratio=a["test_ratio"], seed=a["seed"], ordered=True)
    eval_pts = list(splits["val"]) + list(splits["test"])
    sub = subset_index(index, np.isin(index["patients"], np.array(eval_pts)))
    del index
    ds = EEGWindowDataset(sub, PROCESSED_DIR, a["window"])
    col = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                            delta=a["delta"], max_rate=a["max_rate"], seed=2024)
    ld = DataLoader(ds, batch_size=128, shuffle=False, num_workers=workers,
                    collate_fn=col)
    _, y, probs, _ = collect_representations(model, ld, device)
    pred = (probs >= EVENT_THRESHOLD).astype(int)

    recs = sorted(set(sub["recordings"]))
    starts = sub["starts"] / 256.0  # seconds
    results = []
    tot = {"hours": 0.0, "true_events": 0, "pred_events": 0, "detected": 0,
           "delays": [], "fp_events": 0, "tp_w": 0, "p_w": 0}
    for i, rec in enumerate(recs):
        m = sub["recordings"] == rec
        ym, pm = y[m], pred[m]
        meta = np.load(os.path.join(PROCESSED_DIR, rec + ".meta.npz"))
        sz_s, sz_e = meta["sz_starts"], meta["sz_ends"]
        hours = float(starts[m][-1]) / 3600.0  # same convention as q1_batch.e5
        runs, gap, in_ev = [], 0, False
        for v in pm:
            if v:
                if not in_ev:
                    runs.append(1)
                    in_ev = True
                gap = 0
            else:
                gap += 1
                if in_ev and gap > 2:
                    in_ev = False
        n_pred_ev = len(runs)
        st = starts[m]
        delays, det_ev = [], 0
        for s0, e0 in zip(sz_s, sz_e):
            inside = (st >= s0 - 1) & (st <= e0)
            det = np.where(inside & (pm == 1))[0]
            if len(det):
                det_ev += 1
                delays.append(float(st[det[0]] - s0))
        n_fp = n_pred_ev - det_ev
        sens_w = (float((ym[ym == 1] == pm[ym == 1]).mean())
                  if (ym == 1).any() else None)
        results.append({"recording": rec, "hours": round(hours, 3),
                        "true_events": int(len(sz_s)), "pred_events": int(n_pred_ev),
                        "detected_events": int(det_ev),
                        "fp_events": int(max(0, n_fp)),
                        "fp_per_24h": round(max(0, n_fp) / max(hours, 1e-9) * 24, 2),
                        "detection_delays_s": [round(d, 2) for d in delays],
                        "window_sensitivity": sens_w})
        tot["hours"] += hours
        tot["true_events"] += len(sz_s)
        tot["pred_events"] += n_pred_ev
        tot["detected"] += det_ev
        tot["delays"] += delays
        tot["fp_events"] += max(0, n_fp)
        tot["tp_w"] += int(((ym == 1) & (pm == 1)).sum())
        tot["p_w"] += int((ym == 1).sum())
        if (i + 1) % 25 == 0:
            journal("r4_progress", i=i + 1, n=len(recs))
    agg = {
        "threshold": EVENT_THRESHOLD,
        "n_recordings": len(recs),
        "n_windows": int(len(y)),
        "total_hours": round(tot["hours"], 2),
        "total_true_events": int(tot["true_events"]),
        "total_pred_events": int(tot["pred_events"]),
        "detected_events": int(tot["detected"]),
        "event_sensitivity": round(tot["detected"] / max(1, tot["true_events"]), 4),
        "mean_detection_delay_s": (round(float(np.mean(tot["delays"])), 2)
                                   if tot["delays"] else None),
        "median_detection_delay_s": (round(float(np.median(tot["delays"])), 2)
                                     if tot["delays"] else None),
        "fp_events": int(tot["fp_events"]),
        "fp_per_24h": round(tot["fp_events"] / max(tot["hours"], 1e-9) * 24, 2),
        "window_sensitivity": round(tot["tp_w"] / max(1, tot["p_w"]), 4),
        "window_positive": int(tot["p_w"]),
    }
    return agg, results


def r4_event_level():
    """Event-level evaluation on the ordered-protocol val+test recordings —
    evaluation only. Also root-cause-replicates the q1 e5 contamination:
    e5 ran after the e3 cells in one process, so its model was the champion
    FURTHER TRAINED on the last e3 cell (r=0.8, lr=3e-3, state_feedback).
    """
    rp = os.path.join(OUT, "event_level.json")
    if os.path.exists(rp):
        mark("R4")
        return json.load(open(rp, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, a = _load_champion(device)
    journal("r4_model_loaded")
    agg, results = event_eval(model, a, device)
    journal("r4_eval_done", **agg)

    # cross-check against the existing q1 e5 result (read-only)
    e5_path = os.path.join(ROOT, "outputs", "q1", "e5_events.json")
    e5 = None
    if os.path.exists(e5_path):
        e5d = json.load(open(e5_path, encoding="utf-8"))
        e5 = {"total_true_events": sum(r["true_events"] for r in e5d),
              "total_pred_events": sum(r["pred_events"] for r in e5d),
              "detected": sum(len(r["detection_delays_s"]) for r in e5d),
              "total_hours": round(sum(r["hours"] for r in e5d), 2)}

    # ---- root-cause replication of the e5 numbers ----
    repro = None
    cell = run_train_cell("r4_repro_last_e3_cell", 0.8, 3e-3, "state_feedback",
                          torch_seed=0, loader_seed=300, gamma=6.0)
    q1 = setup()
    agg2, _ = event_eval(q1._model, q1.A, q1.device)
    repro = {"protocol": "champion + last e3 cell (r=0.8, lr=3e-3, "
                         "state_feedback, loader seed 300)",
             "cell_forgetting": round(cell["forgetting"], 4),
             "e5_claim": {"detected": 17, "fp_per_24h": 7.42,
                          "total_true_events": 50},
             "replicated": agg2}
    journal("r4_repro_done", detected=agg2["detected_events"],
            fp24=agg2["fp_per_24h"], sens=agg2["event_sensitivity"])

    res = {"model": "ordered_701515 (champion, pristine)",
           "protocol": "ordered split val+test patients, all windows, natural prevalence",
           **agg,
           "e5_events_json_crosscheck": e5,
           "e5_contamination_replication": repro,
           "per_recording": results}
    json.dump(res, open(rp, "w"), ensure_ascii=False, indent=1, default=_jdefault)
    journal("r4_done", total_true_events=agg["total_true_events"],
            detected=agg["detected_events"], sens=agg["event_sensitivity"],
            fp24=agg["fp_per_24h"])
    mark("R4")
    return res


# ---------------------------------------------------------------- R1
def _probe_auc(z_sub, y, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    preds = np.zeros(len(y))
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=500))
        clf.fit(z_sub[tr], y[tr])
        preds[te] = clf.predict_proba(z_sub[te])[:, 1]
    return float(roc_auc_score(y, preds))


def _null_cache_path(n):
    return os.path.join(OUT, f"r1_null_{n}.npy")


def _null_distribution(z, y, folds, auc_full, n):
    """1000 random ablations of size n -> ΔAUC = AUC_full − AUC(complement)
    null distribution, cached incrementally (resume-safe)."""
    path = _null_cache_path(n)
    if os.path.exists(path):
        vals = list(np.load(path))
    else:
        vals = []
    rng = np.random.default_rng(10000 + n)
    for _ in range(len(vals)):                       # replay past draws
        rng.choice(z.shape[1], size=n, replace=False)
    H = z.shape[1]
    while len(vals) < N_NULL:
        for _ in range(25):
            g = rng.choice(H, size=n, replace=False)
            keep = np.ones(H, bool)
            keep[g] = False
            vals.append(auc_full - _probe_auc(z[:, keep], y, folds))
        np.save(path, np.asarray(vals))
        print(f"    [R1] null n={n}: {len(vals)}/{N_NULL} "
              f"(mean {np.mean(vals):.4f})", flush=True)
    return np.asarray(vals)


def r1_alpha_sweep():
    q1 = setup()
    from eeg_cl.state.contribution import combined_rank
    from eeg_cl.state.recording import collect_representations
    from sklearn.model_selection import StratifiedKFold

    feat_path = os.path.join(OUT, "r1_features.npz")
    if os.path.exists(feat_path):
        d = np.load(feat_path)
        z, y, R_comb = d["z"], d["y"], d["R_comb"]
        journal("r1_features_loaded", n=int(len(y)))
    else:
        d = np.load(os.path.join(ROOT, "outputs", "state_rc1", "contrib_primary.npz"))
        R_comb = combined_rank(d["R"], d["R_geo"])
        torch.manual_seed(0)
        z, y, _, _ = collect_representations(q1._model, q1._dref, q1.device)
        np.savez_compressed(feat_path, z=z, y=y, R_comb=R_comb)
        journal("r1_features_saved", n=int(len(y)))
    H = len(R_comb)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    folds = list(skf.split(z, y))
    auc_full = _probe_auc(z, y, folds)
    journal("r1_auc_full", auc_full=round(auc_full, 4))

    def ablated_dauc(sel):
        """Zero the selected dims (fit the linear readout on the rest)."""
        keep = np.ones(H, bool)
        keep[sel] = False
        return auc_full - _probe_auc(z[:, keep], y, folds)

    rows = []
    for alpha in ALPHA_GRID:
        thr_q = float(np.quantile(R_comb, 1 - alpha))
        sel = np.where(R_comb >= thr_q)[0]
        n_sel = int(len(sel))
        d_auc = ablated_dauc(sel)
        null = _null_distribution(z, y, folds, auc_full, n_sel)
        z_sc = float((d_auc - null.mean()) / (null.std() + 1e-12))
        p_emp = float((null >= d_auc).mean())
        rows.append({"alpha": alpha, "threshold_Rbar": thr_q, "n_selected": n_sel,
                     "auc_full": round(auc_full, 4),
                     "auc_ablated": round(auc_full - d_auc, 4),
                     "d_auc": round(d_auc, 4),
                     "null_mean": round(float(null.mean()), 4),
                     "null_std": round(float(null.std()), 4),
                     "z": round(z_sc, 2), "p_emp": p_emp})
        journal("r1_alpha", alpha=alpha, n=n_sel, d_auc=round(d_auc, 4),
                z=round(z_sc, 2), p=p_emp)

    # ---- adaptive share: max-gap / elbow on the sorted R-comb spectrum ----
    s = np.sort(R_comb)[::-1]
    gaps = s[:-1] - s[1:]           # gap between rank k and k+1 (k = 1..H-1)
    lo, hi = 8, 200                 # exclude trivial head (1-2 neurons) and flat tail
    k_in = np.arange(lo, hi + 1)
    k_star = int(k_in[np.argmax(gaps[k_in - 1])])
    alpha_star = k_star / H
    thr_star = float(np.quantile(R_comb, 1 - alpha_star))
    sel_star = np.where(R_comb >= thr_star)[0]
    n_star = int(len(sel_star))
    d_star = ablated_dauc(sel_star)
    null_star = _null_distribution(z, y, folds, auc_full, n_star)
    z_star = float((d_star - null_star.mean()) / (null_star.std() + 1e-12))
    p_star = float((null_star >= d_star).mean())
    top_gaps = [{"k": int(k), "gap": round(float(gaps[k - 1]), 4)}
                for k in k_in[np.argsort(gaps[k_in - 1])[::-1][:5]]]
    elbow = {"method": "max-gap on sorted Rbar (restricted k in [8,200])",
             "k_star": k_star, "alpha_star": round(alpha_star, 4),
             "n_selected": n_star,
             "d_auc": round(d_star, 4), "z": round(z_star, 2), "p_emp": p_star,
             "top_gaps": top_gaps}
    journal("r1_elbow", **elbow)

    res = {"alphas": rows, "elbow": elbow,
           "meta": {"H": H, "auc_full": round(auc_full, 4), "n_null": N_NULL,
                    "probe": "logistic regression (StandardScaler, 3-fold CV, seed 0)",
                    "features": "champion hidden states on D_ref (2000 windows, seed 100)"}}
    json.dump(res, open(os.path.join(OUT, "alpha_sweep.json"), "w"),
              ensure_ascii=False, indent=1, default=_jdefault)
    mark("R1")
    return res


# ---------------------------------------------------------------- R2/R3
class ErMixer:
    """True experience replay at data level: 70% stream + 30% reservoir buffer.

    Wraps two DataLoaders (stream + buffer) and concatenates encoded batches.
    ``train_task`` iterates it as a plain batch source; condition "er" takes
    the unmasked-update path in the stock trainer (no eeg_cl changes needed).
    """

    def __init__(self, stream_dl, buf_dl):
        self.stream_dl = stream_dl
        self.buf_dl = buf_dl

    def __iter__(self):
        for (xs, ys, ps), (xb, yb, pb) in zip(self.stream_dl, self.buf_dl):
            yield torch.cat([xs, xb], 0), torch.cat([ys, yb], 0), list(ps) + list(pb)

    def __len__(self):
        return min(len(self.stream_dl), len(self.buf_dl))


def _er_loaders(q1, ratio, loader_seed, buf_seed=777, buf_windows=1024):
    """(stream, buffer) loaders: stream batch 45 + buffer batch 19 -> 30% mix."""
    from torch.utils.data import DataLoader
    sc = q1.sc
    base = sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0], ratio,
                                     seed=loader_seed)
    buf = sc.make_mixed_task_loader(q1.A, [], q1.OLD_PTS, 0.0, seed=buf_seed,
                                    n_total=buf_windows)

    def mk(dl, bs):
        return DataLoader(dl.dataset, batch_size=bs, shuffle=True, num_workers=2,
                          pin_memory=True, collate_fn=dl.collate_fn, drop_last=True)
    return mk(base, 45), mk(buf, 19)


def run_train_cell(tag, ratio, lr, cond, torch_seed, loader_seed,
                   gamma=6.0, er=False, aux=None):
    """One training cell; per-cell resume via cells/<tag>.json."""
    from eeg_cl.continual.trainer import train_task, evaluate_auc
    rp = os.path.join(CELLS, f"{tag}.json")
    if os.path.exists(rp):
        return json.load(open(rp, encoding="utf-8"))
    q1 = setup()
    q1._model.load_state_dict(q1.CHAMP_SD)
    torch.manual_seed(torch_seed)
    if er:
        stream_dl, buf_dl = _er_loaders(q1, ratio, loader_seed)
        task_loader = ErMixer(stream_dl, buf_dl)
        use_cond = "er"
    else:
        task_loader = q1.sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0],
                                                   ratio, seed=loader_seed)
        use_cond = cond
    log = {"windows": [], "epochs": []}
    journal("cell_start", tag=tag, ratio=ratio, lr=lr, cond=cond, er=er,
            torch_seed=torch_seed, loader_seed=loader_seed)
    train_task(q1._model, task_loader, q1._dref, q1.device, q1.SR_MASK, q1.SN_MASK,
               q1.FISHER, q1.V_OLD, epochs=6, lr=lr, condition=use_cond,
               diag_every=20, gamma=gamma, p_min=0.05, c_tau=0.05,
               a_new_beta=0.3, new_loader_for_R=q1.T2_EVAL, log=log,
               task_name="T2", aux=aux)
    losses = [float(e["loss"]) for e in log["epochs"]]
    res = {"tag": tag, "ratio": ratio, "lr": lr, "cond": cond, "er": er,
           "gamma": gamma, "torch_seed": torch_seed, "loader_seed": loader_seed,
           "old0": q1.old_auc_global,
           "old_after": evaluate_auc(q1._model, q1.OLD_EVAL, q1.device),
           "t2_auc": evaluate_auc(q1._model, q1.T2_EVAL, q1.device),
           "epochs": log["epochs"], "epoch_loss": losses,
           "loss_nan": bool(not np.all(np.isfinite(losses))),
           "loss_max": float(np.max(losses)) if losses else None}
    res["forgetting"] = res["old0"] - res["old_after"]
    json.dump(res, open(rp, "w"), ensure_ascii=False, default=_jdefault)
    journal("cell_done", tag=tag, F=round(res["forgetting"], 4),
            t2=round(res["t2_auc"], 4), loss_max=res["loss_max"])
    return res


def _ewc_si_aux(q1):
    aux = {"theta_star": {n: p.detach().cpu().clone()
                          for n, p in q1._model.named_parameters()},
           "ewc_lambda": 10.0,
           "si_omega": {n: torch.sqrt(f) for n, f in q1.FISHER.items()}}
    return aux


def r2_noanchor():
    """r=0 pure-new-patient stream, 2 lrs x 6 conditions."""
    agg = os.path.join(OUT, "noanchor.json")
    res_path = os.path.join(CELLS, "_r2_cells.json")
    cells = json.load(open(res_path)) if os.path.exists(res_path) else []
    have = {c["tag"] for c in cells}
    q1 = setup()
    aux = _ewc_si_aux(q1)
    for lr in (8e-4, 2e-3):
        for cond in ("finetune", "fixed_protect", "ewc", "si",
                     "state_feedback", "er_true"):
            tag = f"r2_lr{lr}_{cond}"
            if tag in have:
                continue
            use_aux = aux if cond in ("ewc", "si") else None
            gamma = 2.0 if cond == "state_feedback" else 6.0
            r = run_train_cell(tag, 0.0, lr, cond, torch_seed=0, loader_seed=0,
                               gamma=gamma, er=(cond == "er_true"), aux=use_aux)
            cells.append({k: r[k] for k in
                          ("tag", "ratio", "lr", "cond", "er", "gamma",
                           "old0", "old_after", "t2_auc", "forgetting",
                           "epoch_loss", "loss_nan", "loss_max")})
            json.dump(cells, open(res_path, "w"), ensure_ascii=False, default=_jdefault)
    out = {"cells": cells,
           "note": "r=0: stream = pure T2 val-patient windows (no old data in stream). "
                   "er_true = 1024-window T1 reservoir, 30% of each batch. "
                   "state_feedback gamma=2.0; ewc/si lambda=10."}
    json.dump(out, open(agg, "w"), ensure_ascii=False, indent=1, default=_jdefault)
    mark("R2")
    return out


def r3_rerun():
    """Clean rerun of the corrupted cells: finetune x3 seeds + er_true +
    state_feedback(gamma=2) at (0.66, 2e-3) and (0.33, 2e-3)."""
    agg = os.path.join(OUT, "rerun.json")
    res_path = os.path.join(CELLS, "_r3_cells.json")
    cells = json.load(open(res_path)) if os.path.exists(res_path) else []
    have = {c["tag"] for c in cells}
    setup()
    for ratio in (0.66, 0.33):
        for s in (0, 1, 2):
            tag = f"r3_r{ratio}_finetune_s{s}"
            if tag in have:
                continue
            r = run_train_cell(tag, ratio, 2e-3, "finetune", torch_seed=s,
                               loader_seed=s)
            cells.append({k: r[k] for k in
                          ("tag", "ratio", "lr", "cond", "torch_seed",
                           "loader_seed", "old0", "old_after", "t2_auc",
                           "forgetting", "epoch_loss", "loss_nan", "loss_max")})
            json.dump(cells, open(res_path, "w"), ensure_ascii=False, default=_jdefault)
        for cond, er in (("er_true", True), ("state_feedback", False)):
            tag = f"r3_r{ratio}_{cond}_s0"
            if tag in have:
                continue
            r = run_train_cell(tag, ratio, 2e-3, cond, torch_seed=0, loader_seed=0,
                               gamma=2.0 if cond == "state_feedback" else 6.0,
                               er=er)
            cells.append({k: r[k] for k in
                          ("tag", "ratio", "lr", "cond", "er", "gamma",
                           "torch_seed", "loader_seed", "old0", "old_after",
                           "t2_auc", "forgetting", "epoch_loss", "loss_nan",
                           "loss_max")})
            json.dump(cells, open(res_path, "w"), ensure_ascii=False, default=_jdefault)
    ft66 = [c["forgetting"] for c in cells if c["ratio"] == 0.66 and c["cond"] == "finetune"]
    ft33 = [c["forgetting"] for c in cells if c["ratio"] == 0.33 and c["cond"] == "finetune"]
    verdict = {
        "r0.66_finetune_F": [round(f, 4) for f in ft66],
        "r0.66_mean": round(float(np.mean(ft66)), 4) if ft66 else None,
        "r0.66_std": round(float(np.std(ft66)), 4) if ft66 else None,
        "r0.33_finetune_F": [round(f, 4) for f in ft33],
        "r0.33_mean": round(float(np.mean(ft33)), 4) if ft33 else None,
        "r0.33_std": round(float(np.std(ft33)), 4) if ft33 else None,
        "prior_claims": {"q1_e3_r0.66_lr0.002_finetune": 0.0261,
                         "q2_t4_r0.66_lr0.002_finetune": 0.1050,
                         "q1_e3_r0.33_lr0.002_finetune": 0.0338},
    }
    out = {"cells": cells, "verdict": verdict,
           "note": "fresh runs with torch.manual_seed(s)+loader seed s; "
                   "state_feedback gamma=2.0; er_true 1024-window buffer, 30% mix."}
    json.dump(out, open(agg, "w"), ensure_ascii=False, indent=1, default=_jdefault)
    mark("R3")
    return out


# ---------------------------------------------------------------- summary
def print_summary():
    print("\n" + "=" * 72 + "\nREMEDIATION V2 SUMMARY\n" + "=" * 72, flush=True)
    p = os.path.join(OUT, "alpha_sweep.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        print("[R1] alpha sweep (AUC_full={})".format(d["meta"]["auc_full"]))
        print("  alpha  n_sel   dAUC      z      p")
        for r in d["alphas"]:
            print(f"  {r['alpha']:5.2f}  {r['n_selected']:5d}  {r['d_auc']:+.4f}  "
                  f"{r['z']:6.2f}  {r['p_emp']:.3f}")
        e = d["elbow"]
        print(f"  elbow: alpha*={e['alpha_star']} (k={e['k_star']}) n={e['n_selected']} "
              f"dAUC={e['d_auc']:+.4f} z={e['z']} p={e['p_emp']} top_gaps={e['top_gaps']}")
    p = os.path.join(OUT, "noanchor.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        print("\n[R2] no-anchor grid (r=0): forgetting | T2 AUC")
        print("  lr       cond            F        T2")
        for c in d["cells"]:
            print(f"  {c['lr']:8.0e} {c['cond']:15s} {c['forgetting']:+.4f}  "
                  f"{c['t2_auc']:.4f}")
    p = os.path.join(OUT, "rerun.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        v = d["verdict"]
        print("\n[R3] rerun verdict:")
        print(f"  r=0.66 finetune F={v['r0.66_finetune_F']} mean={v['r0.66_mean']} "
              f"+-{v['r0.66_std']}  (claims: e3=0.0261 | t4=0.1050)")
        print(f"  r=0.33 finetune F={v['r0.33_finetune_F']} mean={v['r0.33_mean']} "
              f"+-{v['r0.33_std']}  (claim: e3=0.0338)")
        print("  cells:")
        for c in d["cells"]:
            print(f"    {c['tag']:28s} F={c['forgetting']:+.4f} T2={c['t2_auc']:.4f} "
                  f"loss_max={c['loss_max']:.3f} nan={c['loss_nan']}")
    p = os.path.join(OUT, "event_level.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        print("\n[R4] event level (thr={}):".format(d["threshold"]))
        print(f"  recordings={d['n_recordings']} hours={d['total_hours']}")
        print(f"  total events={d['total_true_events']} detected={d['detected_events']} "
              f"sens={d['event_sensitivity']}")
        print(f"  mean delay={d['mean_detection_delay_s']}s fp/24h={d['fp_per_24h']} "
              f"window sens={d['window_sensitivity']} (pos windows={d['window_positive']})")
        print(f"  e5 crosscheck: {d['e5_events_json_crosscheck']}")
        r = d.get("e5_contamination_replication")
        if r:
            print(f"  e5 replication: F={r['cell_forgetting']} "
                  f"detected={r['replicated']['detected_events']} "
                  f"fp/24h={r['replicated']['fp_per_24h']} "
                  f"sens={r['replicated']['event_sensitivity']}")
    print("=" * 72, flush=True)


TASKS = {"R4": r4_event_level, "R1": r1_alpha_sweep,
         "R2": r2_noanchor, "R3": r3_rerun}


def main():
    only = (sys.argv[sys.argv.index("--only") + 1].split(",")
            if "--only" in sys.argv else ["R4", "R1", "R2", "R3"])
    for name in only:
        if done(name):
            print(f"[rem] skip {name} (DONE)", flush=True)
            continue
        t0 = time.time()
        try:
            TASKS[name]()
        except Exception as e:
            journal("task_failed", task=name, error=str(e)[:500])
            print(f"[rem] TASK {name} FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
            continue
        journal("task_done", task=name, sec=round(time.time() - t0, 1))
    print_summary()


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
