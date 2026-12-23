# -*- coding: utf-8 -*-
"""V2 (decisive): selection holdout — S_r/S_n chosen on chb01-08, validated on
patients that never entered the selection (chb09-16).

Subject correction: chb01 and chb21 are the SAME subject -> merged as one of
23 independent subjects; subject 1 (both recording dirs) belongs to the
selection set, so no subject straddles the split.

Pipeline (champion model throughout):
  selection phase (subjects 1-8): perturbation ablation scores R and class
    geometry R_geo on selection windows -> S_r/S_n (alpha=0.25 rank protocol)
  eval phase (subjects 9-16, held out from selection):
    (a) exact linear readout decomposition on eval z: d(S_r) vs d(S_n) vs
        1000 random same-size groups -> z / p
    (b) full-network recursive group ablation (spikes forced to zero through
        the forward pass) for S_r / S_n / 100 random groups -> delta AUC

Output: outputs/remediation_v2/decisive/selection_holdout.json

    python -X utf8 scripts/decisive_v2.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

DEC = os.path.join(ROOT, "outputs", "remediation_v2", "decisive")
os.makedirs(DEC, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_NULL_READOUT = 1000
N_NULL_ABLATE = 100


def log(m):
    print(f"[v2 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def subject_of(p):
    m = re.match(r"chb(\d+)", str(p))
    return int(m.group(1)) if m else None


def main():
    import q1_batch as q1
    import cl_rc2 as rc2
    import cl_rc3_scan as sc
    from eeg_cl.data.preprocess import build_window_index
    from eeg_cl.state.contribution import combined_rank
    from eeg_cl.state.geometry import class_geometry
    from eeg_cl.state.recording import collect_representations

    q1._setup()
    index = build_window_index(sc.PROCESSED_DIR, q1.A["window"], q1.A["stride"],
                               q1.A["threshold"])
    sc.build_window_index = lambda *a, **k: index
    rc2.build_window_index = lambda *a, **k: index
    model = q1._model
    H = q1.SR_MASK.shape[0]

    all_pts = sorted(set(index["patients"]))
    subj = {}
    for p in all_pts:
        s = subject_of(p)
        if s is not None:
            subj.setdefault(s, []).append(p)
    sel_pts = [p for s in range(1, 9) for p in subj.get(s, [])]
    ev_pts = [p for s in range(9, 17) for p in subj.get(s, [])]
    log(f"subjects: {len(subj)} | selection {sorted(subj)[:8]}->"
        f"{len(sel_pts)} recs | eval {sorted(subj)[8:16]}->{len(ev_pts)} recs")
    assert not (set(sel_pts) & set(ev_pts)), "subject straddle!"
    if 1 in subj and 21 in subj:
        log("note: chb01/chb21 merged as subject 1 (same subject)")

    sel_ld = rc2.make_eval_loader(q1.A, sel_pts, seed=100)
    ev_ld = rc2.make_eval_loader(q1.A, ev_pts, seed=200)

    # ---------- selection phase ----------
    t0 = time.time()
    torch.manual_seed(0)
    z_sel, y_sel, _, _ = collect_representations(model, sel_ld, DEVICE)
    z_sel = torch.from_numpy(z_sel).float().to(DEVICE)
    y_sel_np = np.asarray(y_sel)
    W = model.fc_out.weight.detach().float()

    def lin_auc(z, cols_zero=None):
        m = torch.ones(H, device=DEVICE)
        if cols_zero is not None:
            m[torch.as_tensor(cols_zero, device=DEVICE).long()] = 0
        return float(roc_auc_score(y_sel_np, torch.softmax((z * m) @ W.T, 1)
                                   .cpu().numpy()[:, 1]))

    base_sel = lin_auc(z_sel)
    R = np.zeros(H)
    for j in range(H):
        m = torch.ones(H, device=DEVICE)
        m[j] = 0
        ps = []
        with torch.no_grad():
            for xb, _, _ in sel_ld:
                xb = xb.to(DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DEVICE == "cuda"):
                    logits = model(xb, ablate_mask=m)
                ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
        R[j] = base_sel - float(roc_auc_score(y_sel_np, np.concatenate(ps)[:, 1]))
        if j % 64 == 0:
            log(f"sel R {j}/{H}")
    zn = z_sel.cpu().numpy()
    g0 = class_geometry(zn, y_sel_np)["J_sep"]
    gj = np.zeros(H)
    for j in range(H):
        m2 = np.ones(H, bool)
        m2[j] = False
        gj[j] = g0 - class_geometry(zn[:, m2], y_sel_np)["J_sep"]
    Rc = combined_rank(R, gj)
    sr = np.where(Rc >= np.quantile(Rc, 0.75))[0]
    sn = np.where(Rc <= np.quantile(Rc, 0.25))[0]
    log(f"selection: base {base_sel:.4f} | S_r {len(sr)} S_n {len(sn)} "
        f"({time.time()-t0:.0f}s)")

    # ---------- eval phase (held-out subjects) ----------
    t1 = time.time()
    torch.manual_seed(0)
    z_ev, y_ev, _, _ = collect_representations(model, ev_ld, DEVICE)
    z_ev = torch.from_numpy(z_ev).float().to(DEVICE)
    y_ev_np = np.asarray(y_ev)
    m_all = torch.ones(H, device=DEVICE)

    def lin_auc_ev(cols_zero):
        m = m_all.clone()
        m[torch.as_tensor(cols_zero, device=DEVICE).long()] = 0
        return float(roc_auc_score(y_ev_np, torch.softmax((z_ev * m) @ W.T, 1)
                                   .cpu().numpy()[:, 1]))

    base_ev = lin_auc_ev([])
    d_sr = base_ev - lin_auc_ev(sr)
    d_sn = base_ev - lin_auc_ev(sn)
    rng = np.random.default_rng(7)
    null = np.array([base_ev - lin_auc_ev(rng.choice(H, len(sr), replace=False))
                     for _ in range(N_NULL_READOUT)])
    z_sr = float((d_sr - null.mean()) / (null.std() + 1e-12))
    p_sr = float((null >= d_sr).mean())
    null_sn = np.array([base_ev - lin_auc_ev(rng.choice(H, len(sn), replace=False))
                        for _ in range(1000)])
    z_sn = float((d_sn - null_sn.mean()) / (null_sn.std() + 1e-12))
    log(f"readout on eval subjects: base {base_ev:.4f} | d(S_r)={d_sr:.4f} "
        f"z={z_sr:.2f} p={p_sr:.4f} | d(S_n)={d_sn:.4f} z={z_sn:.2f}")

    # recursive group ablation (full network, spikes zeroed in-forward)
    @torch.no_grad()
    def ablate_auc(cols):
        m = m_all.clone()
        m[torch.as_tensor(cols, device=DEVICE).long()] = 0
        ps, ys = [], []
        for xb, yb, _ in ev_ld:
            xb = xb.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=DEVICE == "cuda"):
                logits = model(xb, ablate_mask=m)
            ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
            ys.append(yb.numpy())
        return float(roc_auc_score(np.concatenate(ys), np.concatenate(ps)[:, 1]))

    base_fw = ablate_auc([])
    d_fw_sr = base_fw - ablate_auc(sr)
    d_fw_sn = base_fw - ablate_auc(sn)
    null_fw = np.array([base_fw - ablate_auc(rng.choice(H, len(sr), replace=False))
                        for _ in range(N_NULL_ABLATE)])
    z_fw = float((d_fw_sr - null_fw.mean()) / (null_fw.std() + 1e-12))
    p_fw = float((null_fw >= d_fw_sr).mean())
    log(f"recursive ablation on eval: base {base_fw:.4f} | d(S_r)={d_fw_sr:.4f} "
        f"z={z_fw:.2f} p={p_fw:.4f} | d(S_n)={d_fw_sn:.4f} "
        f"({time.time()-t1:.0f}s)")

    res = {
        "subject_correction": "chb01+chb21 merged (23 independent subjects); "
                              "no subject straddles selection/eval",
        "selection_subjects": list(range(1, 9)),
        "eval_subjects": list(range(9, 17)),
        "n_selection_recordings": len(sel_pts),
        "n_eval_recordings": len(ev_pts),
        "selection": {"base_auc": round(base_sel, 4), "n_sr": int(len(sr)),
                      "n_sn": int(len(sn))},
        "eval_readout": {"base_auc": round(base_ev, 4),
                         "d_sr": round(d_sr, 4), "z_sr": round(z_sr, 2),
                         "p_sr": p_sr, "null_mean": round(float(null.mean()), 5),
                         "null_std": round(float(null.std()), 5),
                         "d_sn": round(d_sn, 4), "z_sn": round(z_sn, 2),
                         "n_null": N_NULL_READOUT},
        "eval_recursive_ablation": {"base_auc": round(base_fw, 4),
                                    "d_sr": round(d_fw_sr, 4),
                                    "z_sr": round(z_fw, 2), "p_sr": p_fw,
                                    "null_mean": round(float(null_fw.mean()), 5),
                                    "d_sn": round(d_fw_sn, 4),
                                    "n_null": N_NULL_ABLATE},
        "sr_selection": [int(x) for x in sr],
        "overlap_sel_vs_champ_sr": int(len(set(sr.tolist())
                                          & set(np.where(q1.SR_MASK)[0].tolist()))),
        "note": "champion was trained on ordered-split train patients (which "
                "include the eval subjects' data); the holdout isolates the "
                "SELECTION step only, not the training data.",
        "sec_selection": round(time.time() - t0, 1),
        "sec_eval": round(time.time() - t1, 1),
    }
    json.dump(res, open(os.path.join(DEC, "selection_holdout.json"), "w"),
              ensure_ascii=False, indent=1)
    log("wrote selection_holdout.json")


if __name__ == "__main__":
    main()
