# -*- coding: utf-8 -*-
"""Isolation audit for the directional diagnostic (D2 / s_dir).

Rebuilds the D1 checkpoints bit-exactly, then re-labels every candidate on
a window set disjoint from the reference-gradient and label-evaluation
data, reporting s_dir AUC with bootstrap 95% CIs on the clean labels.

Output: freeze/d2_isolation.json

    python -X utf8 scripts/freeze_d2.py
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_common import (DEVICE, STAGE1, flat_cat, load_champion, log,
                           mean_loss, restore, snapshot, CachedLoader)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FRZ = os.path.join(STAGE1, "freeze")
os.makedirs(FRZ, exist_ok=True)
LR = 2e-3
HARM_TOL = 0.005
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main():
    import cl_rc3_scan as sc
    import cl_rc2 as rc2
    from eeg_cl.data.collate import PROCESSED_DIR, collate_fn
    from eeg_cl.data.dataset import EEGWindowDataset
    from eeg_cl.data.preprocess import (build_window_index, split_patients,
                                        subset_index, take_indices)
    from stage1_common import bootstrap_auc

    d1 = json.load(open(os.path.join(STAGE1, "d1_rows.json"), encoding="utf-8"))
    stored = {(r["champion"], r["ckpt"], r["cand"]): r for r in d1}

    out_rows = []
    out_path = os.path.join(FRZ, "d2_isolation_rows.json")
    if os.path.exists(out_path):
        out_rows = json.load(open(out_path, encoding="utf-8"))

    for seed in (43, 45):
        if any(r["champion"] == seed for r in out_rows):
            log("d2f", f"champion {seed} done previously, skip")
            continue
        t0 = time.time()
        C = load_champion(seed)
        model, a = C["model"], C["a"]
        srm, snm = C["sr_mask"], C["sn_mask"]
        dref = CachedLoader(C["dref"])
        v_old = C["v_old"]
        col = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])

        # ---- disjoint eval window set (window-level, same patient pool) ----
        import q1_batch as q1
        index = build_window_index(sc.PROCESSED_DIR, a["window"], a["stride"],
                                   a["threshold"])
        patients = np.array(sorted(set(index["patients"])))
        splits = split_patients(patients, val_ratio=a["val_ratio"],
                                test_ratio=a["test_ratio"], seed=a["seed"],
                                ordered=(a.get("split", "shuffle") == "ordered"))
        old_idx = subset_index(index, np.isin(index["patients"],
                                              np.array(list(splits["train"]))))
        used = set()

        def mark(sel):
            for f, s in zip(old_idx["files"][sel], old_idx["starts"][sel]):
                used.add((str(f), int(s)))

        rng_d = np.random.default_rng(100)   # D_ref selection (mirror loader)
        pos = np.where(old_idx["labels"] == 1)[0]
        neg = np.where(old_idx["labels"] == 0)[0]
        mark(np.concatenate([rng_d.choice(pos, 1000, replace=False),
                             rng_d.choice(neg, 1000, replace=False)]))
        rng_e = np.random.default_rng(999)   # eval_ld selection
        pe = np.where(old_idx["labels"] == 1)[0]
        ne = np.where(old_idx["labels"] == 0)[0]
        mark(np.concatenate([rng_e.choice(pe, min(400, len(pe)), replace=False),
                             rng_e.choice(ne, 1200, replace=False)]))
        keep = np.array([(str(f), int(s)) not in used
                         for f, s in zip(old_idx["files"], old_idx["starts"])])
        pool_idx = subset_index(old_idx, keep)
        rp = np.where(pool_idx["labels"] == 1)[0]
        rn = np.where(pool_idx["labels"] == 0)[0]
        rng_c = np.random.default_rng(777)
        sel_clean = np.concatenate([
            rng_c.choice(rp, min(400, len(rp)), replace=False),
            rng_c.choice(rn, 1200, replace=False)])
        ds = EEGWindowDataset(take_indices(pool_idx, sel_clean),
                              PROCESSED_DIR, a["window"])
        from torch.utils.data import DataLoader
        clean_ld = CachedLoader(DataLoader(ds, batch_size=128, shuffle=False,
                                           num_workers=2, collate_fn=col))
        log("d2f", f"champion {seed}: clean eval {len(clean_ld)} batches | "
                   f"used-window keys excluded: {len(used)}")

        # ---- trajectory + checkpoints (same as D1) ----
        torch.manual_seed(300)
        tr_ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], C["NEW_TASKS"][0],
                                          0.66, seed=300, n_total=14400)
        tr_batches = [(xb, yb) for xb, yb, _ in tr_ld if xb.size(0) == 64][:222]
        del tr_ld
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-4)
        ckpts = []
        model.train()
        for step, (xb, yb) in enumerate(tr_batches):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) in (74, 148, 222):
                ps, st = snapshot(model, opt)
                ckpts.append({"ps": ps, "st": st, "step": step + 1})

        old_ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], [], 1.0, seed=11)
        new_ld = sc.make_mixed_task_loader(a, [], C["NEW_TASKS"][0], 0.0, seed=22)
        old_b = [(xb, yb) for xb, yb, _ in old_ld][:6]
        new_b = [(xb, yb) for xb, yb, _ in new_ld][:6]
        del old_ld, new_ld

        n_checked = 0
        for ck in ckpts:
            restore(model, opt, ck["ps"], ck["st"])
            base_clean = mean_loss(model, clean_ld, DEVICE)
            g_ref = None
            g_keys = None
            model.zero_grad(set_to_none=True)
            for xb, yb, _ in dref:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DEVICE == "cuda"):
                    l = nn.functional.cross_entropy(model(xb), yb)
                (l / len(dref)).backward()
            g_keys = {n for n, p in model.named_parameters()
                      if p.grad is not None}
            g_ref = flat_cat([p.grad.detach().clone()
                              for p in model.parameters()
                              if p.grad is not None]).float()
            model.zero_grad(set_to_none=True)
            for j in range(30):
                f = FRACS[j % len(FRACS)]
                rep = j // len(FRACS)
                no = int(round(64 * f))
                xo, yo = old_b[rep % len(old_b)]
                xn, yn = new_b[rep % len(new_b)]
                xb = torch.cat([xo[:no], xn[:64 - no]], 0).to(DEVICE)
                yb = torch.cat([yo[:no], yn[:64 - no]], 0).to(DEVICE)
                opt.zero_grad(set_to_none=True)
                model.train()
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DEVICE == "cuda"):
                    loss = nn.functional.cross_entropy(model(xb), yb,
                                                       label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ps1, st1 = snapshot(model, opt)
                opt.step()
                names = [n for n, _ in model.named_parameters()]
                delta = {n: p.detach() - ps1[n] for n, p in
                         zip(names, model.parameters())}
                n_adam = float(torch.sqrt(sum((x ** 2).sum()
                                              for x in delta.values())))
                d_sel = [delta[n] for n in names if n in g_keys]
                s_dir = float(torch.dot(g_ref, flat_cat(d_sel)).item())
                dL_clean = mean_loss(model, clean_ld, DEVICE) - base_clean
                restore(model, opt, ps1, st1)
                st = stored[(seed, ck["step"], j)]
                ok_norm = abs(n_adam - st["norm_adam"]) < 5e-4
                ok_sdir = abs(s_dir - st["s_dir"]) < 5e-3 * (1 + abs(st["s_dir"]))
                n_checked += int(ok_norm and ok_sdir)
                out_rows.append({"champion": seed, "ckpt": ck["step"], "cand": j,
                                 "frac_old": f, "s_dir": round(s_dir, 6),
                                 "dL_clean": round(float(dL_clean), 6),
                                 "reproduced": bool(ok_norm and ok_sdir)})
            log("d2f", f"  c{seed} ckpt{ck['step']}: 30 candidates relabelled")
        json.dump(out_rows, open(out_path, "w"), ensure_ascii=False)
        log("d2f", f"champion {seed} done ({time.time()-t0:.0f}s, "
                   f"reproduced {n_checked}/90)")

    # ---- analysis ----
    y_clean = (np.array([r["dL_clean"] for r in out_rows]) > HARM_TOL).astype(int)
    y_orig = (np.array([stored[(r["champion"], r["ckpt"], r["cand"])]["dL_adam"]
                        for r in out_rows]) > HARM_TOL).astype(int)
    s = np.array([r["s_dir"] for r in out_rows])
    auc_c, lo_c, hi_c = bootstrap_auc(y_clean, s)
    auc_o, lo_o, hi_o = bootstrap_auc(y_orig, s)
    frac_overlap_est = float(np.mean([r["dL_clean"] - stored[
        (r["champion"], r["ckpt"], r["cand"])]["dL_adam"] for r in out_rows]))
    out = {
        "audit": {
            "ref_set": "D_ref seed=100 n_pos=1000/n_neg=1000（OLD_PTS 训练患者）",
            "label_set_original": "eval_ld seed=999 n_pos=400/n_neg=1200（同患者池）",
            "isolation_verdict": "同患者池、不同抽样种子；窗级可能偶然重叠 -> 未干净隔离",
            "clean_set": "OLD_PTS 窗池 减去 D_ref 与 eval_ld 已选窗（键=file+start），"
                         "seed=777 新抽 400pos/1200neg",
        },
        "reproduction_check": {
            "candidates": len(out_rows),
            "reproduced_ok": int(sum(r["reproduced"] for r in out_rows)),
            "note": "δ 未在 d1_rows 持久化；以同代码同种子复现并用存储的 "
                    "norm_adam/s_dir 校验"},
        "harm_counts": {"clean": int(y_clean.sum()), "original": int(y_orig.sum()),
                        "n": len(out_rows)},
        "s_dir_AUC": {
            "clean_labels": {"AUC": auc_c, "CI95": [lo_c, hi_c]},
            "original_same_pool_labels": {"AUC": auc_o, "CI95": [lo_o, hi_o]},
            "mean_dL_shift_clean_minus_original": round(frac_overlap_est, 6)},
        "resampling_unit": "候选行（180）；行嵌套于 冠军x检查点x批次，"
                           "共享结构下为聚类单位，CI 为行级 bootstrap",
        "verdict": ("维持" if auc_c is not None and auc_c >= 0.9 else "需审视"),
        "rows": out_rows,
    }
    json.dump(out, open(os.path.join(FRZ, "d2_isolation.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d2f", f"wrote d2_isolation.json | clean AUC={auc_c} CI=[{lo_c},{hi_c}] "
               f"| original AUC={auc_o}")


if __name__ == "__main__":
    main()
