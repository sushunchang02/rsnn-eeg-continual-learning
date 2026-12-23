# -*- coding: utf-8 -*-
"""Stage-2 third-model extension of the direction diagnostic
(stage2/direction_model3.json).

champion_seed46 (substituted for the requested seed42 — outputs/champion_
seed42 does not exist; 46 is an independently trained champion with its own
contribution/masks from q2 t5) x 3 checkpoints x 20 candidates, identical
construction to stage1 D1. Reports s_dir AUC + bootstrap 95% CI
(resampling unit = candidate; candidates are nested in
model x checkpoint x batch — 3-model hierarchy noted).

    python -X utf8 scripts/stage2_model3.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_common import (DEVICE, STAGE1, bootstrap_auc, flat_cat,
                           load_champion, log, mean_loss, restore, snapshot,
                           CachedLoader)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STAGE2 = os.path.join(ROOT, "outputs", "remediation_v2", "decisive", "stage2")
os.makedirs(STAGE2, exist_ok=True)
LR = 2e-3
HARM_TOL = 0.005
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main():
    import cl_rc3_scan as sc
    rows_p = os.path.join(STAGE2, "model3_rows.json")
    rows = json.load(open(rows_p, encoding="utf-8")) if os.path.exists(rows_p) else []
    if rows:
        log("m3", f"resume with {len(rows)} rows")
        # fall through to analysis
    else:
        C = load_champion(46)
        model, a = C["model"], C["a"]
        srm, snm = C["sr_mask"], C["sn_mask"]
        dref = CachedLoader(C["dref"])
        ev_ld = CachedLoader(C["eval_ld"])
        t2c = CachedLoader(C["T2_EVAL"])
        v_old = C["v_old"]

        torch.manual_seed(300)
        tr_ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], C["NEW_TASKS"][0],
                                          0.66, seed=300, n_total=14400)
        tr_batches = [(xb, yb) for xb, yb, _ in tr_ld if xb.size(0) == 64][:222]
        del tr_ld
        assert len(tr_batches) >= 222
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

        for ck in ckpts:
            restore(model, opt, ck["ps"], ck["st"])
            base_loss = mean_loss(model, ev_ld, DEVICE)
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
            for j in range(20):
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
                d_sel = [delta[n] for n in names if n in g_keys]
                s_dir = float(torch.dot(g_ref, flat_cat(d_sel)).item())
                dL = mean_loss(model, ev_ld, DEVICE) - base_loss
                restore(model, opt, ps1, st1)
                rows.append({"ckpt": ck["step"], "cand": j, "frac_old": f,
                             "s_dir": round(s_dir, 6),
                             "dL_adam": round(float(dL), 6)})
            json.dump(rows, open(rows_p, "w"), ensure_ascii=False)
            log("m3", f"ckpt{ck['step']}: 20 candidates")

    y = (np.array([r["dL_adam"] for r in rows]) > HARM_TOL).astype(int)
    s = np.array([r["s_dir"] for r in rows])
    auc, lo, hi = bootstrap_auc(y, s)
    # per-checkpoint AUCs
    per = {}
    for ck in (74, 148, 222):
        sub = [r for r in rows if r["ckpt"] == ck]
        yy = (np.array([r["dL_adam"] for r in sub]) > HARM_TOL).astype(int)
        ss = np.array([r["s_dir"] for r in sub])
        per[str(ck)] = bootstrap_auc(yy, ss)
    out = {"champion": 46,
           "substitution": "请求 champion_seed42 不存在（outputs 仅有 43/44/45/46）；"
                           "选用 champion_seed46（独立训练，q2 t5 自有 contrib/masks）",
           "n_candidates": len(rows), "n_checkpoints": 3,
           "harm_count": int(y.sum()),
           "s_dir_AUC": {"AUC": auc, "CI95": [lo, hi]},
           "per_checkpoint_AUC": {k: {"AUC": v[0], "CI95": [v[1], v[2]]}
                                  for k, v in per.items()},
           "resampling_unit": "行=候选（60）；嵌套于 模型(本模型为第 3 个)×检查点(3)×"
                              "批次(12)，3 模型层级下 CI 为行级 bootstrap",
           "rows": rows}
    json.dump(out, open(os.path.join(STAGE2, "direction_model3.json"), "w"),
              ensure_ascii=False, indent=1)
    log("m3", f"wrote direction_model3.json | AUC={auc} CI=[{lo},{hi}] "
              f"harm={int(y.sum())}/{len(rows)}")


if __name__ == "__main__":
    main()
