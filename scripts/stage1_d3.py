# -*- coding: utf-8 -*-
"""Stage-1 D3: conditions matrix — do harmful updates exist as mix-ratio varies?

Pre-fixed training-stream old fraction r in {0, 0.3, 0.66}. Per condition:
champions {43,45} x 3 checkpoints (same trajectory as D1) x 20 candidates.
The update under test is the EXECUTED gated step: batch grad masked by the
closed-loop P (computed at the checkpoint, gamma=2 working point), then one
AdamW step. Per candidate the existing signals (C from the SGD-tentative,
d_mu_r/d_mu_n, delta_margin, s_dir) are recorded together with the executed
step's dL_old on the independent eval set (pre-registered harm: dL > +0.005).

Reports per condition: harmful proportion, dL sign distribution, per-signal
AUC+CI, and the trend across r. Supports "old-sample mixing masks the
feedback value" only if high-mix conditions lack harmful updates.

Output: outputs/remediation_v2/decisive/stage1/harmful_conditions.json

    python -X utf8 scripts/stage1_d3.py
"""
from __future__ import annotations

import argparse
import functools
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

LR = 2e-3
HARM_TOL = 0.005
RS = (0.0, 0.3, 0.66)


@torch.no_grad()
def dref_margin(model, dref, device):
    model.eval()
    tot, n = 0.0, 0
    for xb, yb, _ in dref:
        xb = xb.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(xb).float()
        true = logits.gather(1, yb.to(device)[:, None]).squeeze(1)
        other = logits.masked_fill(torch.nn.functional.one_hot(
            yb.to(device), 2).bool(), float("-inf")).max(1).values
        tot += (true - other).sum().item()
        n += yb.numel()
    return tot / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champions", default="43,45")
    args = ap.parse_args()
    seeds = [int(x) for x in args.champions.split(",") if x.strip()]

    import cl_rc3_scan as sc
    from eeg_cl.continual.conflict import compute_C, compute_R_old_new
    from eeg_cl.continual.diagnostics import drift, measure
    from eeg_cl.continual.plasticity import plasticity_gain
    from eeg_cl.state.recording import collect_representations
    from eeg_cl.data.collate import collate_fn
    from torch.utils.data import DataLoader

    rows_out = os.path.join(STAGE1, "d3_rows.json")
    rows = json.load(open(rows_out, encoding="utf-8")) if os.path.exists(rows_out) else []

    for seed in seeds:
        for r in RS:
            if any(x["champion"] == seed and x["r"] == r for x in rows):
                log("d3", f"champion {seed} r={r} present, skip")
                continue
            t0 = time.time()
            C = load_champion(seed)
            model, a = C["model"], C["a"]
            srm, snm = C["sr_mask"], C["sn_mask"]
            dref = CachedLoader(C["dref"])
            ev_ld = CachedLoader(C["eval_ld"])
            t2c = CachedLoader(C["T2_EVAL"])
            v_old, fisher = C["v_old"], C["fisher"]
            col = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                    delta=a["delta"], max_rate=a["max_rate"])

            torch.manual_seed(300)
            tr_ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], C["NEW_TASKS"][0],
                                              0.66, seed=300, n_total=14400)
            tr_batches = [(xb, yb) for xb, yb, _ in tr_ld if xb.size(0) == 64][:222]
            del tr_ld
            assert len(tr_batches) >= 222, \
                f"trajectory too short: {len(tr_batches)} (n_total bug?)"
            log("d3", f"r={r} trajectory batches {len(tr_batches)}")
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

            # candidate pool for this r (20 per checkpoint)
            ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], C["NEW_TASKS"][0],
                                           r, seed=1000 + int(r * 100))
            pool = [(xb, yb) for xb, yb, _ in ld if xb.size(0) == 64][:20]
            del ld
            assert len(pool) >= 20, \
                f"candidate pool too small at r={r}: {len(pool)} (source seed?)"
            log("d3", f"r={r} candidate pool {len(pool)} batches")

            for ck in ckpts:
                restore(model, opt, ck["ps"], ck["st"])
                base_loss = mean_loss(model, ev_ld, DEVICE)
                base_margin = dref_margin(model, dref, DEVICE)
                g_ref = None
                model.zero_grad(set_to_none=True)
                for xb, yb, _ in dref:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=DEVICE == "cuda"):
                        l = nn.functional.cross_entropy(model(xb), yb)
                    (l / len(dref)).backward()
                g_keys_set = {n for n, p in model.named_parameters()
                              if p.grad is not None}
                g_ref = flat_cat([p.grad.detach().clone()
                                  for p in model.parameters()
                                  if p.grad is not None]).float()
                model.zero_grad(set_to_none=True)
                prev = measure(model, dref, DEVICE, srm, snm, seed=0)
                # closed-loop P at the checkpoint (gamma=2 working point)
                torch.manual_seed(0)
                g_tmp = {n: torch.randn_like(p) for n, p in model.named_parameters()}
                Pb = None
                n_before = len(rows)
                for j, (xb, yb) in enumerate(pool):
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    model.train()
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=DEVICE == "cuda"):
                        loss = nn.functional.cross_entropy(model(xb), yb,
                                                           label_smoothing=0.05)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    g = {n: p.grad.detach().clone()
                         for n, p in model.named_parameters() if p.grad is not None}
                    if Pb is None:
                        # one SGD tentative to obtain c at the checkpoint
                        ps0, st0 = snapshot(model, opt)
                        with torch.no_grad():
                            for n, p in model.named_parameters():
                                if n in g:
                                    p.add_(-LR * g[n])
                        cur = measure(model, dref, DEVICE, srm, snm, seed=0)
                        restore(model, opt, ps0, st0)
                        d_ = drift(prev, cur)
                        torch.manual_seed(0)
                        z_new, _, _, _ = collect_representations(
                            model, t2c, DEVICE)
                        R_ = compute_R_old_new(z_new[:, srm], cur)
                        C_ = compute_C(d_, R_, v_old, tau=0.05)
                        Pb = plasticity_gain(fisher, C_["c_scalar"], gamma=2.0,
                                             p_min=0.05,
                                             A_new={n: gg.abs() for n, gg in g.items()},
                                             beta=0.3)
                    # signals via SGD tentative
                    ps0, st0 = snapshot(model, opt)
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in g:
                                p.add_(-LR * g[n])
                    cur = measure(model, dref, DEVICE, srm, snm, seed=0)
                    d1 = drift(prev, cur)
                    torch.manual_seed(0)
                    z_new, _, _, _ = collect_representations(model, t2c, DEVICE)
                    R1 = compute_R_old_new(z_new[:, srm], cur)
                    C1 = compute_C(d1, R1, v_old, tau=0.05)
                    restore(model, opt, ps0, st0)
                    # EXECUTED gated step: mask all grads with Pb, AdamW step
                    ps1, st1 = snapshot(model, opt)
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in g and n in Pb:
                                p.grad.mul_(Pb[n].to(p.grad.device))
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    d_exec = [p.detach() - ps1[n] for n, p in model.named_parameters()]
                    n_exec = float(torch.sqrt(sum((x ** 2).sum() for x in d_exec)))
                    dL = mean_loss(model, ev_ld, DEVICE) - base_loss
                    margin_after = dref_margin(model, dref, DEVICE)
                    restore(model, opt, ps1, st1)
                    d_sel = [dx for (name_x, _), dx in
                             zip(model.named_parameters(), d_exec)
                             if name_x in g_keys_set]
                    rows.append({
                        "champion": seed, "r": r, "ckpt": ck["step"], "cand": j,
                        "C_sgd": round(float(C1["c_scalar"]), 5),
                        "dmu_r_sgd": round(float(d1["r"]["d_mu"]), 5),
                        "dmu_n_sgd": round(float(d1["n"]["d_mu"]), 5),
                        "delta_margin": round(margin_after - base_margin, 5),
                        "norm_exec": round(n_exec, 6),
                        "s_dir": round(float(torch.dot(
                            g_ref, flat_cat(d_sel)).item()), 6),
                        "dL_exec": round(float(dL), 6),
                    })
                assert len(rows) > n_before, \
                    f"ckpt{ck['step']} r={r}: no rows appended (candidate loop silent?)"
                log("d3", f"  c{seed} r={r} ckpt{ck['step']} done "
                          f"(+{len(rows)-n_before} rows)")
            json.dump(rows, open(rows_out, "w"), ensure_ascii=False)
            log("d3", f"champion {seed} r={r} done ({time.time()-t0:.0f}s, "
                      f"{len(rows)} rows)")

    # ---- per-condition aggregation ----
    out = {"harm_tol": HARM_TOL, "conditions": {}}
    for r in RS:
        sub = [x for x in rows if x["r"] == r]
        y = (np.array([x["dL_exec"] for x in sub]) > HARM_TOL).astype(int)
        dL = np.array([x["dL_exec"] for x in sub])
        sigs = {}
        for m in ("C_sgd", "dmu_r_sgd", "dmu_n_sgd", "delta_margin", "s_dir"):
            s = np.array([x[m] for x in sub])
            auc, lo, hi = bootstrap_auc(y, s) if 0 < y.sum() < len(y) else (None, None, None)
            sigs[m] = {"AUC": auc, "CI95": [lo, hi]}
        out["conditions"][str(r)] = {
            "n": len(sub), "n_harmful": int(y.sum()),
            "harm_proportion": round(float(y.mean()), 4),
            "dL_sign": {"pos": int((dL > 0).sum()), "zero": int((dL == 0).sum()),
                        "neg": int((dL < 0).sum()),
                        "mean": round(float(dL.mean()), 6)},
            "signals": sigs}
    out["rule3"] = {
        "passed": any(c["harm_proportion"] > 0.2 and
                      any(s["AUC"] is not None and s["AUC"] >= 0.7
                          for s in c["signals"].values())
                      for c in out["conditions"].values()),
        "rule": "③: 至少一条件有害比例>20% 且某现有信号该条件 AUC>=0.7 -> "
                "信号有效域存在（仅声明适用域）"}
    json.dump(out, open(os.path.join(STAGE1, "harmful_conditions.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d3", f"wrote harmful_conditions.json | rule3 = {out['rule3']['passed']}")


if __name__ == "__main__":
    main()
