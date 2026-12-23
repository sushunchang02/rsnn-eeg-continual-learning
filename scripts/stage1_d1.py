# -*- coding: utf-8 -*-
"""Stage-1 D1: optimizer-path alignment diagnostic (path_alignment.json).

Per-champion checkpoints: the champion finetunes on the anchored r=0.66
stream; snapshots at steps 74/148/222 (params + FULL AdamW state). At each
checkpoint, 30 mixed candidates (old fraction 0->1) undergo the three-way
paired probe with complete restore:
  1. delta_sgd = -lr*g (the feedback's tentative form) -> drift/C
  2. delta_adam = one ungated AdamW step on the batch grad (current momentum
     state) -> drift/C' (+ output-side margin change)
  3. functional: independent old-task loss change of each displacement
     (eval set disjoint from dref/selection; pre-registered harm label
     dL_adam > +0.005, secondary dL_sgd > +0.005)
Also persisted per candidate: d_mu_r/d_mu_n for both tentative forms,
||delta_sgd||, ||delta_adam||, s_dir = <grad L_ref, delta_adam> (one ref
backward per checkpoint; flagged as costlier-than-existing diagnostic),
batch old-fraction.

Scale: champions {43,45} x 3 checkpoints x 30 candidates = 180 rows.
D2 consumes d1_rows.json (analysis only).

    python -X utf8 scripts/stage1_d1.py [--champions 43,45]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_common import (DEVICE, STAGE1, bootstrap_auc, bootstrap_auc_diff,
                           load_champion, log, mean_loss, restore, snapshot,
                           flat_cat, CachedLoader)

LR = 2e-3
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)
HARM_TOL = 0.005          # pre-registered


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
    from eeg_cl.state.recording import collect_representations

    rows_out = os.path.join(STAGE1, "d1_rows.json")
    rows = json.load(open(rows_out, encoding="utf-8")) if os.path.exists(rows_out) else []

    for seed in seeds:
        if any(r["champion"] == seed for r in rows):
            log("d1", f"champion {seed} already in rows, skip")
            continue
        t0 = time.time()
        C = load_champion(seed)
        model, a = C["model"], C["a"]
        srm, snm = C["sr_mask"], C["sn_mask"]
        dref = CachedLoader(C["dref"])          # collate-free from here on
        ev_ld = CachedLoader(C["eval_ld"])
        t2c = CachedLoader(C["T2_EVAL"])
        v_old, fisher = C["v_old"], C["fisher"]
        import functools
        from eeg_cl.data.collate import collate_fn
        col = functools.partial(collate_fn, encode=a["encode"], pool=a["pool"],
                                delta=a["delta"], max_rate=a["max_rate"])

        # candidate batch pools (fraction-controlled)
        old_ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], [], 1.0, seed=11)
        new_ld = sc.make_mixed_task_loader(a, [], C["NEW_TASKS"][0], 0.0, seed=22)
        old_b = [(xb, yb) for xb, yb, _ in old_ld][:6]
        new_b = [(xb, yb) for xb, yb, _ in new_ld][:6]
        del old_ld, new_ld

        # ---- checkpoint trajectory: 222 steps, snapshots at 74/148/222 ----
        from torch.utils.data import DataLoader
        torch.manual_seed(300)
        tr_ld = sc.make_mixed_task_loader(a, C["OLD_PTS"], C["NEW_TASKS"][0],
                                          0.66, seed=300, n_total=14400)
        tr_batches = [(xb, yb) for xb, yb, _ in tr_ld if xb.size(0) == 64][:222]
        del tr_ld
        assert len(tr_batches) >= 222, \
            f"trajectory too short: {len(tr_batches)} batches (n_total bug?)"
        log("d1", f"trajectory batches: {len(tr_batches)} (first "
                  f"{tuple(tr_batches[0][0].shape)})")
        assert old_b and new_b, f"candidate pools empty: old={len(old_b)} new={len(new_b)}"
        log("d1", f"candidate pools: old={len(old_b)} new={len(new_b)} "
                  f"batch={tuple(old_b[0][0].shape)}")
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
        assert len(ckpts) == 3, f"checkpoints={len(ckpts)} (trajectory short?)"
        log("d1", f"champion {seed}: {len(ckpts)} checkpoints "
                  f"({time.time()-t0:.0f}s)")

        for ci, ck in enumerate(ckpts):
            restore(model, opt, ck["ps"], ck["st"])
            base_loss = mean_loss(model, ev_ld, DEVICE)
            base_margin = dref_margin(model, dref, DEVICE)
            # one reference-set backward for s_dir
            g_ref = None
            g_keys = None
            model.zero_grad(set_to_none=True)
            for xb, yb, _ in dref:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DEVICE == "cuda"):
                    l = nn.functional.cross_entropy(model(xb), yb)
                (l / len(dref)).backward()
            g_keys = [n for n, p in model.named_parameters()
                      if p.grad is not None]
            g_keys_set = set(g_keys)
            assert g_ref.numel() > 0 and len(g_keys) > 0, "empty ref gradient"
            assert len(ev_ld) > 0 and len(dref) > 0, \
                f"cached loaders empty: eval={len(ev_ld)} dref={len(dref)}"
            log("d1", f"ckpt{ck['step']}: g_ref {g_ref.numel()} elems | "
                      f"eval batches {len(ev_ld)} | base_loss {base_loss:.4f}")
            g_ref = flat_cat([p.grad.detach().clone()
                              for p in model.parameters()
                              if p.grad is not None]).float()
            model.zero_grad(set_to_none=True)
            prev = measure(model, dref, DEVICE, srm, snm, seed=0)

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
                g = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                     if p.grad is not None}

                # ---- probe 1: SGD tentative -> C ----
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
                dsgd = [p.detach() - ps0[n] for n, p in model.named_parameters()]
                n_sgd = float(torch.sqrt(sum((x ** 2).sum() for x in dsgd)))
                restore(model, opt, ps0, st0)

                # ---- probe 2: AdamW tentative -> C' + margin ----
                ps1, st1 = snapshot(model, opt)
                opt.step()
                dadam = [p.detach() - ps1[n] for n, p in model.named_parameters()]
                n_adam = float(torch.sqrt(sum((x ** 2).sum() for x in dadam)))
                cur2 = measure(model, dref, DEVICE, srm, snm, seed=0)
                d2 = drift(prev, cur2)
                torch.manual_seed(0)
                z_new2, _, _, _ = collect_representations(model, t2c, DEVICE)
                R2 = compute_R_old_new(z_new2[:, srm], cur2)
                C2 = compute_C(d2, R2, v_old, tau=0.05)
                margin_after = dref_margin(model, dref, DEVICE)
                restore(model, opt, ps1, st1)

                # ---- functional: dL for each displacement ----
                ps2, st2 = snapshot(model, opt)
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in g:
                            p.add_(-LR * g[n])
                dL_sgd = mean_loss(model, ev_ld, DEVICE) - base_loss
                restore(model, opt, ps2, st2)
                ps3, st3 = snapshot(model, opt)
                opt.step()
                dL_adam = mean_loss(model, ev_ld, DEVICE) - base_loss
                restore(model, opt, ps3, st3)

                # s_dir over the SAME parameter set as g_ref (beta has no grad)
                d_sel = [dadam_i for (name_i, _), dadam_i in
                         zip(model.named_parameters(), dadam) if name_i in g_keys_set]
                s_dir = float(torch.dot(g_ref, flat_cat(d_sel)).item())
                rows.append({
                    "champion": seed, "ckpt": ck["step"], "cand": j,
                    "frac_old": f,
                    "C_sgd": round(float(C1["c_scalar"]), 5),
                    "C_adam": round(float(C2["c_scalar"]), 5),
                    "dmu_r_sgd": round(float(d1["r"]["d_mu"]), 5),
                    "dmu_n_sgd": round(float(d1["n"]["d_mu"]), 5),
                    "dmu_r_adam": round(float(d2["r"]["d_mu"]), 5),
                    "dmu_n_adam": round(float(d2["n"]["d_mu"]), 5),
                    "delta_margin": round(margin_after - base_margin, 5),
                    "norm_sgd": round(n_sgd, 6), "norm_adam": round(n_adam, 6),
                    "s_dir": round(s_dir, 6),
                    "dL_sgd": round(float(dL_sgd), 6),
                    "dL_adam": round(float(dL_adam), 6),
                })
                if (j + 1) % 10 == 0:
                    log("d1", f"  ckpt{ck['step']} cand {j+1}/30")
            json.dump(rows, open(rows_out, "w"), ensure_ascii=False)
        log("d1", f"champion {seed} done ({time.time()-t0:.0f}s, "
                 f"{len(rows)} rows total)")

    # ---- aggregate ----
    if not rows:
        json.dump({"n_rows": 0, "error": "no rows produced (check trajectory "
                                           "batch count)"},
                  open(os.path.join(STAGE1, "path_alignment.json"), "w"),
                  ensure_ascii=False, indent=1)
        log("d1", "no rows produced; empty output written")
        return
    harm_a = (np.array([r["dL_adam"] for r in rows]) > HARM_TOL).astype(int)
    harm_s = (np.array([r["dL_sgd"] for r in rows]) > HARM_TOL).astype(int)
    out = {"n_rows": len(rows),
           "pre_registered_harm_label": f"dL_adam > +{HARM_TOL} (primary); "
                                        f"dL_sgd > +{HARM_TOL} (secondary)",
           "harm_counts": {"dL_adam": int(harm_a.sum()),
                           "dL_sgd": int(harm_s.sum())},
           "labels": {}, "signals": {}, "Cprime_vs_C": None}
    for labname, lab in (("dL_adam", harm_a), ("dL_sgd", harm_s)):
        lab_ok = lab.sum() > 0 and lab.sum() < len(lab)
        sig = {}
        for name, key in (("C_sgd", "C_sgd"), ("C_adam", "C_adam"),
                          ("dmu_r_sgd", "dmu_r_sgd"),
                          ("dmu_n_sgd", "dmu_n_sgd"),
                          ("dmu_r_adam", "dmu_r_adam"),
                          ("dmu_n_adam", "dmu_n_adam"),
                          ("delta_margin", "delta_margin"),
                          ("s_dir", "s_dir")):
            s = np.array([r[key] for r in rows])
            auc, lo, hi = bootstrap_auc(lab, s) if lab_ok else (None, None, None)
            sig[name] = {"AUC": auc, "CI95": [lo, hi]}
        out["labels"][labname] = {"n_harmful": int(lab.sum()), "signals": sig}
    if harm_a.sum() > 0 and harm_a.sum() < len(harm_a):
        c_adam = np.array([r["C_adam"] for r in rows])
        c_sgd = np.array([r["C_sgd"] for r in rows])
        lo, hi = bootstrap_auc_diff(harm_a, c_adam, c_sgd)
        out["Cprime_vs_C"] = {"auc_adam": out["labels"]["dL_adam"]["signals"]["C_adam"]["AUC"],
                              "auc_sgd": out["labels"]["dL_adam"]["signals"]["C_sgd"]["AUC"],
                              "diff_CI95": [lo, hi],
                              "rule": "路径错配成立：AUC(C') >= AUC(C)+0.1 且 CI 不跨 0"}
        out["Cprime_vs_C"]["verdict"] = bool(
            out["Cprime_vs_C"]["auc_adam"] is not None and
            out["Cprime_vs_C"]["auc_sgd"] is not None and
            out["Cprime_vs_C"]["auc_adam"] >= out["Cprime_vs_C"]["auc_sgd"] + 0.1
            and lo is not None and lo > 0)
    out["dL_distribution"] = {
        "dL_adam": {"min": float(np.min([r["dL_adam"] for r in rows])),
                    "max": float(np.max([r["dL_adam"] for r in rows])),
                    "mean": float(np.mean([r["dL_adam"] for r in rows]))},
        "dL_sgd": {"min": float(np.min([r["dL_sgd"] for r in rows])),
                   "max": float(np.max([r["dL_sgd"] for r in rows])),
                   "mean": float(np.mean([r["dL_sgd"] for r in rows]))}}
    json.dump(out, open(os.path.join(STAGE1, "path_alignment.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d1", f"wrote path_alignment.json | harm counts "
              f"{out['harm_counts']} | C'vsC verdict "
              f"{out['Cprime_vs_C'] and out['Cprime_vs_C']['verdict']}")


if __name__ == "__main__":
    main()
