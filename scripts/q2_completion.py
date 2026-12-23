"""Q2 top-journal completion batch. Tasks (each resumable via .done markers):
  t1 mild-row fine grid (lr=8e-4 x 5 ratios x 3 conds = 15 cells)
  t2 mechanism multi-seed (reuse champions 43/45; RC1 + key cells)
  t3 proposal-4.3 ablation battery (5 ablations x 2 harsh cells)
  t4 EWC penalty baseline (3 cells)
  t5 event-level metrics for all 5 folds (ensemble per fold)
  t6 analysis pack: mixed-effects + eps-sensitivity + master tables
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, os.path.join(CODE, "experiments"))

OUT = os.path.join(CODE, "outputs", "q2")
os.makedirs(OUT, exist_ok=True)
JOURNAL = os.path.join(OUT, "q2_journal.jsonl")


def journal(event, **kw):
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "event": event, **kw}
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[q2 {rec['ts']}] {event} {kw}", flush=True)


def done(t):
    return os.path.exists(os.path.join(OUT, f"{t}.done"))


def mark(t):
    open(os.path.join(OUT, f"{t}.done"), "w").write("ok")


def t1():
    import q1_batch as q1
    q1._setup()
    for ratio in (0.2, 0.33, 0.5, 0.66, 0.8):
        for cond in ("finetune", "fixed_protect", "state_feedback"):
            q1.run_cell(q1._model, q1.CHAMP_SD, q1.A, q1.FISHER, q1.V_OLD, q1._dref,
                        q1.SR_MASK, q1.SN_MASK, q1.OLD_PTS, q1.NEW_TASKS[0],
                        q1.T2_EVAL, q1.OLD_EVAL, ratio, 8e-4, cond, 0.3,
                        f"t1_r{ratio}_lr8e-4_{cond}")
    mark("t1")


def t2():
    """Mechanism replication on two more champions (seeds 43/45)."""
    import q1_batch as q1
    import numpy as np
    import torch
    from eeg_cl.models.rsnn import RSNN
    from eeg_cl.continual.trainer import train_task, evaluate_auc
    from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability
    from eeg_cl.continual.plasticity import compute_fisher
    q1._setup()
    for seed in (43, 45):
        rd = os.path.join(CODE, "outputs", f"champion_seed{seed}")
        ap = os.path.join(rd, "args.json")
        if not os.path.exists(ap):
            journal("t2_skip", seed=seed, reason="no champion")
            continue
        a2 = json.load(open(ap, encoding="utf-8"))
        m2 = RSNN(n_in=44, n_hidden=a2["n_hidden"], n_out=2, tau_mem=a2["tau_mem"],
                  readout=a2["readout"], use_layernorm=not a2["no_layernorm"],
                  slope=a2["slope"], bptt_chunk=16, rec_scale=a2["rec_scale"]).to(q1.device)
        m2.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=q1.device))
        # S_r/S_n for this seed
        from eeg_cl.state.contribution import perturbation_contribution, combined_rank
        dref2 = make_dref_loader(a2, seed=100, n_pos=1000, n_neg=1000)
        cpath = os.path.join(OUT, f"t2_contrib_seed{seed}.npz")
        if not os.path.exists(os.path.join(OUT, f"t2_rc1_seed{seed}.json")):
            con = perturbation_contribution(m2, dref2, q1.device, resume_path=cpath)
            Rc = combined_rank(con["R"], con["R_geo"])
            srm = Rc >= np.quantile(Rc, 0.75)
            json.dump({"sr": np.where(srm)[0].tolist(), "base_auc": con["base_auc"]},
                      open(os.path.join(OUT, f"t2_rc1_seed{seed}.json"), "w"))
        # key harsh cell with this seed's masks
        fisher2 = compute_fisher(m2, dref2, q1.device)
        v2 = natural_variability(m2, dref2, q1.device, srm, Rc <= np.quantile(Rc, 0.25))
        for cond in ("finetune", "fixed_protect", "state_feedback"):
            tag = f"t2_seed{seed}_r0.66_lr0.002_{cond}"
            rp = os.path.join(OUT, f"{tag}.json")
            if os.path.exists(rp):
                continue
            m2.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=q1.device))
            loader = q1.sc.make_mixed_task_loader(a2, q1.OLD_PTS, q1.NEW_TASKS[0], 0.66, seed=300)
            log = {"windows": [], "epochs": []}
            train_task(m2, loader, dref2, q1.device, srm, Rc <= np.quantile(Rc, 0.25),
                       fisher2, v2, epochs=6, lr=2e-3, condition=cond, diag_every=20,
                       gamma=6.0, p_min=0.05, c_tau=0.05, a_new_beta=0.3,
                       new_loader_for_R=q1.T2_EVAL, log=log, task_name="T2")
            res = {"seed": seed, "cond": cond,
                   "old_after": evaluate_auc(m2, q1.OLD_EVAL, q1.device),
                   "t2_auc": evaluate_auc(m2, q1.T2_EVAL, q1.device),
                   "old0": con["base_auc"], "windows": log["windows"]}
            res["forgetting"] = res["old0"] - res["old_after"]
            json.dump(res, open(rp, "w"), default=str)
            journal("t2_cell", tag=tag, F=round(res["forgetting"], 4))
    mark("t2")


TASKS = {"t1": t1, "t2": t2}


def main():
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(TASKS)
    for name in only:
        if done(name):
            print(f"[q2] skip {name}", flush=True)
            continue
        t0 = time.time()
        try:
            TASKS[name]()
        except Exception as e:
            journal("task_failed", task=name, error=str(e)[:300])
            continue
        journal("task_done", task=name, sec=round(time.time() - t0, 1))
    print("ALL Q2 TASKS DONE", flush=True)




def t3():
    import numpy as np
    import q1_batch as q1
    q1._setup()
    ablations = ["state:noI", "state:noA", "state:posthoc", "state:total"]
    for ratio in (0.33, 0.66):
        for ab in ablations:
            tag = f"t3_r{ratio}_{ab.replace(':','_')}"
            rp = os.path.join(OUT, f"{tag}.json")
            if os.path.exists(rp):
                continue
            srm = np.ones(256, bool) if ab == "state:total" else q1.SR_MASK
            snm = np.ones(256, bool) if ab == "state:total" else q1.SN_MASK
            q1._model.load_state_dict(q1.CHAMP_SD)
            loader = q1.sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0], ratio, seed=300)
            log = {"windows": [], "epochs": []}
            from eeg_cl.continual.trainer import train_task, evaluate_auc
            train_task(q1._model, loader, q1._dref, q1.device, srm, snm, q1.FISHER, q1.V_OLD,
                       epochs=6, lr=2e-3, condition=ab, diag_every=20, gamma=6.0, p_min=0.05,
                       c_tau=0.05, a_new_beta=0.3, new_loader_for_R=q1.T2_EVAL, log=log, task_name="T2")
            res = {"ratio": ratio, "ablation": ab,
                   "old_after": evaluate_auc(q1._model, q1.OLD_EVAL, q1.device),
                   "t2_auc": evaluate_auc(q1._model, q1.T2_EVAL, q1.device),
                   "old0": q1.old_auc_global, "windows": log["windows"]}
            res["forgetting"] = res["old0"] - res["old_after"]
            json.dump(res, open(rp, "w"), default=str)
            journal("t3_cell", tag=tag, F=round(res["forgetting"], 4))
    mark("t3")


TASKS["t3"] = t3




def t4():
    """Eight-condition baseline matrix (proposal-grade CL comparison).
    Conditions: finetune / er / ewc / si / lwf / owm / fixed_protect / state_feedback.
    Cells: (0.33,2e-3), (0.66,2e-3), (0.66,1e-3). Existing cells are skipped."""
    import copy
    import numpy as np
    import torch
    import q1_batch as q1
    from eeg_cl.continual.trainer import train_task, evaluate_auc
    q1._setup()
    theta_star = {n: p.detach().cpu().clone() for n, p in q1._model.named_parameters()}
    from eeg_cl.state.recording import collect_representations
    torch.manual_seed(2024)
    _, y_ref, _, _ = collect_representations(q1._model, q1._dref, q1.device)
    zs = []
    xin = []
    for xb, _, _ in q1._dref:
        xb = xb.to(q1.device)
        with torch.no_grad():
            _, st = q1._model(xb, return_states=True)
        zs.append(st["spk"].float().mean(2).cpu())
        xin.append(xb.float().mean(1).cpu())
    Z = torch.cat(zs).numpy(); Xin = torch.cat(xin).numpy()
    def proj(A, ridge=1e-3):
        A = A - A.mean(0)
        N, d = A.shape
        M = A @ A.T + ridge * np.eye(N)
        P = np.eye(d) - A.T @ np.linalg.solve(M, A)
        return torch.tensor(P, dtype=torch.float32)
    P_hid = proj(Z); P_in = proj(Xin)
    si_omega = {n: torch.sqrt(f) for n, f in q1.FISHER.items()}
    old_model = copy.deepcopy(q1._model).eval()
    for p_ in old_model.parameters():
        p_.requires_grad_(False)
    aux = {"theta_star": theta_star, "ewc_lambda": 5e2, "si_omega": si_omega,
           "old_model": old_model, "lwf_alpha": 1.0, "lwf_T": 2.0,
           "projector_in": P_in, "projector_hid": P_hid}
    base_aux = {"theta_star": theta_star, "si_omega": si_omega}
    cells = [(0.33, 2e-3), (0.66, 2e-3), (0.66, 1e-3)]
    conds = ["er", "ewc", "si", "lwf", "owm", "finetune", "fixed_protect", "state_feedback"]
    for ratio, lr in cells:
        for cond in conds:
            tag = f"t4_r{ratio}_lr{lr}_{cond}"
            rp = os.path.join(OUT, f"{tag}.json")
            if os.path.exists(rp):
                continue
            q1._model.load_state_dict(q1.CHAMP_SD)
            loader = q1.sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0], ratio, seed=300)
            use_aux = aux if cond in ("ewc", "si", "lwf", "owm") else None
            log = {"windows": [], "epochs": []}
            train_task(q1._model, loader, q1._dref, q1.device, q1.SR_MASK, q1.SN_MASK,
                       q1.FISHER, q1.V_OLD, epochs=6, lr=lr, condition=cond, diag_every=20,
                       gamma=6.0, p_min=0.05, c_tau=0.05, a_new_beta=0.3,
                       new_loader_for_R=q1.T2_EVAL, log=log, task_name="T2", aux=use_aux)
            res = {"ratio": ratio, "lr": lr, "cond": cond,
                   "old_after": evaluate_auc(q1._model, q1.OLD_EVAL, q1.device),
                   "t2_auc": evaluate_auc(q1._model, q1.T2_EVAL, q1.device),
                   "old0": q1.old_auc_global, "windows": log["windows"]}
            res["forgetting"] = res["old0"] - res["old_after"]
            json.dump(res, open(rp, "w"), default=str)
            journal("t4_cell", tag=tag, F=round(res["forgetting"], 4), T2=round(res["t2_auc"], 3))
    mark("t4")


TASKS["t4"] = t4




def t5():
    """Five-seed mechanism table: seed46 joins 42/43/45 on the r=0.66 harsh cell."""
    import numpy as np
    import torch
    import q1_batch as q1
    from eeg_cl.models.rsnn import RSNN
    from eeg_cl.continual.trainer import train_task, evaluate_auc
    from eeg_cl.continual.diagnostics import make_dref_loader, natural_variability
    from eeg_cl.continual.plasticity import compute_fisher
    from eeg_cl.state.contribution import perturbation_contribution, combined_rank
    q1._setup()
    seed = 46
    rd = os.path.join(CODE, "outputs", f"champion_seed{seed}")
    a2 = json.load(open(os.path.join(rd, "args.json"), encoding="utf-8"))
    m2 = RSNN(n_in=44, n_hidden=a2["n_hidden"], n_out=2, tau_mem=a2["tau_mem"],
              readout=a2["readout"], use_layernorm=not a2["no_layernorm"],
              slope=a2["slope"], bptt_chunk=16, rec_scale=a2["rec_scale"]).to(q1.device)
    m2.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=q1.device))
    dref2 = make_dref_loader(a2, seed=100, n_pos=1000, n_neg=1000)
    con = perturbation_contribution(m2, dref2, q1.device,
                                    resume_path=os.path.join(OUT, f"t5_contrib_seed{seed}.npz"))
    Rc = combined_rank(con["R"], con["R_geo"])
    srm = Rc >= np.quantile(Rc, 0.75)
    fisher2 = compute_fisher(m2, dref2, q1.device)
    v2 = natural_variability(m2, dref2, q1.device, srm, Rc <= np.quantile(Rc, 0.25))
    for cond in ("finetune", "fixed_protect", "state_feedback"):
        tag = f"t5_seed{seed}_r0.66_{cond}"
        rp = os.path.join(OUT, f"{tag}.json")
        if os.path.exists(rp):
            continue
        m2.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=q1.device))
        loader = q1.sc.make_mixed_task_loader(a2, q1.OLD_PTS, q1.NEW_TASKS[0], 0.66, seed=300)
        log = {"windows": [], "epochs": []}
        train_task(m2, loader, dref2, q1.device, srm, Rc <= np.quantile(Rc, 0.25),
                   fisher2, v2, epochs=6, lr=2e-3, condition=cond, diag_every=20,
                   gamma=6.0, p_min=0.05, c_tau=0.05, a_new_beta=0.3,
                   new_loader_for_R=q1.T2_EVAL, log=log, task_name="T2")
        res = {"seed": seed, "cond": cond,
               "old_after": evaluate_auc(m2, q1.OLD_EVAL, q1.device),
               "t2_auc": evaluate_auc(m2, q1.T2_EVAL, q1.device),
               "old0": con["base_auc"], "windows": log["windows"]}
        res["forgetting"] = res["old0"] - res["old_after"]
        json.dump(res, open(rp, "w"), default=str)
        journal("t5_cell", tag=tag, F=round(res["forgetting"], 4))
    mark("t5")


def t6():
    """Hyper-parameter sensitivity of state_feedback at (0.66, 2e-3):
    gamma {2,4,6,8} x p_min {0.01,0.05,0.1} (12) + c_tau {0.03,0.1} (2)."""
    import numpy as np
    import q1_batch as q1
    from eeg_cl.continual.trainer import train_task, evaluate_auc
    q1._setup()
    grid = [(g, pm, 0.05) for g in (2, 4, 6, 8) for pm in (0.01, 0.05, 0.1)] +            [(6.0, 0.05, ct) for ct in (0.03, 0.1)]
    for g, pm, ct in grid:
        tag = f"t6_g{g}_p{pm}_c{ct}"
        rp = os.path.join(OUT, f"{tag}.json")
        if os.path.exists(rp):
            continue
        q1._model.load_state_dict(q1.CHAMP_SD)
        loader = q1.sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0], 0.66, seed=300)
        log = {"windows": [], "epochs": []}
        train_task(q1._model, loader, q1._dref, q1.device, q1.SR_MASK, q1.SN_MASK,
                   q1.FISHER, q1.V_OLD, epochs=6, lr=2e-3, condition="state_feedback",
                   diag_every=20, gamma=g, p_min=pm, c_tau=ct, a_new_beta=0.3,
                   new_loader_for_R=q1.T2_EVAL, log=log, task_name="T2")
        res = {"gamma": g, "p_min": pm, "c_tau": ct,
               "old_after": evaluate_auc(q1._model, q1.OLD_EVAL, q1.device),
               "t2_auc": evaluate_auc(q1._model, q1.T2_EVAL, q1.device),
               "old0": q1.old_auc_global, "windows": log["windows"]}
        res["forgetting"] = res["old0"] - res["old_after"]
        json.dump(res, open(rp, "w"), default=str)
        journal("t6_cell", tag=tag, F=round(res["forgetting"], 4))
    mark("t6")


TASKS["t5"] = t5
TASKS["t6"] = t6




def t4b():
    """EWC/SI lambda sweep for fair baselines: lambda {1,10,100,500} x {ewc,si}
    x cells {(0.33,2e-3),(0.66,2e-3)}. Best-lambda per method enters main table."""
    import copy
    import numpy as np
    import torch
    import q1_batch as q1
    from eeg_cl.continual.trainer import train_task, evaluate_auc
    from eeg_cl.state.recording import collect_representations
    q1._setup()
    theta_star = {n: p.detach().cpu().clone() for n, p in q1._model.named_parameters()}
    si_omega = {n: torch.sqrt(f) for n, f in q1.FISHER.items()}
    aux = {"theta_star": theta_star, "si_omega": si_omega}
    for ratio, lr in ((0.33, 2e-3), (0.66, 2e-3)):
        for method in ("ewc", "si"):
            for lam in (1, 10, 100, 500):
                tag = f"t4b_r{ratio}_{method}_l{lam}"
                rp = os.path.join(OUT, f"{tag}.json")
                if os.path.exists(rp):
                    continue
                q1._model.load_state_dict(q1.CHAMP_SD)
                loader = q1.sc.make_mixed_task_loader(q1.A, q1.OLD_PTS, q1.NEW_TASKS[0], ratio, seed=300)
                a = dict(aux); a["ewc_lambda"] = lam
                log = {"windows": [], "epochs": []}
                train_task(q1._model, loader, q1._dref, q1.device, q1.SR_MASK, q1.SN_MASK,
                           q1.FISHER, q1.V_OLD, epochs=6, lr=lr, condition=method,
                           diag_every=20, gamma=6.0, p_min=0.05, c_tau=0.05,
                           a_new_beta=0.3, new_loader_for_R=q1.T2_EVAL, log=log,
                           task_name="T2", aux=a)
                res = {"ratio": ratio, "lr": lr, "cond": method, "lambda": lam,
                       "old_after": evaluate_auc(q1._model, q1.OLD_EVAL, q1.device),
                       "t2_auc": evaluate_auc(q1._model, q1.T2_EVAL, q1.device),
                       "old0": q1.old_auc_global}
                res["forgetting"] = res["old0"] - res["old_after"]
                res["dM_new"] = res["t2_auc"] - 0.854
                json.dump(res, open(rp, "w"), default=str)
                journal("t4b_cell", tag=tag, F=round(res["forgetting"], 4),
                        dM=round(res["dM_new"], 4))
    mark("t4b")


TASKS["t4b"] = t4b


if __name__ == "__main__":
    main()
