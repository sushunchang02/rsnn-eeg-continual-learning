"""Continual-learning trainer with the state-feedback inner loop.

Closed loop per the proposal (eq. 58):
    theta -> tentative update -> (D_r, D_n) on D_ref -> C -> P -> masked update

Audit fixes applied:
  * tentative update (eq. 39-41) is real: gradient g is taken at theta, a
    tentative step theta* = theta - eta*g is applied, drift is measured under
    theta*, theta is restored, and the masked update uses P computed from the
    theta* measurement.
  * A_new (eq. 53/56): the current batch's |grad| feeds P so new-task-relevant
    synapses keep plasticity.
  * aligned logging: c_scalar of window t is paired with old-task AUC measured
    at window t+1 (anti-misalignment, audit RC2-3).

Conditions (proposal 4.3): finetune / fixed_protect / state_feedback.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..state.recording import collect_representations
from .conflict import compute_C, compute_R_old_new
from .diagnostics import drift, measure
from .plasticity import apply_masked_step, plasticity_gain


def _auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if np.unique(y).size > 1 else float("nan")


def evaluate_auc(model, loader, device, seed=0):
    torch.manual_seed(seed)
    _, y, probs, _ = collect_representations(model, loader, device)
    return _auc(y, probs)


def train_task(model, task_loader, dref_loader, device, sr_mask, sn_mask, fisher,
               v_old, epochs=3, lr=8e-4, condition="state_feedback",
               diag_every=20, gamma=6.0, p_min=0.05, c_tau=0.05, a_new_beta=0.5,
               tentative=True, new_loader_for_R=None, log=None, task_name="T",
               aux=None):
    """``aux`` carries baseline hyper-parameters:
    {"theta_star": {...}, "ewc_lambda": f, "si_omega": {...}, "old_model": nn.Module,
     "lwf_alpha": f, "lwf_T": f, "projector_in": (44,44), "projector_hid": (256,256)}
    Conditions: finetune / er (P=1, caller passes mixed loader) / ewc / si / lwf /
    owm / fixed_protect / state_feedback / state:* ablations."""
    if log is None:
        log = {"windows": [], "epochs": []}
    if aux is None:
        aux = {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    model.train()

    prev_meas = measure(model, dref_loader, device, sr_mask, sn_mask, seed=0)
    P = None
    pending = None   # previous window's C/drift, paired with the next measurement's old AUC
    step = 0
    for ep in range(1, epochs + 1):
        ep_loss, ep_n = 0.0, 0
        for xb, yb, _ in task_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(xb)
                loss = torch.nn.functional.cross_entropy(logits, yb, label_smoothing=0.05)
                if condition in ("ewc", "si") and aux.get("theta_star") is not None:
                    lam = float(aux.get("ewc_lambda", 1e3))
                    wt = fisher if condition == "ewc" else aux.get("si_omega", fisher)
                    pen = logits.new_zeros(())
                    for n_, p_ in model.named_parameters():
                        ts = aux["theta_star"].get(n_)
                        w = wt.get(n_)
                        if ts is not None and w is not None:
                            pen = pen + (w.to(device) * (p_ - ts.to(device)) ** 2).sum()
                    loss = loss + 0.5 * lam * pen
                elif condition == "lwf" and aux.get("old_model") is not None:
                    T = float(aux.get("lwf_T", 2.0))
                    al = float(aux.get("lwf_alpha", 1.0))
                    with torch.no_grad():
                        po = torch.softmax(aux["old_model"](xb).float() / T, 1)
                    pc = torch.log_softmax(logits.float() / T, 1)
                    loss = loss + al * T * T * torch.nn.functional.kl_div(
                        pc, po, reduction="batchmean")
            loss.backward()
            if condition == "owm":
                Pin, Ph = aux.get("projector_in"), aux.get("projector_hid")
                with torch.no_grad():
                    for n_, p_ in model.named_parameters():
                        if p_.grad is None:
                            continue
                        if n_ == "W_in.weight" and Pin is not None:
                            p_.grad.copy_(p_.grad @ Pin.to(device))
                        elif n_ == "W_rec.weight" and Ph is not None:
                            p_.grad.copy_(p_.grad @ Ph.to(device))
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                     if p.grad is not None}

            if condition.startswith("state") and step % diag_every == 0:
                backup = {n: p.detach().clone() for n, p in model.named_parameters()}
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in grads:
                            p.add_(-lr * grads[n])               # tentative theta* (eq. 39)
                cur = measure(model, dref_loader, device, sr_mask, sn_mask, seed=0)
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        p.copy_(backup[n])                   # restore theta
                d = drift(prev_meas, cur)
                if new_loader_for_R is not None:
                    torch.manual_seed(0)
                    z_new, _, _, _ = collect_representations(model, new_loader_for_R, device)
                    R = compute_R_old_new(z_new[:, sr_mask], cur)
                else:
                    R = {"centre_cos": 1.0, "sub_overlap": 1.0}
                C = compute_C(d, R, v_old, tau=c_tau)
                ablate = condition.split(":", 1)[1] if condition.startswith("state:") else ""
                if ablate == "noI":            # remove I_theta_old from P
                    P = plasticity_gain({n: torch.ones_like(f) for n, f in fisher.items()},
                                        C["c_scalar"], gamma=0.0, p_min=p_min,
                                        A_new={n: g.abs() for n, g in grads.items()},
                                        beta=a_new_beta)
                elif ablate == "noA":          # remove A_theta_new from P
                    P = plasticity_gain(fisher, C["c_scalar"], gamma=gamma, p_min=p_min,
                                        A_new=None, beta=0.0)
                elif ablate == "posthoc":      # measure only; never modulate
                    P = None
                else:
                    P = plasticity_gain(fisher, C["c_scalar"], gamma=gamma, p_min=p_min,
                                        A_new={n: g.abs() for n, g in grads.items()},
                                        beta=a_new_beta)
                # aligned logging: previous window's conflict vs current old AUC
                if pending is not None:
                    rec = dict(pending)
                    rec.update({"task": task_name, "epoch": ep, "step": step,
                                "old_auc": _auc(cur["y"], cur["probs"])})
                    log["windows"].append(rec)
                pending = {"d_mu_r": d["r"]["d_mu"], "d_sig_r": d["r"]["d_sig"],
                           "d_sub_r": d["r"]["d_sub"], "d_mu_n": d["n"]["d_mu"],
                           "c_scalar": C["c_scalar"], "R_centre_cos": R["centre_cos"],
                           "p_mean": float(torch.stack([v.mean() for v in P.values()]).mean()) if P is not None else 1.0}
                prev_meas = cur

            if condition in ("finetune", "state:posthoc", "ewc", "si", "lwf", "owm", "er"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            elif condition == "fixed_protect":
                if P is None:
                    P = plasticity_gain(fisher, 1.0, gamma=gamma, p_min=p_min)
                apply_masked_step(model, optimizer, P, clip_norm=1.0)
            else:
                if P is None:
                    P = plasticity_gain(fisher, 0.0, gamma=gamma, p_min=p_min)
                apply_masked_step(model, optimizer, P, clip_norm=1.0)
            ep_loss += loss.item() * yb.size(0)
            ep_n += yb.size(0)
            step += 1

        old_auc = evaluate_auc(model, dref_loader, device)
        log["epochs"].append({"task": task_name, "epoch": ep,
                              "loss": ep_loss / max(1, ep_n), "old_auc": old_auc})
        print(f"    [{task_name}|{condition}] epoch {ep} loss {ep_loss / max(1, ep_n):.4f} "
              f"old AUC {old_auc:.4f}", flush=True)
    return log
