"""Sleep-EDF full pipeline (cross-domain testbed): preprocess -> 5-class
sleep-stage RSNN baseline -> RC1 (S_r/S_n on the Sleep-EDF champion) ->
RC2 (domain-incremental by subject group, anchored, 3 conditions).
Phases write .done markers and are skipped on rerun.

    python -X utf8 experiments/sleep_main.py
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

CODE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

from eeg_cl.data import sleep as sleep_data  # noqa: E402
from eeg_cl.data.collate import collate_fn  # noqa: E402
from eeg_cl.data.encoding import encode_batch  # noqa: E402
from eeg_cl.models.rsnn import RSNN  # noqa: E402

OUT = os.path.join(CODE, "outputs", "sleep_main")
os.makedirs(OUT, exist_ok=True)
WINDOW = 7680
POOL = 16
ALL = [f"SC{i:04d}" for i in range(4001, 4080)] + [f"ST{i:04d}" for i in range(7011, 7030)]
ALL = ALL[:80]
SEED_OLD = ALL[:30]
SEED_TASKS = [ALL[30:45], ALL[45:60], ALL[60:75]]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mark(p):
    open(os.path.join(OUT, f"{p}.done"), "w").write("ok")


def done(p):
    return os.path.exists(os.path.join(OUT, f"{p}.done"))


class TrialSet(Dataset):
    def __init__(self, index, npz_dir=None, n_per_class=400, seed=0):
        rng = np.random.default_rng(seed)
        sel = []
        for c in np.unique(index["labels"]):
            idx = np.where(index["labels"] == c)[0]
            sel.append(rng.choice(idx, min(n_per_class, len(idx)), replace=False))
        sel = np.concatenate(sel)
        rng.shuffle(sel)
        self.i = {k: v[sel] for k, v in index.items()}

    def __len__(self):
        return len(self.i["labels"])

    def __getitem__(self, k):
        x = torch.from_numpy(np.load(self.i["files"][k] + ".npy")).float()
        return {"x": x.reshape(1, -1) if x.dim() == 1 else x, "y": int(self.i["labels"][k]), "patient": str(self.i["patients"][k])}


COLL = functools.partial(collate_fn, encode="none", pool=1, delta=0.3, max_rate=0.5)


@torch.no_grad()
def ovr_auc(model, loader):
    model.eval()
    ys, ps = [], []
    for xb, yb, _ in loader:
        xb = xb.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(xb)
        ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
        ys.append(yb.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2, 3, 4]))


def train_epochs(model, loader, epochs, lr=8e-4, tag=""):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.3)
    model.train()
    for ep in range(1, epochs + 1):
        tl, n = 0.0, 0
        for xb, yb, _ in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item() * yb.size(0); n += yb.size(0)
        print(f"    [{tag}] ep{ep} loss {tl / max(1, n):.4f}", flush=True)


def p1_preprocess():
    sleep_data.preprocess(max_subjects=80)
    mark("p1")


def p2_baseline():
    idx = sleep_data.epoch_index(subjects=SEED_OLD)
    tr = TrialSet(idx, n_per_class=150, seed=1)
    ld = DataLoader(tr, batch_size=32, shuffle=True, num_workers=2,
                    pin_memory=True, collate_fn=COLL)
    model = RSNN(n_in=1, n_hidden=256, n_out=5, slope=10.0,
                 bptt_chunk=16).to(DEVICE)
    train_epochs(model, ld, epochs=8, lr=8e-4, tag="sleep-base")
    torch.save(model.state_dict(), os.path.join(OUT, "seed_champion.pt"))
    json.dump({"n_train": len(tr)}, open(os.path.join(OUT, "baseline.json"), "w"))
    mark("p2")
    return model


def _collect_z(model, loader):
    zs, ys = [], []
    with torch.no_grad():
        for xb, yb, _ in loader:
            xb = xb.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                _, st = model(xb, return_states=True)
            zs.append(st["spk"].float().mean(2).cpu())
            ys.append(yb.numpy())
    return torch.cat(zs).numpy(), np.concatenate(ys)


def p3_rc1():
    from eeg_cl.state.contribution import combined_rank
    model = RSNN(n_in=1, n_hidden=256, n_out=5, slope=10.0).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(OUT, "seed_champion.pt"), map_location=DEVICE))
    model.eval()
    idx = sleep_data.epoch_index(subjects=SEED_OLD)
    ref = TrialSet(idx, n_per_class=100, seed=7)
    ld = DataLoader(ref, batch_size=128, shuffle=False, num_workers=2,
                    pin_memory=True, collate_fn=COLL)
    y = None
    probs0, zs = [], []
    with torch.no_grad():
        for xb, yb, _ in ld:
            xb = xb.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits, st = model(xb, return_states=True)
            probs0.append(torch.softmax(logits.float(), 1).cpu().numpy())
            zs.append(st["spk"].float().mean(2).cpu())
            y = yb.numpy() if y is None else np.concatenate([y, yb.numpy()])
    P0 = np.concatenate(probs0)
    base = float(roc_auc_score(y, P0, multi_class="ovr", average="macro", labels=[0, 1, 2, 3, 4]))
    R = np.zeros(256)
    for j in range(256):
        mask = torch.ones(256, device=DEVICE); mask[j] = 0
        ps = []
        with torch.no_grad():
            for xb, _, _ in ld:
                xb = xb.to(DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    logits = model(xb, ablate_mask=mask)
                ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
        R[j] = base - float(roc_auc_score(y, np.concatenate(ps), multi_class="ovr", average="macro", labels=[0, 1, 2, 3, 4]))
        if j % 64 == 0:
            print(f"    rc1 {j}/256", flush=True)
    # geometry contribution (3-class J_sep via SW/SB)
    from eeg_cl.state.geometry import class_geometry
    z = torch.cat(zs).numpy()
    gj = np.zeros(256)
    g0 = class_geometry(z, y)["J_sep"]
    for j in range(256):
        m2 = np.ones(256, bool); m2[j] = False
        gj[j] = g0 - class_geometry(z[:, m2], y)["J_sep"]
    Rc = combined_rank(R, gj)
    sr = np.where(Rc >= np.quantile(Rc, 0.75))[0]
    # exact linear-readout validation (3-class OvR macro AUC)
    W = model.fc_out.weight.detach().float()
    zz = torch.from_numpy(z).float().to(DEVICE)
    def auc_zero(cols):
        m = torch.ones(256, device=DEVICE); m[cols] = 0
        return float(roc_auc_score(y, torch.softmax((zz * m) @ W.T, 1).cpu().numpy(),
                                   multi_class="ovr", average="macro", labels=[0, 1, 2, 3, 4]))
    d_sr = base - auc_zero(sr)
    rng = np.random.default_rng(7)
    null = np.array([base - auc_zero(rng.choice(256, len(sr), replace=False)) for _ in range(1000)])
    zscore = float((d_sr - null.mean()) / (null.std() + 1e-9))
    json.dump({"base_auc": base, "R": R.tolist(), "R_geo": gj.tolist(), "R_comb": Rc.tolist(),
               "sr": sr.tolist(), "d_sr": d_sr, "z": zscore,
               "p": float((null >= d_sr).mean())},
              open(os.path.join(OUT, "rc1.json"), "w"))
    print(f"    SEED rc1: base {base:.4f} | S_r {len(sr)} | z {zscore:.2f}", flush=True)
    mark("p3")


def p4_rc2():
    from eeg_cl.continual.diagnostics import natural_variability
    from eeg_cl.continual.plasticity import compute_fisher, plasticity_gain, apply_masked_step
    from eeg_cl.continual.conflict import compute_C, compute_R_old_new
    from eeg_cl.continual.diagnostics import drift, measure
    model = RSNN(n_in=1, n_hidden=256, n_out=5, slope=10.0, bptt_chunk=16).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(OUT, "seed_champion.pt"), map_location=DEVICE))
    rc1 = json.load(open(os.path.join(OUT, "rc1.json")))
    sr_mask = np.zeros(256, bool); sr_mask[rc1["sr"]] = True
    sn_mask = np.array(rc1["R_comb"]) <= np.quantile(rc1["R_comb"], 0.25)
    dref_ld = DataLoader(TrialSet(sleep_data.epoch_index(subjects=SEED_OLD), n_per_class=250, seed=7),
                         batch_size=128, shuffle=False, num_workers=2, pin_memory=True, collate_fn=COLL)
    v_old = natural_variability(model, dref_ld, DEVICE, sr_mask, sn_mask)
    fisher = compute_fisher(model, dref_ld, DEVICE)
    idx_old = sleep_data.epoch_index(subjects=SEED_OLD)
    old_eval = DataLoader(TrialSet(idx_old, n_per_class=150, seed=99),
                          batch_size=128, shuffle=False, num_workers=2, pin_memory=True, collate_fn=COLL)
    old0 = ovr_auc(model, old_eval)
    results = {"old0": old0}
    for cond in ("finetune", "fixed_protect", "state_feedback"):
        model.load_state_dict(torch.load(os.path.join(OUT, "seed_champion.pt"), map_location=DEVICE))
        aucs = {"old0": old0}
        prev = measure(model, dref_ld, DEVICE, sr_mask, sn_mask, seed=0)
        for gi, grp in enumerate(SEED_TASKS):
            ti = sleep_data.epoch_index(subjects=grp)
            tr = TrialSet(ti, n_per_class=500, seed=700 + gi)
            ev = TrialSet(ti, n_per_class=150, seed=900 + gi)
            old_anchor = TrialSet(idx_old, n_per_class=120, seed=778)
            trld = DataLoader(tr, batch_size=32, shuffle=True, num_workers=2,
                              pin_memory=True, collate_fn=COLL)
            anld = DataLoader(old_anchor, batch_size=32, shuffle=True, num_workers=2,
                              pin_memory=True, collate_fn=COLL)
            evld = DataLoader(ev, batch_size=128, shuffle=False, num_workers=2,
                              pin_memory=True, collate_fn=COLL)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
            model.train()
            P = None
            step = 0
            an_it = iter(anld)
            for ep in range(1, 7):
                for xb, yb, _ in trld:
                    try:
                        xa, ya, _ = next(an_it)
                    except StopIteration:
                        an_it = iter(anld); xa, ya, _ = next(an_it)
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    xa, ya = xa.to(DEVICE), ya.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                        loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05) \
                             + nn.functional.cross_entropy(model(xa), ya, label_smoothing=0.05)
                    loss.backward()
                    if cond == "state_feedback" and step % 25 == 0:
                        backup = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()}
                        with torch.no_grad():
                            for n_, p_ in model.named_parameters():
                                if p_.grad is not None:
                                    p_.add_(-1e-3 * p_.grad)
                        cur = measure(model, dref_ld, DEVICE, sr_mask, sn_mask, seed=0)
                        with torch.no_grad():
                            for n_, p_ in model.named_parameters():
                                p_.copy_(backup[n_])
                        d = drift(prev, cur)
                        C = compute_C(d, {"centre_cos": 1.0, "sub_overlap": 1.0}, v_old, tau=0.05)
                        P = plasticity_gain(fisher, C["c_scalar"], gamma=6.0, p_min=0.05,
                                            A_new={n_: p_.grad.detach().abs() for n_, p_ in
                                                   model.named_parameters() if p_.grad is not None},
                                            beta=0.3)
                        prev = cur
                    if cond == "finetune":
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    elif cond == "fixed_protect":
                        if P is None:
                            P = plasticity_gain(fisher, 1.0, gamma=6.0, p_min=0.05)
                        apply_masked_step(model, opt, P, clip_norm=1.0)
                    else:
                        if P is None:
                            P = plasticity_gain(fisher, 0.0, gamma=6.0, p_min=0.05)
                        apply_masked_step(model, opt, P, clip_norm=1.0)
                    step += 1
            aucs[f"G{gi}"] = ovr_auc(model, evld)
            aucs[f"old_after_G{gi}"] = ovr_auc(model, old_eval)
            print(f"  [{cond}] G{gi}: AUC {aucs[f'G{gi}']:.4f} | old {aucs[f'old_after_G{gi}']:.4f}",
                  flush=True)
        results[cond] = aucs
        json.dump(results, open(os.path.join(OUT, "rc2.json"), "w"), indent=1)
    mark("p4")


PHASES = [("p1", p1_preprocess), ("p2", p2_baseline), ("p3", p3_rc1), ("p4", p4_rc2)]


def main():
    for name, fn in PHASES:
        if done(name):
            print(f"skip {name}", flush=True)
            continue
        t0 = time.time()
        fn()
        print(f"[seed_main] {name} done in {time.time() - t0:.0f}s", flush=True)
    print("SEED PIPELINE DONE", flush=True)


if __name__ == "__main__":
    main()
