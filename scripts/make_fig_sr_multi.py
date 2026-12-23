# -*- coding: utf-8 -*-
"""Figure 3: state-importance multi-panel figure.

(a) readout-masking null distribution with the observed S_r (Z = 16.2) and
S_n effects; (b) independent linear-probe decoding AUCs; (c) five-seed S_r
identity pairwise Jaccard matrix (data: state_rc1_validation/ and
rc1_multiseed/ result artifacts).
"""
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "0.85",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
})

BLUE, RED, GRAY = "#4878CF", "#D65F5F", "#8c8c8c"
ROOT = ".."

val = np.load(f"{ROOT}/outputs/state_rc1_validation/real_null_dist.npz")
null = val["null"]
d_sr = float(val["d_sr"])
sr42 = set(int(i) for i in val["sr"])

# ---- reconstruct S_r for seeds 43-46 and validate against reported jaccard vs 42 ----
sets = {42: sr42}
reported = {}
for s in (43, 44, 45, 46):
    c = np.load(f"{ROOT}/outputs/rc1_multiseed/contrib_seed{s}.npz")
    R, Rg = c["R"], c["R_geo"]
    rbar = 0.5 * (np.argsort(np.argsort(R)) + np.argsort(np.argsort(Rg)))
    meta = json.load(open(f"{ROOT}/outputs/rc1_multiseed/result_seed{s}.json", encoding="utf-8"))
    n_sr = int(meta["n_sr"])
    sets[s] = set(int(i) for i in np.argsort(-rbar)[:n_sr])
    reported[s] = meta["sr_jaccard_vs_42"]

def jacc(a, b):
    return len(a & b) / len(a | b)

print("validation (recomputed vs reported jaccard vs seed42):")
for s in (43, 44, 45, 46):
    print(f"  seed{s}: {jacc(sets[s], sr42):.5f} vs reported {reported[s]:.5f}")

seeds = [42, 43, 45, 46, 44]
J = np.array([[jacc(sets[a], sets[b]) for b in seeds] for a in seeds])

fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.3))

# ---------- Panel (a): readout null distribution ----------
ax = axes[0]
ax.hist(null, bins=40, color=BLUE, alpha=0.75, edgecolor="white", lw=0.4)
z_sr = (d_sr - null.mean()) / null.std()
ax.axvline(d_sr, color=RED, lw=1.4)
ax.axvline(0.0, color=GRAY, lw=1.2, ls="--")
ax.annotate(f"$S_r$ ablation\n$z$ = {z_sr:.1f}", xy=(d_sr, ax.get_ylim()[1] * 0.97),
            xytext=(d_sr - 0.030, ax.get_ylim()[1] * 0.80), fontsize=7, color=RED,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=RED))
ax.text(0.032, ax.get_ylim()[1] * 0.5, "$S_n$ ablation ($z$ = $-$0.6)", fontsize=7,
        color=GRAY, rotation=90, va="center", ha="center")
ax.set_xlabel("Readout $\\Delta$AUC of random groups")
ax.set_ylabel("Count (of 1000)")
ax.set_title("(a) Readout-decomposition null", loc="left", fontweight="bold")

# ---------- Panel (b): independent probe decode AUC ----------
ax = axes[1]
names = ["$S_r$", "Full\nstate", "Random\nsubset", "$S_n$"]
vals = [0.805, 0.782, 0.767, 0.681]
errs = [0, 0, 0.027, 0]
colors = [RED, GRAY, BLUE, "#9ECAE1"]
bars = ax.bar(range(4), vals, yerr=errs, color=colors, width=0.62,
              error_kw=dict(lw=0.9, capsize=2.5, ecolor="0.3"), zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + (0.012 if i != 2 else 0.042), f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(range(4))
ax.set_xticklabels(names, fontsize=7.5)
ax.set_ylim(0.6, 0.9)
ax.set_yticks([0.6, 0.7, 0.8, 0.9])
ax.set_ylabel("Probe decode AUC")
ax.set_title("(b) Independent linear probe", loc="left", fontweight="bold")

fig.suptitle("Functional differentiation of the state structure",
             fontsize=8.5, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.88])
OUT_ROOT = os.environ.get("EEG_CL_OUTPUT_ROOT", "../outputs")
os.makedirs(f"{OUT_ROOT}/figures", exist_ok=True)
fig.savefig(f"{OUT_ROOT}/figures/fig_sr.pdf")
fig.savefig(f"{OUT_ROOT}/fig_sr_multi_preview.png", dpi=200)
print(f"saved {OUT_ROOT}/figures/fig_sr.pdf")
