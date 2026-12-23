# -*- coding: utf-8 -*-
"""Figure 1: patient-level five-fold seizure-detection performance.

Single-model seeds (outputs/q1/e0_kfold.json) vs per-fold ensemble
(outputs/q1/e0_ensemble.json).
"""
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

BLUE, RED = "#4878CF", "#D65F5F"

ROOT = ".."
kfold = json.load(open(f"{ROOT}/outputs/q1/e0_kfold.json", encoding="utf-8"))
ens = json.load(open(f"{ROOT}/outputs/q1/e0_ensemble.json", encoding="utf-8"))

fig, ax = plt.subplots(figsize=(3.2, 2.4))
folds = np.arange(5)
single = np.array([[r["test_auc"] for r in kfold if r["fold"] == f] for f in range(5)])
ens_auc = np.array([e["ensemble_auc"] for e in ens])
single_mean = single.mean(axis=1)
for i in range(5):
    ax.scatter(np.full(3, i) + np.linspace(-0.07, 0.07, 3), single[i],
               s=9, color=BLUE, alpha=0.45, zorder=3, linewidths=0)
ax.plot(folds, single_mean, "-o", color=BLUE, ms=3.2, lw=1.0,
        label="Single (mean of 3 seeds)", zorder=4)
ax.plot(folds, ens_auc, "-s", color=RED, ms=3.2, lw=1.2,
        label="3-seed ensemble", zorder=4)
ax.set_ylim(0.5, 1.0)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xticks(folds)
ax.set_xticklabels(["F1", "F2", "F3", "F4", "F5"])
ax.set_ylabel("Test AUC")
ax.set_xlabel("Fold")
ax.set_title("Patient-level 5-fold CV", loc="left", fontweight="bold")
ax.annotate("0.854$\\pm$0.090", xy=(4, ens_auc[4]), xytext=(1.9, 0.955),
            fontsize=7.5, color=RED)
ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="white",
          handlelength=1.4, borderaxespad=0.1)
fig.tight_layout()
OUT_ROOT = os.environ.get("EEG_CL_OUTPUT_ROOT", "../outputs")
os.makedirs(f"{OUT_ROOT}/figures", exist_ok=True)
fig.savefig(f"{OUT_ROOT}/figures/fig_kfold.pdf")
print(f"saved {OUT_ROOT}/figures/fig_kfold.pdf (1-panel)")
