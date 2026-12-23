# -*- coding: utf-8 -*-
"""Stage-1 D2: directionality information test — analysis over d1_rows.json.

Compares discrimination of harm under the available AdamW displacement norms:
  magnitude metrics : d_mu_r / d_mu_n (both tentative forms)
  output-side       : delta_margin (logit classification margin change on ref)
  directional       : s_dir = <grad L_ref, delta_adam>  (HIGHER info cost —
                      one full reference-set backward per checkpoint; kept as
                      a diagnostic reference only)
Reports AUC + bootstrap 95% CI per metric for both pre-registered labels
(primary dL_adam > +0.005, secondary dL_sgd > +0.005), norm-tercile
stratification (comparable ||delta||), and norm/metric correlations.
Rule ② (pre-registered): s_dir AUC >= 0.8 -> directionality established.

Output: outputs/remediation_v2/decisive/stage1/directional.json

    python -X utf8 scripts/stage1_d2.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_common import STAGE1, bootstrap_auc, log

HARM_TOL = 0.005
METRICS = ("dmu_r_sgd", "dmu_n_sgd", "dmu_r_adam", "dmu_n_adam",
           "delta_margin", "s_dir")


def main():
    rows_p = os.path.join(STAGE1, "d1_rows.json")
    assert os.path.exists(rows_p), "d1_rows.json missing (D1 must run first)"
    rows = json.load(open(rows_p, encoding="utf-8"))
    assert len(rows) > 0, "d1_rows.json is empty"
    log("d2", f"loaded {len(rows)} candidate rows")
    norms = np.array([r["norm_adam"] for r in rows])
    terc = np.quantile(norms, [1 / 3, 2 / 3])
    strata = np.digitize(norms, terc)   # 0/1/2

    out = {"n": len(rows), "harm_tol": HARM_TOL, "labels": {}}
    for lab_name, key in (("dL_adam", "dL_adam"), ("dL_sgd", "dL_sgd")):
        y = (np.array([r[key] for r in rows]) > HARM_TOL).astype(int)
        lab = {"n_harmful": int(y.sum()), "metrics": {}}
        for m in METRICS + ("norm_adam",):
            s = np.array([r[m] for r in rows])
            auc, lo, hi = bootstrap_auc(y, s) if 0 < y.sum() < len(y) else (None, None, None)
            per_stratum = {}
            for st in (0, 1, 2):
                mask = strata == st
                if y[mask].sum() > 0 and y[mask].sum() < mask.sum() and mask.sum() >= 10:
                    a2, l2, h2 = bootstrap_auc(y[mask], s[mask])
                else:
                    a2, l2, h2 = None, None, None
                per_stratum[f"tercile{st}"] = {"n": int(mask.sum()), "AUC": a2,
                                               "CI95": [l2, h2]}
            sp = stats.spearmanr(s, np.array([r[key] for r in rows]))
            lab["metrics"][m] = {"AUC": auc, "CI95": [lo, hi],
                                 "spearman_dL": {"rho": round(float(sp.statistic), 4),
                                                 "p": f"{sp.pvalue:.3g}"},
                                 "per_norm_tercile": per_stratum}
        out["labels"][lab_name] = lab
    sdir_auc = out["labels"]["dL_adam"]["metrics"]["s_dir"]["AUC"]
    out["verdict_rule2"] = {
        "s_dir_AUC": sdir_auc,
        "passed": bool(sdir_auc is not None and sdir_auc >= 0.8),
        "rule": "方向性补足成立：s_dir AUC >= 0.8（预注册）",
        "info_cost_note": "s_dir 需要参考集完整反向（每检查点一次），信息成本"
                          "高于现有信号，仅作诊断参照。"}
    json.dump(out, open(os.path.join(STAGE1, "directional.json"), "w"),
              ensure_ascii=False, indent=1)
    log("d2", f"wrote directional.json | s_dir AUC(dL_adam) = {sdir_auc} "
              f"| rule2 passed = {out['verdict_rule2']['passed']}")


if __name__ == "__main__":
    main()
