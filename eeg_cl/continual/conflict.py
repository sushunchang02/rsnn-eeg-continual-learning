"""Multi-dimensional knowledge-conflict representation C (proposal eq. 49-50).

C = g_xi(D_r, R_old,new, V_old):
  D_r        task-relevant drift on S_r (centre / covariance / subspace)
  R_old,new  relationship between new-task states and old states on S_r
  V_old      natural fluctuation floors of each metric

Forgetting F NEVER enters C — F is only an external validation target
(anti-circularity, proposal eq. 51). C is kept as a feature vector; a scalar
signal-to-noise drift gain c_scalar drives the plasticity feedback.
"""

from __future__ import annotations

import numpy as np

from ..state.recording import collect_representations


def compute_R_old_new(z_new, before, sub_dim=5):
    """State-space relationship between new-task activity and old S_r (eq. 49).

    ``z_new`` must already be restricted to the S_r columns by the caller.
    Returns centre cosine distance proxy and top-subspace overlap.
    """
    sr = before["r"]
    mu_new = z_new.mean(axis=0)
    num = float(mu_new @ sr["mu"])
    den = float(np.linalg.norm(mu_new) * np.linalg.norm(sr["mu"]) + 1e-9)
    centre_cos = num / den
    zc = z_new - mu_new
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    V_new = vt[:sub_dim].T
    sub_overlap = float(np.linalg.norm(sr["V"].T @ V_new, "fro") ** 2 / sub_dim)
    return {"centre_cos": centre_cos, "sub_overlap": sub_overlap}


def compute_C(drift_rn, R_old_new, v_old, tau=0.05, eps=1e-9):
    """Conflict features + scalar drift gain, c_scalar = tanh(d_mu_r / tau).

    ``tau`` is the typical real-drift scale (NOT the noise floor): c_scalar is
    bounded in [0, 1) so the plasticity gain stays in its meaningful range
    instead of saturating at the encoding-noise ratio.
    """
    dr = drift_rn["r"]
    v_r = v_old["r"]
    c_scalar = float(np.tanh(dr["d_mu"] / (float(tau) + eps)))
    features = {
        "d_mu_r": dr["d_mu"], "d_sig_r": dr["d_sig"], "d_sub_r": dr["d_sub"],
        "d_mu_n": drift_rn["n"]["d_mu"],
        "R_centre_cos": R_old_new["centre_cos"], "R_sub_overlap": R_old_new["sub_overlap"],
        "v_d_mu_r": v_r["d_mu"],
        "snr_d_mu_r": dr["d_mu"] / (v_r["d_mu"] + eps),
    }
    return {"features": features, "c_scalar": c_scalar}
