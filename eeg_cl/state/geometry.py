"""State-space geometry of recorded representations (proposal eq. 29-32)."""

from __future__ import annotations

import numpy as np


def class_geometry(z, y, eps=1e-8):
    """Class-conditional second-moment structure of the state space.

    Parameters
    ----------
    z : (N, H) per-window state fingerprints
    y : (N,) labels

    Returns
    -------
    dict with class centres mu_c, within-class scatter SW, between-class
    scatter SB and the separation index J_sep = tr(SB)/(tr(SW)+eps) (eq. 32).
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y)
    classes = np.unique(y)
    n, mu = len(z), z.mean(axis=0)
    H = z.shape[1]

    SW = np.zeros((H, H))
    mus = {}
    for c in classes:
        zc = z[y == c]
        mus[int(c)] = zc.mean(axis=0)
        d = zc - mus[int(c)]
        SW += d.T @ d
    SB = np.zeros((H, H))
    for c in classes:
        nc = int((y == c).sum())
        d = (mus[int(c)] - mu).reshape(-1, 1)
        SB += nc * (d @ d.T)

    return {
        "classes": classes.tolist(),
        "mu": mu,
        "mu_c": mus,
        "SW": SW,
        "SB": SB,
        "J_sep": float(np.trace(SB) / (np.trace(SW) + eps)),
    }


def pca(z, n_components=2):
    """Simple PCA of the state matrix; returns scores and explained variance."""
    z = np.asarray(z, dtype=np.float64)
    zc = z - z.mean(axis=0)
    _, s, vt = np.linalg.svd(zc, full_matrices=False)
    scores = zc @ vt[:n_components].T
    var = (s ** 2) / max(1, len(z) - 1)
    evr = var / var.sum()
    return scores, evr[:n_components]
