"""Sequential tests SEQ1 and SEQ2 (paper Section 5).

Ported from the paper's reference (dev/reference/python/seq_test.py) and the R package's core
(R/core-seq.R). With null residuals e_t = Y_t - Ybar, centred regressors z_t, S = sum z_t e_t
and Omega = sum e_t^2 z_t z_t' = L L' (Cholesky, in the fixed order of the regressors),
eta = L^-1 S gives the robust LM statistic of the first j blocks as the partial sum of eta^2.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np
from scipy.linalg import solve_triangular


def seq_core(Y: np.ndarray, Z: np.ndarray, blocks: np.ndarray, V: np.ndarray | None = None
             ) -> dict:
    """Profile LM(1..J), the AN, OS and LM functionals and their score-bootstrap p-values."""
    e = Y - Y.mean()
    Zc = Z - Z.mean(axis=0)
    A = Zc * e[:, None]
    L = np.linalg.cholesky(A.T @ A)                       # lower triangular, A'A = L L'
    D = np.cumsum(blocks)
    eta = solve_triangular(L, Zc.T @ e, lower=True)
    lm = np.cumsum(eta**2)[D - 1]
    an_v = (lm - D) / np.sqrt(2 * D)
    out = {
        "N": Y.size, "K": int(D[-1]), "AN": float(an_v.max()), "OS": float(np.max(lm / D)),
        "LMall": float(lm[-1]), "k_AN": int(np.argmax(an_v)) + 1, "LM_profile": lm,
    }
    if V is None:
        return out
    etab = solve_triangular(L, ((V * e[None, :]) @ Zc).T, lower=True).T   # (B, K)
    lmb = np.cumsum(etab**2, axis=1)[:, D - 1]
    anb = np.max((lmb - D) / np.sqrt(2 * D), axis=1)
    osb = np.max(lmb / D, axis=1)
    out.update(
        p_AN_boot=float(np.mean(anb >= out["AN"])),
        p_OS_boot=float(np.mean(osb >= out["OS"])),
        p_LMall_boot=float(np.mean(lmb[:, -1] >= out["LMall"])),
        AN_boot=anb, OS_boot=osb, LMall_boot=lmb[:, -1],
    )
    return out


@lru_cache(maxsize=1)
def _null_laws() -> dict[str, np.ndarray]:
    """Thinned null laws of AN and OS for SEQ1 and SEQ2 (scripts/make_seq_null_laws.py)."""
    ref = resources.files("mdhtest").joinpath("data", "seq_null_laws.npz")
    with ref.open("rb") as f, np.load(f) as z:
        return {k: z[k] for k in z.files}


def seq_law_pvalue(spec: str, functional: str, stat: float) -> float:
    """Asymptotic p-value of AN or OS from the precomputed null law: order statistics x with
    survival shares s, linear interpolation in between (1 to the left, 0 to the right)."""
    laws = _null_laws()
    x = laws[f"{spec}_{functional}_x"]
    s = laws[f"{spec}_{functional}_s"]
    return float(np.interp(stat, x, s, left=1.0, right=0.0))
