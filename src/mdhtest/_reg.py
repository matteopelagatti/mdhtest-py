"""Rank/spline regression test: statistics and wild bootstrap (paper Sections 2-4).

Ported from the paper's reference (dev/reference/python/mdtest.py, ``md_pvalues``) in the
batched form of the R package's core (R/core-reg.R). All statistics are computed in an
orthonormal basis Q of the column space of the design, to which they are invariant.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ._design import complement_basis, orth_basis


def _sym(v: np.ndarray, dd: int, iu: np.ndarray, ju: np.ndarray) -> np.ndarray:
    """Symmetric (..., dd, dd) matrices from their upper triangles (..., dd(dd+1)/2)."""
    M = np.empty(v.shape[:-1] + (dd, dd))
    M[..., iu, ju] = v
    M[..., ju, iu] = v
    return M


def reg_core(
    yv: np.ndarray, X: np.ndarray, null: str = "mean", V: np.ndarray | None = None,
    wald_boot: bool = True,
) -> dict:
    """Statistics, asymptotic p-values and (if V is given) wild-bootstrap p-values.

    yv: response (t = M+1..T); X: design with intercept; null "zero" (H0^(0)) or "mean"
    (H0^(mu)); V: (B, N) Rademacher weights or None.
    """
    N = yv.size
    Q = orth_basis(X)
    r = Q.shape[1]
    zero = null == "zero"
    e0 = yv if zero else yv - yv.mean()
    df0 = N if zero else N - 1
    rss0 = float(e0 @ e0)
    proj = Q.T @ yv
    resid = yv - Q @ proj
    rss1 = float(resid @ resid)
    df1 = N - r
    d = df0 - df1
    F = ((rss0 - rss1) / d) / (rss1 / df1)
    LR = N * np.log(rss0 / rss1)
    # tested directions: all of col(X) under H0^(0); its part orthogonal to 1 under H0^(mu)
    if zero:
        Qt = Q
    else:
        a = Q.T @ np.ones(N)
        a /= np.linalg.norm(a)
        Qt = Q @ complement_basis(a)
    # HC3 Wald (MacKinnon-White), computed in the orthonormal basis
    h = np.clip(np.sum(Q * Q, axis=1), 0.0, 0.9999)
    om2 = (resid / (1.0 - h)) ** 2
    S0 = Qt.T @ e0
    Vq = (Qt * om2[:, None]).T @ Qt
    W = float(S0 @ np.linalg.solve(Vq, S0))
    # robust score statistic LM = 1'P_A 1, A = diag(e0) Qt
    Qa = orth_basis(Qt * e0[:, None])
    LM = float(np.sum(Qa.sum(axis=0) ** 2))
    out = {
        "N": N, "d": d, "df1": df1, "F": F, "LR": LR, "Wald": W, "LM": LM,
        "p_F_asy": float(stats.f.sf(F, d, df1)),
        "p_LR_asy": float(stats.chi2.sf(LR, d)),
        "p_Wald_asy_F": float(stats.f.sf(W / d, d, df1)),
        "p_Wald_asy_chisq": float(stats.chi2.sf(W, d)),
        "p_LM_asy": float(stats.chi2.sf(LM, d)),
    }
    if V is None:
        return out
    Es = V * e0[None, :]                                  # rows: v_b * e0
    EQ = Es @ Q
    rss0_s = np.full(V.shape[0], rss0) if zero else rss0 - Es.sum(axis=1) ** 2 / N
    rss1_s = rss0 - np.sum(EQ**2, axis=1)
    F_s = ((rss0_s - rss1_s) / d) / (rss1_s / df1)
    LM_s = np.sum((V @ Qa) ** 2, axis=1)
    out.update(
        p_F_boot=float(np.mean(F_s >= F)),
        p_LM_boot=float(np.mean(LM_s >= LM - 1e-12)),
        F_boot=F_s, LM_boot=LM_s,
    )
    if wald_boot:
        St = EQ if zero else Es @ Qt
        Rs = Es - EQ @ Q.T                                # residuals of Y* on X
        w = (Rs / (1.0 - h)[None, :]) ** 2                # (B, N) HC3 weights
        dd = Qt.shape[1]
        iu, ju = np.triu_indices(dd)
        Mb = _sym(w @ (Qt[:, iu] * Qt[:, ju]), dd, iu, ju)  # (B, dd, dd): Qt' diag(w_b) Qt
        try:
            x = np.linalg.solve(Mb, St[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            x = np.stack([np.linalg.lstsq(Mb[b], St[b], rcond=None)[0]
                          for b in range(Mb.shape[0])])
        W_s = np.sum(St * x, axis=1)
        out.update(p_Wald_boot=float(np.mean(W_s >= W)), Wald_boot=W_s)
    return out
