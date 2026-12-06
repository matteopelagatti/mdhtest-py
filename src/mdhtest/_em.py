"""Data-driven smooth test of Escanciano and Mayoral (2010).

Ported from the paper's reference (dev/reference/python/em_test.py).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def em_default_d(n: int) -> int:
    return 5 if n < 150 else (8 if n < 250 else 11)


def em_core(y: np.ndarray, m0: int = 3, d: int | None = None, q: float = 2.4,
            center: bool = False, form: str = "eq18") -> dict:
    if center:
        y = y - y.mean()
    Y, X = y[1:], y[:-1]
    n = Y.size
    if d is None:
        d = em_default_d(n)
    s2 = np.mean(Y**2)
    o = np.argsort(X, kind="stable")
    Ys = Y[o]
    R = np.cumsum(Ys) / np.sqrt(s2 * n)
    tau2 = np.cumsum(Ys**2) / (s2 * n)
    w = (np.arange(1, d + 1) - 0.5) * np.pi
    if form == "eq4":   # Riemann-Stieltjes form of eq. (4): oversized under heavy tails
        eps = w * np.sqrt(2) / (s2 * n) * ((Ys**2 * R) @ np.sin(np.outer(tau2, w)))
    else:               # asymptotically equivalent form, eq. (18)
        eps = np.sqrt(2) / np.sqrt(s2 * n) * (Ys @ np.cos(np.outer(tau2, w)))
    Tm = np.cumsum(eps**2)
    m = np.arange(1, d + 1)
    pen = 2 * m if np.max(np.abs(eps)) > np.sqrt(q * np.log(n)) else 2 * m * np.log(n)
    Lm = np.where(m >= m0, Tm - pen, -np.inf)
    mt = int(m[np.argmax(Lm)])
    out = {"d": d, "m": mt, "T_dd": float(Tm[mt - 1]),
           "p_dd": float(stats.chi2.sf(Tm[mt - 1], m0)), "eps": eps}
    if m0 <= d:
        out.update(T_m0=float(Tm[m0 - 1]), p_m0=float(stats.chi2.sf(Tm[m0 - 1], m0)))
    return out
