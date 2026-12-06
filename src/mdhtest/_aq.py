"""Automatic portmanteau test of Escanciano and Lobato (2009).

Ported from the paper's reference (dev/reference/python/competitors.py, ``auto_q``).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def aq_core(y: np.ndarray, max_lag: int = 10, q: float = 2.4) -> dict:
    T = y.size
    d = y - y.mean()
    d2 = d * d
    j = range(1, max_lag + 1)
    gam = np.array([d[k:] @ d[:-k] for k in j]) / T
    tau = np.array([d2[k:] @ d2[:-k] / (T - k) for k in j])
    ac3 = gam**2 / tau
    BP = T * np.cumsum(ac3)
    pin = np.log(T) if np.sqrt(T) * np.sqrt(ac3.max()) <= np.sqrt(q * np.log(T)) else 2.0
    sel = int(np.argmax(BP - np.arange(1, max_lag + 1) * pin))
    stat = float(BP[sel])
    return {"stat": stat, "p": float(stats.chi2.sf(stat, 1)), "lag": sel + 1}
