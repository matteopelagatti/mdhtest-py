"""Test of Dominguez and Lobato (2003).

Ported from the paper's reference (dev/reference/python/competitors.py, ``dl_stat`` and
``dl_test``) and the R package's core (R/comp-dl.R). For p = 1 the marked sums
c_j = sum_{i: Z_i <= Z_j} e_i are computed by sorting (O(n log n) per series), with ties
handled as in the dominance definition (each member of a tie group gets the sum up to the last
member of the group). For p >= 2 the (n - p) x (n - p) dominance matrix is used and the
bootstrap is processed in chunks.
"""

from __future__ import annotations

import numpy as np


def dl_dominance(ym: np.ndarray, p: int) -> np.ndarray:
    """A[j, i] = 1 if (ym[i-1], ..., ym[i-p]) <= (ym[j-1], ..., ym[j-p]) componentwise."""
    n = ym.size
    Z = np.column_stack([ym[p - k : n - k] for k in range(1, p + 1)])
    A = np.ones((n - p, n - p), dtype=bool)
    for k in range(p):
        A &= Z[None, :, k] <= Z[:, None, k]
    return A.astype(np.float64)


def dl_sorted_sums(E: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Marked sums for p = 1 by sorting; E: (m,) or (B, m). Returned in the sorted order of z
    (the order is irrelevant for the CvM and KS functionals)."""
    o = np.argsort(z, kind="stable")
    zs = z[o]
    last = np.searchsorted(zs, zs, side="right") - 1       # last index of each tie group
    return np.cumsum(E[..., o], axis=-1)[..., last]


def _marked_sums(E: np.ndarray, ym: np.ndarray, p: int, A: np.ndarray | None) -> np.ndarray:
    if p == 1:
        return dl_sorted_sums(E, ym[:-1])
    return E @ A.T


def dl_core(y: np.ndarray, p: int = 1, W: np.ndarray | None = None, chunk: int = 100) -> dict:
    """Cp and Kp on the vrtest::DLtest scale; bootstrap with the indicators held fixed."""
    ym = y - y.mean()
    n = ym.size
    e = ym[p:]
    A = None if p == 1 else dl_dominance(ym, p)
    c0 = _marked_sums(e, ym, p, A)
    s2 = np.sum(ym**2) / (n - p)
    out = {"Cp": float(np.sum(c0**2) / (s2 * (n - p) ** 2)),
           "Kp": float(np.max(np.abs(c0)) / np.sqrt(n - p) / np.sqrt(s2))}
    if W is None:
        return out
    Ys = ym[None, :] * (W - W.mean(axis=1, keepdims=True))
    Ys = Ys - Ys.mean(axis=1, keepdims=True)
    Es = Ys[:, p:]
    s2s = np.sum(Ys**2, axis=1) / (n - p)
    Cps = np.empty(W.shape[0])
    Kps = np.empty(W.shape[0])
    for st in range(0, W.shape[0], chunk):
        rows = slice(st, st + chunk)
        cs = _marked_sums(Es[rows], ym, p, A)
        Cps[rows] = np.sum(cs**2, axis=1) / (s2s[rows] * (n - p) ** 2)
        Kps[rows] = np.max(np.abs(cs), axis=1) / np.sqrt(n - p) / np.sqrt(s2s[rows])
    out.update(p_Cp_boot=float(np.mean(Cps > out["Cp"])),
               p_Kp_boot=float(np.mean(Kps > out["Kp"])), Cp_boot=Cps, Kp_boot=Kps)
    return out


def dl_core_recompute(y: np.ndarray, p: int, W: np.ndarray) -> dict:
    """Bootstrap as coded in vrtest::DL.test: the statistics are recomputed on each bootstrap
    series (y - mean(y)) * (w_b - mean(w_b)), conditioning indicators included. Slow."""
    out = dl_core(y, p)
    ym = y - y.mean()
    bs = np.array([[v for v in dl_core(ym * (w - w.mean()), p).values()] for w in W])
    out.update(p_Cp_boot=float(np.mean(np.abs(bs[:, 0]) > abs(out["Cp"]))),
               p_Kp_boot=float(np.mean(np.abs(bs[:, 1]) > abs(out["Kp"]))),
               Cp_boot=bs[:, 0], Kp_boot=bs[:, 1])
    return out
