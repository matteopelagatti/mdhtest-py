"""Generalized spectral test of Escanciano and Velasco (2006).

Ported from the paper's reference (dev/reference/python/competitors.py, ``gs_quadforms`` and
``gs_test``), always in double precision (the reference's single-precision ``fast`` path is not
ported).

D_n^2 = sum_{j=1}^{n-1} (j pi)^-2 (n-j+1)^-1 e[j:]' K_j e[j:] / var(e), with the Gaussian
kernel K[s, t] = exp(-(y_s - y_t)^2 / 2) of the raw lagged values. The kernel is written as a
trapezoid Fourier sum exp(-d^2/2) = sum_m w_m cos(x_m d), accurate to about exp(-6.5^2/2) for
every |d| within the range of the data (Poisson summation), and the quadratic forms become
sums of squared cross-correlations computed with the FFT: O(M n log n) instead of O(n^3).
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import stats


def gs_nodes(y1: np.ndarray, tol_arg: float = 6.5) -> tuple[np.ndarray, np.ndarray]:
    D = float(y1.max() - y1.min())
    h = 2.0 * np.pi / (D + tol_arg)
    M = int(np.ceil(tol_arg / h))
    x = h * np.arange(0, M + 1)
    w = 2.0 * h * stats.norm.pdf(x)
    w[0] = h * stats.norm.pdf(0.0)
    return x, w


def gs_quadforms(E: np.ndarray, y1: np.ndarray, n: int) -> np.ndarray:
    """sum_j a_j e[j:]' K_j e[j:] for each row e of E (length n)."""
    E = np.atleast_2d(E)
    x, w = gs_nodes(y1)
    L = sfft.next_fast_len(2 * n - 1, real=True)
    FE = sfft.rfft(E, n=L, axis=1)
    j = np.arange(1, n)
    a = 1.0 / ((j * np.pi) ** 2 * (n - j + 1))
    out = np.zeros(E.shape[0])
    for xm, wm in zip(x, w, strict=True):
        # real and imaginary parts of sum_t e[t + j] exp(i x y1[t])
        Fc = np.conj(sfft.rfft(np.cos(xm * y1), n=L))
        Rc = sfft.irfft(FE * Fc[None, :], n=L, axis=1)[:, 1:n]
        out += wm * ((Rc * Rc) @ a)
        if xm > 0.0:
            Fs = np.conj(sfft.rfft(np.sin(xm * y1), n=L))
            Rs = sfft.irfft(FE * Fs[None, :], n=L, axis=1)[:, 1:n]
            out += wm * ((Rs * Rs) @ a)
    return out


def gs_core(y: np.ndarray, W: np.ndarray | None = None, chunk: int = 128) -> dict:
    n = y.size
    e = y - y.mean()
    v = np.var(e, ddof=1)
    y1 = y[: n - 1]
    q0 = gs_quadforms(e, y1, n)[0]
    out = {"stat": float(q0 / v)}
    if W is None:
        return out
    Eb = W * e[None, :]
    Eb = Eb - Eb.mean(axis=1, keepdims=True)
    qb = np.concatenate([gs_quadforms(Eb[i:i + chunk], y1, n)
                         for i in range(0, Eb.shape[0], chunk)])
    out.update(p_boot=float(np.mean(qb > q0)), stat_boot=qb / v)
    return out


def gs_stat_direct(y: np.ndarray) -> float:
    """D_n^2 exactly as vrtest::Gen.Spec.Test (O(n^3)); for validation only (n <= 300)."""
    n = y.size
    e = y - y.mean()
    v = np.var(e, ddof=1)
    y1 = y[: n - 1]
    K = np.exp(-0.5 * (y1[:, None] - y1[None, :]) ** 2)
    tot = 0.0
    for j in range(1, n):
        ej = e[j:]
        tot += ej @ K[: n - j, : n - j] @ ej / ((j * np.pi) ** 2 * (n - j + 1))
    return float(tot / v)
