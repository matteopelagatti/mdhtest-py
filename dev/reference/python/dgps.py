"""
Data generating processes for the Monte Carlo study.

`NULL_DGPS` are martingale difference sequences (some of them strongly
dependent in higher moments); `ALT_DGPS` are not.  Every generator has the
signature  gen(T, rng) -> array of length T  and discards a burn-in of 500.
All innovations e_t, u_t are i.i.d. N(0, 1) unless stated otherwise.
"""
from __future__ import annotations

import numpy as np
from numba import njit

BURN = 500


# ------------------------------------------------------------------ helpers
@njit(cache=True)
def _garch(e, omega, alpha, beta, gamma):
    n = e.size
    y = np.empty(n)
    pers = alpha + 0.5 * gamma + beta
    s2 = omega / (1.0 - pers) if pers < 1.0 else omega
    for t in range(n):
        y[t] = np.sqrt(s2) * e[t]
        a = alpha + (gamma if y[t] < 0.0 else 0.0)
        s2 = omega + a * y[t] * y[t] + beta * s2
    return y


@njit(cache=True)
def _ar1(e, phi):
    n = e.size
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


@njit(cache=True)
def _tar(e):
    n = e.size
    y = np.empty(n)
    y[0] = e[0]
    for t in range(1, n):
        if y[t - 1] >= 1.0:
            y[t] = -0.5 * y[t - 1] + e[t]
        else:
            y[t] = 0.4 * y[t - 1] + e[t]
    return y


@njit(cache=True)
def _expar(e, a):
    n = e.size
    y = np.empty(n)
    y[0] = e[0]
    for t in range(1, n):
        y[t] = a * y[t - 1] * np.exp(-0.5 * y[t - 1] ** 2) + e[t]
    return y


@njit(cache=True)
def _bilinear(e, b1, b2):
    n = e.size
    y = np.empty(n)
    y[0] = e[0]
    y[1] = e[1]
    for t in range(2, n):
        y[t] = e[t] + b1 * e[t - 1] * y[t - 1] + b2 * e[t - 1] * y[t - 2]
    return y


@njit(cache=True)
def _archm(e, lam, omega, alpha):
    n = e.size
    y = np.empty(n)
    xi_prev = 0.0
    for t in range(n):
        s2 = omega + alpha * xi_prev * xi_prev
        xi = np.sqrt(s2) * e[t]
        y[t] = lam * s2 + xi
        xi_prev = xi
    return y


@njit(cache=True)
def _sinar(e, a, w):
    n = e.size
    y = np.empty(n)
    y[0] = e[0]
    for t in range(1, n):
        y[t] = a * np.sin(w * y[t - 1]) + e[t]
    return y


@njit(cache=True)
def _logistic(x0, n):
    y = np.empty(n)
    x = x0
    for t in range(n):
        x = 4.0 * x * (1.0 - x)
        if x <= 0.0 or x >= 1.0:          # guard against floating-point absorption
            x = 0.3
        y[t] = x
    return y


def _e(T, rng, extra=0):
    return rng.standard_normal(T + BURN + extra)


# ------------------------------------------------------------------ nulls
def iid_n(T, rng):
    return rng.standard_normal(T)


def iid_t3(T, rng):
    return rng.standard_t(3, T)


def garch(T, rng, omega=0.001, alpha=0.09, beta=0.89):
    return _garch(_e(T, rng), omega, alpha, beta, 0.0)[BURN:]


def gjr(T, rng, omega=0.001, alpha=0.02, gamma=0.14, beta=0.89):
    return _garch(_e(T, rng), omega, alpha, beta, gamma)[BURN:]


def arch1(T, rng, omega=0.5, alpha=0.5):
    return _garch(_e(T, rng), omega, alpha, 0.0, 0.0)[BURN:]


def sv(T, rng, phi=0.936, s=0.32):
    e = _e(T, rng)
    h = _ar1(s * rng.standard_normal(T + BURN), phi)
    return (e * np.exp(h))[BURN:]


def prod_mds(T, rng):
    e = rng.standard_normal(T + 1)
    return e[1:] * e[:-1]


# ------------------------------------------------------------------ alternatives
def ar1(T, rng, phi=0.2):
    return _ar1(_e(T, rng), phi)[BURN:]


def ndar(T, rng, phi=0.85):
    e = _e(T, rng)
    x = _ar1(rng.standard_normal(T + BURN), phi)
    y = e.copy()
    y[1:] += x[1:] - x[:-1]
    return y[BURN:]


def tar(T, rng):
    return _tar(_e(T, rng))[BURN:]


def expar(T, rng, a=0.6):
    return _expar(_e(T, rng), a)[BURN:]


def bil1(T, rng):
    return _bilinear(_e(T, rng), 0.15, 0.05)[BURN:]


def bil2(T, rng):
    return _bilinear(_e(T, rng), 0.25, 0.15)[BURN:]


def bilx(T, rng, b=0.5):
    """y_t = e_t + b e_{t-1} y_{t-2}: uncorrelated, conditional mean b e_{t-1} y_{t-2}."""
    return _bilinear(_e(T, rng), 0.0, b)[BURN:]


def nlma(T, rng):
    e = rng.standard_normal(T + 2)
    return e[1:-1] * e[:-2] * (e[:-2] + e[2:] + 1.0)


def nlma_sq(T, rng, b=0.6):
    e = rng.standard_normal(T + 1)
    return e[1:] - b * (e[:-1] ** 2 - 1.0)


def nlma_x(T, rng, b=0.5):
    """y_t = e_t + b e_{t-1} e_{t-2}: no pairwise mean dependence at any lag."""
    e = rng.standard_normal(T + 2)
    return e[2:] + b * e[1:-1] * e[:-2]


def archm(T, rng, lam=0.4, omega=0.5, alpha=0.5):
    return _archm(_e(T, rng), lam, omega, alpha)[BURN:]


def sin_ar(T, rng, a=0.6, w=3.0):
    """y_t = a sin(w y_{t-1}) + e_t: an oscillating conditional mean, almost uncorrelated."""
    e = _e(T, rng)
    return _sinar(e, a, w)[BURN:]


def logistic(T, rng):
    x0 = rng.beta(0.5, 0.5)
    return _logistic(x0, T + 50)[50:]


NULL_DGPS = {
    "IID-N": iid_n,
    "IID-t3": iid_t3,
    "GARCH": garch,
    "GJR": gjr,
    "ARCH": arch1,
    "SV": sv,
    "PROD": prod_mds,
}

ALT_DGPS = {
    "AR": ar1,
    "NDAR": ndar,
    "TAR": tar,
    "EXP": expar,
    "BIL-I": bil1,
    "BIL-II": bil2,
    "NLMA": nlma,
    "NLMA-SQ": nlma_sq,
    "ARCH-M": archm,
    "SIN": sin_ar,
    "NLMA-X": nlma_x,
    "BIL-X": bilx,
    "LOGISTIC": logistic,
}

ALL_DGPS = {**NULL_DGPS, **ALT_DGPS}
