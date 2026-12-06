"""
Competing tests of the martingale difference hypothesis, implemented to
reproduce the reference R package `vrtest` (Kim, version 1.2), with fast
algorithms so that they can be run at T = 1000 with 499 bootstrap draws.

  AQ   automatic portmanteau test, Escanciano and Lobato (2009)        [Auto.Q]
  AVR  automatic variance ratio test of Choi (1999) with the wild
       bootstrap of Kim (2009)                                 [AutoBoot.test]
  DL   Cramer-von Mises test of Dominguez and Lobato (2003), p lags [DL.test]
  GS   generalized spectral test, Escanciano and Velasco (2006) [Gen.Spec.Test]
  LB   Ljung-Box test (not robust to conditional heteroskedasticity)

All tests are applied to the demeaned series, i.e. they test the constant-mean
version of the hypothesis.  Statistics are checked against the R code in
`validate_against_vrtest.py`.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import stats as st

SQ5 = np.sqrt(5.0)


def mammen(B: int, n: int, rng) -> np.ndarray:
    """Mammen (1993) two-point weights, as vrtest::Mammen."""
    p = (SQ5 + 1.0) / (2.0 * SQ5)
    u = rng.random((B, n))
    return np.where(u > p, (SQ5 + 1.0) / 2.0, -(SQ5 - 1.0) / 2.0)


# --------------------------------------------------------------------------
# Ljung-Box
# --------------------------------------------------------------------------
def ljung_box(y, m=5):
    y = np.asarray(y, float)
    T = y.size
    d = y - y.mean()
    g0 = d @ d
    rho = np.array([d[j:] @ d[:-j] for j in range(1, m + 1)]) / g0
    Q = T * (T + 2) * np.sum(rho ** 2 / (T - np.arange(1, m + 1)))
    return float(st.chi2.sf(Q, m))


# --------------------------------------------------------------------------
# AQ: Escanciano-Lobato automatic portmanteau
# --------------------------------------------------------------------------
def auto_q(y, lags=10, q=2.4, return_stat=False):
    y = np.asarray(y, float)
    T = y.size
    d = y - y.mean()
    d2 = d * d
    gam = np.array([d[j:] @ d[:-j] for j in range(1, lags + 1)]) / T
    tau = np.array([d2[j:] @ d2[:-j] / (T - j) for j in range(1, lags + 1)])
    ac3 = gam ** 2 / tau
    BP = T * np.cumsum(ac3)
    maxro = np.sqrt(T) * np.sqrt(ac3.max())
    pin = np.log(T) if maxro <= np.sqrt(q * np.log(T)) else 2.0
    Lp = BP - np.arange(1, lags + 1) * pin
    stat = BP[int(np.argmax(Lp))]
    pv = float(st.chi2.sf(stat, 1))
    return (pv, float(stat)) if return_stat else pv


# --------------------------------------------------------------------------
# AVR: Choi's automatic variance ratio, wild bootstrap of Kim (2009)
# --------------------------------------------------------------------------
def _qs_kernel(x):
    a = 6.0 * np.pi * x / 5.0
    return 25.0 / (12.0 * np.pi ** 2 * x ** 2) * (np.sin(a) / a - np.cos(a))


def auto_vr_stat(Y):
    """Auto.VR statistic for each row of Y (rows are series)."""
    Y = np.atleast_2d(np.asarray(Y, float))
    Bn, T = Y.shape
    # AR(1) coefficient exactly as vrtest::AR1 (which drops the last observation)
    y0 = Y[:, :T - 2]
    y1 = Y[:, 1:T - 1]
    alpha = np.sum(y0 * y1, axis=1) / np.sum(y0 * y0, axis=1)
    lq = 1.3221 * ((4.0 * alpha ** 2 / (1.0 - alpha) ** 4) * T) ** 0.2
    L = 1 << int(np.ceil(np.log2(2 * T)))
    F = np.fft.rfft(Y, n=L, axis=1)
    acov = np.fft.irfft(F * np.conj(F), n=L, axis=1)[:, :T]
    rho = acov[:, 1:] / acov[:, [0]]
    i = np.arange(1, T)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        k = _qs_kernel(i / lq[:, None])
        vrsum = 1.0 + 2.0 * np.sum(k * rho, axis=1)
        stat = np.sqrt(T / lq) * (vrsum - 1.0) / np.sqrt(2.0)
    return stat, vrsum


def auto_vr_boot(y, B=499, rng=None, wild="Normal", demean=True):
    """Wild bootstrap AVR test; two-sided p-value as vrtest::AutoBoot.test."""
    rng = np.random.default_rng(rng)
    y = np.asarray(y, float)
    if demean:
        y = y - y.mean()
    T = y.size
    stat = auto_vr_stat(y)[0][0]
    if wild == "Normal":
        W = rng.standard_normal((B, T))
    elif wild == "Mammen":
        W = mammen(B, T, rng)
    else:
        W = rng.integers(0, 2, (B, T)) * 2.0 - 1.0
    sb = auto_vr_stat(W * y[None, :])[0]
    return float(np.mean(np.abs(sb) > abs(stat)))


# --------------------------------------------------------------------------
# DL: Dominguez-Lobato Cramer-von Mises and Kolmogorov-Smirnov tests
# --------------------------------------------------------------------------
def dl_stat(y, p=1):
    """Cp and Kp exactly as vrtest::DLtest."""
    y = np.asarray(y, float)
    ym = y - y.mean()
    n = ym.size
    s2 = np.sum(ym ** 2) / (n - p)
    e = ym[p:]
    A = _dominance(ym, p)
    c = A @ e
    Cp = np.sum(c ** 2) / (s2 * (n - p) ** 2)
    Kp = np.max(np.abs(c)) / np.sqrt(n - p) / np.sqrt(s2)
    return float(Cp), float(Kp)


def _dominance(ym, p):
    """A[j, i] = 1 if (ym[i-1],...,ym[i-p]) <= (ym[j-1],...,ym[j-p]) componentwise."""
    n = ym.size
    Z = np.column_stack([ym[p - k:n - k] for k in range(1, p + 1)])   # (n-p, p)
    A = np.ones((n - p, n - p), dtype=bool)
    for k in range(p):
        A &= Z[None, :, k] <= Z[:, None, k]
    return A.astype(np.float64)


def dl_test(y, B=499, rng=None, p=1, W=None):
    """Cramer-von Mises (and Kolmogorov-Smirnov) DL test with the wild bootstrap
    of Dominguez and Lobato (2003): the demeaned series is multiplied by
    recentred Mammen weights, demeaned again (exactly as vrtest::DL.test does),
    and the statistic is recomputed with the conditioning indicators held fixed
    at their sample values.  W: optional (B, T) weights.  Returns (p_Cp, p_Kp)."""
    rng = np.random.default_rng(rng)
    y = np.asarray(y, float)
    ym = y - y.mean()
    n = ym.size
    e = ym[p:]
    if W is None:
        W = mammen(B, n, rng)
    Ys = ym[None, :] * (W - W.mean(axis=1, keepdims=True))
    Ys = Ys - Ys.mean(axis=1, keepdims=True)
    Es = Ys[:, p:]
    if p == 1:
        order = np.argsort(ym[:n - 1], kind="stable")
        c = np.cumsum(e[order])
        cs = np.cumsum(Es[:, order], axis=1)
    else:
        A = _dominance(ym, p)
        c = A @ e
        cs = Es @ A.T
    # the scale factor s2 (n - p)^2 is recomputed on each bootstrap series
    Cp = np.sum(c ** 2) / np.sum(ym ** 2)
    Kp = np.max(np.abs(c)) / np.sqrt(np.sum(ym ** 2))
    s2s = np.sum(Ys ** 2, axis=1)
    Cps = np.sum(cs ** 2, axis=1) / s2s
    Kps = np.max(np.abs(cs), axis=1) / np.sqrt(s2s)
    return float(np.mean(Cps > Cp)), float(np.mean(Kps > Kp))


def dl_test_vrtest_style(y, B=300, rng=None, p=1):
    """DL test with the bootstrap exactly as coded in vrtest::DL.test, where the
    statistic is recomputed on the bootstrap series itself (indicators not held
    fixed).  Slow; used only to compare the two bootstrap schemes."""
    rng = np.random.default_rng(rng)
    y = np.asarray(y, float)
    n = y.size
    Cp, Kp = dl_stat(y, p)
    m = mammen(B, n, rng)
    cnt_c = cnt_k = 0
    for b in range(B):
        ys = (y - y.mean()) * (m[b] - m[b].mean())
        c_, k_ = dl_stat(ys, p)
        cnt_c += abs(c_) > abs(Cp)
        cnt_k += abs(k_) > abs(Kp)
    return cnt_c / B, cnt_k / B


# --------------------------------------------------------------------------
# GS: Escanciano-Velasco generalized spectral test
# --------------------------------------------------------------------------
def gs_stat_direct(y):
    """D_n^2 exactly as vrtest::Gen.Spec.Test (O(n^3)); for validation."""
    y = np.asarray(y, float)
    n = y.size
    e = y - y.mean()
    v = np.var(e, ddof=1)
    y1 = y[:n - 1]
    K = np.exp(-0.5 * (y1[:, None] - y1[None, :]) ** 2)
    tot = 0.0
    for j in range(1, n):
        ej = e[j:]
        tot += ej @ K[:n - j, :n - j] @ ej / ((j * np.pi) ** 2 * (n - j + 1))
    return float(tot / v)


def _gs_nodes(y1, tol_arg=6.5):
    """Trapezoid nodes/weights such that sum_m w_m cos(x_m d) = exp(-d^2/2) to
    about exp(-tol_arg^2 / 2) for all |d| <= range(y1) (Poisson summation)."""
    D = float(y1.max() - y1.min())
    h = 2.0 * np.pi / (D + tol_arg)
    M = int(np.ceil(tol_arg / h))
    x = h * np.arange(0, M + 1)
    w = 2.0 * h * st.norm.pdf(x)
    w[0] = h * st.norm.pdf(0.0)
    return x, w


def gs_quadforms(E, y1, n, fast=False):
    """For each row e of E (length n), sum_j a_j e[j:]' K_j e[j:], computed with
    the Fourier representation of the Gaussian kernel and FFT cross-correlations.

    fast=True uses single precision and a slightly looser quadrature (relative
    error about 1e-5 instead of 1e-9); it is used for T = 1000 only."""
    E = np.atleast_2d(E)
    if fast:
        x, w = _gs_nodes(y1, tol_arg=5.0)
        ft, ct = np.float32, np.complex64
    else:
        x, w = _gs_nodes(y1)
        ft, ct = np.float64, np.complex128
    L = sfft.next_fast_len(2 * n - 1, real=True)
    FE = sfft.rfft(E.astype(ft, copy=False), n=L, axis=1)        # (B, L/2+1)
    j = np.arange(1, n)
    a = (1.0 / ((j * np.pi) ** 2 * (n - j + 1))).astype(ft)
    out = np.zeros(E.shape[0])
    y1 = y1.astype(np.float64)
    for xm, wm in zip(x, w):
        # real and imaginary parts of sum_t e[t + j] exp(i x y1[t])
        Fc = np.conj(sfft.rfft(np.cos(xm * y1).astype(ft), n=L)).astype(ct)
        Rc = sfft.irfft(FE * Fc[None, :], n=L, axis=1)[:, 1:n]
        out += wm * ((Rc * Rc) @ a)
        if xm > 0.0:
            Fs = np.conj(sfft.rfft(np.sin(xm * y1).astype(ft), n=L)).astype(ct)
            Rs = sfft.irfft(FE * Fs[None, :], n=L, axis=1)[:, 1:n]
            out += wm * ((Rs * Rs) @ a)
    return out


def gs_test(y, B=499, rng=None, W=None, return_stat=False, fast=None):
    """Generalized spectral test with Mammen wild bootstrap, as vrtest."""
    rng = np.random.default_rng(rng)
    y = np.asarray(y, float)
    n = y.size
    if fast is None:
        fast = n >= 800
    e = y - y.mean()
    y1 = y[:n - 1]
    if W is None:
        W = mammen(B, n, rng)
    Eb = W * e[None, :]
    Eb = Eb - Eb.mean(axis=1, keepdims=True)
    q = gs_quadforms(np.vstack([e[None, :], Eb]), y1, n, fast=fast)
    pv = float(np.mean(q[1:] > q[0]))
    if return_stat:
        return pv, float(q[0] / np.var(e, ddof=1))
    return pv
