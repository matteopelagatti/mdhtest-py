"""Sequential (nested) robust score test for the MDH.

Regressors: orthonormal shifted-Legendre polynomials of the copula ranks of the lags, in a fixed
order of increasing complexity, grouped in blocks.  With null residuals e_t = Y_t - Ybar, centred
regressors z_t, S = sum z_t e_t and Omega = sum e_t^2 z_t z_t' = L L' (Cholesky, in the fixed order),
eta = L^{-1} S gives the robust LM of the first k blocks exactly as LM(k) = sum_{j <= D_k} eta_j^2.
Under the MD null eta -> N(0, I): the profile is a random walk with independent chi2_{d_k} increments.
Functionals: adaptive Neyman AN = max_k (LM(k) - D_k)/sqrt(2 D_k), order selection OS = max_k LM(k)/D_k,
and the plain robust LM on all blocks.  p-values: score (multiplier) bootstrap of the whole profile,
eta* = L^{-1} S*, S* = sum z_t v_t e_t (Rademacher v), or the pivotal asymptotic law.

  SEQ1: lag 1, degrees 1..8, one polynomial per step (K = 8)
  SEQ2: lags 1-2, tensor terms P_i(u1) P_j(u2), 1 <= i + j <= 4, blocks by total degree (2,3,4,5; K = 14)
"""
import numpy as np
from scipy.special import eval_legendre
from scipy.stats import rankdata
from scipy.linalg import solve_triangular

def _leg(u, j):
    return np.ones_like(u) if j == 0 else np.sqrt(2*j + 1)*eval_legendre(j, 2*u - 1)

def seq_design(y, kind="SEQ1"):
    y = np.asarray(y, float)
    if kind == "SEQ1":
        Y = y[1:]; N = Y.size
        u1 = rankdata(y[:-1])/(N + 1)
        return Y, np.column_stack([_leg(u1, j) for j in range(1, 9)]), np.ones(8, int)
    if kind == "SEQ2":
        Y = y[2:]; N = Y.size
        u1 = rankdata(y[1:-1])/(N + 1); u2 = rankdata(y[:-2])/(N + 1)
        cols, blocks = [], []
        for deg in range(1, 5):
            tb = [(i, deg - i) for i in range(deg, -1, -1)]
            cols += [_leg(u1, i)*_leg(u2, j) for i, j in tb]
            blocks.append(len(tb))
        return Y, np.column_stack(cols), np.array(blocks)
    raise ValueError(kind)

_NULL = {}
def _null_law(blocks, R=1_000_000, seed=0):
    key = tuple(blocks)
    if key not in _NULL:
        D = np.cumsum(blocks)
        z = np.random.default_rng(seed).standard_normal((R, D[-1]))
        lm = np.cumsum(z**2, axis=1)[:, D - 1]
        _NULL[key] = {"AN": np.sort(np.max((lm - D)/np.sqrt(2*D), axis=1)),
                      "OS": np.sort(np.max(lm/D, axis=1))}
    return _NULL[key]

def seq_pvalues(Y, Z, blocks, V):
    """V: (B, N) Rademacher signs.  Returns bootstrap and asymptotic p-values."""
    e = Y - Y.mean()
    Zc = Z - Z.mean(0)
    A = Zc*e[:, None]
    L = np.linalg.cholesky(A.T @ A)
    D = np.cumsum(blocks)
    eta = solve_triangular(L, Zc.T @ e, lower=True)
    etab = solve_triangular(L, ((V*e[None, :]) @ Zc).T, lower=True).T
    lm, lmb = np.cumsum(eta**2)[D - 1], np.cumsum(etab**2, axis=1)[:, D - 1]
    an, anb = np.max((lm - D)/np.sqrt(2*D)), np.max((lmb - D)/np.sqrt(2*D), axis=1)
    os_, osb = np.max(lm/D), np.max(lmb/D, axis=1)
    nl = _null_law(blocks)
    asy = lambda s, x: 1.0 - np.searchsorted(s, x, side="left")/s.size
    return {"AN": float(np.mean(anb >= an)), "OS": float(np.mean(osb >= os_)),
            "LMall": float(np.mean(lmb[:, -1] >= lm[-1])),
            "AN.asy": float(asy(nl["AN"], an)), "OS.asy": float(asy(nl["OS"], os_)),
            "k_AN": int(np.argmax((lm - D)/np.sqrt(2*D)) + 1)}
