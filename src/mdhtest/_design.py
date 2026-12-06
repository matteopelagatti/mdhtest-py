"""Ranks, B-spline and Legendre bases, lag matrices and regression designs (paper Section 2).

Ported from the paper's reference implementation (dev/reference/python/mdtest.py and
seq_test.py) and the R package's core (R/core-design.R). The column order of the designs is
the one of the reference: the golden values depend on it.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import eval_legendre
from scipy.stats import rankdata


def ranks01(x: np.ndarray) -> np.ndarray:
    """Normalised ranks (empirical copula transform) rank / (N + 1), mid-ranks for ties."""
    return rankdata(x, method="average") / (x.shape[0] + 1.0)


def bs01(u: np.ndarray, k: int = 3) -> np.ndarray:
    """Cubic B-spline basis on [0, 1] with ``k`` columns.

    ``k - 3`` equally spaced interior knots, boundary knots 0 and 1, first basis function
    dropped, so that span{1, basis} is the whole spline space. For k = 3: cubic polynomials.
    """
    deg = 3
    n_int = k - deg
    inner = np.linspace(0.0, 1.0, n_int + 2)[1:-1] if n_int > 0 else np.array([])
    knots = np.concatenate([np.zeros(deg + 1), inner, np.ones(deg + 1)])
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    B = BSpline.design_matrix(u, knots, deg).toarray()
    return B[:, 1:]


def leg01(u: np.ndarray, m: int) -> np.ndarray:
    """Orthonormal shifted Legendre polynomial on [0, 1]: sqrt(2m+1) Legendre_m(2u - 1)."""
    if m == 0:
        return np.ones_like(u)
    return np.sqrt(2 * m + 1) * eval_legendre(m, 2 * u - 1)


def default_lags(T: int) -> np.ndarray:
    """Default lags of the additive design: 1, ..., floor(T^0.3)."""
    return np.arange(1, max(1, int(np.floor(T**0.3))) + 1)


def lag_matrix(y: np.ndarray, lags: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Response y_t (t = M+1..T), the (N, p) matrix of lagged values and M = max lag."""
    M = int(lags.max())
    T = y.size
    Z = np.column_stack([y[M - L : T - L] for L in lags])
    return y[M:], Z, M


def design_matrix(
    Z: np.ndarray, design: str = "additive", k: int = 3, directions: np.ndarray | None = None
) -> np.ndarray:
    """Design matrix with the intercept in column 0 (paper Section 2.3).

    additive   (A):  b(U_1), ..., b(U_p)
    tensor     (T):  additive + all pairwise products of the additive columns
                     (products of two columns of the same lag included)
    cross      (Tx): additive + products of columns of different lags only
    projection (R):  b(rank(beta_j' U) / (N + 1)), j = 1..q, directions beta (p x q)
    """
    N, p = Z.shape
    one = np.ones((N, 1))
    U = np.column_stack([ranks01(Z[:, i]) for i in range(p)])
    if design == "projection":
        P = U @ directions
        return np.column_stack([one] + [bs01(ranks01(P[:, j]), k) for j in range(P.shape[1])])
    blocks = [bs01(U[:, i], k) for i in range(p)]
    base = np.column_stack(blocks)
    if design == "tensor" and base.shape[1] > 1:
        i, j = np.triu_indices(base.shape[1], 1)
        return np.column_stack([one, base, base[:, i] * base[:, j]])
    if design == "cross" and p > 1:
        inter = []
        for a in range(p):
            for b in range(a + 1, p):
                inter.append((blocks[a][:, :, None] * blocks[b][:, None, :]).reshape(N, -1))
        return np.column_stack([one, base] + inter)
    return np.column_stack([one, base])


def design_colnames(lags: np.ndarray, design: str, k: int, q: int | None = None) -> list[str]:
    """Column names in the order of design_matrix(), intercept included (as in R)."""
    if design == "projection":
        names = [f"P{j}.b{i}" for j in range(1, q + 1) for i in range(1, k + 1)]
        return ["(Intercept)"] + names
    blocks = [[f"L{lag}.b{i}" for i in range(1, k + 1)] for lag in lags]
    base = [c for b in blocks for c in b]
    p = len(lags)
    out = ["(Intercept)"] + base
    if design == "tensor" and len(base) > 1:
        i, j = np.triu_indices(len(base), 1)
        out += [f"{base[a]}:{base[b]}" for a, b in zip(i, j, strict=True)]
    elif design == "cross" and p > 1:
        for a in range(p):
            for b in range(a + 1, p):
                out += [f"{ca}:{cb}" for ca in blocks[a] for cb in blocks[b]]
    return out


def orth_basis(X: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the column space of X (rank-revealing SVD)."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, s > tol * s[0]]


def complement_basis(a: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the orthogonal complement of the unit vector a in R^r."""
    r = a.size
    return np.linalg.svd(np.eye(r) - np.outer(a, a))[0][:, : r - 1]


def seq_design(y: np.ndarray, spec: str = "SEQ2") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Response, regressors and block sizes of the sequential designs (paper Section 5).

    SEQ1: lag 1, P_1(u1), ..., P_8(u1), one per block.
    SEQ2: lags 1-2, P_i(u1) P_j(u2) with 1 <= i + j <= 4, blocks by total degree
    (sizes 2, 3, 4, 5); within a block i = deg, deg - 1, ..., 0.
    """
    if spec == "SEQ1":
        Y = y[1:]
        u1 = ranks01(y[:-1])
        Z = np.column_stack([leg01(u1, j) for j in range(1, 9)])
        return Y, Z, np.ones(8, dtype=int)
    Y = y[2:]
    u1 = ranks01(y[1:-1])
    u2 = ranks01(y[:-2])
    cols, blocks = [], []
    for deg in range(1, 5):
        terms = [(i, deg - i) for i in range(deg, -1, -1)]
        cols += [leg01(u1, i) * leg01(u2, j) for i, j in terms]
        blocks.append(len(terms))
    return Y, np.column_stack(cols), np.array(blocks)
