"""
Fast, vectorised implementation of the spline/rank regression test of the
martingale difference hypothesis (MDH).

The design matrix and the four statistics (F, Chisq, HC3, WildBoot) reproduce
`doobpy.md_test` / `doobr::md_test` exactly (see `validate_against_doobpy.py`);
the only differences are computational:

* the wild bootstrap is evaluated for all B replications at once;
* the same Rademacher draws can be shared by several designs built on the same
  series;
* one extra statistic is returned, the heteroskedasticity-robust score (LM)
  statistic, which is not (yet) in the packages.

Notation follows the paper: T observations, lag set L, M = max L, N = T - M
effective observations, K slope regressors, d restrictions (K under the
constant-mean null, K + 1 under the zero-mean null).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from scipy.interpolate import BSpline

__all__ = ["bspline_basis", "copula", "design_matrix", "design_from_Z", "md_pvalues", "md_test",
           "default_lags", "rademacher"]


# --------------------------------------------------------------------------
# basis
# --------------------------------------------------------------------------
def bspline_basis(u: np.ndarray, df: int = 3) -> np.ndarray:
    """Cubic B-spline basis on [0, 1] with `df` columns and no intercept.

    Interior knots (df - 3 of them) are equally spaced, i.e. they sit at the
    quantiles of the uniform distribution; the first basis function is dropped,
    so that span{1, basis} is the whole spline space.  For df = 3 this is the
    space of cubic polynomials.  Identical to doobpy's `_bspline_basis`.
    """
    deg = 3
    n_int = max(df - deg, 0)
    qs = np.linspace(0.0, 1.0, n_int + 2)[1:-1] if n_int > 0 else np.array([])
    knots = np.concatenate([np.zeros(deg + 1), qs, np.ones(deg + 1)])
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    B = BSpline.design_matrix(u, knots, deg).toarray()
    return B[:, 1:] if B.shape[1] > df else B


def copula(col: np.ndarray) -> np.ndarray:
    """Empirical copula (rank) transform: rank / (N + 1)."""
    return st.rankdata(col) / (col.shape[0] + 1.0)


def default_lags(n: int) -> np.ndarray:
    return np.arange(1, max(1, int(np.floor(n ** 0.3))) + 1)


def lag_matrix(y: np.ndarray, lags) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    lags = np.asarray(lags, dtype=int)
    M = int(lags.max())
    n = y.size
    Z = np.column_stack([y[M - L:n - L] for L in lags])
    return y[M:], Z


def design_from_Z(Z, df=3, q=3, method="additive", rng=None, directions=None):
    """Design matrix (intercept in column 0) from the (N, p) matrix Z of
    conditioning variables.

    method: 'additive' | 'tensor' | 'random' as in the packages, plus
            'tensor2' (cross-lag products only, a genuine tensor product) and
            'rawpoly' (powers 1..df of the raw, unranked lags; ablation only).
    """
    N, p = Z.shape
    one = np.ones((N, 1))

    if method == "rawpoly":
        cols = [Z ** k for k in range(1, df + 1)]
        return np.column_stack([one] + cols)

    U = np.column_stack([copula(Z[:, i]) for i in range(p)])
    if method in ("additive", "tensor", "tensor2"):
        blocks = [bspline_basis(U[:, i], df) for i in range(p)]
        base = np.column_stack(blocks)
        if method == "tensor" and base.shape[1] > 1:
            i, j = np.triu_indices(base.shape[1], 1)
            return np.column_stack([one, base, base[:, i] * base[:, j]])
        if method == "tensor2" and p > 1:
            inter = []
            for a in range(p):
                for b in range(a + 1, p):
                    inter.append((blocks[a][:, :, None] * blocks[b][:, None, :])
                                 .reshape(N, -1))
            return np.column_stack([one, base] + inter)
        return np.column_stack([one, base])
    if method == "random":
        if directions is None:
            rng = np.random.default_rng(rng)
            directions = rng.standard_normal((p, q))
        P = U @ directions
        return np.column_stack([one] + [bspline_basis(copula(P[:, j]), df)
                                        for j in range(P.shape[1])])
    raise ValueError(method)


def design_matrix(y, lags=None, df=3, q=3, method="additive", rng=None,
                  directions=None):
    """Return (y_vec, X) for the series y, with X including the intercept."""
    y = np.asarray(y, dtype=float)
    if lags is None:
        lags = default_lags(y.size)
    y_vec, Z = lag_matrix(y, lags)
    return y_vec, design_from_Z(Z, df=df, q=q, method=method, rng=rng,
                                directions=directions)


def rademacher(B: int, N: int, rng) -> np.ndarray:
    return rng.integers(0, 2, size=(B, N), dtype=np.int8).astype(np.float64) * 2.0 - 1.0


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def md_pvalues(y_vec, X, zero_mean=True, B=499, rng=None, V=None,
               want=("F", "Chisq", "HC3", "WildBoot", "LM"), return_stats=False):
    """p-values of the requested statistics for a given design matrix.

    V : optional (B, N) array of Rademacher signs to use for the wild bootstrap.
    """
    y_vec = np.asarray(y_vec, dtype=float)
    N = y_vec.size
    out = {}
    Q, R = np.linalg.qr(X)
    diagR = np.abs(np.diag(R))
    rank = int(np.sum(diagR > 1e-10 * diagR.max()))
    if rank < X.shape[1]:
        # rank-deficient design: fall back on an orthonormal basis of col(X)
        Uu, s, _ = np.linalg.svd(X, full_matrices=False)
        Q = Uu[:, s > 1e-10 * s.max()]
        rank = Q.shape[1]
    df1 = N - rank
    if zero_mean:
        e0 = y_vec
        df0 = N
    else:
        e0 = y_vec - y_vec.mean()
        df0 = N - 1
    rss0 = float(e0 @ e0)
    proj = Q.T @ y_vec
    fitted = Q @ proj
    resid = y_vec - fitted
    rss1 = float(resid @ resid)
    d = df0 - df1
    if d <= 0 or df1 <= 0 or rss1 <= 1e-10:
        return {k: np.nan for k in want}
    f_obs = ((rss0 - rss1) / d) / (rss1 / df1)
    stats_ = {"F": f_obs, "d": d, "df1": df1}

    if "F" in want:
        out["F"] = float(st.f.sf(f_obs, d, df1))
    if "Chisq" in want:
        out["Chisq"] = float(st.chi2.sf(N * np.log(rss0 / rss1), d))
    if "HC3" in want:
        # work in the orthonormal basis Q: the Wald statistic of all slopes (and
        # the intercept under the zero-mean null) is invariant to the basis.
        h = np.clip(np.sum(Q * Q, axis=1), 0.0, 0.9999)
        om = resid / (1.0 - h)
        Qo = Q * om[:, None]
        Vq = Qo.T @ Qo                      # HC3 covariance of Q'y (bread = I)
        if zero_mean:
            wald = float(proj @ np.linalg.solve(Vq, proj))
        else:
            # restrictions: all coefficients except the intercept.  In the
            # Q-basis the intercept direction is a = Q'1 / sqrt(N); test the
            # component of the coefficient vector orthogonal to it.
            a = Q.T @ np.ones(N)
            a /= np.linalg.norm(a)
            # orthonormal complement of a in R^rank
            Hh = np.linalg.svd(np.eye(rank) - np.outer(a, a))[0][:, :rank - 1]
            b = Hh.T @ proj
            wald = float(b @ np.linalg.solve(Hh.T @ Vq @ Hh, b))
        stats_["HC3"] = wald
        out["HC3"] = float(st.f.sf(wald / d, d, df1))
    if "LM" in want:
        # heteroskedasticity-robust score statistic: variance estimated with
        # the null-imposed residuals e0.
        if zero_mean:
            S = Q.T @ e0
            Qe = Q * e0[:, None]
            lm = float(S @ np.linalg.solve(Qe.T @ Qe, S))
        else:
            a = Q.T @ np.ones(N)
            a /= np.linalg.norm(a)
            Hh = np.linalg.svd(np.eye(rank) - np.outer(a, a))[0][:, :rank - 1]
            Qc = Q @ Hh                     # orthonormal, orthogonal to 1
            S = Qc.T @ e0
            Qe = Qc * e0[:, None]
            lm = float(S @ np.linalg.solve(Qe.T @ Qe, S))
        stats_["LM"] = lm
        out["LM"] = float(st.chi2.sf(lm, d))
    boot = [w for w in want if w.startswith("WildBoot")]
    if boot:
        if V is None:
            rng = np.random.default_rng(rng)
            V = rademacher(B, N, rng)
        Es = V * e0[None, :]                # (B, N) bootstrap null residuals
        EQ = Es @ Q                         # (B, rank)
    if "WildBoot" in want:
        fit_s = np.sum(EQ ** 2, axis=1)
        if zero_mean:
            rss0_s = rss0
        else:
            rss0_s = rss0 - Es.sum(axis=1) ** 2 / N
        rss1_s = rss0 - fit_s
        f_s = ((rss0_s - rss1_s) / d) / (rss1_s / df1)
        out["WildBoot"] = float(np.mean(f_s >= f_obs))
    if "WildBootW" in want or "WildBootLM" in want:
        # Wild bootstrap of the heteroskedasticity-robust statistics, with the
        # same null-imposed Rademacher scheme as above.
        # Qt: orthonormal basis of the tested directions (orthogonal to the
        # constant under the constant-mean null), so that S = Qt'e0, S* = Qt'(v e0).
        if zero_mean:
            Qt, St = Q, EQ
        else:
            a = Q.T @ np.ones(N)
            a /= np.linalg.norm(a)
            Hh = np.linalg.svd(np.eye(rank) - np.outer(a, a))[0][:, :rank - 1]
            Qt, St = Q @ Hh, EQ @ Hh
        dd = Qt.shape[1]
        iu, ju = np.triu_indices(dd)
        S0 = Qt.T @ e0

        def sym(v):
            M = np.empty(v.shape[:-1] + (dd, dd))
            M[..., iu, ju] = v
            M[..., ju, iu] = v
            return M

        if "WildBootLM" in want:
            # Robust score statistic LM = S' Om^{-1} S, Om = sum_t e0_t^2 q_t q_t'.
            # Score (multiplier) bootstrap: S* = sum_t v_t e0_t q_t with Om held
            # fixed, i.e. LM = 1'P1 and LM* = v'Pv with P the projection on the
            # columns of diag(e0) Qt.  Under the zero-mean null this is exactly
            # the statistic recomputed on the bootstrap sample, since
            # (v_t e0_t)^2 = e0_t^2; under the constant-mean null it differs from
            # it only by the re-centring of the bootstrap sample.
            A0 = (Qt * e0[:, None]).T @ (Qt * e0[:, None])
            lm_obs = float(S0 @ np.linalg.solve(A0, S0))
            lm_s = np.sum(St * np.linalg.solve(A0, St.T).T, axis=1)
            stats_["WildBootLM"] = lm_obs
            out["WildBootLM"] = float(np.mean(lm_s >= lm_obs))
        if "WildBootW" in want:
            # HC3 Wald statistic recomputed on every bootstrap sample (Y*, X).
            hlev = np.clip(np.sum(Q * Q, axis=1), 0.0, 0.9999)
            P = Qt[:, iu] * Qt[:, ju]       # (N, dd(dd+1)/2) products of regressors
            w0 = (resid / (1.0 - hlev)) ** 2
            w_obs = float(S0 @ np.linalg.solve(sym(w0 @ P), S0))
            Rs = Es - EQ @ Q.T              # residuals of the regression of Y* on X
            Ws = ((Rs / (1.0 - hlev)[None, :]) ** 2).astype(np.float32)
            M = sym((Ws @ P.astype(np.float32)).astype(np.float64))
            try:
                x = np.linalg.solve(M, St[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                x = np.stack([np.linalg.lstsq(M[b], St[b], rcond=None)[0] for b in range(M.shape[0])])
            w_s = np.sum(St * x, axis=1)
            stats_["WildBootW"] = w_obs
            out["WildBootW"] = float(np.mean(w_s >= w_obs))
    if return_stats:
        return out, stats_
    return out


def md_test(y, lags=None, zero_mean=True, df=3, q=3, method="additive",
            test="F", B=499, random_state=None):
    """Drop-in equivalent of doobpy.md_test (same arguments, same p-value)."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y, dtype=float)
    if lags is None:
        lags = default_lags(y.size)
    y_vec, X = design_matrix(y, lags, df=df, q=q, method=method, rng=rng)
    return md_pvalues(y_vec, X, zero_mean=zero_mean, B=B, rng=rng,
                      want=(test,))[test]
