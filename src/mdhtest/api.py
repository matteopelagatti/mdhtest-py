"""Public functions of mdhtest: the tests of the martingale difference hypothesis.

Names, arguments and defaults are those of the R package mdhtest; see ``dev/API_NOTES.md`` in
the repository for the few differences.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from ._aq import aq_core
from ._avr import avr_core
from ._checks import (
    WILD,
    check_count,
    check_lags,
    check_number,
    check_series,
    data_name,
    draw_weights,
    fmt_lags,
    match_arg,
    resolve_weights,
)
from ._design import default_lags, design_colnames, design_matrix, lag_matrix, seq_design
from ._dl import dl_core, dl_core_recompute
from ._em import em_core
from ._gs import gs_core
from ._reg import reg_core
from ._seq import seq_core, seq_law_pvalue
from .results import BatteryResult, MDHTestResult

__all__ = [
    "mdh_reg",
    "mdh_seq",
    "mdh_aq",
    "mdh_avr",
    "mdh_dl",
    "mdh_gs",
    "mdh_em",
    "mdh_battery",
    "mdh_regressors",
    "mdh_weights",
]

DESIGNS = ("additive", "tensor", "cross", "projection")
BATTERY = ("reg", "seq", "aq", "avr", "dl1", "dl2", "gs", "em")
_NAN = float("nan")


# --------------------------------------------------------------------------- regressors
def _build_regressors(y, lags, design, k, q, directions, rng) -> dict:
    T = y.size
    k = check_count(k, "k", min=3)
    if lags is None:
        lags = default_lags(T) if design == "additive" else np.array([1, 2])
    lags = check_lags(lags, T)
    p = lags.size
    if design == "projection":
        if directions is None:
            q = p * (p + 1) // 2 if q is None else check_count(q, "q")
            directions = np.random.default_rng(rng).standard_normal((p, q))
        else:
            try:
                directions = np.asarray(directions, dtype=float)
            except (TypeError, ValueError):
                directions = None
            if directions is not None and directions.ndim == 1 and p == 1:
                directions = directions[None, :]
            if (directions is None or directions.ndim != 2 or directions.shape[0] != p
                    or not np.isfinite(directions).all()):
                raise ValueError("`directions` must be a numeric matrix with one row per lag "
                                 f"({p}).")
            if q is not None and check_count(q, "q") != directions.shape[1]:
                raise ValueError(f"`q` ({q}) differs from the number of columns of "
                                 f"`directions` ({directions.shape[1]}).")
            directions = directions.copy()
            q = directions.shape[1]
    else:
        q = None
        directions = None
    yv, Z, M = lag_matrix(y, lags)
    X = design_matrix(Z, design, k, directions)
    return {"y": yv, "X": X, "M": M, "N": yv.size, "lags": lags, "k": k, "q": q,
            "directions": directions, "colnames": design_colnames(lags, design, k, q)}


def mdh_regressors(y, lags=None, design: str = "additive", k: int = 3, q: int | None = None,
                   directions=None, rng=None) -> dict:
    """Regressors of the rank/spline regression test.

    Builds the response and the design matrix used by :func:`mdh_reg`, for transparency and
    for custom analyses.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 10 finite values, not constant).
    lags, design, k, q, directions
        As in :func:`mdh_reg`.
    rng : None, int or numpy.random.Generator, optional
        Source of the random projection directions (``design="projection"`` with
        ``directions=None``), passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    dict
        ``y``: the response :math:`Y_t`, :math:`t = M+1, \\dots, T`;
        ``X``: the :math:`N \\times (K+1)` design matrix, intercept in column 0;
        ``colnames``: the names of the columns of ``X``, such as ``"L1.b2"`` (lag 1, second
        basis function), ``"L1.b2:L2.b1"`` (a product) and ``"P3.b1"`` (third projection);
        ``M``: the largest lag; ``N``: the number of usable observations, :math:`T - M`;
        ``lags``, ``k``, ``q``, ``directions``: the settings used (``q`` and ``directions``
        are ``None`` except for the projection design).

    Notes
    -----
    The design matrix is invariant to strictly increasing transformations of ``y``.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_regressors
    >>> r = mdh_regressors(np.random.default_rng(1).standard_normal(200), lags=[1, 2],
    ...                    design="tensor")
    >>> r["X"].shape
    (198, 22)
    >>> r["colnames"][:3]
    ['(Intercept)', 'L1.b1', 'L1.b2']
    """
    design = match_arg(design, DESIGNS, "design")
    y = check_series(y)
    return _build_regressors(y, lags, design, k, q, directions, rng)


# --------------------------------------------------------------------------- mdh_reg
def mdh_reg(y, lags=None, design: str = "additive", k: int = 3, q: int | None = None,
            directions=None, null: str = "mean", statistic: str = "auto",
            critical: str = "bootstrap", B: int = 499, weights=None, rng=None
            ) -> MDHTestResult:
    """Rank/spline regression test of the martingale difference hypothesis.

    Tests whether the conditional mean of a time series given its past is zero, or constant,
    by regressing the series on cubic B-spline functions of the ranks of its own lags and
    testing the joint significance of the regressors (Pelagatti, 2026).

    Parameters
    ----------
    y : array_like
        The series: 1-D array-like (list, :class:`numpy.ndarray`, :class:`pandas.Series`)
        of at least 10 finite values, not constant.
    lags : sequence of int, optional
        The lags whose ranks enter the regression. Default ``1, ..., floor(T**0.3)`` for the
        additive design (3, 5 and 7 lags for T = 100, 300 and 1000) and ``[1, 2]`` for the
        other designs.
    design : {"additive", "tensor", "cross", "projection"}
        The regressors (see Notes).
    k : int, default 3
        Number of B-spline functions per lag or projection, ``k >= 3``; ``k = 3`` gives
        cubic polynomials.
    q : int, optional
        Number of random projections for ``design="projection"``. Default :math:`p(p+1)/2`
        (3 for two lags, 6 for three), the number of rank-one matrices that span the
        quadratic forms in :math:`p` variables.
    directions : array_like, optional
        :math:`p \\times q` matrix of projection directions. If None they are drawn from
        ``rng`` (standard normal) and returned in ``details["design"]["directions"]``. The
        projection test is a randomised test: report the seed.
    null : {"mean", "zero"}
        ``"mean"``: :math:`H_0^{(\\mu)}: E[Y_t \\mid \\mathcal F_{t-1}] = \\mu` for some
        :math:`\\mu` (the level is free; the usual form for asset returns). ``"zero"``:
        :math:`H_0^{(0)}: E[Y_t \\mid \\mathcal F_{t-1}] = 0` (the martingale difference
        hypothesis proper, e.g. for residuals).
    statistic : {"auto", "LM", "F", "Wald", "LR"}
        The reported statistic (see Notes). ``"auto"`` follows the rule of thumb of the paper
        (Section 8): the robust score statistic LM when :math:`d \\le T/30`, F otherwise.
    critical : {"bootstrap", "asymptotic"}
        Wild-bootstrap or tabulated critical values.
    B : int, default 499
        Number of bootstrap replications (ignored when ``weights`` is given).
    weights : array_like, optional
        Bootstrap weights: a B x T array, one column per observation (observations
        :math:`t = M+1, \\dots, T` use the last N columns), or a B x N array. If None,
        Rademacher weights are drawn from ``rng``. Passing the same weights to several tests
        makes them use the same bootstrap draws.
    rng : None, int or numpy.random.Generator, optional
        Source of the bootstrap weights and of the projection directions, passed to
        :func:`numpy.random.default_rng`. Numpy's global random state is never used.

    Returns
    -------
    MDHTestResult
        ``statistic``, ``statistic_name``, ``parameter`` (``{"d": d}``), ``pvalue``,
        ``method``, ``critical`` and

        - ``table``: rows ``F``, ``LR``, ``Wald``, ``LM``; columns ``statistic``,
          ``p_asymptotic`` and ``p_bootstrap`` (the F and LM bootstraps share the same
          weights; the LR row repeats the F bootstrap p-value, since LR is a monotone function
          of F; the Wald bootstrap is computed only when ``statistic="Wald"``; NaN where not
          computed);
        - ``boot``: bootstrap draws of the reported statistic (None for asymptotic critical
          values);
        - ``details["design"]``: dict with ``design``, ``lags``, ``k``, ``q``, ``directions``,
          ``d``, ``N``, ``null``, ``colnames``;
        - ``details["coefficients"]``: least-squares coefficients of the regression of
          :math:`Y_t` on :math:`x_t = (1, w_t')'`, by column name.

    Notes
    -----
    **Regressors.** For the lags :math:`L = \\{l_1 < \\dots < l_p\\}`, :math:`M = l_p`, the
    usable observations are :math:`t = M+1, \\dots, T` and :math:`N = T - M`. Each lag is
    replaced by its normalised rank :math:`U_{t,i} = \\mathrm{rank}(Y_{t-l_i})/(N+1)`
    (mid-ranks for ties). With :math:`b(u)` the last :math:`k` functions of the cubic B-spline
    basis on [0, 1] with :math:`k-3` equally spaced interior knots, the regressors
    :math:`w_t` are

    - ``"additive"`` (A): :math:`b(U_{t,1}), \\dots, b(U_{t,p})`, :math:`pk` regressors;
    - ``"tensor"`` (T): the additive regressors and all their pairwise products (products of
      two functions of the same lag included), :math:`pk(pk+1)/2` regressors;
    - ``"cross"`` (T×): the additive regressors and the products of functions of different
      lags only, :math:`pk + k^2 p(p-1)/2` regressors;
    - ``"projection"`` (R): :math:`b(\\tilde U_{t,1}), \\dots, b(\\tilde U_{t,q})`, where
      :math:`\\tilde U_{t,j}` is the normalised rank of :math:`\\beta_j' U_t` and the
      directions :math:`\\beta_j` are drawn from :math:`N(0, I_p)`; :math:`qk` regressors.

    **Statistics.** Let :math:`(\\tilde y_t, z_t) = (Y_t, x_t)` under :math:`H_0^{(0)}`, with
    :math:`x_t = (1, w_t')'`, and :math:`(Y_t - \\bar Y, w_t - \\bar w)` under
    :math:`H_0^{(\\mu)}`; :math:`d = \\dim z_t` restrictions are tested,
    :math:`S_N = N^{-1/2}\\sum_t z_t \\tilde y_t`, :math:`RSS_0 = \\sum_t \\tilde y_t^2`, and
    :math:`RSS_1`, :math:`e_t`, :math:`h_t` are the residual sum of squares, residuals and
    leverages of the regression of :math:`Y_t` on :math:`x_t`.

    - ``"F"``: :math:`F_N = \\{(RSS_0 - RSS_1)/d\\} / \\{RSS_1/(N-K-1)\\}`, referred to
      :math:`F_{d, N-K-1}`;
    - ``"LR"``: :math:`LR_N = N \\log(RSS_0/RSS_1)`, referred to :math:`\\chi^2_d`;
    - ``"Wald"``: :math:`W_N = S_N' \\hat\\Omega^{-1} S_N` with the HC3 estimator
      :math:`\\hat\\Omega = N^{-1}\\sum_t e_t^2 (1-h_t)^{-2} z_t z_t'` (MacKinnon and White,
      1985); :math:`W_N/d` is referred to :math:`F_{d, N-K-1}`;
    - ``"LM"``: the robust score statistic :math:`LM_N = S_N'\\tilde\\Omega^{-1}S_N`,
      :math:`\\tilde\\Omega = N^{-1}\\sum_t \\tilde y_t^2 z_t z_t'`, equivalently
      :math:`\\iota' P_A \\iota` with :math:`A` the matrix with rows
      :math:`\\tilde y_t z_t'`; referred to :math:`\\chi^2_d`.

    **Wild bootstrap.** With Rademacher weights :math:`v_t`, the bootstrap series is
    :math:`Y_t^* = v_t Y_t` under :math:`H_0^{(0)}` and
    :math:`Y_t^* = \\bar Y + v_t(Y_t - \\bar Y)` under :math:`H_0^{(\\mu)}`, with the
    regressors held fixed (Wu, 1986; Liu, 1988; Davidson and Flachaire, 2008). :math:`F^*`
    and :math:`W^*` are recomputed on :math:`(Y^*, X)`; the score bootstrap is
    :math:`LM^* = v' P_A v` with :math:`\\tilde\\Omega` held fixed (Kline and Santos, 2012).
    The p-value is the share of bootstrap statistics :math:`\\ge` the observed one.

    References
    ----------
    Pelagatti, M. (2026). Testing the martingale difference hypothesis with rank-transformed
    spline regressions. Working paper, University of Milano-Bicocca.

    MacKinnon, J. G. and White, H. (1985). Some heteroskedasticity-consistent covariance
    matrix estimators with improved finite sample properties. *Journal of Econometrics*,
    29(3), 305-325.

    Davidson, R. and Flachaire, E. (2008). The wild bootstrap, tamed at last. *Journal of
    Econometrics*, 146(1), 162-169.

    Kline, P. and Santos, A. (2012). A score based approach to wild bootstrap inference.
    *Journal of Econometric Methods*, 1(1), 23-41.

    See Also
    --------
    mdh_seq : the sequential (data-driven) version.
    mdh_regressors : the design matrix.
    mdh_battery : several tests at once.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_reg
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> y = 100 * np.diff(np.log(load_eustockmarkets()["SMI"]))
    >>> r = mdh_reg(y, lags=[1], B=99, rng=1)
    >>> print(r)                                                  # doctest: +SKIP
    >>> mdh_reg(y, design="tensor", statistic="F", critical="asymptotic").pvalue  # doctest: +SKIP
    """
    dname = data_name(y)
    design = match_arg(design, DESIGNS, "design")
    null = match_arg(null, ("mean", "zero"), "null")
    statistic = match_arg(statistic, ("auto", "LM", "F", "Wald", "LR"), "statistic")
    critical = match_arg(critical, ("bootstrap", "asymptotic"), "critical")
    y = check_series(y)
    T = y.size
    gen = np.random.default_rng(rng)
    reg = _build_regressors(y, lags, design, k, q, directions, gen)
    N = reg["N"]
    if N - reg["X"].shape[1] < 2:
        raise ValueError(f"The series is too short for this design: {N} usable observations "
                         f"for {reg['X'].shape[1]} regressors (intercept included).")
    V = resolve_weights(weights, B, T, N, gen) if critical == "bootstrap" else None
    r = reg_core(reg["y"], reg["X"], null, V, wald_boot=statistic == "Wald")
    stat = statistic
    if statistic == "auto":
        stat = "LM" if r["d"] <= T / 30 else "F"
    boot_ok = V is not None
    table = {
        "F": {"statistic": r["F"], "p_asymptotic": r["p_F_asy"],
              "p_bootstrap": r["p_F_boot"] if boot_ok else _NAN},
        "LR": {"statistic": r["LR"], "p_asymptotic": r["p_LR_asy"],
               "p_bootstrap": r["p_F_boot"] if boot_ok else _NAN},
        "Wald": {"statistic": r["Wald"], "p_asymptotic": r["p_Wald_asy_F"],
                 "p_bootstrap": r.get("p_Wald_boot", _NAN) if boot_ok else _NAN},
        "LM": {"statistic": r["LM"], "p_asymptotic": r["p_LM_asy"],
               "p_bootstrap": r["p_LM_boot"] if boot_ok else _NAN},
    }
    boot = None
    if boot_ok:
        boot = {"F": lambda: r["F_boot"], "LM": lambda: r["LM_boot"],
                "Wald": lambda: r["Wald_boot"],
                "LR": lambda: N * np.log1p(r["d"] * r["F_boot"] / r["df1"])}[stat]()
    pcol = "p_bootstrap" if critical == "bootstrap" else "p_asymptotic"

    coefs = np.linalg.lstsq(reg["X"], reg["y"], rcond=None)[0]
    stat_label = {"F": "F", "LR": "LR", "Wald": "HC3 Wald", "LM": "robust score (LM)"}[stat]
    if critical == "bootstrap":
        crit_txt = f"wild bootstrap, B = {V.shape[0]}"
    else:
        crit_txt = {"F": "F distribution", "Wald": "W/d against the F distribution"}.get(
            stat, "chi-squared distribution")
    method = (
        "Rank/spline regression test of the martingale difference hypothesis: "
        f"{design} design, lags {fmt_lags(reg['lags'])}, k = {reg['k']}"
        + (f", q = {reg['q']}" if design == "projection" else "")
        + "; H0: " + ("constant conditional mean" if null == "mean" else "zero conditional mean")
        + f"; {stat_label} statistic"
        + (" (auto: d <= T/30 gives LM, else F)" if statistic == "auto" else "")
        + f", {crit_txt}"
    )
    return MDHTestResult(
        statistic=float(table[stat]["statistic"]), statistic_name=stat,
        parameter={"d": int(r["d"])}, pvalue=float(table[stat][pcol]), method=method,
        data_name=dname, critical=critical, table=table, boot=boot,
        details={
            "design": {"design": design, "lags": reg["lags"], "k": reg["k"], "q": reg["q"],
                       "directions": reg["directions"], "d": int(r["d"]), "N": N, "null": null,
                       "colnames": reg["colnames"]},
            "coefficients": dict(zip(reg["colnames"], coefs.tolist(), strict=True)),
        },
        test="reg",
    )


# --------------------------------------------------------------------------- mdh_seq
def mdh_seq(y, spec: str = "SEQ2", functional: str = "AN", critical: str = "bootstrap",
            B: int = 499, weights=None, nsim: int = 200_000, rng=None) -> MDHTestResult:
    """Sequential (data-driven) regression tests of the martingale difference hypothesis.

    Nested versions of the rank regression test (Pelagatti, 2026, Section 5): the test
    regressors are ordered in blocks from the simplest to the most complex, the robust score
    statistics of all the nested tests are computed at once, and an adaptive Neyman or
    order-selection functional of their profile is referred to its bootstrap or asymptotic
    null distribution. The null hypothesis is
    :math:`H_0^{(\\mu)}: E[Y_t \\mid \\mathcal F_{t-1}] = \\mu`.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 20 values for SEQ1 and 30 for SEQ2, finite, not constant).
    spec : {"SEQ2", "SEQ1"}
        The specification (see Notes).
    functional : {"AN", "OS", "LM"}
        Adaptive Neyman, order selection, or the robust score statistic of all blocks.
    critical : {"bootstrap", "asymptotic"}
        Score bootstrap or asymptotic critical values.
    B : int, default 499
        Number of bootstrap replications (ignored when ``weights`` is given).
    weights : array_like, optional
        Bootstrap weights: a B x T array (the last N columns are used: N = T - 1 for SEQ1,
        T - 2 for SEQ2) or a B x N array. If None, Rademacher weights are drawn from ``rng``.
    nsim : int, default 200000
        Kept for compatibility with the R package, where it is documented as the number of
        draws used to simulate the null law of custom block structures; not used by SEQ1 and
        SEQ2, whose laws are precomputed.
    rng : None, int or numpy.random.Generator, optional
        Source of the bootstrap weights, passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    MDHTestResult
        ``statistic``, ``parameter`` (``{"d": d}``, the number of regressors of the largest
        design), ``pvalue``, ``method``, ``critical``, ``table`` (rows ``AN``, ``OS``, ``LM``;
        columns ``statistic``, ``p_asymptotic``, ``p_bootstrap``, from the same weights; NaN
        when ``critical="asymptotic"``), ``boot`` (bootstrap draws of the reported
        functional) and ``details`` with

        - ``profile``: :math:`LM(1), \\dots, LM(J)`;
        - ``selected``: the step (from 1) at which the AN functional attains its maximum: it
          indicates the kind of departure that drives a rejection;
        - ``blocks``: the block sizes.

    Notes
    -----
    **Specifications.** Regressors are the orthonormal shifted Legendre polynomials
    :math:`P_m(u) = \\sqrt{2m+1}\\, \\mathrm{Legendre}_m(2u-1)` of the normalised ranks of the
    lags, centred.

    - ``"SEQ1"``: lag 1, :math:`P_1(U_{t,1}), \\dots, P_8(U_{t,1})`, one polynomial per block
      (:math:`J = d = 8`). The first three steps span the additive design with one lag and
      :math:`k = 3`.
    - ``"SEQ2"``: lags 1 and 2, the products :math:`P_i(U_{t,1}) P_j(U_{t,2})` with
      :math:`1 \\le i + j \\le 4`, in blocks of equal total degree (sizes 2, 3, 4, 5;
      :math:`d = 14`); within a block :math:`i` runs from the degree down to 0.

    **Statistics.** With :math:`D_j` the number of regressors in the first :math:`j` blocks
    and :math:`LM(j)` the robust score statistic of the :math:`j`-th nested test, computed from
    one Cholesky factorisation :math:`\\tilde\\Omega = LL'` as the partial sums of squares of
    :math:`\\eta = L^{-1}S_N`:

    - ``"AN"`` (adaptive Neyman; Fan, 1996): :math:`\\max_j (LM(j) - D_j)/\\sqrt{2 D_j}`;
    - ``"OS"`` (order selection): :math:`\\max_j LM(j)/D_j`;
    - ``"LM"``: :math:`LM(J)`, the robust score statistic of the largest design.

    Under the null :math:`\\eta` is asymptotically :math:`N(0, I_d)`, so the profile converges
    to partial sums of independent :math:`\\chi^2` increments with the block sizes as degrees
    of freedom (Theorem 5 of the paper). The asymptotic p-values of AN and OS use this law,
    simulated once with :math:`10^6` draws and shipped with the package; that of LM is
    :math:`\\chi^2_d`. The score bootstrap (Kline and Santos, 2012) uses
    :math:`\\eta^* = L^{-1}S_N^*`, :math:`S_N^* = N^{-1/2}\\sum_t z_t v_t \\tilde y_t`, with
    Rademacher :math:`v_t`.

    SEQ2 with the AN functional and the score bootstrap is the paper's "safest single choice"
    when there is no prior information on the lag or form of a departure.

    References
    ----------
    Pelagatti, M. (2026). Testing the martingale difference hypothesis with rank-transformed
    spline regressions. Working paper, University of Milano-Bicocca.

    Fan, J. (1996). Test of significance based on wavelet thresholding and Neyman's
    truncation. *Journal of the American Statistical Association*, 91(434), 674-688.

    Kline, P. and Santos, A. (2012). A score based approach to wild bootstrap inference.
    *Journal of Econometric Methods*, 1(1), 23-41.

    See Also
    --------
    mdh_reg

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_seq
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> y = 100 * np.diff(np.log(load_eustockmarkets()["SMI"]))
    >>> r = mdh_seq(y, B=99, rng=1)
    >>> r.details["selected"]                                     # doctest: +SKIP
    >>> mdh_seq(y, "SEQ1", critical="asymptotic").pvalue          # doctest: +SKIP
    """
    dname = data_name(y)
    spec = match_arg(spec, ("SEQ2", "SEQ1"), "spec")
    functional = match_arg(functional, ("AN", "OS", "LM"), "functional")
    critical = match_arg(critical, ("bootstrap", "asymptotic"), "critical")
    y = check_series(y, min_T=20 if spec == "SEQ1" else 30)
    T = y.size
    Y, Z, blocks = seq_design(y, spec)
    N = Y.size
    V = resolve_weights(weights, B, T, N, rng) if critical == "bootstrap" else None
    try:
        r = seq_core(Y, Z, blocks, V)
    except np.linalg.LinAlgError as err:
        raise ValueError(f"The sequential test could not be computed ({err}); is the series "
                         "too short?") from None
    K = r["K"]
    table = {
        "AN": {"statistic": r["AN"], "p_asymptotic": seq_law_pvalue(spec, "AN", r["AN"])},
        "OS": {"statistic": r["OS"], "p_asymptotic": seq_law_pvalue(spec, "OS", r["OS"])},
        "LM": {"statistic": r["LMall"], "p_asymptotic": float(stats.chi2.sf(r["LMall"], K))},
    }
    boot = None
    for row, key in (("AN", "p_AN_boot"), ("OS", "p_OS_boot"), ("LM", "p_LMall_boot")):
        table[row]["p_bootstrap"] = r[key] if V is not None else _NAN
    if V is not None:
        boot = {"AN": r["AN_boot"], "OS": r["OS_boot"], "LM": r["LMall_boot"]}[functional]
    pcol = "p_bootstrap" if critical == "bootstrap" else "p_asymptotic"
    fname = {"AN": "adaptive Neyman", "OS": "order selection",
             "LM": "robust score (all blocks)"}[functional]
    if critical == "bootstrap":
        crit_txt = f"score bootstrap, B = {V.shape[0]}"
    else:
        crit_txt = "chi-squared distribution" if functional == "LM" else "asymptotic null law"
    method = (
        "Sequential regression test of the martingale difference hypothesis: " + spec
        + (" (lag 1, Legendre degrees 1-8)" if spec == "SEQ1"
           else " (lags 1-2, Legendre products of total degree 1-4)")
        + f"; H0: constant conditional mean; {fname} statistic, {crit_txt}"
    )
    return MDHTestResult(
        statistic=float(table[functional]["statistic"]), statistic_name=functional,
        parameter={"d": K}, pvalue=float(table[functional][pcol]), method=method,
        data_name=dname, critical=critical, table=table, boot=boot,
        details={"profile": r["LM_profile"], "selected": r["k_AN"], "blocks": blocks},
        test="seq",
    )


# --------------------------------------------------------------------------- competitors
def mdh_aq(y, max_lag: int = 10, q: float = 2.4) -> MDHTestResult:
    """Automatic portmanteau test (Escanciano and Lobato, 2009).

    Robust Box-Pierce test of the absence of autocorrelation with a data-driven number of
    lags.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 10 finite values, not constant).
    max_lag : int, default 10
        Largest number of lags considered.
    q : float, default 2.4
        Constant of the switching rule (the value recommended by Escanciano and Lobato).

    Returns
    -------
    MDHTestResult
        Statistic ``AQ``, ``parameter = {"lag": selected number of lags}``, asymptotic
        p-value.

    Notes
    -----
    With :math:`\\hat\\gamma_j` the sample autocovariances of the demeaned series
    :math:`\\tilde y_t` and :math:`\\hat\\tau_j = (T-j)^{-1}\\sum_t \\tilde y_t^2
    \\tilde y_{t-j}^2`, the robust autocorrelations are
    :math:`\\tilde\\rho_j^2 = \\hat\\gamma_j^2/\\hat\\tau_j` and
    :math:`Q_p = T\\sum_{j=1}^p \\tilde\\rho_j^2`. The number of lags maximises
    :math:`Q_p - \\pi(p, T)` over :math:`1 \\le p \\le` ``max_lag``, with the switching
    penalty :math:`\\pi = p \\log T` if :math:`\\sqrt T \\max_j |\\tilde\\rho_j| \\le
    \\sqrt{q \\log T}`, and :math:`2p` otherwise. The statistic :math:`Q_{\\tilde p}` is
    referred to :math:`\\chi^2_1`. The test is sensitive to autocorrelation only, not to
    non-linear departures from the martingale difference hypothesis.

    References
    ----------
    Escanciano, J. C. and Lobato, I. N. (2009). An automatic Portmanteau test for serial
    correlation. *Journal of Econometrics*, 151(2), 140-149.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_aq
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> r = mdh_aq(100 * np.diff(np.log(load_eustockmarkets()["FTSE"])))
    >>> r.parameter                                               # doctest: +SKIP
    """
    dname = data_name(y)
    y = check_series(y)
    max_lag = check_count(max_lag, "max_lag")
    if max_lag >= y.size - 1:
        raise ValueError("`max_lag` must be smaller than the length of `y` minus 1.")
    q = check_number(q, "q")
    r = aq_core(y, max_lag, q)
    return MDHTestResult(
        statistic=r["stat"], statistic_name="AQ", parameter={"lag": r["lag"]}, pvalue=r["p"],
        method="Automatic portmanteau test (Escanciano and Lobato, 2009)", data_name=dname,
        critical="asymptotic", test="aq")


def mdh_avr(y, B: int = 499, wild: str = "normal", weights=None, demean: bool = True,
            rng=None) -> MDHTestResult:
    """Automatic variance ratio test (Choi, 1999) with wild bootstrap (Kim, 2009).

    Variance ratio test with the quadratic spectral (QS) kernel and a data-driven bandwidth,
    and wild-bootstrap critical values.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 10 finite values, not constant).
    B : int, default 499
        Number of bootstrap replications (ignored when ``weights`` is given).
    wild : {"normal", "mammen", "rademacher"}
        Distribution of the bootstrap weights (see :func:`mdh_weights`). The default normal
        weights match ``vrtest::AutoBoot.test``.
    weights : array_like, optional
        B x T array of bootstrap weights. If None, they are drawn from ``rng``.
    demean : bool, default True
        Whether to demean the series first.
    rng : None, int or numpy.random.Generator, optional
        Source of the bootstrap weights, passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    MDHTestResult
        Statistic ``AVR``, ``parameter = {"bandwidth": l}``, bootstrap p-value, and ``boot``
        (the bootstrap statistics).

    Notes
    -----
    The statistic is :math:`AVR = \\sqrt{T/l}\\,\\{\\widehat{VR}(l) - 1\\}/\\sqrt 2`, with
    :math:`\\widehat{VR}(l) = 1 + 2\\sum_{i=1}^{T-1} k_{QS}(i/l)\\hat\\rho_i` and the bandwidth
    :math:`l = 1.3221\\,\\{4\\hat\\alpha^2 T/(1-\\hat\\alpha)^4\\}^{1/5}` from an AR(1) fit
    computed as in ``vrtest::AR1`` (which drops the last observation). The bootstrap series
    are :math:`w_t \\tilde y_t`; the p-value is two-sided, the share of
    :math:`|AVR^*| > |AVR|`.

    References
    ----------
    Choi, I. (1999). Testing the random walk hypothesis for real exchange rates. *Journal of
    Applied Econometrics*, 14(3), 293-308.

    Kim, J. H. (2009). Automatic variance ratio test under conditional heteroskedasticity.
    *Finance Research Letters*, 6(3), 179-185.

    Kim, J. H. (2023). vrtest: Variance Ratio Tests and Other Tests for Martingale Difference
    Hypothesis. R package version 1.2.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_avr
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> r = mdh_avr(100 * np.diff(np.log(load_eustockmarkets()["FTSE"])), B=99, rng=1)
    """
    dname = data_name(y)
    wild = match_arg(wild, ("normal", "mammen", "rademacher"), "wild")
    y = check_series(y)
    T = y.size
    W = resolve_weights(weights, B, T, T, rng, wild, allow_N=False)
    r = avr_core(y, W, demean=bool(demean))
    return MDHTestResult(
        statistic=r["stat"], statistic_name="AVR", parameter={"bandwidth": r["lq"]},
        pvalue=r["p_boot"],
        method=("Automatic variance ratio test (Choi, 1999); wild bootstrap (Kim, 2009), "
                f"{wild} weights, B = {W.shape[0]}"),
        data_name=dname, critical="bootstrap", boot=r["stat_boot"], test="avr")


def mdh_dl(y, p: int = 1, statistic: str = "CvM", B: int = 499, wild: str = "mammen",
           weights=None, bootstrap: str = "fixed", rng=None) -> MDHTestResult:
    """Test of Dominguez and Lobato (2003).

    Cramér-von Mises and Kolmogorov-Smirnov tests of the martingale difference hypothesis
    based on the marked empirical process with indicator functions of :math:`p` lags.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 10 finite values, not constant).
    p : int, default 1
        Number of lags in the conditioning set.
    statistic : {"CvM", "KS"}
        Cramér-von Mises (default) or Kolmogorov-Smirnov.
    B : int, default 499
        Number of bootstrap replications (ignored when ``weights`` is given).
    wild : {"mammen", "rademacher", "normal"}
        Distribution of the bootstrap weights (see :func:`mdh_weights`).
    weights : array_like, optional
        B x T array of bootstrap weights. If None, they are drawn from ``rng``.
    bootstrap : {"fixed", "recompute"}
        ``"fixed"`` holds the conditioning indicators at their sample values (as in the
        original paper and in Pelagatti, 2026); ``"recompute"`` recomputes the statistics on
        each bootstrap series, indicators included, as ``vrtest`` does (slower).
    rng : None, int or numpy.random.Generator, optional
        Source of the bootstrap weights, passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    MDHTestResult
        ``parameter = {"p": p}``, bootstrap p-value, ``table`` (rows ``CvM``, ``KS``; columns
        ``statistic``, ``p_bootstrap``, from the same weights) and ``boot``.

    Notes
    -----
    With :math:`\\tilde y_t` the demeaned series, :math:`Z_t = (\\tilde y_{t-1}, \\dots,
    \\tilde y_{t-p})` and :math:`c_j = \\sum_{t} \\tilde y_t 1(Z_t \\le Z_j)` (componentwise
    inequality), the statistics on the scale of ``vrtest::DLtest`` are
    :math:`C_p = \\sum_j c_j^2 / \\{\\hat\\sigma^2 (n-p)^2\\}` (CvM) and
    :math:`K_p = \\max_j |c_j| / \\{\\hat\\sigma\\sqrt{n-p}\\}` (KS), with
    :math:`\\hat\\sigma^2 = \\sum_t \\tilde y_t^2/(n-p)`.

    The wild bootstrap multiplies the demeaned series by recentred weights and demeans it
    again, as in ``vrtest::DL.test``. The p-value is the share of bootstrap statistics greater
    than the observed one (with ``bootstrap="recompute"``, of absolute values, as in
    ``vrtest``). For ``p = 1`` the statistic is computed by sorting (:math:`O(n \\log n)`);
    for ``p >= 2`` through the :math:`(n-p)^2` dominance matrix, which limits the series
    length to a few thousand observations.

    References
    ----------
    Dominguez, M. A. and Lobato, I. N. (2003). Testing the martingale difference hypothesis.
    *Econometric Reviews*, 22(4), 351-377.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_dl
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> r = mdh_dl(100 * np.diff(np.log(load_eustockmarkets()["SMI"])), B=99, rng=1)
    """
    dname = data_name(y)
    statistic = match_arg(statistic, ("CvM", "KS"), "statistic")
    wild = match_arg(wild, ("mammen", "rademacher", "normal"), "wild")
    bootstrap = match_arg(bootstrap, ("fixed", "recompute"), "bootstrap")
    y = check_series(y)
    T = y.size
    p = check_count(p, "p")
    if p >= T - 2:
        raise ValueError(f"`p` is too large for a series of length {T}.")
    W = resolve_weights(weights, B, T, T, rng, wild, allow_N=False)
    r = dl_core(y, p, W) if bootstrap == "fixed" else dl_core_recompute(y, p, W)
    table = {"CvM": {"statistic": r["Cp"], "p_bootstrap": r["p_Cp_boot"]},
             "KS": {"statistic": r["Kp"], "p_bootstrap": r["p_Kp_boot"]}}
    held = "held fixed" if bootstrap == "fixed" else "recomputed"
    sname = "Cramer-von Mises" if statistic == "CvM" else "Kolmogorov-Smirnov"
    return MDHTestResult(
        statistic=float(table[statistic]["statistic"]), statistic_name=statistic,
        parameter={"p": p}, pvalue=float(table[statistic]["p_bootstrap"]),
        method=(f"Dominguez-Lobato test of the martingale difference hypothesis: {sname} "
                f"statistic, wild bootstrap ({wild} weights, indicators {held}), "
                f"B = {W.shape[0]}"),
        data_name=dname, critical="bootstrap", table=table,
        boot=r["Cp_boot"] if statistic == "CvM" else r["Kp_boot"], test="dl")


def mdh_gs(y, B: int = 499, wild: str = "mammen", weights=None, rng=None) -> MDHTestResult:
    """Generalized spectral test (Escanciano and Velasco, 2006).

    Cramér-von Mises test of the martingale difference hypothesis based on the generalized
    spectral distribution function, with wild-bootstrap critical values.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 10 finite values, not constant).
    B : int, default 499
        Number of bootstrap replications (ignored when ``weights`` is given).
    wild : {"mammen", "rademacher", "normal"}
        Distribution of the bootstrap weights (see :func:`mdh_weights`).
    weights : array_like, optional
        B x T array of bootstrap weights. If None, they are drawn from ``rng``.
    rng : None, int or numpy.random.Generator, optional
        Source of the bootstrap weights, passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    MDHTestResult
        Statistic ``D2``, no parameter, bootstrap p-value and ``boot``.

    Notes
    -----
    The statistic is

    .. math::

        D_n^2 = \\sum_{j=1}^{n-1} \\frac{1}{(j\\pi)^2 (n-j+1)}
        \\frac{\\tilde y_{j+1:n}' K \\tilde y_{j+1:n}}{\\widehat{\\mathrm{var}}(y)},

    with :math:`K_{st} = \\exp\\{-(y_s - y_t)^2/2\\}` the Gaussian kernel of the raw lagged
    values, as in ``vrtest::Gen.Spec.Test``. Because the kernel acts on the raw values,
    **the test is not invariant to the scale of the series**; like ``vrtest``, it is applied
    to the series as given. It is computed in :math:`O(M n \\log n)` operations through a
    trapezoid Fourier representation of the kernel and FFT cross-correlations, in double
    precision. The bootstrap series are the demeaned series times the weights, demeaned
    again; the p-value is the share of bootstrap statistics greater than the observed one.

    References
    ----------
    Escanciano, J. C. and Velasco, C. (2006). Generalized spectral tests for the martingale
    difference hypothesis. *Journal of Econometrics*, 134(1), 151-185.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_gs
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> r = mdh_gs(100 * np.diff(np.log(load_eustockmarkets()["SMI"][:500])), B=99, rng=1)
    """
    dname = data_name(y)
    wild = match_arg(wild, ("mammen", "rademacher", "normal"), "wild")
    y = check_series(y)
    T = y.size
    W = resolve_weights(weights, B, T, T, rng, wild, allow_N=False)
    r = gs_core(y, W)
    return MDHTestResult(
        statistic=r["stat"], statistic_name="D2", parameter={}, pvalue=r["p_boot"],
        method=("Generalized spectral test (Escanciano and Velasco, 2006); wild bootstrap, "
                f"{wild} weights, B = {W.shape[0]}"),
        data_name=dname, critical="bootstrap", boot=r["stat_boot"], test="gs")


def mdh_em(y, m0: int = 3, d: int | None = None, q: float = 2.4, center: bool = False,
           form: str = "eq18") -> MDHTestResult:
    """Data-driven smooth test (Escanciano and Mayoral, 2010).

    Neyman-type smooth test of the martingale difference hypothesis with one lag, based on
    the principal components of a marked empirical process in "variance time", with a
    data-driven number of components.

    Parameters
    ----------
    y : array_like
        The series (1-D, at least 10 finite values, not constant).
    m0 : int, default 3
        Smallest number of components; also the degrees of freedom of the reference
        distribution.
    d : int, optional
        Largest number of components. Default 5, 8 or 11 for :math:`n < 150`, :math:`< 250`
        and larger, :math:`n = T - 1`.
    q : float, default 2.4
        Constant of the switching rule.
    center : bool, default False
        Whether to demean the series first.
    form : {"eq18", "eq4"}
        Form of the components (see Notes).

    Returns
    -------
    MDHTestResult
        Statistic ``T``, ``parameter = {"df": m0, "m": selected, "d": d}``, asymptotic
        p-value, and ``details`` with

        - ``components``: :math:`\\varepsilon_1, \\dots, \\varepsilon_d`;
        - ``m``: the selected number of components;
        - ``fixed``: dict with ``statistic`` :math:`T_{n,m_0}` and ``pvalue`` from
          :math:`\\chi^2_{m_0}`: the test with the first :math:`m_0` components
          (:math:`T_{n,3}` in Table 1 of Escanciano and Mayoral).

    Notes
    -----
    With :math:`Y_t` sorted by :math:`Y_{t-1}`, :math:`\\hat\\sigma^2 = n^{-1}\\sum_t Y_t^2`,
    :math:`\\tau_n^2(\\cdot)` the cumulated share of :math:`\\sum Y_t^2` and
    :math:`\\omega_j = (j - 1/2)\\pi`, the components are, in the form of equation (18) of
    Escanciano and Mayoral (``form="eq18"``, default),

    .. math::

        \\varepsilon_j = \\frac{\\sqrt 2}{\\sqrt{n\\hat\\sigma^2}} \\sum_t Y_t
        \\cos\\{\\omega_j \\tau_n^2(Y_{t-1})\\},

    and in the Riemann-Stieltjes form of their equation (4) (``form="eq4"``) the sum
    :math:`\\omega_j\\sqrt 2/(n\\hat\\sigma^2)\\sum_t Y_t^2 R_n \\sin(\\omega_j\\tau_n^2)`.
    With :math:`T_m = \\sum_{j \\le m}\\varepsilon_j^2`, the number of components maximises
    :math:`T_m - \\pi(m)` over :math:`m_0 \\le m \\le d`, with the switching penalty
    :math:`\\pi(m) = 2m\\log n`, or :math:`2m` if
    :math:`\\max_j|\\varepsilon_j| > \\sqrt{q\\log n}`; the statistic :math:`T_{\\tilde m}`
    is referred to :math:`\\chi^2_{m_0}`.

    The two forms are asymptotically equivalent, but the published form (4) is badly
    oversized when the tails are heavy (Pelagatti, 2026, Section 6.8: about 50% rejections at
    the 5% level for stochastic volatility and :math:`t_3` noise with :math:`T = 300`); form
    (18), used in the paper's simulations, is not. The test is designed for a known zero mean
    (:math:`H_0^{(0)}`); ``center=True`` applies it to the demeaned series, which is not
    covered by its theory and gives a conservative test.

    References
    ----------
    Escanciano, J. C. and Mayoral, S. (2010). Data-driven smooth tests for the martingale
    difference hypothesis. *Computational Statistics & Data Analysis*, 54(8), 1983-1998.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_em
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> r = mdh_em(100 * np.diff(np.log(load_eustockmarkets()["SMI"])), center=True)
    >>> r.details["m"]                                            # doctest: +SKIP
    """
    dname = data_name(y)
    form = match_arg(form, ("eq18", "eq4"), "form")
    y = check_series(y)
    m0 = check_count(m0, "m0")
    if d is not None:
        d = check_count(d, "d")
        if d < m0:
            raise ValueError("`d` must be at least `m0`.")
    q = check_number(q, "q")
    r = em_core(y, m0=m0, d=d, q=q, center=bool(center), form=form)
    if r["d"] < m0:
        raise ValueError(f"`m0` ({m0}) exceeds the number of components ({r['d']}).")
    return MDHTestResult(
        statistic=r["T_dd"], statistic_name="T",
        parameter={"df": m0, "m": r["m"], "d": r["d"]}, pvalue=r["p_dd"],
        method=("Data-driven smooth test (Escanciano and Mayoral, 2010); components by eq. "
                + form[2:] + (", centred series" if center else ", zero-mean null")),
        data_name=dname, critical="asymptotic", test="em",
        details={"components": r["eps"], "m": r["m"],
                 "fixed": {"statistic": r["T_m0"], "pvalue": r["p_m0"]}})


# --------------------------------------------------------------------------- utilities
def mdh_weights(B: int, T: int, wild: str = "rademacher", rng=None) -> np.ndarray:
    """Bootstrap weights.

    Draws a matrix of wild-bootstrap weights in the layout expected by the ``weights``
    argument of the test functions: one row per bootstrap replication, one column per
    observation.

    Parameters
    ----------
    B : int
        Number of bootstrap replications.
    T : int
        Number of observations.
    wild : {"rademacher", "mammen", "normal"}
        Distribution of the weights:

        - ``"rademacher"``: :math:`\\pm 1` with probability 1/2 each (the regression and
          sequential tests);
        - ``"mammen"``: :math:`-(\\sqrt5-1)/2` with probability
          :math:`(\\sqrt5+1)/(2\\sqrt5)`, and :math:`(\\sqrt5+1)/2` otherwise (mean 0,
          variance 1, third moment 1; Mammen, 1993; DL and GS tests);
        - ``"normal"``: standard normal (AVR test).
    rng : None, int or numpy.random.Generator, optional
        Passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    numpy.ndarray
        B x T array.

    Notes
    -----
    Passing the same matrix to several tests makes them use the same bootstrap draws, as in
    the paper's simulations.

    References
    ----------
    Mammen, E. (1993). Bootstrap and wild bootstrap for high dimensional linear models.
    *Annals of Statistics*, 21(1), 255-285.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_weights, mdh_reg, mdh_seq
    >>> rng = np.random.default_rng(1)
    >>> V = mdh_weights(99, 200, rng=rng)
    >>> y = rng.standard_normal(200)
    >>> p_reg = mdh_reg(y, lags=[1], weights=V).pvalue
    >>> p_seq = mdh_seq(y, weights=V).pvalue
    """
    wild = match_arg(wild, WILD, "wild")
    B = check_count(B, "B")
    T = check_count(T, "T")
    return draw_weights(B, T, wild, np.random.default_rng(rng))


def mdh_battery(y, tests: Sequence[str] = BATTERY, B: int = 499, rng=None) -> BatteryResult:
    """Run several tests of the martingale difference hypothesis on one series.

    Applies a set of tests with their default settings and collects the results, as in the
    illustration of Pelagatti (2026, Section 7).

    Parameters
    ----------
    y : array_like
        The series.
    tests : sequence of str
        Codes of the tests to run: ``"reg"`` (:func:`mdh_reg`), ``"seq"`` (:func:`mdh_seq`),
        ``"aq"`` (:func:`mdh_aq`), ``"avr"`` (:func:`mdh_avr`), ``"dl1"`` and ``"dl2"``
        (:func:`mdh_dl` with ``p = 1`` and ``p = 2``), ``"gs"`` (:func:`mdh_gs`), ``"em"``
        (:func:`mdh_em` on the centred series, since the other tests are of
        :math:`H_0^{(\\mu)}`). Default: all of them.
    B : int, default 499
        Number of bootstrap replications for the bootstrap tests.
    rng : None, int or numpy.random.Generator, optional
        Source of all the random numbers, passed to :func:`numpy.random.default_rng`; the
        tests draw from it in the order given.

    Returns
    -------
    BatteryResult
        A dict test code -> :class:`MDHTestResult`, printed as a table; ``to_frame()``
        returns a :class:`pandas.DataFrame` with columns ``test``, ``statistic``,
        ``parameter``, ``pvalue`` and ``critical``.

    Notes
    -----
    Every test uses its own default settings; call the functions directly for other
    settings.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest import mdh_battery
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> y = 100 * np.diff(np.log(load_eustockmarkets()["FTSE"][:601]))
    >>> res = mdh_battery(y, tests=["reg", "seq", "aq", "dl1"], B=99, rng=1)
    >>> print(res)                                                # doctest: +SKIP
    """
    if isinstance(tests, str):
        tests = [tests]
    y_arr = check_series(y)
    bad = [t for t in tests if t not in BATTERY]
    if bad:
        raise ValueError(f"Unknown test code(s): {', '.join(map(str, bad))}.")
    gen = np.random.default_rng(rng)
    runs = {
        "reg": lambda: mdh_reg(y, B=B, rng=gen),
        "seq": lambda: mdh_seq(y, B=B, rng=gen),
        "aq": lambda: mdh_aq(y),
        "avr": lambda: mdh_avr(y, B=B, rng=gen),
        "dl1": lambda: mdh_dl(y, p=1, B=B, rng=gen),
        "dl2": lambda: mdh_dl(y, p=2, B=B, rng=gen),
        "gs": lambda: mdh_gs(y, B=B, rng=gen),
        "em": lambda: mdh_em(y, center=True),
    }
    del y_arr
    return BatteryResult({t: runs[t]() for t in tests})
