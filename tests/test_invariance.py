"""Invariance and algebra (SPEC 5.2)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mdhtest import mdh_reg, mdh_regressors, mdh_seq, mdh_weights
from mdhtest._design import design_matrix, lag_matrix
from mdhtest._reg import reg_core

DIRS2 = np.array([[0.3, 0.8, 0.4], [-1.2, 1.1, -0.7]])


def _tables_close(a: dict, b: dict, tol: float = 1e-9) -> None:
    for row in a:
        for col in a[row]:
            x, y = a[row][col], b[row][col]
            if np.isnan(x):
                assert np.isnan(y), (row, col)
            else:
                assert y == pytest.approx(x, rel=tol, abs=tol), (row, col)


@pytest.mark.parametrize("design", ["additive", "tensor", "cross", "projection"])
def test_design_invariant_to_increasing_transformations(design):
    y = np.random.default_rng(11).standard_normal(250)
    lags = [1, 2, 3] if design == "additive" else [1, 2]
    dirs = DIRS2 if design == "projection" else None
    a = mdh_regressors(y, lags, design, k=4, directions=dirs)
    b = mdh_regressors(np.exp(y), lags, design, k=4, directions=dirs)
    c = mdh_regressors(5 * y**3 + 2, lags, design, k=4, directions=dirs)
    np.testing.assert_allclose(a["X"], b["X"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["X"], c["X"], rtol=0, atol=1e-12)
    assert a["N"] == 250 - max(lags) == a["X"].shape[0]
    assert a["colnames"][0] == "(Intercept)"
    assert len(a["colnames"]) == a["X"].shape[1]
    np.testing.assert_array_equal(a["X"][:, 0], 1.0)


def test_design_dimensions_follow_the_paper():
    y = np.random.default_rng(1).standard_normal(300)
    p, k = 2, 3
    assert mdh_regressors(y, [1, 2], "additive")["X"].shape[1] - 1 == p * k
    assert mdh_regressors(y, [1, 2], "tensor")["X"].shape[1] - 1 == p * k * (p * k + 1) // 2
    assert (mdh_regressors(y, [1, 2], "cross")["X"].shape[1] - 1
            == p * k + k**2 * p * (p - 1) // 2)
    r = mdh_regressors(y, [1, 2, 3], "projection", rng=2)
    assert r["directions"].shape == (3, 6)                  # default q = p(p+1)/2
    assert r["X"].shape[1] - 1 == 6 * 3
    big = np.random.default_rng(2).standard_normal(1000)
    np.testing.assert_array_equal(mdh_regressors(big)["lags"], np.arange(1, 8))
    # column names in R's order
    names = mdh_regressors(y, [1, 2], "cross")["colnames"]
    assert names[:7] == ["(Intercept)", "L1.b1", "L1.b2", "L1.b3", "L2.b1", "L2.b2", "L2.b3"]
    assert names[7:10] == ["L1.b1:L2.b1", "L1.b1:L2.b2", "L1.b1:L2.b3"]
    assert mdh_regressors(y, [1, 2], "tensor")["colnames"][7] == "L1.b1:L1.b2"


def test_lags_are_sorted_and_deduplicated():
    y = np.random.default_rng(3).standard_normal(100)
    np.testing.assert_array_equal(mdh_regressors(y, [3, 1, 3])["lags"], [1, 3])


def test_statistics_scale_and_location_invariant():
    rng = np.random.default_rng(12)
    y = rng.standard_normal(200) + 0.3 * np.concatenate([[0.0], rng.standard_normal(199)]) ** 2
    V = mdh_weights(49, 200, rng=rng)
    for null in ("mean", "zero"):
        a = mdh_reg(y, lags=[1, 2], design="tensor", null=null, statistic="Wald", weights=V)
        b = mdh_reg(7 * y, lags=[1, 2], design="tensor", null=null, statistic="Wald",
                    weights=V)
        _tables_close(a.table, b.table)
    a = mdh_reg(y, lags=[1, 2], null="mean", statistic="Wald", weights=V)
    b = mdh_reg(y - 3, lags=[1, 2], null="mean", statistic="Wald", weights=V)
    _tables_close(a.table, b.table)
    for spec in ("SEQ1", "SEQ2"):
        a = mdh_seq(y, spec, weights=V)
        b = mdh_seq(0.1 * y + 5, spec, weights=V)
        _tables_close(a.table, b.table)
        np.testing.assert_allclose(a.details["profile"], b.details["profile"], rtol=1e-9)


@pytest.mark.parametrize("null", ["mean", "zero"])
def test_lm_minus_d_is_the_off_diagonal_sum_of_PA(null):
    y = np.random.default_rng(13).standard_normal(150)
    r = mdh_reg(y, lags=[1, 2], null=null, statistic="LM", critical="asymptotic")
    reg = mdh_regressors(y, lags=[1, 2])
    if null == "mean":
        e = reg["y"] - reg["y"].mean()
        Z = reg["X"][:, 1:] - reg["X"][:, 1:].mean(axis=0)
    else:
        e = reg["y"]
        Z = reg["X"]
    A = Z * e[:, None]
    P = A @ np.linalg.solve(A.T @ A, A.T)
    assert r.statistic - r.parameter["d"] == pytest.approx(P.sum() - np.trace(P), abs=1e-10)


@pytest.mark.parametrize("null", ["mean", "zero"])
def test_score_bootstrap_mean_is_d_over_all_sign_vectors(null):
    y = np.random.default_rng(14).standard_normal(9)       # N = 8 with one lag
    yv, Z, _ = lag_matrix(y, np.array([1]))
    X = design_matrix(Z, "additive", 3)                     # 3 regressors
    V = np.array(list(itertools.product([-1.0, 1.0], repeat=8)))
    r = reg_core(yv, X, null, V, wald_boot=False)
    assert r["d"] == (3 if null == "mean" else 4)
    assert r["LM_boot"].mean() == pytest.approx(r["d"], abs=1e-10)


def test_seq_profile_ends_with_the_full_lm():
    y = np.random.default_rng(15).standard_normal(300)
    r = mdh_seq(y, "SEQ1", critical="asymptotic")
    assert r.details["profile"].size == 8
    assert r.table["LM"]["statistic"] == pytest.approx(r.details["profile"][-1])
    assert np.all(np.diff(r.details["profile"]) >= 0)
    an = (r.details["profile"] - np.arange(1, 9)) / np.sqrt(2 * np.arange(1, 9))
    assert r.details["selected"] == int(np.argmax(an)) + 1
    np.testing.assert_array_equal(mdh_seq(y, critical="asymptotic").details["blocks"],
                                  [2, 3, 4, 5])
