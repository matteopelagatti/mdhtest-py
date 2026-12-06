"""Input validation (SPEC 5.3)."""

from __future__ import annotations

import numpy as np
import pytest

from mdhtest import (
    mdh_aq,
    mdh_avr,
    mdh_battery,
    mdh_dl,
    mdh_em,
    mdh_gs,
    mdh_reg,
    mdh_regressors,
    mdh_seq,
    mdh_weights,
)

Y = np.random.default_rng(1).standard_normal(100)
ALL = [mdh_reg, mdh_seq, mdh_aq, mdh_avr, mdh_dl, mdh_gs, mdh_em]


@pytest.mark.parametrize("f", ALL)
def test_bad_series_are_rejected(f):
    with pytest.raises(ValueError, match="missing values"):
        f(np.append(Y, np.nan))
    with pytest.raises(ValueError, match="infinite"):
        f(np.append(Y, np.inf))
    with pytest.raises(ValueError, match="constant"):
        f(np.zeros(50))
    with pytest.raises(ValueError, match="too short"):
        f(np.arange(5.0))
    with pytest.raises(ValueError, match="univariate"):
        f(np.column_stack([Y, Y]))
    with pytest.raises(TypeError, match="numeric"):
        f(["a", "b"] * 20)


def test_seq_needs_a_longer_series():
    with pytest.raises(ValueError, match="too short"):
        mdh_seq(np.random.default_rng(2).standard_normal(15), "SEQ1")
    with pytest.raises(ValueError, match="too short"):
        mdh_seq(np.random.default_rng(2).standard_normal(25), "SEQ2")


def test_accepted_inputs():
    lst = Y.tolist()
    col = Y[:, None]
    a = mdh_reg(Y, critical="asymptotic")
    assert mdh_reg(lst, critical="asymptotic").statistic == a.statistic
    assert mdh_reg(col, critical="asymptotic").statistic == a.statistic
    y = Y.copy()
    mdh_reg(y, B=9, rng=1)
    np.testing.assert_array_equal(y, Y)                    # input not modified


def test_data_frame_is_rejected():
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="data frame"):
        mdh_reg(pd.DataFrame({"y": Y}))


def test_invalid_design_arguments():
    with pytest.raises(ValueError, match="positive integers"):
        mdh_reg(Y, lags=0)
    with pytest.raises(ValueError, match="positive integers"):
        mdh_reg(Y, lags=1.5)
    with pytest.raises(ValueError, match="positive integers"):
        mdh_reg(Y, lags=[1, np.nan])
    with pytest.raises(ValueError, match="positive integers"):
        mdh_reg(Y, lags=[])
    with pytest.raises(ValueError, match="too large"):
        mdh_reg(Y, lags=99)
    with pytest.raises(ValueError, match="`k`"):
        mdh_reg(Y, k=2)
    with pytest.raises(ValueError, match="`k`"):
        mdh_reg(Y, k=3.5)
    with pytest.raises(ValueError, match="`q`"):
        mdh_reg(Y, design="projection", q=0)
    with pytest.raises(ValueError, match="one row per lag"):
        mdh_reg(Y, design="projection", directions=np.ones((3, 2)))
    with pytest.raises(ValueError, match="differs"):
        mdh_reg(Y, design="projection", q=2, directions=np.ones((2, 3)))
    with pytest.raises(ValueError, match="too short"):
        mdh_reg(np.random.default_rng(3).standard_normal(30), lags=[1, 2, 3], design="tensor")
    with pytest.raises(ValueError, match="at least"):
        mdh_em(Y, m0=4, d=3)
    with pytest.raises(ValueError, match="max_lag"):
        mdh_aq(Y, max_lag=0)
    with pytest.raises(ValueError, match="`q`"):
        mdh_aq(Y, q=-1)
    with pytest.raises(ValueError, match="`p`"):
        mdh_dl(Y, p=0)
    with pytest.raises(ValueError, match="Unknown"):
        mdh_battery(Y, tests=["xyz"])
    with pytest.raises(ValueError, match="`B`"):
        mdh_weights(0, 10)
    with pytest.raises(ValueError, match="`B`"):
        mdh_reg(Y, B=0)


@pytest.mark.parametrize("call", [
    lambda: mdh_reg(Y, design="nope"),
    lambda: mdh_reg(Y, null="nope"),
    lambda: mdh_reg(Y, statistic="wald"),
    lambda: mdh_reg(Y, critical="boot"),
    lambda: mdh_regressors(Y, design="add"),
    lambda: mdh_seq(Y, spec="SEQ3"),
    lambda: mdh_seq(Y, functional="an"),
    lambda: mdh_avr(Y, wild="gauss"),
    lambda: mdh_dl(Y, statistic="cvm"),
    lambda: mdh_dl(Y, bootstrap="nope"),
    lambda: mdh_gs(Y, wild="nope"),
    lambda: mdh_em(Y, form="eq5"),
    lambda: mdh_weights(9, 10, wild="nope"),
])
def test_unknown_option_strings(call):
    with pytest.raises(ValueError, match="must be one of"):
        call()


def test_weights_of_the_wrong_shape():
    with pytest.raises(ValueError, match="columns"):
        mdh_reg(Y, lags=1, weights=np.ones((9, 50)))
    with pytest.raises(ValueError, match="2-D"):
        mdh_reg(Y, lags=1, weights=np.ones(100))
    with pytest.raises(ValueError, match="non-finite"):
        mdh_reg(Y, lags=1, weights=np.full((9, 100), np.nan))
    with pytest.raises(ValueError, match="columns"):
        mdh_seq(Y, weights=np.ones((9, 50)))
    for f in (mdh_avr, mdh_dl, mdh_gs):                    # T columns only
        with pytest.raises(ValueError, match="columns"):
            f(Y, weights=np.ones((9, 99)))


def test_weights_with_N_columns_equal_T_columns():
    V = mdh_weights(19, 100, rng=4)
    for f in (mdh_reg, mdh_seq):                           # both use lags 1-2 here
        a = f(Y, weights=V) if f is mdh_seq else f(Y, lags=[1, 2], weights=V)
        b = f(Y, weights=V[:, 2:]) if f is mdh_seq else f(Y, lags=[1, 2], weights=V[:, 2:])
        np.testing.assert_array_equal(a.boot, b.boot)
        assert a.pvalue == b.pvalue
