"""Randomness: rng handling, global state, weights (SPEC 2)."""

from __future__ import annotations

import numpy as np
import pytest

from mdhtest import (
    mdh_avr,
    mdh_battery,
    mdh_dl,
    mdh_gs,
    mdh_reg,
    mdh_regressors,
    mdh_seq,
    mdh_weights,
)

Y = np.random.default_rng(7).standard_normal(150)


def test_global_numpy_state_is_never_touched():
    np.random.seed(123)  # noqa: NPY002 - the legacy global state is what is checked
    before = np.random.get_state()  # noqa: NPY002
    mdh_reg(Y, B=9)
    mdh_reg(Y, design="projection", B=9)
    mdh_seq(Y, B=9)
    mdh_avr(Y, B=9)
    mdh_dl(Y, B=9)
    mdh_gs(Y, B=9)
    mdh_weights(9, 10)
    mdh_battery(Y, B=9)
    after = np.random.get_state()  # noqa: NPY002
    np.testing.assert_array_equal(after[1], before[1])
    assert after[2:] == before[2:]                            # position unchanged


def test_same_seed_same_result_and_generators_are_accepted():
    a = mdh_reg(Y, design="projection", B=49, rng=3)
    b = mdh_reg(Y, design="projection", B=49, rng=3)
    np.testing.assert_array_equal(a.details["design"]["directions"],
                                  b.details["design"]["directions"])
    np.testing.assert_array_equal(a.boot, b.boot)
    c = mdh_reg(Y, design="projection", B=49, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a.boot, c.boot)
    d = mdh_reg(Y, design="projection", B=49, rng=4)
    assert not np.array_equal(a.details["design"]["directions"],
                              d.details["design"]["directions"])


def test_directions_are_drawn_before_the_weights():
    g = np.random.default_rng(8)
    dirs = g.standard_normal((2, 3))
    V = mdh_weights(29, Y.size, rng=g)
    a = mdh_reg(Y, design="projection", B=29, rng=8)
    b = mdh_reg(Y, design="projection", directions=dirs, weights=V)
    np.testing.assert_array_equal(a.details["design"]["directions"], dirs)
    np.testing.assert_array_equal(a.boot, b.boot)
    r = mdh_regressors(Y, design="projection", rng=8)
    np.testing.assert_array_equal(r["directions"], dirs)


def test_weights_bypass_rng():
    V = mdh_weights(29, Y.size, rng=1)
    for f in (mdh_reg, mdh_seq, mdh_dl, mdh_gs):
        Vw = V if f in (mdh_reg, mdh_seq) else mdh_weights(29, Y.size, "mammen", rng=1)
        a = f(Y, weights=Vw, rng=1)
        b = f(Y, weights=Vw, rng=2)
        np.testing.assert_array_equal(a.boot, b.boot)
        assert a.boot.size == 29


def test_weights_distributions():
    r = mdh_weights(200, 100, rng=21)
    assert r.shape == (200, 100)
    assert set(np.unique(r)) == {-1.0, 1.0}
    m = mdh_weights(400, 100, "mammen", rng=21)
    assert np.unique(m).size == 2
    assert abs(m.mean()) < 0.02
    assert abs((m**2).mean() - 1) < 0.02
    assert abs((m**3).mean() - 1) < 0.05
    z = mdh_weights(400, 100, "normal", rng=21)
    assert abs(z.mean()) < 0.02 and abs(z.var() - 1) < 0.02


@pytest.mark.parametrize("B", [1, 7])
def test_small_B(B):
    r = mdh_reg(Y, B=B, rng=1)
    assert r.boot.size == B
