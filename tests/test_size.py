"""Size sanity (SPEC 5.4): 200 IID-N series with T = 200, each bootstrap test with B = 99;
rejection rate at 5% in [0.01, 0.10]. Slow: run with ``pytest -m slow``."""

from __future__ import annotations

import numpy as np
import pytest

from mdhtest import mdh_avr, mdh_dl, mdh_gs, mdh_reg, mdh_seq

R, T, B = 200, 200, 99
TESTS = {
    "reg_additive_LM": lambda y, g: mdh_reg(y, B=B, rng=g),
    "reg_tensor_F": lambda y, g: mdh_reg(y, design="tensor", B=B, rng=g),
    "reg_cross_Wald": lambda y, g: mdh_reg(y, design="cross", statistic="Wald", B=B, rng=g),
    "reg_projection": lambda y, g: mdh_reg(y, design="projection", B=B, rng=g),
    "reg_zero_F": lambda y, g: mdh_reg(y, lags=[1], null="zero", statistic="F", B=B, rng=g),
    "seq_SEQ2_AN": lambda y, g: mdh_seq(y, B=B, rng=g),
    "seq_SEQ1_OS": lambda y, g: mdh_seq(y, "SEQ1", functional="OS", B=B, rng=g),
    "avr": lambda y, g: mdh_avr(y, B=B, rng=g),
    "dl1": lambda y, g: mdh_dl(y, B=B, rng=g),
    "dl2": lambda y, g: mdh_dl(y, p=2, B=B, rng=g),
    "gs": lambda y, g: mdh_gs(y, B=B, rng=g),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(TESTS))
def test_size(name):
    g = np.random.default_rng(2026)
    rej = np.mean([TESTS[name](g.standard_normal(T), g).pvalue < 0.05 for _ in range(R)])
    assert 0.01 <= rej <= 0.10, f"{name}: rejection rate {rej:.3f}"
