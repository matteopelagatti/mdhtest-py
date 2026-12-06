"""Result objects (SPEC 5.5)."""

from __future__ import annotations

import builtins
import dataclasses

import numpy as np
import pytest

from mdhtest import (
    BatteryResult,
    MDHTestResult,
    mdh_aq,
    mdh_avr,
    mdh_battery,
    mdh_dl,
    mdh_em,
    mdh_gs,
    mdh_reg,
    mdh_seq,
)

Y = np.random.default_rng(5).standard_normal(200)


def all_results():
    return [
        mdh_reg(Y, B=19, rng=1),
        mdh_reg(Y, design="projection", statistic="Wald", B=19, rng=1),
        mdh_reg(Y, statistic="F", critical="asymptotic"),
        mdh_seq(Y, B=19, rng=1),
        mdh_seq(Y, "SEQ1", functional="OS", critical="asymptotic"),
        mdh_aq(Y),
        mdh_avr(Y, B=19, rng=1),
        mdh_dl(Y, B=19, rng=1),
        mdh_dl(Y, p=2, statistic="KS", B=19, rng=1),
        mdh_dl(Y[:60], bootstrap="recompute", B=9, rng=1),
        mdh_gs(Y, B=19, rng=1),
        mdh_em(Y),
        mdh_em(Y, center=True, form="eq4"),
    ]


@pytest.mark.parametrize("r", all_results(), ids=lambda r: r.method[:40])
def test_str_and_dict(r):
    s = str(r)
    assert r.method.split()[0] in s
    assert "p-value" in s
    assert r.statistic_name in s
    assert repr(r).startswith("MDHTestResult(")
    d = r.to_dict()
    r2 = MDHTestResult(**d)
    assert r2.to_dict().keys() == d.keys()
    for k, v in d.items():
        w = getattr(r2, k)
        assert w is v
    assert r.test in {"reg", "seq", "aq", "avr", "dl", "gs", "em"}
    assert r.critical in {"bootstrap", "asymptotic"}
    assert 0.0 <= r.pvalue <= 1.0
    if r.critical == "bootstrap":
        assert r.boot is not None and r.boot.ndim == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.pvalue = 0.5


def test_reported_statistic_matches_table():
    r = mdh_reg(Y, statistic="Wald", B=19, rng=1)
    assert r.statistic == r.table["Wald"]["statistic"]
    assert r.pvalue == r.table["Wald"]["p_bootstrap"]
    assert r.table["LR"]["p_bootstrap"] == r.table["F"]["p_bootstrap"]   # as in R
    r = mdh_reg(Y, statistic="LR", B=19, rng=1)
    np.testing.assert_allclose(
        np.mean(r.boot >= r.statistic), r.table["F"]["p_bootstrap"], atol=1e-12)
    r = mdh_reg(Y, critical="asymptotic")                    # lags 1:4, d = 12 > 200/30
    assert r.boot is None
    assert np.isnan(r.table["F"]["p_bootstrap"])
    assert "auto" in r.method and r.statistic_name == "F"
    assert mdh_reg(Y, lags=[1], critical="asymptotic").statistic_name == "LM"   # d = 3
    r = mdh_reg(Y, design="tensor", critical="asymptotic")
    assert r.statistic_name == "F"                           # d = 27 > 200/30


def test_zero_bootstrap_pvalue_is_printed_as_less_than_one_over_B():
    y = np.sin(np.arange(300) * 0.7) + 0.1 * np.random.default_rng(1).standard_normal(300)
    r = mdh_reg(y, lags=[1], B=19, rng=1)
    assert r.pvalue == 0
    assert "p-value < 0.0526" in str(r)


def test_to_frame_and_table_frame():
    pd = pytest.importorskip("pandas")
    r = mdh_reg(Y, B=19, rng=1)
    f = r.to_frame()
    assert list(f.columns) == ["test", "statistic", "parameter", "pvalue", "critical"]
    assert f.shape == (1, 5) and f.loc[0, "parameter"] == "d = 12"
    t = r.table_frame()
    assert list(t.index) == ["F", "LR", "Wald", "LM"]
    assert list(t.columns) == ["statistic", "p_asymptotic", "p_bootstrap"]
    assert mdh_aq(Y).table_frame() is None
    assert mdh_gs(Y, B=9, rng=1).to_frame().loc[0, "parameter"] is None
    s = pd.Series(Y, name="returns")
    assert mdh_reg(s, critical="asymptotic").data_name == "returns"
    assert "data:  returns" in str(mdh_aq(s))


def test_pandas_missing_gives_the_documented_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pandas" or name.startswith("pandas."):
            raise ImportError("No module named 'pandas'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    r = mdh_aq(Y)
    with pytest.raises(ImportError, match=r"pip install mdhtest\[pandas\]"):
        r.to_frame()
    with pytest.raises(ImportError, match=r"pip install mdhtest\[pandas\]"):
        r.table_frame()


def test_battery():
    res = mdh_battery(Y, tests=["reg", "seq", "aq", "dl1", "em"], B=19, rng=1)
    assert isinstance(res, BatteryResult)
    assert list(res) == ["reg", "seq", "aq", "dl1", "em"]
    assert all(isinstance(v, MDHTestResult) for v in res.values())
    assert "centred series" in res["em"].method
    s = str(res)
    assert s.splitlines()[0].startswith("test")
    assert "dl1" in s
    assert set(res.summary()) == set(res)
    again = mdh_battery(Y, tests=["reg", "seq", "aq", "dl1", "em"], B=19, rng=1)
    assert [r.pvalue for r in again.values()] == [r.pvalue for r in res.values()]
    pd = pytest.importorskip("pandas")
    f = res.to_frame()
    assert list(f.columns) == ["test", "statistic", "parameter", "pvalue", "critical"]
    assert list(f["test"]) == ["reg", "seq", "aq", "dl1", "em"]
    assert isinstance(f, pd.DataFrame)
