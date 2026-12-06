"""Golden values (tests/fixtures/golden_values.csv, copied from dev/golden) reproduced through
the PUBLIC API, with the inputs rebuilt as in dev/golden/make_golden.py: B = 99; LCG weights
with seeds rademacher 1001, mammen 2002, normal 3003 (full B x T matrices, so the column
convention of ``weights`` is exercised); the fixed projection directions below.

Tolerances: statistics 1e-8 (relative, floor 1); bootstrap p-values with the given weights
1e-12; asymptotic SEQ p-values 0.005 (simulated null laws).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from mdhtest import (
    mdh_aq,
    mdh_avr,
    mdh_dl,
    mdh_em,
    mdh_gs,
    mdh_reg,
    mdh_seq,
)
from mdhtest._gs import gs_stat_direct

from .lcg_weights import lcg_weights

FIX = Path(__file__).parent / "fixtures"
GOLDEN_B = 99
SEED = {"rademacher": 1001, "mammen": 2002, "normal": 3003}
DIRECTIONS = np.array([[np.pi / 10, -np.sqrt(1.5), np.cos(np.pi / 5)],
                       [np.sqrt(5) / 2, np.sqrt(2) - 1, -1 / np.sqrt(2)]])


def _load_golden():
    cases = defaultdict(lambda: {"values": {}})
    with open(FIX / "golden_values.csv", newline="") as f:
        for r in csv.DictReader(f):
            c = cases[r["case"]]
            c.update(series=r["series"], test=r["test"], config=r["config"])
            c["values"][r["quantity"]] = float(r["value"])
    return dict(cases)


GOLDEN = _load_golden()


@cache
def series(name: str) -> np.ndarray:
    return np.loadtxt(FIX / f"series_{name}.csv")


@cache
def weights(kind: str, T: int) -> np.ndarray:
    W = lcg_weights(GOLDEN_B, T, kind, SEED[kind])
    W.setflags(write=False)
    return W


def parse_cfg(s: str) -> dict:
    return dict(kv.split("=", 1) if "=" in kv else (kv, None) for kv in s.split(";"))


def api_values(test: str, y: np.ndarray, cfg: dict) -> dict:
    """All the golden quantities of one case, computed with the public API."""
    T = y.size
    if test == "mdh_reg":
        lags = None if cfg["lags"] == "default" else [int(v) for v in cfg["lags"].split(":")]
        dirs = DIRECTIONS if cfg["design"] == "projection" else None
        V = weights("rademacher", T)

        def run(stat):
            return mdh_reg(y, lags=lags, design=cfg["design"], k=int(cfg["k"]),
                           directions=dirs, null=cfg["null"], statistic=stat,
                           critical="bootstrap", weights=V)

        rw, rf, rl = run("Wald"), run("F"), run("LM")
        tb, d, N = rw.table, rw.parameter["d"], rw.details["design"]["N"]
        return dict(
            N=N, d=d, df1=N - len(rw.details["coefficients"]),
            F=tb["F"]["statistic"], LR=tb["LR"]["statistic"], Wald=tb["Wald"]["statistic"],
            LM=tb["LM"]["statistic"],
            p_F_asy=tb["F"]["p_asymptotic"], p_LR_asy=tb["LR"]["p_asymptotic"],
            p_Wald_asy_F=tb["Wald"]["p_asymptotic"],
            p_Wald_asy_chisq=float(stats.chi2.sf(tb["Wald"]["statistic"], d)),
            p_LM_asy=tb["LM"]["p_asymptotic"],
            p_F_boot=tb["F"]["p_bootstrap"], p_LM_boot=tb["LM"]["p_bootstrap"],
            p_Wald_boot=tb["Wald"]["p_bootstrap"],
            mean_F_boot=rf.boot.mean(), mean_LM_boot=rl.boot.mean())
    if test == "mdh_seq":
        r = mdh_seq(y, spec=cfg["spec"], functional="AN", weights=weights("rademacher", T))
        tb = r.table
        out = dict(N=T - (1 if cfg["spec"] == "SEQ1" else 2), K=r.parameter["d"],
                   AN=tb["AN"]["statistic"], OS=tb["OS"]["statistic"],
                   LMall=tb["LM"]["statistic"], k_AN=r.details["selected"],
                   p_AN_boot=tb["AN"]["p_bootstrap"], p_OS_boot=tb["OS"]["p_bootstrap"],
                   p_LMall_boot=tb["LM"]["p_bootstrap"], mean_AN_boot=r.boot.mean(),
                   p_AN_asy=tb["AN"]["p_asymptotic"], p_OS_asy=tb["OS"]["p_asymptotic"])
        for j, v in enumerate(r.details["profile"], 1):
            out[f"LM_step{j}"] = v
        return out
    if test == "mdh_em":
        r = mdh_em(y, center=cfg["center"] == "True", form=cfg["form"])
        out = dict(d=r.parameter["d"], m=r.details["m"], T_dd=r.statistic, p_dd=r.pvalue,
                   T_m0=r.details["fixed"]["statistic"], p_m0=r.details["fixed"]["pvalue"])
        for j, v in enumerate(r.details["components"], 1):
            out[f"eps{j}"] = v
        return out
    if test == "mdh_aq":
        r = mdh_aq(y)
        return dict(stat=r.statistic, p=r.pvalue, lag=r.parameter["lag"])
    if test == "mdh_avr":
        r = mdh_avr(y, weights=weights("normal", T))
        lq = r.parameter["bandwidth"]
        return dict(stat=r.statistic, vrsum=1 + r.statistic * np.sqrt(2) / np.sqrt(T / lq),
                    p_boot=r.pvalue, mean_abs_boot=np.mean(np.abs(r.boot)))
    if test == "mdh_dl":
        p = int(cfg["p"])
        W = weights("mammen", T)
        rc = mdh_dl(y, p=p, statistic="CvM", weights=W)
        rk = mdh_dl(y, p=p, statistic="KS", weights=W)
        return dict(Cp=rc.table["CvM"]["statistic"], Kp=rc.table["KS"]["statistic"],
                    p_Cp_boot=rc.table["CvM"]["p_bootstrap"],
                    p_Kp_boot=rc.table["KS"]["p_bootstrap"],
                    mean_Cp_boot=rc.boot.mean(), mean_Kp_boot=rk.boot.mean())
    if test == "mdh_gs":
        r = mdh_gs(y, weights=weights("mammen", T))
        out = dict(stat=r.statistic, p_boot=r.pvalue)
        if T <= 300:
            out["stat_direct"] = gs_stat_direct(y)
        return out
    raise AssertionError(test)


def tolerance(quantity: str, ref: float) -> float:
    if quantity in ("p_AN_asy", "p_OS_asy"):
        return 0.005                                   # simulated null law
    if quantity == "p_boot" or (quantity.startswith("p_") and quantity.endswith("_boot")):
        return 1e-12                                   # same weights: equal
    return 1e-8 * max(1.0, abs(ref))                   # statistics


def test_golden_file_is_complete():
    n = sum(len(c["values"]) for c in GOLDEN.values())
    assert n == 1046
    assert len(GOLDEN) == 76


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_golden_case(case):
    g = GOLDEN[case]
    got = api_values(g["test"], series(g["series"]), parse_cfg(g["config"]))
    errors = []
    for q, ref in g["values"].items():
        assert q in got, f"{case}: quantity {q} not computed"
        err = abs(float(got[q]) - ref)
        if not err <= tolerance(q, ref):
            errors.append(f"{q}: got {got[q]!r}, golden {ref!r}, |diff| {err:.3g}")
    assert not errors, f"{case}:\n  " + "\n  ".join(errors)
