"""Stock index illustration of Pelagatti (2026, Section 7) with mdhtest.

Daily log returns (in percent) of four European stock indices, 1991-1998 (R's EuStockMarkets
data: DAX, SMI, CAC, FTSE; T = 1859). Every test is of the constant-mean hypothesis
H0^(mu): E[y_t | past] = mu. B = 999 bootstrap replications (the paper uses 9999 for the F and
LM bootstraps; the R package's inst/paper/06_application.R reproduces those numbers exactly).

    python examples/illustration.py

Runs in well under a minute.
"""

from __future__ import annotations

import time

import numpy as np

from mdhtest import (
    mdh_aq,
    mdh_avr,
    mdh_dl,
    mdh_em,
    mdh_gs,
    mdh_reg,
    mdh_seq,
    mdh_weights,
)
from mdhtest.datasets import load_eustockmarkets

B = 999
N_DIRECTIONS = 19          # draws of the projection directions (the paper: 99)
DESIGNS = {                # label: (lags, design), as in the paper's Table "illustration"
    "A1": ([1], "additive"),
    "A5": ([1, 2, 3, 4, 5], "additive"),
    "Ad": (None, "additive"),
    "T2": ([1, 2], "tensor"),
}


def describe(y: np.ndarray) -> str:
    yc = y - y.mean()
    kurt = np.mean(yc**4) / np.mean(yc**2) ** 2
    acf1 = np.corrcoef(y[1:], y[:-1])[0, 1]
    acf1_sq = np.corrcoef(y[1:] ** 2, y[:-1] ** 2)[0, 1]
    return (f"T = {y.size}, mean {y.mean():.3f}, sd {y.std(ddof=1):.3f}, kurtosis {kurt:.1f}, "
            f"acf(1) {acf1:.3f}, acf(1) of squares {acf1_sq:.3f}")


def analyse(name: str, y: np.ndarray, rng: np.random.Generator) -> dict[str, tuple]:
    """p-values of all the tests for one index: label -> (p-value, note)."""
    out = {}
    V = mdh_weights(B, y.size, rng=rng)       # the regression tests share the same draws
    for lab, (lags, design) in DESIGNS.items():
        rf = mdh_reg(y, lags=lags, design=design, statistic="F", weights=V)
        rw = mdh_reg(y, lags=lags, design=design, statistic="Wald", weights=V)
        d = rf.parameter["d"]
        out[f"{lab} F boot"] = (rf.table["F"]["p_bootstrap"], f"d = {d}")
        out[f"{lab} LM boot"] = (rf.table["LM"]["p_bootstrap"], "")
        out[f"{lab} Wald boot"] = (rw.table["Wald"]["p_bootstrap"], "")
        out[f"{lab} F asy"] = (rf.table["F"]["p_asymptotic"], "")
        out[f"{lab} HC3 asy"] = (rf.table["Wald"]["p_asymptotic"], "")
    # random projections: the p-value depends on the directions; report its median
    ps = [mdh_reg(y, lags=[1, 2], design="projection", statistic="F", B=B, rng=rng).pvalue
          for _ in range(N_DIRECTIONS)]
    out["R2 F boot (median)"] = (float(np.median(ps)),
                                 f"{N_DIRECTIONS} draws, {np.mean(np.array(ps) < 0.05):.0%} "
                                 "below 0.05")
    s2 = mdh_seq(y, "SEQ2", weights=V)
    out["SEQ2 AN boot"] = (s2.pvalue, f"selected step {s2.details['selected']}")
    s1 = mdh_seq(y, "SEQ1", weights=V)
    out["SEQ1 AN boot"] = (s1.pvalue, f"selected step {s1.details['selected']}")
    aq = mdh_aq(y)
    out["AQ"] = (aq.pvalue, f"lags = {aq.parameter['lag']}")
    out["AVR boot"] = (mdh_avr(y, B=B, rng=rng).pvalue, "")
    out["DL1 boot"] = (mdh_dl(y, p=1, B=B, rng=rng).pvalue, "")
    out["DL2 boot"] = (mdh_dl(y, p=2, B=B, rng=rng).pvalue, "")
    out["GS boot"] = (mdh_gs(y, B=B, rng=rng).pvalue, "")
    em = mdh_em(y, center=True)
    out["EM (centred)"] = (em.pvalue, f"m = {em.details['m']}")
    return out


def main() -> None:
    t0 = time.perf_counter()
    prices = load_eustockmarkets()
    results = {}
    for name, px in prices.items():
        y = 100 * np.diff(np.log(px))
        print(f"{name}: {describe(y)}")
        results[name] = analyse(name, y, np.random.default_rng(2026))
    names = list(results)
    labels = list(results[names[0]])
    w = max(len(lab) for lab in labels)
    print(f"\np-values (B = {B})\n")
    print(" " * w + "".join(f"{n:>9}" for n in names))
    for lab in labels:
        print(lab.ljust(w) + "".join(f"{results[n][lab][0]:9.4f}" for n in names))
    print("\nNotes: " + "; ".join(f"{n} " + ", ".join(
        f"{lab.split()[0]} {results[n][lab][1]}" for lab in labels
        if results[n][lab][1] and lab.split()[0] in ("SEQ2", "AQ", "EM")) for n in names))
    print(f"\nElapsed: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
