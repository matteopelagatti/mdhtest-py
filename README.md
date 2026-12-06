# mdhtest

Tests of the **martingale difference hypothesis** for Python: is the conditional mean of a time
series, given its past, zero or constant? The main tests (Pelagatti, 2026) regress the series on
cubic B-splines of the **ranks of its own lags** and test the joint significance of the
regressors, with F, likelihood-ratio, heteroskedasticity-robust (HC3) Wald or robust score
statistics and tabulated or wild-bootstrap critical values; sequential versions on Legendre
polynomials of the ranks use adaptive Neyman and order-selection functionals. The five competing
tests compared in the paper are included:

| Function | Test |
|---|---|
| `mdh_reg()` | rank/spline regression test: additive, tensor, cross and random-projection designs |
| `mdh_seq()` | sequential (data-driven) tests SEQ1 and SEQ2, adaptive Neyman / order selection |
| `mdh_aq()` | automatic portmanteau test (Escanciano and Lobato, 2009) |
| `mdh_avr()` | automatic variance ratio test (Choi, 1999) with wild bootstrap (Kim, 2009) |
| `mdh_dl()` | Cramér–von Mises / Kolmogorov–Smirnov test of Domínguez and Lobato (2003) |
| `mdh_gs()` | generalized spectral test (Escanciano and Velasco, 2006) |
| `mdh_em()` | data-driven smooth test (Escanciano and Mayoral, 2010) |
| `mdh_battery()` | several tests on one series |
| `mdh_regressors()`, `mdh_weights()` | design matrix; bootstrap weights shared across tests |

## Installation

```
pip install "git+https://github.com/matteopelagatti/mdhtest-py"
```

The only dependencies are numpy and scipy. For the `to_frame()` methods install pandas too:
`pip install "mdhtest[pandas] @ git+https://github.com/matteopelagatti/mdhtest-py"`.

## Example

```python
import numpy as np
from mdhtest import mdh_reg, mdh_seq, mdh_battery
from mdhtest.datasets import load_eustockmarkets

y = 100 * np.diff(np.log(load_eustockmarkets()["SMI"]))   # daily returns, T = 1859

print(mdh_reg(y, rng=1))                     # additive design, lags 1-9 (floor(T^0.3)), auto statistic
print(mdh_reg(y, lags=[1, 2], design="tensor", statistic="Wald", rng=1))
print(mdh_seq(y, rng=1))                     # SEQ2 with the adaptive Neyman statistic
print(mdh_battery(y, B=199, rng=1))          # all the tests at once
```

Every test returns an `MDHTestResult` with `statistic`, `parameter`, `pvalue`, `method`, a
`table` of all the statistics computed at once and the bootstrap draws (`boot`). Randomness
comes only from the `rng` argument (a seed or a `numpy.random.Generator`) or from a `weights`
matrix, never from numpy's global state; passing the same `weights` to several tests makes them
use the same bootstrap draws. `examples/illustration.py` runs the stock index illustration of
the paper (Section 7) in about 15 seconds.

## Relation to the R package and to the paper

`mdhtest` is the Python twin of the R package
[mdhtest](https://github.com/matteopelagatti/mdhtest): same function names, arguments,
defaults and results. Both are tested against the same 1046 golden values computed with the
code that produced the paper's numbers (statistics to 1e-8, bootstrap p-values with given
weights exactly), and a test checks that the two packages give the same results when R is
installed. The few differences in the interface (`rng` instead of R's global seed, result
objects instead of `htest` lists) are listed in `dev/API_NOTES.md`. The scripts that reproduce
the paper's simulations and tables are in the R package (`inst/paper/`).

Pelagatti, M. (2026). Testing the martingale difference hypothesis with rank-transformed spline
regressions. Working paper, University of Milano-Bicocca.

## License

GPL-3.0-or-later.
