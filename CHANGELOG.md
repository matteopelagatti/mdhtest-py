# Changelog

## 0.1.0 (unreleased)

First version, the Python twin of the R package mdhtest 0.1.0: same tests, function names,
arguments, defaults and numbers.

### Tests

* `mdh_reg()`: rank/spline regression tests of the martingale difference hypothesis
  (Pelagatti, 2026) with additive, tensor, cross and random-projection designs, the null of a
  zero or of a constant conditional mean, F, LR, HC3 Wald and robust score statistics, and wild
  bootstrap or asymptotic critical values. `statistic="auto"` reports the robust score
  statistic when d <= T/30 and the F statistic otherwise.
* `mdh_seq()`: sequential (data-driven) regression tests SEQ1 and SEQ2 with the adaptive Neyman
  and order-selection statistics, score bootstrap or asymptotic critical values (the null laws
  are simulated with 1e6 draws by `scripts/make_seq_null_laws.py` and shipped as package data).
* The five competitors of the paper: `mdh_aq()` (Escanciano and Lobato, 2009), `mdh_avr()`
  (Choi, 1999; wild bootstrap of Kim, 2009), `mdh_dl()` (Domínguez and Lobato, 2003),
  `mdh_gs()` (Escanciano and Velasco, 2006) and `mdh_em()` (Escanciano and Mayoral, 2010).
* `mdh_battery()` runs several tests on one series; `mdh_regressors()` returns the design
  matrix; `mdh_weights()` draws bootstrap weights that several tests can share;
  `mdhtest.datasets.load_eustockmarkets()` loads R's EuStockMarkets data.
* Results are `MDHTestResult` objects (R's `htest`), printed like R's `print.htest` with the
  table of all statistics, with `to_dict()`, `to_frame()` and `table_frame()` (the last two
  need pandas).

### Defaults

The defaults are those of the R package, unchanged from the specification: `null="mean"`,
`statistic="auto"` in `mdh_reg()`, SEQ2 with the adaptive Neyman statistic in `mdh_seq()`.

### Differences from the R package

* Randomness comes from the `rng` argument (None, a seed or a `numpy.random.Generator`) instead
  of R's global random number generator; numpy's global state is never used.
* Option strings must match exactly (R also accepts unambiguous abbreviations).
* `mdh_battery()` returns a `BatteryResult` (a dict of results) whose `to_frame()` is R's data
  frame; the column `p.value` is called `pvalue` throughout.
* The asymptotic SEQ p-values come from a different simulation of the same null laws (numpy
  instead of R's generator): they agree with R within simulation error.

See `dev/API_NOTES.md` in the repository for the complete list.

### Numerics

* Every statistic and bootstrap p-value reproduces the Python code used in the paper on the
  1046 golden values shared with the R package (statistics to 1e-8, bootstrap p-values with
  the given weights exactly).
* The HC3 Wald bootstrap is batched (one `(B, d, d)` solve) in double precision; the
  Domínguez–Lobato test with one lag uses sorting instead of the T x T indicator matrix, and the
  generalized spectral test uses the FFT. With B = 499 and T = 1000 every test runs in well
  under a second on a laptop.
