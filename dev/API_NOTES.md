# API notes: R package mdhtest vs dev/SPEC.md

Phase 0 of `CLAUDE.md`. The finished R package (`C:\GitHub\mdhtest`, commit a4ea49b on main,
github.com/matteopelagatti/mdhtest) was compared with `dev/SPEC.md` §3 and §7. Where they
differ, the Python package follows the R package. Exported R functions: `mdh_reg`, `mdh_seq`,
`mdh_aq`, `mdh_avr`, `mdh_dl`, `mdh_gs`, `mdh_em`, `mdh_battery`, `mdh_regressors`,
`mdh_weights`, plus `print()` and `as.data.frame()` methods. All are present in Python with the
same names, argument names, argument order and defaults.

## Where the R package differs from SPEC (Python follows R)

| Topic | SPEC | R package (followed) |
|---|---|---|
| `mdh_reg()` table, row `LR`, `p_bootstrap` | NaN | the F bootstrap p-value (the LR bootstrap is a monotone function of the F bootstrap: LR\* = N log(1 + d F\*/df1)) |
| `mdh_reg()` `boot` when `statistic="LR"` | – | N log1p(d F\*/df1) |
| `mdh_seq()` arguments | `spec, functional, critical, B, weights, rng` | also `nsim = 2e5`, documented as "not used by SEQ1 and SEQ2"; kept in Python for parity, also unused |
| `mdh_seq()` minimum length | – | T >= 20 (SEQ1), T >= 30 (SEQ2) |
| SEQ null laws | `seq_null_laws.npz` from 1e6 draws | same, stored thinned as in R: order statistics `x` and survival shares `s` (every 100th, every 10th in the upper 1%, the largest 100), linear interpolation, 1 to the left and 0 to the right. The draws differ from R's (numpy PCG64 instead of Mersenne-Twister), so asymptotic SEQ p-values agree with R within simulation error (golden tolerance 0.005) |
| `mdh_regressors()` result | `y, X, M, N` | also `lags, k, q, directions` and column names (`(Intercept)`, `L1.b2`, `L1.b2:L2.b1`, `P3.b1`); Python adds `colnames` since a numpy array has no column names |
| `mdh_battery()` result | `BatteryResult` | R returns a data frame with columns `test, statistic, parameter, p.value, critical`; Python returns a `BatteryResult` (dict of results) whose `to_frame()` has those columns (`pvalue` for `p.value`). The `em` code runs `mdh_em(y, center=True)`, as in R |
| Statistic names (`statistic_name`) | e.g. `"LM"`, `"F"`, `"AN"` | `reg`: `F`, `LR`, `Wald`, `LM`; `seq`: `AN`, `OS`, `LM`; `aq`: `AQ`; `avr`: `AVR`; `dl`: `CvM`, `KS`; `gs`: `D2`; `em`: `T` |
| `parameter` | e.g. `{"d": 21}` | `reg`, `seq`: `{"d"}`; `aq`: `{"lag"}`; `avr`: `{"bandwidth"}`; `dl`: `{"p"}`; `gs`: none (`{}`); `em`: `{"df": m0, "m", "d"}` |
| `mdh_em()` extra fields | `components, m, fixed` | same; `fixed = {"statistic", "pvalue"}` (R: `statistic`, `p.value`) |
| `mdh_dl(bootstrap="recompute")` | – | p-value as `vrtest`: share of \|C\*\| > \|C\| |
| `mdh_dl()`, `mdh_gs()` `wild` choices | – | `"mammen"` (default), `"rademacher"`, `"normal"`; `mdh_avr()`: `"normal"` (default), `"mammen"`, `"rademacher"`; `mdh_weights()`: `"rademacher"` (default), `"mammen"`, `"normal"` |
| `weights` for AVR, DL, GS | B × T (or B × N) | B × T only (these tests use every observation) |
| Series validation | NaN/Inf, 2-D, too short, constant | same, at least 10 observations; a one-column 2-D array is accepted (R accepts a one-column matrix); a pandas DataFrame is rejected |
| Lags | – | sorted and de-duplicated; the largest lag must be < T − 1 |
| Projection design | `q` default p(p+1)/2 | same; `q` given together with `directions` must equal `ncol(directions)` |
| Too short for a design | – | `mdh_reg()` requires N − (K + 1) >= 2 |
| Printing | like `print.htest` | as R: the method, `data:`, statistic, parameter and p-value, then the table "All statistics (same data, same bootstrap draws)"; a bootstrap p-value of 0 is printed as `< 1/B` |
| Summary row | `to_frame()` | R `as.data.frame()`: one row with `test, statistic, parameter, p.value, critical`; Python `to_frame()` gives the same columns (`pvalue`) |

## Python-specific choices (no R counterpart)

- `rng` argument (None, seed or `numpy.random.Generator`) on every function that draws random
  numbers: `mdh_reg`, `mdh_seq`, `mdh_avr`, `mdh_dl`, `mdh_gs`, `mdh_battery`,
  `mdh_regressors`, `mdh_weights`. R uses the global RNG. Functions never touch numpy's
  global state. Within one call, projection directions are drawn before bootstrap weights, as
  in R.
- Option strings must match exactly (R's `match.arg()` also accepts unambiguous prefixes).
- Results carry a `test` field (`"reg"`, `"seq"`, …, R's `$test`), used by `to_frame()`.
- `data_name` is the `name` of a `pandas.Series`, otherwise `None` (R deparses the call).
- `coefficients` is a dict column name → least-squares coefficient (R: a named vector).
- The HC3 Wald bootstrap is computed in double precision and batched (one `(B, d, d)` solve);
  the paper's reference accumulated part of it in single precision, R in double precision one
  replication at a time. The bootstrap p-values are identical on the golden cases.

## Note on the golden values

`golden_values.csv` has 1046 rows; the R package's NEWS speaks of 1030. The Python tests
check all 1046.
