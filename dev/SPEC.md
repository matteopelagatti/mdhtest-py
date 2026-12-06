# mdhtest (Python) — package specification

Python package implementing the tests of the martingale difference hypothesis (MDH) of the
paper *Testing the martingale difference hypothesis with rank-transformed spline regressions*
(M. Pelagatti; draft in `dev/paper/mdh_paper.pdf`) and the five competing tests it compares.
It is the Python twin of the R package **mdhtest**: same tests, same function and argument
names, same defaults, same numbers. This document is the contract for the implementation;
`CLAUDE.md` describes the workflow.

Decisions already taken by the author:
- Repository: **`mdhtest-py`** on GitHub, **private** until the paper is submitted.
- Distribution and import name: **`mdhtest`** (`pip install mdhtest`, `import mdhtest`). The
  name is free on PyPI; nothing is published until the author says so.
- API: **mirrors the R package** (§3). Where the finished R package differs from this document,
  the R package wins (`CLAUDE.md`, phase 0).
- Competitors: all five tests compared in the paper (AQ, AVR, DL, GS, E&M).
- License: **GPL-3.0-or-later**, as the R package.
- Dependencies: **numpy and scipy only**; pandas is optional.
- The paper's replication scripts live in the R package (`inst/paper/`), not here.

---------------------------------------------------------------------------------------------

## 1. Sources of truth

| What | Where |
|---|---|
| Definitions, notation, theory | `dev/paper/mdh_paper.pdf`; references in `dev/paper/mdh_paper.bib`. |
| **The API** | The finished R package mdhtest, when available (its `NAMESPACE`, `R/*.R`, `man/*.Rd`); otherwise §3 below, which is the R specification translated to Python. |
| **Numerical reference** | `dev/reference/python/`: `mdtest.py` (regression test), `seq_test.py`, `em_test.py`, `competitors.py` (AQ, AVR, DL, GS, Ljung–Box). This code produced the paper's numbers and the golden values. **Port it; do not re-derive the formulas.** |
| Vectorised algorithms | `dev/reference/R/ref_impl.R`: the same numerics as the R package's core (FFT for GS and AVR, batched bootstraps). Useful where the Python reference loops. |
| **Golden values** | `dev/golden/golden_values.csv` (1046 rows, 76 cases) and `dev/golden/series_*.csv`: the same files the R package is tested against. `dev/golden/verify_golden.py` checks that the reference reproduces them in your environment. |
| Deterministic bootstrap weights | `dev/golden/lcg_weights.py` (identical to `lcg_weights.R`). |
| Data for the illustration | `dev/data/EuStockMarkets.csv` (R's `datasets::EuStockMarkets`). |
| Simulated processes (for tests and examples) | `dev/reference/python/dgps.py` (uses numba; for the package, port the few processes needed to numpy, without numba). |

If the paper and the reference code disagree, the reference code wins; flag the disagreement
to the author.

---------------------------------------------------------------------------------------------

## 2. Notation and conventions (paper §2)

Identical to the R package. In short:

**Data and lags.** `y`: 1-D array-like of floats (list, `numpy.ndarray`, `pandas.Series`),
converted with `np.asarray(y, dtype=float)`. Raise `ValueError` on NaN/Inf, on 2-D input, on T
too small for the design and on a constant series. Lag set L = {l_1 < … < l_p}, M = max lag;
usable observations t = M+1, …, T; N = T − M.

**Ranks.** U_{t,i} = rank(y_{t−l_i})/(N + 1), ranking over t = M+1..T, mid-ranks for ties
(`scipy.stats.rankdata(method="average")`).

**Basis.** Cubic B-spline basis on [0, 1] with k columns: k − 3 equally spaced interior knots,
boundary knots 0 and 1, first function dropped (`bspline_basis()` in `mdtest.py`; for k = 3 the
cubic polynomials). The knots never depend on the data.

**Designs** (paper §2.3):

| `design` | paper | regressors (intercept in column 0) | d under H0^(mu) | reference name |
|---|---|---|---|---|
| `"additive"` | A | b(U_1), …, b(U_p) | pk | `additive` |
| `"tensor"` | T | additive + all pairwise products of additive columns (same-lag products included) | pk(pk+1)/2 | `tensor` |
| `"cross"` | T× | additive + products of columns of different lags only | pk + k²p(p−1)/2 | `tensor2` |
| `"projection"` | R | b(rank(β_j'U)/(N+1)), j = 1..q; directions β (p × q) | qk | `random` |

Column order as in `design_from_Z()` of `mdtest.py` (the golden values depend on it).

**Null hypotheses.** `null="zero"`: H0^(0), E[y_t | F_{t−1}] = 0; test regressors (1, w_t),
null residuals y_t, d = K + 1. `null="mean"`: H0^(mu), E[y_t | F_{t−1}] = μ; centred w_t,
null residuals y_t − ȳ, d = K.

**Statistics.** F; LR = N log(RSS0/RSS1); HC3 Wald W; robust score LM = 1'P_A 1, A with rows
ỹ_t z_t'.

**Bootstrap.** Rademacher weights. H0^(0): Y* = v·Y. H0^(mu): Y* = ȳ + v·(Y − ȳ). F* recomputed
on (Y*, X), with RSS0* = RSS0 − (Σ v ỹ)²/N under H0^(mu); W* recomputed with the residuals of
Y* on X; LM* = v'P_A v (score bootstrap, Ω̃ fixed). p-value: mean(T* >= T_obs).

**Weight-matrix convention** (as in R; it is what makes the golden tests possible):
- every function with a bootstrap takes `weights=None` or a B × T array indexed by time;
- a statistic that uses observations t = M+1..T uses columns M..T−1 (0-based); a B × N array is
  also accepted;
- if `weights` is None, the function draws them from `rng`.

**Randomness.** Every function that draws random numbers takes `rng=None`, passed to
`np.random.default_rng(rng)`: None, an integer seed or a `numpy.random.Generator`. Functions
never touch numpy's global state. (In R the global RNG and `set.seed()` play this role.)

**p-value conventions:** our tests (reg, seq): mean(T* >= T); AVR: mean(|T*| > |T|); DL, GS:
mean(T* > T).

---------------------------------------------------------------------------------------------

## 3. User-facing API

```python
import mdhtest
from mdhtest import (mdh_reg, mdh_seq, mdh_aq, mdh_avr, mdh_dl, mdh_gs, mdh_em,
                     mdh_battery, mdh_regressors, mdh_weights)
```

The names are those of the R package, prefix included, so that code, documentation and the
paper read the same in both languages. Arguments are keyword-friendly and take strings where R
takes strings; the first choice listed is the default.

### 3.1 Result objects

Every test returns an `MDHTestResult` (a frozen dataclass), the counterpart of R's `htest`:

| Attribute | R | Content |
|---|---|---|
| `statistic` | `statistic` | float |
| `statistic_name` | `names(statistic)` | e.g. `"LM"`, `"F"`, `"AN"` |
| `parameter` | `parameter` | dict, e.g. `{"d": 21}` |
| `pvalue` | `p.value` | float |
| `method` | `method` | long description, including the design and the statistic chosen by `"auto"` |
| `data_name` | `data.name` | name of the series if known (`pandas.Series.name`), else `None` |
| `critical` | – | `"bootstrap"` or `"asymptotic"` |
| `table` | `$table` | dict: row name → dict of columns (see each test) |
| `boot` | `$boot` | bootstrap draws of the reported statistic, or `None` |
| `details` | other `$` fields | dict with the extra fields listed for each test |

Methods: `__str__` (a report formatted like R's `print.htest`, followed by the table);
`to_dict()`; `table_frame()` and `to_frame()` (pandas DataFrames; raise an `ImportError` that
says `pip install mdhtest[pandas]` if pandas is missing).

### 3.2 `mdh_reg()` — rank/spline regression test (paper §2–4)

```python
mdh_reg(y, lags=None, design="additive", k=3, q=None, directions=None, null="mean",
        statistic="auto", critical="bootstrap", B=499, weights=None, rng=None)
```
- `design` in `"additive"`, `"tensor"`, `"cross"`, `"projection"`; `null` in `"mean"`,
  `"zero"`; `statistic` in `"auto"`, `"LM"`, `"F"`, `"Wald"`, `"LR"`; `critical` in
  `"bootstrap"`, `"asymptotic"`.
- `lags`: default `range(1, floor(T**0.3) + 1)` for `"additive"`, `[1, 2]` otherwise.
- `q`: default p(p+1)/2. `directions`: p × q array; if None, drawn from `rng`
  (standard normal) and stored in `details["design"]["directions"]`.
- `statistic="auto"`: `"LM"` if d <= T/30, else `"F"`; record the choice in `method`.
- Asymptotic references: F ~ F(d, N−K−1); LR, LM ~ χ²_d; Wald: W/d against F(d, N−K−1).
- `table`: rows `F`, `LR`, `Wald`, `LM`; columns `statistic`, `p_asymptotic`, `p_bootstrap`
  (bootstrap for F and LM, from the same weights; for Wald only when it is the reported
  statistic; otherwise NaN).
- `details`: `design` (dict: design, lags, k, q, directions, d, N, null), `coefficients`
  (unrestricted least-squares coefficients).

### 3.3 `mdh_seq()` — sequential tests (paper §5)

```python
mdh_seq(y, spec="SEQ2", functional="AN", critical="bootstrap", B=499, weights=None, rng=None)
```
- `spec="SEQ1"`: lag 1, orthonormal shifted Legendre polynomials of degree 1..8, one per step.
  `spec="SEQ2"`: lags 1–2, terms P_i(u1)P_j(u2) with 1 <= i+j <= 4, blocks by total degree
  (sizes 2, 3, 4, 5), within a block i = deg, deg−1, …, 0 (`seq_design()` in `seq_test.py`).
  Null H0^(mu) only.
- `functional`: `"AN"` (adaptive Neyman), `"OS"` (order selection), `"LM"` (all blocks).
- Asymptotic p-values from the simulated null laws of SEQ1 and SEQ2 (1e6 draws), shipped as
  package data (`src/mdhtest/data/seq_null_laws.npz`, generated by `scripts/make_seq_null_laws.py`
  with a fixed seed).
- `table`: rows `AN`, `OS`, `LM`; columns `statistic`, `p_asymptotic`, `p_bootstrap`.
- `details`: `profile` (LM(j) by step), `selected` (argmax step of AN), `blocks`.

### 3.4 `mdh_aq()` — automatic portmanteau (Escanciano & Lobato 2009)

```python
mdh_aq(y, max_lag=10, q=2.4)
```
Robust Box–Pierce with data-driven order; p-value from χ²_1; `parameter = {"lag": selected}`.

### 3.5 `mdh_avr()` — automatic variance ratio (Choi 1999; Kim 2009)

```python
mdh_avr(y, B=499, wild="normal", weights=None, demean=True, rng=None)
```
QS kernel, AR(1) plug-in bandwidth as `vrtest::AR1` (drops the last observation), two-sided
bootstrap p-value. `wild` in `"normal"`, `"mammen"`, `"rademacher"`.

### 3.6 `mdh_dl()` — Domínguez & Lobato (2003)

```python
mdh_dl(y, p=1, statistic="CvM", B=499, wild="mammen", weights=None, bootstrap="fixed", rng=None)
```
Statistics on the `vrtest::DLtest` scale; `bootstrap="fixed"` holds the conditioning
indicators at their sample values (the paper's choice), `"recompute"` recomputes them (slow,
optional). `table`: rows `CvM`, `KS`; columns `statistic`, `p_bootstrap`. For p = 1 use sorting
(O(n log n) per series); for p >= 2 the dense dominance matrix, with the bootstrap in chunks.

### 3.7 `mdh_gs()` — generalized spectral test (Escanciano & Velasco 2006)

```python
mdh_gs(y, B=499, wild="mammen", weights=None, rng=None)
```
D²_n with the Gaussian kernel of the raw lagged values (not scale invariant: document it),
computed by the trapezoid Fourier representation with FFT cross-correlations
(`gs_quadforms()`), always in double precision (the reference's `fast` single-precision path is
not ported). Keep the O(n³) direct formula as a private function for the tests (n <= 300).

### 3.8 `mdh_em()` — data-driven smooth test (Escanciano & Mayoral 2010)

```python
mdh_em(y, m0=3, d=None, q=2.4, center=False, form="eq18")
```
Components in variance time; penalty 2m log n, or 2m if max|ε_j| > sqrt(q log n); default d =
5, 8, 11 for n < 150, < 250, otherwise; p-value from χ²_{m0}. `form="eq4"` is the
Riemann–Stieltjes form (oversized under heavy tails; document it); `center=True` is
conservative. `details`: `components`, `m` (selected), `fixed` (statistic and p-value of the
test with the first m0 components).

### 3.9 Utilities

| Function | Description |
|---|---|
| `mdh_battery(y, tests=("reg", "seq", "aq", "avr", "dl1", "dl2", "gs", "em"), B=499, rng=None)` | Runs several tests on one series; returns a `BatteryResult` (dict of `MDHTestResult` with a text report and `to_frame()`). |
| `mdh_regressors(y, lags=None, design="additive", k=3, q=None, directions=None, rng=None)` | dict with `y` (response), `X` (design with intercept), `M`, `N`. |
| `mdh_weights(B, T, wild="rademacher", rng=None)` | B × T array of bootstrap weights. |
| `mdhtest.datasets.load_eustockmarkets()` | dict of closing prices (DAX, SMI, CAC, FTSE), shipped as package data. |

---------------------------------------------------------------------------------------------

## 4. Packaging

- **Layout** (src layout):
  ```
  pyproject.toml   README.md   LICENSE   CHANGELOG.md   .gitignore
  src/mdhtest/__init__.py          public names, __version__
  src/mdhtest/_design.py _reg.py _seq.py _aq.py _avr.py _dl.py _gs.py _em.py   private cores
  src/mdhtest/api.py               the mdh_* functions
  src/mdhtest/results.py           MDHTestResult, BatteryResult
  src/mdhtest/datasets.py          load_eustockmarkets()
  src/mdhtest/data/                seq_null_laws.npz, eustockmarkets.csv
  scripts/make_seq_null_laws.py
  tests/                           pytest, fixtures/ with the golden files
  examples/illustration.py         the stock index illustration
  .github/workflows/tests.yml
  ```
- **`pyproject.toml`**: build backend hatchling; `name = "mdhtest"`; `version = "0.1.0"`;
  `requires-python = ">=3.10"`; `dependencies = ["numpy>=1.23", "scipy>=1.10"]`;
  optional dependencies `pandas = ["pandas>=1.5"]` and
  `dev = ["pytest", "pytest-cov", "ruff", "build", "twine"]`; `license = "GPL-3.0-or-later"`;
  authors: Matteo Pelagatti (ask for the e-mail address, never guess it); package data included;
  ruff configuration (line length 100); pytest configuration (`-m "not slow"` by default).
- **LICENSE**: the full GPL-3.0 text.
- **Docstrings**: numpydoc style. Each test gives the hypothesis, the statistic in formulas, the
  defaults and their justification from the paper, the reference (from `mdh_paper.bib`; do not
  invent DOIs), and an example that runs in under 5 s (B = 99).
- **README.md**: purpose; installation from the private repository
  (`pip install "git+https://github.com/<owner>/mdhtest-py"`); a 10-line example; the relation
  to the R package and to the paper.
- **`.gitignore`**: the standard Python template plus `.venv/`, `dev/paper/`.
- **CI** (`.github/workflows/tests.yml`): ruff and pytest on Linux with Python 3.10 and 3.13
  while the repository is private (Actions minutes are limited there, and Windows and macOS
  jobs count several times); add Windows and macOS when it becomes public.

---------------------------------------------------------------------------------------------

## 5. Tests (pytest)

**1. Golden tests** (`tests/test_golden.py`).
- Copy `dev/golden/golden_values.csv` and `series_*.csv` to `tests/fixtures/`; copy
  `lcg_weights.py` to `tests/lcg_weights.py`.
- For every case, rebuild the inputs as `dev/golden/make_golden.py` does (B = 99; LCG seeds
  rademacher 1001, mammen 2002, normal 3003; the fixed projection directions) and call the
  **public API** with those weights.
- Tolerances: statistics 1e-8 (relative); bootstrap p-values with the given weights equal up to
  1e-12; asymptotic SEQ p-values 0.005 (simulated laws).

**2. Invariance and algebra.** Design matrix invariant to strictly increasing transformations
of y (check with `exp(y)`); statistics invariant to scale, and under H0^(mu) to location;
LM − d equals the sum of the off-diagonal elements of P_A; E*(LM*) = d exactly over all 2^N sign
vectors (private core, small design, e.g. N = 8, d = 3).

**3. Input validation.** NaN, too short a series, constant series, invalid lags, k < 3, a
weights array of the wrong shape, unknown option strings.

**4. Size sanity** (`@pytest.mark.slow`). 200 IID-N series with T = 200, each bootstrap test with
B = 99: rejection rate at 5% in [0.01, 0.10].

**5. Results objects.** `str()` runs for every test; `to_dict()` round-trips; `to_frame()` works
when pandas is installed and raises the documented `ImportError` otherwise.

**6. Optional cross-check with the R package** (skipped unless `Rscript` and the R package
mdhtest are installed): a few tests on the golden series with the LCG weights give the same
values in both languages.

---------------------------------------------------------------------------------------------

## 6. Performance

At least as fast as the R package. Targets with B = 499 and T = 1000:
`mdh_reg` (F or LM bootstrap) < 0.2 s; with the Wald bootstrap and d = 21 < 1 s (batched
`np.linalg.solve` on a (B, d, d) stack); `mdh_seq` < 0.2 s; `mdh_gs` < 5 s; `mdh_dl(p=1)` < 1 s.
numba, Cython or other compiled code only with the author's agreement.

---------------------------------------------------------------------------------------------

## 7. Defaults

The same as the R package, as agreed there with the author. At the time of writing: `null="mean"`
everywhere; `statistic="auto"` in `mdh_reg()`; SEQ2 with AN in `mdh_seq()`. If the R package
changed any of them, follow the R package and say so in CHANGELOG.md.
