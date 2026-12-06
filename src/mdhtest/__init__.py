"""mdhtest: tests of the martingale difference hypothesis.

Tests of the hypothesis that the conditional mean of a time series given its past is zero, or
constant (Pelagatti, 2026), the Python twin of the R package mdhtest.

- :func:`mdh_reg`: regression of the series on cubic B-splines of the ranks of its lags
  (additive, tensor, cross and random-projection designs), with F, LR, HC3 Wald or robust
  score statistics and tabulated or wild-bootstrap critical values.
- :func:`mdh_seq`: sequential (data-driven) versions with adaptive Neyman and
  order-selection functionals.
- Competing tests: :func:`mdh_aq` (Escanciano and Lobato), :func:`mdh_avr` (Choi; Kim),
  :func:`mdh_dl` (Dominguez and Lobato), :func:`mdh_gs` (Escanciano and Velasco),
  :func:`mdh_em` (Escanciano and Mayoral).
- Utilities: :func:`mdh_battery`, :func:`mdh_regressors`, :func:`mdh_weights`, and
  :func:`mdhtest.datasets.load_eustockmarkets`.

Functions never use numpy's global random state: bootstrap weights and projection directions
come from the ``rng`` argument (None, a seed or a :class:`numpy.random.Generator`) or from the
``weights`` and ``directions`` arguments.
"""

from . import datasets
from .api import (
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
from .results import BatteryResult, MDHTestResult

__version__ = "0.1.0"

__all__ = [
    "mdh_reg",
    "mdh_seq",
    "mdh_aq",
    "mdh_avr",
    "mdh_dl",
    "mdh_gs",
    "mdh_em",
    "mdh_battery",
    "mdh_regressors",
    "mdh_weights",
    "MDHTestResult",
    "BatteryResult",
    "datasets",
    "__version__",
]
