"""Input validation and helpers shared by the public functions (R/utils.R)."""

from __future__ import annotations

import numbers
from collections.abc import Sequence

import numpy as np

WILD = ("rademacher", "mammen", "normal")


def match_arg(value, choices: Sequence[str], name: str) -> str:
    """The first choice is the default; ``value`` must be one of ``choices`` exactly."""
    if value is None:
        return choices[0]
    if not isinstance(value, str) or value not in choices:
        opts = ", ".join(f'"{c}"' for c in choices)
        raise ValueError(f"`{name}` must be one of {opts}; got {value!r}.")
    return value


def data_name(y) -> str | None:
    """Name of a pandas Series (or any object with a string ``name``), else None."""
    name = getattr(y, "name", None)
    return str(name) if isinstance(name, str | numbers.Number) and name is not None else None


def check_series(y, min_T: int = 10, what: str = "y") -> np.ndarray:
    """Validate the series and return it as a 1-D float array."""
    if type(y).__name__ == "DataFrame":
        raise ValueError(f"`{what}` must be a 1-D array-like or a pandas Series, "
                         "not a data frame.")
    try:
        arr = np.asarray(y, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(f"`{what}` must be numeric.") from None
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"`{what}` must be univariate (1-D); it has shape {arr.shape}.")
    if np.isnan(arr).any():
        raise ValueError(f"`{what}` contains missing values (NaN).")
    if not np.isfinite(arr).all():
        raise ValueError(f"`{what}` contains infinite values.")
    if arr.size < min_T:
        raise ValueError(f"`{what}` is too short: {arr.size} observations, at least {min_T} "
                         "are needed.")
    if arr.max() == arr.min():
        raise ValueError(f"`{what}` is constant.")
    return np.array(arr, dtype=float)          # a copy: the caller's data are never modified


def check_count(x, name: str, min: int = 1) -> int:
    """A single integer >= min (integral floats are accepted, booleans are not)."""
    ok = (isinstance(x, numbers.Real) and not isinstance(x, bool)
          and np.isfinite(x) and float(x) == int(x) and int(x) >= min)
    if not ok:
        raise ValueError(f"`{name}` must be a single integer >= {min}.")
    return int(x)


def check_number(x, name: str) -> float:
    if not (isinstance(x, numbers.Real) and not isinstance(x, bool) and np.isfinite(x) and x > 0):
        raise ValueError(f"`{name}` must be a positive number.")
    return float(x)


def check_lags(lags, T: int) -> np.ndarray:
    """Positive integers, sorted and de-duplicated; the largest must be < T - 1."""
    try:
        arr = np.atleast_1d(np.asarray(lags, dtype=float))
    except (TypeError, ValueError):
        raise ValueError("`lags` must be a vector of positive integers.") from None
    if (arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all()
            or np.any(arr != np.round(arr)) or np.any(arr < 1)):
        raise ValueError("`lags` must be a vector of positive integers.")
    out = np.unique(arr.astype(int))
    if out.max() >= T - 1:
        raise ValueError(f"The largest lag ({out.max()}) is too large for a series of length "
                         f"{T}.")
    return out


def draw_weights(B: int, T: int, wild: str, rng: np.random.Generator) -> np.ndarray:
    """B x T wild-bootstrap weights drawn from ``rng`` (R: mdh_weights())."""
    if wild == "rademacher":
        return 2.0 * (rng.random((B, T)) < 0.5) - 1.0
    if wild == "mammen":
        s5 = np.sqrt(5.0)
        return np.where(rng.random((B, T)) > (s5 + 1) / (2 * s5), (s5 + 1) / 2, -(s5 - 1) / 2)
    return rng.standard_normal((B, T))


def resolve_weights(weights, B, T: int, N: int, rng, wild: str = "rademacher",
                    allow_N: bool = True) -> np.ndarray:
    """Bootstrap weights as a B x N array.

    ``weights`` is None (draw B x T weights from ``rng``) or a B x T array indexed by time, of
    which the statistic uses the last N columns (observations t = M+1..T); a B x N array is
    also accepted when ``allow_N``.
    """
    if weights is None:
        B = check_count(B, "B")
        W = draw_weights(B, T, wild, np.random.default_rng(rng))
    else:
        try:
            W = np.asarray(weights, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("`weights` must be None or a numeric 2-D array with one row per "
                             "bootstrap replication.") from None
        if W.ndim != 2:
            raise ValueError("`weights` must be None or a numeric 2-D array (matrix) with one "
                             "row per bootstrap replication.")
        if not np.isfinite(W).all():
            raise ValueError("`weights` contains non-finite values.")
        if not (W.shape[1] == T or (allow_N and W.shape[1] == N)):
            alt = (f" (one per observation) or {N} (one per usable observation)"
                   if allow_N and N != T else "")
            raise ValueError(f"`weights` has {W.shape[1]} columns; it must have {T}{alt}.")
    return W if W.shape[1] == N else W[:, W.shape[1] - N:]


def fmt_lags(lags: np.ndarray) -> str:
    if len(lags) > 1 and np.all(np.diff(lags) == 1):
        return f"{lags[0]}:{lags[-1]}"
    return ",".join(str(int(v)) for v in lags)
