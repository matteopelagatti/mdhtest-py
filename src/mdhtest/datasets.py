"""Data sets shipped with mdhtest."""

from __future__ import annotations

import csv
import io
from importlib import resources

import numpy as np

__all__ = ["load_eustockmarkets"]


def load_eustockmarkets() -> dict[str, np.ndarray]:
    """Daily closing prices of four European stock indices, 1991-1998.

    The ``EuStockMarkets`` data set distributed with R (package datasets): 1860 business
    days, from the 130th day of 1991 to 1998, sampled in business time (weekends and holidays
    omitted).

    Returns
    -------
    dict of str to numpy.ndarray
        Closing prices of ``"DAX"`` (Germany), ``"SMI"`` (Switzerland), ``"CAC"`` (France) and
        ``"FTSE"`` (UK), each of length 1860.

    Notes
    -----
    The illustration of Pelagatti (2026, Section 7) tests the daily log returns
    ``100 * np.diff(np.log(prices))``.

    Examples
    --------
    >>> import numpy as np
    >>> from mdhtest.datasets import load_eustockmarkets
    >>> px = load_eustockmarkets()
    >>> sorted(px)
    ['CAC', 'DAX', 'FTSE', 'SMI']
    >>> y = 100 * np.diff(np.log(px["SMI"]))
    >>> y.size
    1859
    """
    text = resources.files("mdhtest").joinpath("data", "eustockmarkets.csv").read_text("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    header, values = rows[0], np.array(rows[1:], dtype=float)
    return {name: values[:, j].copy() for j, name in enumerate(header)}
