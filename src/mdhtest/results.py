"""Result objects: :class:`MDHTestResult` (R: ``htest``) and :class:`BatteryResult`."""

from __future__ import annotations

import dataclasses
import math
import textwrap
from typing import Any

import numpy as np

__all__ = ["MDHTestResult", "BatteryResult"]

_PANDAS_MSG = ("pandas is needed for this method: install it with "
               "`pip install mdhtest[pandas]` (or `pip install pandas`).")


def _pandas():
    try:
        import pandas as pd
    except ImportError as err:          # pragma: no cover - depends on the environment
        raise ImportError(_PANDAS_MSG) from err
    return pd


def _fmt(x: Any, digits: int = 5) -> str:
    if isinstance(x, bool | np.bool_):
        return str(x)
    if isinstance(x, int | np.integer):
        return str(int(x))
    if isinstance(x, float | np.floating):
        if math.isnan(x):
            return "NA"
        if float(x).is_integer() and abs(x) < 1e15:
            return str(int(x))
        return f"{x:.{digits}g}"
    return str(x)


def _fmt_pvalue(p: float, critical: str | None, nboot: int | None, digits: int = 4) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "p-value = NA"
    if critical == "bootstrap" and p == 0 and nboot:
        return f"p-value < {1 / nboot:.3g}"
    eps = float(np.finfo(float).eps)
    if p < eps:
        return f"p-value < {eps:.2g}"
    return f"p-value = {p:.{digits}g}"


@dataclasses.dataclass(frozen=True, eq=False)
class MDHTestResult:
    """Result of a test of the martingale difference hypothesis.

    The Python counterpart of R's ``htest`` objects returned by the R package mdhtest.

    Attributes
    ----------
    statistic : float
        Value of the reported test statistic.
    statistic_name : str
        Its name, e.g. ``"LM"``, ``"F"``, ``"AN"``, ``"CvM"``.
    parameter : dict
        Parameters of the null distribution or of the test, e.g. ``{"d": 21}``.
    pvalue : float
        p-value of the reported statistic.
    method : str
        Description of the test, including the design and the statistic chosen by
        ``statistic="auto"``.
    data_name : str or None
        Name of the series, if known (the ``name`` of a :class:`pandas.Series`).
    critical : str
        ``"bootstrap"`` or ``"asymptotic"``.
    table : dict or None
        All the statistics computed at once: row name -> dict of columns (``statistic``,
        ``p_asymptotic``, ``p_bootstrap``); ``None`` for the tests with one statistic.
    boot : numpy.ndarray or None
        Bootstrap draws of the reported statistic, or ``None``.
    details : dict
        Further results, documented with each test.
    test : str
        Short code of the test: ``"reg"``, ``"seq"``, ``"aq"``, ``"avr"``, ``"dl"``, ``"gs"``,
        ``"em"``.
    """

    statistic: float
    statistic_name: str
    parameter: dict
    pvalue: float
    method: str
    data_name: str | None = None
    critical: str = "asymptotic"
    table: dict | None = None
    boot: np.ndarray | None = None
    details: dict = dataclasses.field(default_factory=dict)
    test: str = ""

    # ----------------------------------------------------------------- printing
    def __str__(self) -> str:
        lines = [""]
        lines += textwrap.wrap(self.method, width=72, initial_indent="\t",
                               subsequent_indent="\t")
        lines.append("")
        if self.data_name is not None:
            lines.append(f"data:  {self.data_name}")
        parts = [f"{self.statistic_name} = {_fmt(self.statistic)}"]
        parts += [f"{k} = {_fmt(v)}" for k, v in self.parameter.items()]
        nboot = None if self.boot is None else len(self.boot)
        parts.append(_fmt_pvalue(self.pvalue, self.critical, nboot))
        lines += textwrap.wrap(", ".join(parts), width=79)
        lines.append("")
        if self.table is not None:
            same = ", same bootstrap draws" if self.critical == "bootstrap" else ""
            lines.append(f"All statistics (same data{same}):")
            lines += _format_table(self.table)
            lines.append("")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"MDHTestResult(test={self.test!r}, {self.statistic_name}={_fmt(self.statistic)}, "
                f"parameter={self.parameter!r}, pvalue={_fmt(self.pvalue)}, "
                f"critical={self.critical!r})")

    # ----------------------------------------------------------------- conversion
    def to_dict(self) -> dict:
        """All fields as a dict; ``MDHTestResult(**r.to_dict())`` rebuilds the result."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def _parameter_text(self) -> str | None:
        if not self.parameter:
            return None
        return ", ".join(f"{k} = {_fmt(v, 4)}" for k, v in self.parameter.items())

    def to_frame(self):
        """One-row :class:`pandas.DataFrame` with columns ``test``, ``statistic``,
        ``parameter`` (text, e.g. ``"d = 9"``), ``pvalue`` and ``critical`` (R:
        ``as.data.frame()``). Needs pandas."""
        pd = _pandas()
        return pd.DataFrame({"test": [self.test], "statistic": [self.statistic],
                             "parameter": [self._parameter_text()], "pvalue": [self.pvalue],
                             "critical": [self.critical]})

    def table_frame(self):
        """The ``table`` as a :class:`pandas.DataFrame` (one row per statistic), or ``None``
        when the test has no table. Needs pandas."""
        pd = _pandas()
        if self.table is None:
            return None
        return pd.DataFrame.from_dict(self.table, orient="index")


def _format_table(table: dict) -> list[str]:
    rows = list(table)
    cols = list(next(iter(table.values())))
    cells = [[_fmt(table[r][c], 4) for c in cols] for r in rows]
    w0 = max(len(r) for r in rows)
    widths = [max(len(c), *(len(cells[i][j]) for i in range(len(rows))))
              for j, c in enumerate(cols)]
    out = [" " * w0 + "".join(" " + c.rjust(w) for c, w in zip(cols, widths, strict=True))]
    for r, cl in zip(rows, cells, strict=True):
        out.append(r.ljust(w0) + "".join(" " + v.rjust(w) for v, w in zip(cl, widths,
                                                                           strict=True)))
    return out


class BatteryResult(dict):
    """Results of :func:`mdhtest.mdh_battery`: a dict test code -> :class:`MDHTestResult`."""

    def summary(self) -> dict:
        """dict code -> dict with ``statistic``, ``parameter``, ``pvalue``, ``critical``."""
        return {k: {"statistic": r.statistic, "parameter": r._parameter_text(),
                    "pvalue": r.pvalue, "critical": r.critical} for k, r in self.items()}

    def to_frame(self):
        """:class:`pandas.DataFrame` with one row per test and columns ``test`` (the code),
        ``statistic``, ``parameter``, ``pvalue`` and ``critical`` (R: the data frame returned by
        ``mdh_battery()``). Needs pandas."""
        pd = _pandas()
        frames = [r.to_frame().assign(test=k) for k, r in self.items()]
        return pd.concat(frames, ignore_index=True)

    def __str__(self) -> str:
        if not self:
            return "BatteryResult (no tests)"
        table = {k: {"statistic": v.statistic_name + " = " + _fmt(v.statistic, 4),
                     "parameter": v._parameter_text() or "",
                     "p-value": _fmt(v.pvalue, 4), "critical": v.critical}
                 for k, v in self.items()}
        rows = list(table)
        cols = ["statistic", "parameter", "p-value", "critical"]
        w0 = max(4, *(len(r) for r in rows))
        widths = [max(len(c), *(len(table[r][c]) for r in rows)) for c in cols]
        out = ["test".ljust(w0) + "".join("  " + c.ljust(w) for c, w in zip(cols, widths,
                                                                            strict=True))]
        for r in rows:
            out.append(r.ljust(w0) + "".join("  " + table[r][c].ljust(w)
                                             for c, w in zip(cols, widths, strict=True)))
        return "\n".join(out)

    def __repr__(self) -> str:
        return f"BatteryResult({', '.join(self)})"
