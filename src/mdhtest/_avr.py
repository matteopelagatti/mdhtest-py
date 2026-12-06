"""Automatic variance ratio test of Choi (1999) with the wild bootstrap of Kim (2009).

Ported from the paper's reference (dev/reference/python/competitors.py, ``auto_vr_stat``),
which reproduces vrtest::Auto.VR and vrtest::AutoBoot.test.
"""

from __future__ import annotations

import numpy as np


def _qs_kernel(x: np.ndarray) -> np.ndarray:
    a = 6.0 * np.pi * x / 5.0
    return 25.0 / (12.0 * np.pi**2 * x**2) * (np.sin(a) / a - np.cos(a))


def avr_stat(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """AVR statistic, VR sum and bandwidth for each row of Y (rows are series)."""
    Y = np.atleast_2d(Y)
    T = Y.shape[1]
    # AR(1) coefficient exactly as vrtest::AR1 (which drops the last observation)
    y0 = Y[:, : T - 2]
    y1 = Y[:, 1 : T - 1]
    alpha = np.sum(y0 * y1, axis=1) / np.sum(y0 * y0, axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lq = 1.3221 * ((4.0 * alpha**2 / (1.0 - alpha) ** 4) * T) ** 0.2
        L = 1 << int(np.ceil(np.log2(2 * T)))
        F = np.fft.rfft(Y, n=L, axis=1)
        acov = np.fft.irfft(F * np.conj(F), n=L, axis=1)[:, :T]
        rho = acov[:, 1:] / acov[:, [0]]
        i = np.arange(1, T)[None, :]
        k = _qs_kernel(i / lq[:, None])
        vrsum = 1.0 + 2.0 * np.sum(k * rho, axis=1)
        stat = np.sqrt(T / lq) * (vrsum - 1.0) / np.sqrt(2.0)
    return stat, vrsum, lq


def avr_core(y: np.ndarray, W: np.ndarray | None = None, demean: bool = True) -> dict:
    yd = y - y.mean() if demean else y
    stat, vrsum, lq = avr_stat(yd)
    out = {"stat": float(stat[0]), "vrsum": float(vrsum[0]), "lq": float(lq[0])}
    if W is not None:
        sb = avr_stat(W * yd[None, :])[0]
        out.update(p_boot=float(np.mean(np.abs(sb) > abs(out["stat"]))), stat_boot=sb)
    return out
