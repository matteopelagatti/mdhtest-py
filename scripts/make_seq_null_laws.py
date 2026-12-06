"""Asymptotic null laws of the sequential statistics AN and OS (paper, Theorem 5).

Partial sums of independent chi-square increments with the block sizes as degrees of
freedom, simulated with 1e6 draws and a fixed seed, for SEQ1 (blocks 1 x 8) and SEQ2 (blocks
2, 3, 4, 5). Stored thinned, as in the R package (data-raw/seq_null_laws.R): order statistics
x and the share s of draws >= x; every 100th order statistic, every 10th in the upper 1%, and
all of the largest 100, so p-values have a resolution of 1e-4 (1e-5 below 0.01), well within
the simulation error of 1e6 draws.

    python scripts/make_seq_null_laws.py        (from the repository root)

writes src/mdhtest/data/seq_null_laws.npz.
"""

from __future__ import annotations

import os

import numpy as np

SEED = 20261206
NSIM = 1_000_000
SPECS = {"SEQ1": np.ones(8, dtype=int), "SEQ2": np.array([2, 3, 4, 5])}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "mdhtest", "data",
                   "seq_null_laws.npz")


def simulate_law(blocks: np.ndarray, nsim: int, rng: np.random.Generator) -> dict:
    D = np.cumsum(blocks)
    K = int(D[-1])
    lm = np.empty((nsim, D.size))
    acc = np.zeros(nsim)
    j = 0
    for i in range(1, K + 1):          # column by column: no nsim x K matrix kept
        acc += rng.standard_normal(nsim) ** 2
        if i == D[j]:
            lm[:, j] = acc
            j += 1
    return {"AN": np.sort(np.max((lm - D) / np.sqrt(2 * D), axis=1)),
            "OS": np.sort(np.max(lm / D, axis=1))}


def thin(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = v.size
    idx = np.unique(np.concatenate([np.arange(1, n + 1, 100), np.arange(n - 9999, n + 1, 10),
                                    np.arange(n - 99, n + 1)]))          # 1-based, as in R
    return v[idx - 1], (n - idx + 1) / n


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = {"nsim": np.array(NSIM), "seed": np.array(SEED)}
    for spec, blocks in SPECS.items():
        law = simulate_law(blocks, NSIM, rng)
        out[f"{spec}_blocks"] = blocks
        for f in ("AN", "OS"):
            x, s = thin(law[f])
            out[f"{spec}_{f}_x"] = x
            out[f"{spec}_{f}_s"] = s
    np.savez_compressed(OUT, **out)
    print(f"wrote {os.path.normpath(OUT)}: " + ", ".join(f"{k} {v.size}" for k, v in out.items()))


if __name__ == "__main__":
    main()
