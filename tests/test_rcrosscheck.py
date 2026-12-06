"""Optional cross-check with the R package mdhtest (SPEC 5.6).

Skipped unless Rscript and the R package mdhtest are installed. Rscript is looked up in the
environment variable MDHTEST_RSCRIPT, on the PATH, and in the default Windows location. The
same series and weights go to both packages; the results must agree to 1e-8 (statistics) and
1e-12 (bootstrap p-values).
"""

from __future__ import annotations

import csv
import glob
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from mdhtest import mdh_aq, mdh_avr, mdh_dl, mdh_em, mdh_gs, mdh_reg, mdh_seq, mdh_weights

FIX = Path(__file__).parent / "fixtures"

R_SCRIPT = r"""
suppressPackageStartupMessages(library(mdhtest))
args <- commandArgs(trailingOnly = TRUE)
d <- args[1]
y <- scan(file.path(d, "y.csv"), quiet = TRUE)
rd <- as.matrix(read.csv(file.path(d, "rad.csv"), header = FALSE))
mm <- as.matrix(read.csv(file.path(d, "mam.csv"), header = FALSE))
nn <- as.matrix(read.csv(file.path(d, "nor.csv"), header = FALSE))
dimnames(rd) <- dimnames(mm) <- dimnames(nn) <- NULL
out <- list()
add <- function(name, r) {
  out[[length(out) + 1]] <<- data.frame(name = name, statistic = unname(r$statistic[1]),
                                        pvalue = r$p.value)
}
add("reg_tensor_wald", mdh_reg(y, lags = 1:2, design = "tensor", statistic = "Wald", weights = rd))
add("reg_additive_auto", mdh_reg(y, weights = rd))
add("reg_cross_zero_F", mdh_reg(y, lags = 1:2, design = "cross", null = "zero", statistic = "F",
                                weights = rd))
add("seq_SEQ2", mdh_seq(y, weights = rd))
add("seq_SEQ1_OS", mdh_seq(y, "SEQ1", functional = "OS", weights = rd))
add("aq", mdh_aq(y))
add("avr", mdh_avr(y, weights = nn))
add("dl1", mdh_dl(y, weights = mm))
add("dl2_KS", mdh_dl(y, p = 2, statistic = "KS", weights = mm))
add("gs", mdh_gs(y, weights = mm))
add("em", mdh_em(y, center = TRUE))
write.csv(do.call(rbind, out), file.path(d, "out.csv"), row.names = FALSE)
"""


@cache
def rscript() -> str | None:
    cands = [os.environ.get("MDHTEST_RSCRIPT"), shutil.which("Rscript")]
    cands += sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"), reverse=True)
    for c in cands:
        if c and os.path.exists(c):
            ok = subprocess.run([c, "-e", "library(mdhtest)"], capture_output=True)
            if ok.returncode == 0:
                return c
    return None


def python_results(y, rd, mm, nn) -> dict:
    return {
        "reg_tensor_wald": mdh_reg(y, lags=[1, 2], design="tensor", statistic="Wald",
                                   weights=rd),
        "reg_additive_auto": mdh_reg(y, weights=rd),
        "reg_cross_zero_F": mdh_reg(y, lags=[1, 2], design="cross", null="zero",
                                    statistic="F", weights=rd),
        "seq_SEQ2": mdh_seq(y, weights=rd),
        "seq_SEQ1_OS": mdh_seq(y, "SEQ1", functional="OS", weights=rd),
        "aq": mdh_aq(y),
        "avr": mdh_avr(y, weights=nn),
        "dl1": mdh_dl(y, weights=mm),
        "dl2_KS": mdh_dl(y, p=2, statistic="KS", weights=mm),
        "gs": mdh_gs(y, weights=mm),
        "em": mdh_em(y, center=True),
    }


@pytest.mark.parametrize("name", ["nlma300", "smi"])
def test_same_results_as_the_r_package(name, tmp_path):
    rs = rscript()
    if rs is None:
        pytest.skip("Rscript with the R package mdhtest is not available")
    y = np.loadtxt(FIX / f"series_{name}.csv")
    T = y.size
    rd = mdh_weights(49, T, "rademacher", rng=1)
    mm = mdh_weights(49, T, "mammen", rng=2)
    nn = mdh_weights(49, T, "normal", rng=3)
    np.savetxt(tmp_path / "y.csv", y, fmt="%.17g")
    for fn, W in (("rad.csv", rd), ("mam.csv", mm), ("nor.csv", nn)):
        np.savetxt(tmp_path / fn, W, fmt="%.17g", delimiter=",")
    (tmp_path / "check.R").write_text(R_SCRIPT)
    run = subprocess.run([rs, str(tmp_path / "check.R"), str(tmp_path)], capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    with open(tmp_path / "out.csv", newline="") as f:
        rres = {r["name"]: r for r in csv.DictReader(f)}
    py = python_results(y, rd, mm, nn)
    assert set(rres) == set(py)
    for k, r in py.items():
        s_r, p_r = float(rres[k]["statistic"]), float(rres[k]["pvalue"])
        assert abs(r.statistic - s_r) <= 1e-8 * max(1.0, abs(s_r)), k
        tol = 1e-12 if r.critical == "bootstrap" else 1e-8
        assert abs(r.pvalue - p_r) <= tol, k
