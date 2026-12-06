"""
Illustration on the daily closing prices of four European stock indices,
1991-1998 (the EuStockMarkets data set distributed with R: DAX, SMI, CAC, FTSE;
1860 business days).  Tests are applied to the daily log returns.

  python illustration.py  ->  results/illustration.json, paper/tab_illustration.tex
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import numpy as np
import pandas as pd

from competitors import auto_q, auto_vr_boot, dl_test, gs_test, ljung_box
from mdtest import design_matrix, md_pvalues

HERE = os.path.dirname(os.path.abspath(__file__))
px = pd.read_csv(os.path.join(HERE, "..", "data", "EuStockMarkets.csv"))
B = 9999
out = {}
for name in px.columns:
    y = 100 * np.diff(np.log(px[name].values))
    T = y.size
    rng = np.random.default_rng(2026)
    r = {"T": int(T), "mean": float(y.mean()), "sd": float(y.std(ddof=1)),
         "kurt": float(np.mean((y - y.mean()) ** 4) / y.var() ** 2),
         "acf1": float(np.corrcoef(y[1:], y[:-1])[0, 1]),
         "acf1_sq": float(np.corrcoef(y[1:] ** 2, y[:-1] ** 2)[0, 1])}
    designs = {"A1": dict(method="additive", lags=[1], df=3),
               "A5": dict(method="additive", lags=[1, 2, 3, 4, 5], df=3),
               "Ad": dict(method="additive", lags=None, df=3),
               "T2": dict(method="tensor", lags=[1, 2], df=3)}
    for lab, cfg in designs.items():
        yv, X = design_matrix(y, **cfg)
        pv = md_pvalues(yv, X, zero_mean=False, B=B, rng=rng, want=("F", "HC3", "LM", "WildBoot"))
        r[lab] = pv
        r[lab]["d"] = int(X.shape[1] - 1)
    # random projections: the p-value depends on the directions; report its distribution over 99 draws
    for lab, cfg in {"R2": dict(method="random", lags=[1, 2], df=3, q=3),
                     "R3": dict(method="random", lags=[1, 2, 3], df=3, q=6)}.items():
        ps = []
        for s in range(99):
            yv, X = design_matrix(y, rng=np.random.default_rng(1000 + s), **cfg)
            ps.append(md_pvalues(yv, X, zero_mean=False, B=1999, rng=np.random.default_rng(5000 + s),
                                 want=("WildBoot",))["WildBoot"])
        ps = np.array(ps)
        r[lab] = {"median": float(np.median(ps)), "q25": float(np.quantile(ps, .25)),
                  "q75": float(np.quantile(ps, .75)), "share_below_05": float(np.mean(ps < 0.05)),
                  "d": int(X.shape[1] - 1)}
    r["LB5"] = ljung_box(y, 5)
    r["AQ"] = auto_q(y)
    r["AVR"] = auto_vr_boot(y, B=1999, rng=rng)
    r["DL1"] = dl_test(y, B=1999, rng=rng, p=1)[0]
    r["DL2"] = dl_test(y, B=999, rng=rng, p=2)[0]
    r["GS"] = gs_test(y, B=999, rng=rng)
    out[name] = r
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                 if not isinstance(v, dict)})
    for lab in ("A1", "A5", "Ad", "T2"):
        print("   ", lab, {k: round(v, 4) for k, v in r[lab].items()})
    for lab in ("R2", "R3"):
        print("   ", lab, {k: round(v, 3) for k, v in r[lab].items()})
json.dump(out, open(os.path.join(HERE, "..", "results", "illustration.json"), "w"), indent=1)
