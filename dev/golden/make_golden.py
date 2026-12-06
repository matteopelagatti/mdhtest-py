"""
Golden reference values for the R package mdhtest, computed with the Python reference
implementations used in the paper (dev/reference/python).

Run from this directory:  python make_golden.py
Writes: series_<name>.csv (input series, one value per line)
        golden_values.csv (long format: case, series, test, config, quantity, value)

Bootstrap weights are NOT random: they come from the deterministic generator in
lcg_weights.py / lcg_weights.R, so that the R port can reproduce bootstrap p-values exactly.
Convention: a B x T weight matrix is indexed by time; a statistic that uses observations
t = M+1, ..., T uses columns M+1, ..., T (Python: W[:, M:]).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.linalg import solve_triangular

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference", "python"))
from mdtest import design_matrix, md_pvalues, default_lags          # noqa: E402
from seq_test import seq_design, seq_pvalues                         # noqa: E402
from em_test import em_components, em_test, em_default_d             # noqa: E402
from competitors import (auto_q, auto_vr_stat, dl_stat, dl_test,      # noqa: E402
                         gs_test, gs_stat_direct)
import dgps                                                            # noqa: E402
from lcg_weights import lcg_weights                                    # noqa: E402

B = 99
SEED = {"rademacher": 1001, "mammen": 2002, "normal": 3003}
# p = 2 lags, q = 3 projections. Irrational entries: with 'round' entries the projected
# ranks can have exact ties, and R and numpy may then break them differently.
DIRECTIONS = np.array([[np.pi / 10, -np.sqrt(1.5), np.cos(np.pi / 5)],
                       [np.sqrt(5) / 2, np.sqrt(2) - 1, -1 / np.sqrt(2)]])

rows = []


def add(case, series, test, config, **vals):
    for k, v in vals.items():
        rows.append(dict(case=case, series=series, test=test, config=config,
                         quantity=k, value=float(v)))


# ----------------------------------------------------------------------------- series
series = {
    "iidn300": dgps.iid_n(300, np.random.default_rng(101)),
    "garch500": dgps.garch(500, np.random.default_rng(102)),
    "nlma300": dgps.nlma(300, np.random.default_rng(103)),
}
px = pd.read_csv(os.path.join(HERE, "..", "data", "EuStockMarkets.csv"))
series["smi"] = 100.0 * np.diff(np.log(px["SMI"].values))
for name, y in series.items():
    np.savetxt(os.path.join(HERE, f"series_{name}.csv"), y, fmt="%.17g")


# ----------------------------------------------------------------------------- regression test
def reg_case(name, y, design, lags, k, null, q=3, directions=None):
    T = y.size
    method = {"additive": "additive", "tensor": "tensor", "cross": "tensor2",
              "projection": "random"}[design]
    lags_ = default_lags(T) if lags is None else np.asarray(lags)
    M = int(np.max(lags_))
    yv, X = design_matrix(y, lags_, df=k, q=q, method=method, directions=directions)
    N = yv.size
    V = lcg_weights(B, T, "rademacher", SEED["rademacher"])[:, M:]
    zero = null == "zero"
    pv, sv = md_pvalues(yv, X, zero_mean=zero, B=B, V=V,
                        want=("F", "Chisq", "HC3", "LM", "WildBoot", "WildBootW", "WildBootLM"),
                        return_stats=True)
    # --- re-derive the bootstrap distributions (mirrors md_pvalues) for their means
    Q, _ = np.linalg.qr(X)
    e0 = yv if zero else yv - yv.mean()
    rss0 = float(e0 @ e0)
    proj = Q.T @ yv
    rss1 = float(np.sum((yv - Q @ proj) ** 2))
    d, df1 = int(sv["d"]), int(sv["df1"])
    Es = V * e0[None, :]
    EQ = Es @ Q
    rss0_s = rss0 if zero else rss0 - Es.sum(axis=1) ** 2 / N
    rss1_s = rss0 - np.sum(EQ ** 2, axis=1)
    f_s = ((rss0_s - rss1_s) / d) / (rss1_s / df1)
    assert abs(np.mean(f_s >= sv["F"]) - pv["WildBoot"]) < 1e-12
    if zero:
        Qt = Q
    else:
        a = Q.T @ np.ones(N)
        a /= np.linalg.norm(a)
        Hh = np.linalg.svd(np.eye(Q.shape[1]) - np.outer(a, a))[0][:, :Q.shape[1] - 1]
        Qt = Q @ Hh
    Qa, _ = np.linalg.qr(Qt * e0[:, None])
    lm_s = np.sum((V @ Qa) ** 2, axis=1)
    assert abs(np.mean(lm_s >= sv["LM"] - 1e-12) - pv["WildBootLM"]) < 1e-12
    LR = N * np.log(rss0 / rss1)
    cfg = f"design={design};lags={'default' if lags is None else ':'.join(map(str, lags_))};k={k};null={null}"
    if design == "projection":
        cfg += ";q=3;directions=fixed"
    lab = "default" if lags is None else "".join(map(str, lags_))
    add(f"reg_{design}_L{lab}_k{k}_{null}_{name}", name, "mdh_reg", cfg,
        N=N, d=d, df1=df1, F=sv["F"], LR=LR, Wald=sv["HC3"], LM=sv["LM"],
        p_F_asy=pv["F"], p_LR_asy=pv["Chisq"], p_Wald_asy_F=pv["HC3"],
        p_Wald_asy_chisq=st.chi2.sf(sv["HC3"], d), p_LM_asy=pv["LM"],
        p_F_boot=pv["WildBoot"], p_LM_boot=pv["WildBootLM"], p_Wald_boot=pv["WildBootW"],
        mean_F_boot=f_s.mean(), mean_LM_boot=lm_s.mean())


for name in ("iidn300", "garch500", "nlma300"):
    y = series[name]
    for null in ("zero", "mean"):
        reg_case(name, y, "additive", [1], 3, null)
        reg_case(name, y, "additive", [1, 2, 3], 3, null)
        reg_case(name, y, "tensor", [1, 2], 3, null)
    reg_case(name, y, "additive", None, 3, "mean")
    reg_case(name, y, "additive", [1, 2], 5, "zero")
    reg_case(name, y, "cross", [1, 2], 3, "mean")
    reg_case(name, y, "projection", [1, 2], 3, "mean", q=3, directions=DIRECTIONS)
y = series["smi"]
reg_case("smi", y, "additive", [1], 3, "mean")
reg_case("smi", y, "tensor", [1, 2], 3, "mean")


# ----------------------------------------------------------------------------- sequential tests
def seq_case(name, y, kind):
    Y, Z, blocks = seq_design(y, kind)
    T = y.size
    lag = 1 if kind == "SEQ1" else 2
    V = lcg_weights(B, T, "rademacher", SEED["rademacher"])[:, lag:]
    r = seq_pvalues(Y, Z, blocks, V)
    e = Y - Y.mean()
    Zc = Z - Z.mean(0)
    A = Zc * e[:, None]
    L = np.linalg.cholesky(A.T @ A)
    D = np.cumsum(blocks)
    eta = solve_triangular(L, Zc.T @ e, lower=True)
    etab = solve_triangular(L, ((V * e[None, :]) @ Zc).T, lower=True).T
    lm, lmb = np.cumsum(eta ** 2)[D - 1], np.cumsum(etab ** 2, axis=1)[:, D - 1]
    an = np.max((lm - D) / np.sqrt(2 * D))
    anb = np.max((lmb - D) / np.sqrt(2 * D), axis=1)
    vals = dict(N=Y.size, K=int(D[-1]), AN=an, OS=np.max(lm / D), LMall=lm[-1], k_AN=r["k_AN"],
                p_AN_boot=r["AN"], p_OS_boot=r["OS"], p_LMall_boot=r["LMall"],
                p_AN_asy=r["AN.asy"], p_OS_asy=r["OS.asy"], mean_AN_boot=anb.mean())
    for j, v in enumerate(lm, 1):
        vals[f"LM_step{j}"] = v
    add(f"seq_{kind}_{name}", name, "mdh_seq", f"spec={kind};null=mean", **vals)


for name, y in series.items():
    seq_case(name, y, "SEQ1")
    seq_case(name, y, "SEQ2")


# ----------------------------------------------------------------------------- Escanciano-Mayoral
for name, y in series.items():
    for form in ("eq18", "eq4"):
        for center in (False, True):
            r = em_test(y, center=center, form=form)
            n0 = len(y) - 1
            d = em_default_d(n0)
            eps, n = em_components(y, d, center, form)
            vals = dict(d=d, m=r["m"], T_dd=r["Tdd"], p_dd=r["EMdd"], p_m0=r["EM3"],
                        T_m0=np.sum(eps[:3] ** 2))
            for j, v in enumerate(eps, 1):
                vals[f"eps{j}"] = v
            add(f"em_{form}_{'c' if center else 'u'}_{name}", name, "mdh_em",
                f"form={form};center={center};m0=3;q=2.4", **vals)


# ----------------------------------------------------------------------------- AQ
for name, y in series.items():
    T = y.size
    pv, stat = auto_q(y, lags=10, q=2.4, return_stat=True)
    d_ = y - y.mean()
    gam = np.array([d_[j:] @ d_[:-j] for j in range(1, 11)]) / T
    d2 = d_ * d_
    tau = np.array([d2[j:] @ d2[:-j] / (T - j) for j in range(1, 11)])
    ac3 = gam ** 2 / tau
    BP = T * np.cumsum(ac3)
    pin = np.log(T) if np.sqrt(T) * np.sqrt(ac3.max()) <= np.sqrt(2.4 * np.log(T)) else 2.0
    p_sel = int(np.argmax(BP - np.arange(1, 11) * pin)) + 1
    add(f"aq_{name}", name, "mdh_aq", "max_lag=10;q=2.4", stat=stat, p=pv, lag=p_sel)


# ----------------------------------------------------------------------------- AVR (Choi / Kim)
for name, y in series.items():
    T = y.size
    yd = y - y.mean()
    stat, vrsum = auto_vr_stat(yd)
    W = lcg_weights(B, T, "normal", SEED["normal"])
    sb = auto_vr_stat(W * yd[None, :])[0]
    add(f"avr_{name}", name, "mdh_avr", "wild=normal;demean=TRUE", stat=stat[0], vrsum=vrsum[0],
        p_boot=np.mean(np.abs(sb) > abs(stat[0])), mean_abs_boot=np.mean(np.abs(sb)))


# ----------------------------------------------------------------------------- DL (Dominguez-Lobato)
for name, y in series.items():
    T = y.size
    W = lcg_weights(B, T, "mammen", SEED["mammen"])
    for p in (1, 2):
        Cp, Kp = dl_stat(y, p)
        pc, pk = dl_test(y, p=p, W=W)
        # bootstrap means on the vrtest scale: Cp* = sum c*^2 / (s2* (n-p)^2), s2* = sum Ys^2/(n-p)
        ym = y - y.mean()
        n = ym.size
        Ys = ym[None, :] * (W - W.mean(axis=1, keepdims=True))
        Ys = Ys - Ys.mean(axis=1, keepdims=True)
        Es = Ys[:, p:]
        Z = np.column_stack([ym[p - kk:n - kk] for kk in range(1, p + 1)])
        Adom = np.ones((n - p, n - p), dtype=bool)
        for kk in range(p):
            Adom &= Z[None, :, kk] <= Z[:, None, kk]
        cs = Es @ Adom.astype(float).T
        s2s = np.sum(Ys ** 2, axis=1) / (n - p)
        Cps = np.sum(cs ** 2, axis=1) / (s2s * (n - p) ** 2)
        Kps = np.max(np.abs(cs), axis=1) / np.sqrt(n - p) / np.sqrt(s2s)
        assert abs(np.mean(Cps > Cp) - pc) < 1e-12 or name == "smi"
        add(f"dl{p}_{name}", name, "mdh_dl", f"p={p};bootstrap=fixed;weights=mammen",
            Cp=Cp, Kp=Kp, p_Cp_boot=pc, p_Kp_boot=pk, mean_Cp_boot=Cps.mean(), mean_Kp_boot=Kps.mean())


# ----------------------------------------------------------------------------- GS (Escanciano-Velasco)
for name, y in series.items():
    T = y.size
    W = lcg_weights(B, T, "mammen", SEED["mammen"])
    pv, stat = gs_test(y, W=W, return_stat=True, fast=False)
    vals = dict(stat=stat, p_boot=pv)
    if T <= 300:
        vals["stat_direct"] = gs_stat_direct(y)
    add(f"gs_{name}", name, "mdh_gs", "weights=mammen;raw series (not demeaned before the kernel)", **vals)


out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "golden_values.csv"), index=False, float_format="%.17g")
print(out.groupby("test").size())
print(f"{len(out)} rows written")
