"""Usage (from code/): python em_validate.py 2000 | python run_em_h2h.py 100,300,1000 (needs ../results/main and ../results/boot unzipped) | python em_summary.py | python em_local_power.py"""
"""Escanciano & Mayoral (2010, CSDA 54:1983-1998) data-driven smooth test for the MDH.

R_n(x)    = (s sqrt n)^-1 sum_t Y_t 1(Y_{t-1} <= x),       s^2 = n^-1 sum Y_t^2
tau_n^2(x)= (s^2 n)^-1   sum_t Y_t^2 1(Y_{t-1} <= x)       (variance time)
eps_j     = lambda_j^-1/2 sqrt2/(s^2 n) sum_s Y_s^2 R_n(Y_{s-1}) sin((j-1/2) pi tau_n^2(Y_{s-1}))   (eq. 4)
T_{n,m}   = sum_{j<=m} eps_j^2 -> chi2_m
m~        = argmax_{m0<=m<=d} {T_{n,m} - pi(m)},  pi = 2m log n if max_{j<=d}|eps_j| <= sqrt(q log n), else 2m
T_{n,m~}  -> chi2_{m0}   (q = 2.4, m0 = 3, d = 5/8/11 for n = 100/200/>=300 as in the paper)
"""
import numpy as np
from scipy.stats import chi2

def em_components(y, d=11, center=False, form="eq18"):
    y = np.asarray(y, float)
    if center:
        y = y - y.mean()
    Y, X = y[1:], y[:-1]
    n = Y.size
    s2 = np.mean(Y**2)
    o = np.argsort(X, kind="mergesort")
    Ys = Y[o]
    R = np.cumsum(Ys)/np.sqrt(s2*n)
    tau2 = np.cumsum(Ys**2)/(s2*n)
    w = (np.arange(1, d+1) - .5)*np.pi
    if form == "eq4":       # Riemann-Stieltjes form of eq. (4): unstable under heavy tails (large jumps of tau_n^2)
        eps = w*np.sqrt(2)/(s2*n)*((Ys**2*R) @ np.sin(np.outer(tau2, w)))
    else:                   # asymptotically equivalent form, eq. (18), with sigma and tau^2 estimated
        eps = np.sqrt(2)/np.sqrt(s2*n)*(Ys @ np.cos(np.outer(tau2, w)))
    return eps, n

def em_default_d(n):
    return 5 if n < 150 else (8 if n < 250 else 11)

def em_test(y, m0=3, d=None, q=2.4, center=False, form="eq18"):
    """returns dict with p-values of T_{n,m~} (data-driven) and T_{n,m0}, and m~"""
    n0 = len(y) - 1
    d = d or em_default_d(n0)
    eps, n = em_components(y, d, center, form)
    T = np.cumsum(eps**2)
    m = np.arange(1, d+1)
    pen = 2*m if np.max(np.abs(eps)) > np.sqrt(q*np.log(n)) else 2*m*np.log(n)
    L = np.where(m >= m0, T - pen, -np.inf)
    mt = int(m[np.argmax(L)])
    return {"EMdd": float(chi2.sf(T[mt-1], m0)), "EM3": float(chi2.sf(T[m0-1], m0)), "m": mt,
            "Tdd": float(T[mt-1])}
