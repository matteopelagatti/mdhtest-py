"""Deterministic bootstrap weights shared by the Python reference and the R package tests.

state_{i+1} = (69069 * state_i + 1) mod 2^32,  u_i = (state_i + 0.5) / 2^32,  state_0 = seed.
The B x T matrix is filled row by row (b = 1..B, t = 1..T) with u_1, u_2, ...
  rademacher: -1 if u < 0.5 else +1
  mammen    : (sqrt5+1)/2 if u > (sqrt5+1)/(2 sqrt5) else -(sqrt5-1)/2
  normal    : Box-Muller on consecutive pairs (u1, u2): sqrt(-2 log u1) cos(2 pi u2), sqrt(-2 log u1) sin(2 pi u2)
"""
import numpy as np

M32 = 2 ** 32

def lcg_uniform(n, seed):
    out = np.empty(n)
    s = int(seed) % M32
    for i in range(n):
        s = (69069 * s + 1) % M32
        out[i] = (s + 0.5) / M32
    return out

def lcg_weights(B, T, kind="rademacher", seed=1):
    n = B * T
    if kind == "normal":
        m = n + (n % 2)
        u = lcg_uniform(m, seed)
        u1, u2 = u[0::2], u[1::2]
        r = np.sqrt(-2.0 * np.log(u1))
        z = np.empty(m)
        z[0::2] = r * np.cos(2.0 * np.pi * u2)
        z[1::2] = r * np.sin(2.0 * np.pi * u2)
        return z[:n].reshape(B, T)
    u = lcg_uniform(n, seed).reshape(B, T)
    if kind == "rademacher":
        return np.where(u < 0.5, -1.0, 1.0)
    if kind == "mammen":
        s5 = np.sqrt(5.0)
        p = (s5 + 1.0) / (2.0 * s5)
        return np.where(u > p, (s5 + 1.0) / 2.0, -(s5 - 1.0) / 2.0)
    raise ValueError(kind)
