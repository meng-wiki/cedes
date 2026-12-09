"""``bta`` cell geometry and the sequential sums, one pass over the mesh.

``np.cumsum(..., axis=-1).take(-1)`` is a left-to-right sum along the last
axis. The flattened energy sums walk that same mesh in C order, which is
not the sum of the row sums. ``a ** 2`` on a numpy array is a multiply.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np


@nb.njit
def bta_sums(n, m, xpl, ypl, psi, ha, f, p, pp, pff, rs0, pi):
    nr = n - 1
    nc = m - 2
    bp_0 = np.empty(nr)
    dl_b = np.zeros(nr)
    bpb = np.zeros(nr)
    si = np.zeros(nr)
    vi = np.zeros(nr)
    dbsi = np.zeros(nr)
    dbvi = np.zeros(nr)
    epol = 0.0
    dlint = 0.0
    s = 0.0
    v = 0.0
    for i in range(nr):
        ps = psi[i + 1]
        hh = ha[i + 1]
        for j in range(nc):
            u1 = xpl[i + 1, j + 1]
            u2 = xpl[i, j + 1]
            u3 = xpl[i, j]
            u4 = xpl[i + 1, j]
            v1 = ypl[i + 1, j + 1]
            v2 = ypl[i, j + 1]
            v3 = ypl[i, j]
            v4 = ypl[i + 1, j]
            ua = u1 - u2 + u4 - u3
            ut = u1 - u4 + u2 - u3
            va = v1 - v2 + v4 - v3
            vt = v1 - v4 + v2 - v3
            ds = 0.25 * (ua * vt - va * ut)
            uc = 0.25 * (u1 + u2 + u3 + u4)
            g22 = 0.25 * (ut * ut + vt * vt)
            sg = math.sqrt(g22)
            gg = uc * ds
            bpj = sg / (2.0 * pi * gg)
            bpol = -bpj * ps * hh * 1.0e3
            b2 = bpol * bpol
            dl_b[i] = dl_b[i] + sg
            bpb[i] = bpb[i] + bpol * sg
            epol = epol + b2 * ds * uc / (8.0 * pi)
            dlint = dlint + b2 * ds * uc
            si[i] = si[i] + ds
            vi[i] = vi[i] + ds * uc
            dbsi[i] = dbsi[i] + ds / (uc * uc)
            dbvi[i] = dbvi[i] + ds / uc
        s = s + si[i]
        v = v + vi[i]
        bp_0[i] = bpb[i] / dl_b[i]
    p0c = 0.0
    f0c = 0.0
    p1c = 0.0
    f1c = 0.0
    tkp = 0.0
    tkf = 0.0
    for i in range(nr):
        pc = 0.5 * (p[i + 1] + p[i])
        ff = f[i + 1] * rs0 * 1.0e3
        fc = ff * ff
        ppc = -pp[i + 1] / rs0
        pffc = -pff[i + 1] * 0.5 * rs0
        p0c = p0c + pc * vi[i]
        f0c = f0c + fc * dbvi[i]
        p1c = p1c + pc * si[i]
        f1c = f1c + fc * dbsi[i]
        tkp = tkp + ppc * vi[i]
        tkf = tkf + pffc * dbvi[i]
    return bp_0, epol, dlint, s, v, p0c, f0c, p1c, f1c, tkp, tkf


@nb.njit
def fsqrt_back(n, f, pff, psi, ha, pi, rs0, fsqrt0):
    """Inward ``f`` from ``f(n) = bt0``. ``fsqrt0`` is ``float(f[n-1]) ** 2`` (libm pow)."""
    for i in range(n, 1, -1):
        fprime = -pff[i - 1]
        fhelp = fprime * (psi[i - 1] / (2.0 * pi * rs0))
        fsqrt0 = fsqrt0 - fhelp * ha[i - 1]
        f[i - 2] = math.sqrt(fsqrt0)
