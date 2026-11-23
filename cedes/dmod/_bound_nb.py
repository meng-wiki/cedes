"""Resample a polyline every ``ds`` cm, and the 24 first-wall distances.

``jj / float(nd)`` stays a division by the float, not a multiply by a
reciprocal. ``int`` truncates toward zero, as in the Python loop.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np


@nb.njit
def resample(rb, zb, ds):
    n = rb.shape[0]
    nds = np.empty(n - 1, np.int64)
    total = 0
    for i in range(n - 1):
        dr = rb[i + 1] - rb[i]
        dz = zb[i + 1] - zb[i]
        nd = int(math.sqrt(dr * dr + dz * dz) / ds)
        nds[i] = nd
        total += nd
    rr = np.empty(total)
    zz = np.empty(total)
    p = 0
    for i in range(n - 1):
        nd = nds[i]
        if nd == 0:
            continue
        dr = rb[i + 1] - rb[i]
        dz = zb[i + 1] - zb[i]
        fnd = float(nd)
        base_r = rb[i]
        base_z = zb[i]
        for j in range(nd):
            jj = float(j)
            rr[p] = base_r + (dr * jj) / fnd
            zz[p] = base_z + (dz * jj) / fnd
            p += 1
    return rr, zz


@nb.njit
def pfw_min(rb, zb, fr, fz):
    """``minimum(1e8, hypot).min`` over the boundary, one value per wall point."""
    n = rb.shape[0]
    out = np.empty(fr.shape[0])
    for i in range(fr.shape[0]):
        best = 1.0e8
        ri = fr[i]
        zi = fz[i]
        for j in range(n):
            dr = rb[j] - ri
            dz = zb[j] - zi
            d = math.sqrt(dr * dr + dz * dz)
            if d < best:
                best = d
        out[i] = best
    return out
