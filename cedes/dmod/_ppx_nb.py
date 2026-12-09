"""``ppx_pffx`` feet: interval search and quadratic fit for every node.

``a ** 2`` on a Python float is libm ``pow`` (not ``x*x``). Those powers go
through ``_cpow``. The product ``aak * x * x`` stays two multiplies.
"""
from __future__ import annotations

import numba as nb

from cedes.dmod._nb import _cpow


@nb.njit
def _sq(x):
    return _cpow(x, 2.0)


@nb.njit
def _feet_one(f, x, xp, aval, nnode):
    """``feet_p`` for one scalar. ``x`` and ``f`` have ``nnode`` entries."""
    n1 = nnode - 1
    interval = -1
    i = 1
    while i <= n1:
        if not ((xp - x[i]) * (xp - x[i - 1]) > 0.0):
            interval = 2 if i == 1 else i
            break
        i += 1
    if interval < 0:
        return aval
    i = interval
    a0 = x[i - 2]
    a1 = x[i - 1]
    a2 = x[i]
    a0s = _sq(a0)
    a1s = _sq(a1)
    a2s = _sq(a2)
    delt = a2s * a1 + a1s * a0 + a0s * a2 - a0s * a1 - a1s * a2 - a2s * a0
    if abs(delt) < 1.0e-14:
        out = aval
        j = 0
        while j < nnode - 1:
            if not ((xp - x[j + 1]) * (xp - x[j]) > 0.0):
                out = f[j] + (xp - x[j]) * (f[j + 1] - f[j]) / (x[j + 1] - x[j])
            j += 1
        return out
    f0 = f[i - 2]
    f1 = f[i - 1]
    f2 = f[i]
    aak = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
    bbk = (a2s * f1 + a1s * f0 + a0s * f2 - a0s * f1 - a1s * f2 - a2s * f0) / delt
    cck = f1 - aak * a1s - bbk * a1
    return aak * xp * xp + bbk * xp + cck


@nb.njit
def ppx_pair(pp, pff, aiz, a, ppx, pffx, n):
    """``ppx[i-1]``, ``pffx[i-1]`` for ``i = 2 .. n-1``. Nodes are ``0 .. n``."""
    nnode = n + 1
    i = 2
    while i < n:
        xp = a[i - 1]
        ppx[i - 1] = _feet_one(pp, aiz, xp, ppx[i - 1], nnode)
        pffx[i - 1] = _feet_one(pff, aiz, xp, pffx[i - 1], nnode)
        i += 1
