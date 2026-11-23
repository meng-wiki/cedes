"""The two scans in ``get_gaps_2x``.

``(y - zmag) ** 2`` is a numpy-scalar power, so it is libm ``pow``. The
update on ``<=`` keeps the last minimum, as the Python loop does.
"""
from __future__ import annotations

import math

import numba as nb

from cedes.dmod._nb import _cpow


@nb.njit
def gaps_2x_min(xs, ys, x2, y2, rmag, zmag):
    """Return ``(d_min2, found)``. ``found`` is 0 when no ``x_sep > rmag``."""
    d_min = 1.0e5
    urr = 0.0
    vrr = 0.0
    found = 0
    for j in range(xs.shape[0]):
        dist = math.sqrt(_cpow(ys[j] - zmag, 2.0))
        if dist <= d_min and xs[j] > rmag:
            d_min = dist
            urr = xs[j]
            vrr = ys[j]
            found = 1
    if found == 0:
        return 0.0, 0
    d_min2 = 1.0e5
    for j in range(x2.shape[0]):
        dist = math.sqrt(_cpow(x2[j] - urr, 2.0) + _cpow(y2[j] - vrr, 2.0))
        if dist <= d_min2:
            d_min2 = dist
    return d_min2, 1
