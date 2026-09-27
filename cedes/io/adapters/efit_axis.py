"""Map sparse equilibrium-fit columns onto a regular time base.

Non-zero samples are taken in order and placed on 600, 610, …, 1400 ms,
leaving out 700 ms. A sample is kept for a gate only when the midpoint of
its major-radius extent agrees with the measured major radius to 3 cm.
"""

from __future__ import annotations

import numpy as np


def alignment_times(t0: float = 600.0, t1: float = 1400.0, step: float = 10.0,
                    skip: float | tuple | list = 700.0) -> np.ndarray:
    t = np.arange(t0, t1 + 0.1 * step, step)
    skips = np.atleast_1d(np.asarray(skip, dtype=np.float64))
    keep = np.ones(t.shape, dtype=bool)
    for s in skips:
        keep &= np.abs(t - s) > 1e-6
    return t[keep]


def align_extents(rmax, rmin, kappa, rp=None, t0: float = 600.0, t1: float = 1400.0,
                  step: float = 10.0, skip: float | tuple | list = 700.0):
    rmax = np.asarray(rmax, dtype=np.float64)
    rmin = np.asarray(rmin, dtype=np.float64)
    kappa = np.asarray(kappa, dtype=np.float64)
    good = (np.abs(rmax) > 1e-6) & (np.abs(rmin) > 1e-6) & np.isfinite(rmax)
    times = alignment_times(t0, t1, step, skip)
    n = min(int(np.sum(good)), int(times.size))
    out_t = times[:n]
    out = {
        "t_ms": out_t,
        "R_out": rmax[good][:n],
        "R_in": rmin[good][:n],
        "kappa": kappa[good][:n],
        "usable": np.ones(n, dtype=bool),
    }
    if rp is not None:
        mid = 0.5 * (out["R_out"] + out["R_in"])
        rp_i = np.interp(out_t, np.asarray(rp[0], dtype=np.float64), np.asarray(rp[1], dtype=np.float64))
        out["usable"] = np.abs(mid - rp_i) <= 0.03
    return out
