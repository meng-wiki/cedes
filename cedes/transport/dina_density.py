"""Programmed deuterium and tritium densities on the ITER dina path.

``n_dd_read`` (``break_new.f``) sets ``pd0_p`` from ``n_d.dat``.
``den_read_t`` (``sh1_N2.f``) sets ``pt0_p`` from ``dens.dat``. Both times
are multiplied by 1000, so the comparison is in milliseconds.
``dens_prog_dt`` (``ndop1_new2_400.f``) then rescales the profiles when
``kcchp = 1``. ``pne = pd0 + pt0``. The numbers below are the columns in
``machines/iter/15MA_40ka/dina_data.dat``.
"""

from __future__ import annotations

import numpy as np

# n_d.dat: time in seconds, density in 10^19 m^-3. Fortran stores pd0_p
# before the later ``n_d = n_d * 0.1``.
N_D_T_S = np.array(
    [-0.01, 0.0, 1.1, 1.25, 1.5, 3.5, 15.05, 75.004999, 85.004999, 95.004999, 105.004999, 115.0, 580.0, 5000.0]
)
N_D_19 = np.array(
    [0.001, 0.001, 0.16, 0.16, 0.16, 0.16, 0.5669, 2.0, 2.0, 4.5, 5.0, 5.05, 5.05, 5.05]
)
# dens.dat
N_T_T_S = np.array(
    [0.0, 1.5, 3.5, 15.05, 75.004999, 85.004999, 95.004999, 105.004999, 115.0, 580.0, 6100.0]
)
N_T_19 = np.array(
    [0.0, 0.0, 0.0, 0.5669, 2.0, 2.0, 4.5, 5.0, 5.05, 5.05, 5.05]
)


def _piecewise(tt_ms, t_s, y):
    """The bracket ``(tt - t_{i-1}) * (tt - t_i) <= 0`` and the linear blend."""
    t_ms = np.asarray(t_s, dtype=np.float64) * 1000.0
    y = np.asarray(y, dtype=np.float64)
    tt = float(tt_ms)
    if tt <= t_ms[0]:
        return float(y[0])
    if tt >= t_ms[-1]:
        return float(y[-1])
    for i in range(1, t_ms.size):
        if (tt - t_ms[i - 1]) * (tt - t_ms[i]) <= 0.0:
            span = t_ms[i] - t_ms[i - 1]
            coef = 0.0 if span == 0.0 else (tt - t_ms[i - 1]) / span
            return float(y[i - 1] + coef * (y[i] - y[i - 1]))
    return float(y[-1])


def pd0_p_of(tt_ms):
    """``pd0_p = n_d`` from ``n_dd_read``, before ``n_d = n_d * 0.1``."""
    return _piecewise(tt_ms, N_D_T_S, N_D_19)


def pt0_p_of(tt_ms):
    """``pt0_p`` from ``den_read_t_c`` (the argument there is named ``pcchp``)."""
    return _piecewise(tt_ms, N_T_T_S, N_T_19)


def dens_prog_dt(pd, pt, vi, ha, pd0_p, pt0_p, kcchp=1):
    """``dens_prog_dt_c``. Volume averages use ``0.5 * (n_i + n_{i-1})``.

    ``kcchp = 1`` on this case. ``pp_t <= 1e-8`` forces the tritium factor
    to 0. ``pne = pd0 + pt0`` inside that branch. ``kcchp = 0`` is not this path.
    """
    pd = np.array(pd, dtype=np.float64, copy=True)
    pt = np.array(pt, dtype=np.float64, copy=True)
    vi = np.asarray(vi, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    n = pd.size
    pp_d = 0.0
    pp_t = 0.0
    vv = 0.0
    for i in range(1, n):
        vv += vi[i] * ha[i]
        pp_d += 0.5 * (pd[i] + pd[i - 1]) * vi[i] * ha[i]
        pp_t += 0.5 * (pt[i] + pt[i - 1]) * vi[i] * ha[i]
    if vv == 0.0:
        return pd, pt, pd + pt
    pp_d /= vv
    pp_t /= vv
    if int(kcchp) != 1:
        pne = pd + pt
        return pd, pt, pne
    al1_d = 0.0 if pp_d == 0.0 else float(pd0_p) / pp_d
    al1_t = 0.0 if pp_t <= 1.0e-8 else float(pt0_p) / pp_t
    pd *= al1_d
    pt *= al1_t
    pne = pd + pt
    return pd, pt, pne
