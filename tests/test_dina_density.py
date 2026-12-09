"""dens_prog_dt. The discharge itself is not run here."""

from __future__ import annotations

import numpy as np

from cedes.transport.dina_density import dens_prog_dt, pd0_p_of, pt0_p_of


def test_programmed_targets_follow_the_15ma_tables():
    assert pd0_p_of(0.0) == 0.001
    assert pd0_p_of(1100.0) == 0.16
    assert pt0_p_of(3500.0) == 0.0
    assert pt0_p_of(15050.0) == 0.5669
    # 1.0 s sits between 0 and 1.1 s: 0.001 -> 0.16.
    mid = pd0_p_of(1000.0)
    assert np.isclose(mid, 0.001 + (0.16 - 0.001) * (1.0 / 1.1))


def _average(y, vi, ha):
    num = vv = 0.0
    for i in range(1, y.size):
        vv += vi[i] * ha[i]
        num += 0.5 * (y[i] + y[i - 1]) * vi[i] * ha[i]
    return num / vv


def test_kcchp_scales_the_volume_averages_and_sets_pne():
    vi = np.array([0.0, 4.0, 4.0])
    ha = np.array([0.0, 0.5, 0.5])
    pd, pt, pne = dens_prog_dt(
        np.array([0.0, 2.0, 2.0]), np.array([0.0, 1.0, 1.0]), vi, ha,
        pd0_p=0.2, pt0_p=0.05,
    )
    assert np.isclose(_average(pd, vi, ha), 0.2)
    assert np.isclose(_average(pt, vi, ha), 0.05)
    assert np.allclose(pne, pd + pt)


def test_small_tritium_average_is_zeroed():
    pd = np.array([0.0, 1.0, 1.0])
    pt = np.array([0.0, 1.0e-12, 1.0e-12])
    vi = np.array([0.0, 1.0, 1.0])
    ha = np.array([0.0, 0.5, 0.5])
    _pd, pt, _pne = dens_prog_dt(pd, pt, vi, ha, pd0_p=1.0, pt0_p=1.0)
    assert np.all(pt == 0.0)
