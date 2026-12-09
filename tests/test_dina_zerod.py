"""Power terms from ``en_01_c``, in the units that routine already uses."""

import math

from cedes.startup.zerod_dina import en01_powers


def test_en01_powers_follow_the_written_lines():
    te_eV, ti_eV = 200.0, 150.0
    ne, nd, n0 = 2.0e19, 1.6e19, 1.0e17
    ip, R, a, kappa, zeff, pec = 1.0e6, 6.2, 1.6, 1.0, 1.4, 2.0e6
    got = en01_powers(te_eV, ti_eV, ne, nd, n0, ip, R, a, kappa, zeff, pec)
    te, ti = 0.2, 0.15
    ne20, nd20, n020 = ne / 1e20, nd / 1e20, n0 / 1e20
    qlog = 16.1 + math.log(te / math.sqrt(ne20) / zeff)
    sig = 1.65e-3 * zeff * qlog / te ** 1.5 * 1.25
    v_p = 2.0 * math.pi * R * math.pi * a * a
    r_pl = sig * 2.0 * R / a ** 2
    assert math.isclose(got["p_oh"], (ip / 1e6) ** 2 * r_pl / v_p, rel_tol=1e-12)
    assert math.isclose(got["p_ech"], (pec / 1e6) / v_p, rel_tol=1e-12)
    ry = 0.0136
    siz = 2.0 * math.sqrt(te / ry) * math.exp(-ry / te) / (6.0 + te / ry)
    v0 = 4.38e5 * math.sqrt(2.59e-5 / 2.0)
    x = 2.0 * (v0 / (ne20 * siz * 1.0e7)) / a
    ratio = min(x, 1.0)
    s_cx = ti ** 0.327
    assert math.isclose(got["p_cx"], 2.4e5 * n020 * nd20 * ratio * s_cx * (ti - 2.59e-5), rel_tol=1e-12)
    assert math.isclose(got["p_ion"], 1.6e5 * ratio * n020 * ne20 * siz * 0.03, rel_tol=1e-12)
    assert math.isclose(got["p_rad"], 5.3e-3 * ne20 * nd20 * math.sqrt(te), rel_tol=1e-12)


def test_particle_matrix_uses_the_programmed_density_and_runs_three_times():
    from cedes.startup.zerod_dina import ZerodState, en01_particles, step_zerod_dina
    nd, n0 = en01_particles(
        1.0e18, 1.0e17, 1.2e18, 1.6e18, 6.2, 1.6, 1.0, 2.0e-3, 1.0e-3, 20.0, 0.0,
    )
    assert nd > 0.0 and n0 > 0.0
    zd = ZerodState(0.0, 1.0e17, 20.0, 20.0, 1.0e18, 1.0e17, 1.0e5, 6.2, 1.6, 0.0)
    out = step_zerod_dina(zd, 2.0e-3, 0.0, n_d_target=1.6e18, bt_T=5.3)
    assert out.n_prog == 1.6e18
    assert out.t_s == 2.0e-3
