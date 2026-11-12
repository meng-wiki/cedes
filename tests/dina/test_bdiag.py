"""Print-only boundary diagnostics. No discharge."""

import numpy as np

from cedes.dina import a_dina
from cedes.dina.bdiag import N_THETA, beta_parts, bp_line, field_at, surface_points, theta_mean


def _grid():
    from types import SimpleNamespace

    R = np.linspace(3.0, 9.0, 49)
    Z = np.linspace(-6.0, 6.0, 97)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    return SimpleNamespace(
        R=R, Z=Z, RR=RR, ZZ=ZZ, dR=float(R[1] - R[0]), dZ=float(Z[1] - Z[0]),
        limiter_R=np.array([3.5, 8.5, 8.5, 3.5]),
        limiter_Z=np.array([-5.0, -5.0, 5.0, 5.0]),
    ), RR, ZZ


def test_surface_circle_equal_angle_mean():
    em, RR, _ZZ = _grid()
    psi = -((RR - 6.0) ** 2 + _ZZ ** 2)
    pts, n_wall = surface_points(em, psi, -1.0, 6.0, 0.0)
    dist = np.hypot(pts[:, 0] - 6.0, pts[:, 1])
    assert np.max(np.abs(dist - 1.0)) < 1.0e-9
    got = theta_mean(em, RR ** 2, pts)
    assert abs(got - 36.5) / 36.5 < 1.0e-9
    assert n_wall == 0


def test_theta_mean_is_equal_angle_not_arc_length():
    em, RR, ZZ = _grid()
    psi = -((RR - 6.0) ** 2 + (ZZ / 2.0) ** 2)
    pts, _n_wall = surface_points(em, psi, -1.0, 6.0, 0.0)
    got = theta_mean(em, ZZ ** 2, pts)
    th = 2.0 * np.pi * np.arange(N_THETA) / N_THETA
    radius = (np.cos(th) ** 2 + np.sin(th) ** 2 / 4.0) ** (-0.5)
    analytic = float(np.mean((radius * np.sin(th)) ** 2))
    assert abs(got - analytic) / abs(analytic) < 1.0e-9
    fine = np.linspace(0.0, 2.0 * np.pi, 20001, endpoint=False)
    rf = (np.cos(fine) ** 2 + np.sin(fine) ** 2 / 4.0) ** (-0.5)
    xf = rf * np.cos(fine)
    zf = rf * np.sin(fine)
    ds = np.hypot(np.roll(xf, -1) - xf, np.roll(zf, -1) - zf)
    arc = float(np.sum(zf ** 2 * ds) / np.sum(ds))
    assert abs(got - arc) > 1.0e-2


def test_field_at_virtual_field_formula():
    em, RR, ZZ = _grid()
    psi = 0.3 * ZZ + 0.7 * RR ** 2 / (2.0 * 5.88)
    bz, br = field_at(em, psi)
    assert abs(bz - 0.7 / 5.88) < 1.0e-12
    assert abs(br - (-0.3 / 5.88)) < 1.0e-12


def test_bnd_motion_requires_upstream():
    try:
        a_dina.run(bnd_motion=True, ip_schedule="circuit")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_bp_line_parabolic():
    from cedes.constants import E_CHARGE, MU0, TWOPI

    rho = np.linspace(0.0, 1.0, 101)
    te = 25.0 + 489.0 * (1.0 - rho ** 2)
    ne = 3.0e18 * (1.0 - 0.5 * rho ** 2)
    ni = np.zeros_like(rho)
    ti = np.zeros_like(rho)
    saved = (rho.copy(), te.copy(), ne.copy(), ni.copy(), ti.copy())
    product = ne * te
    weight = np.diff(rho ** 2)
    shell = 0.5 * (product[:-1] + product[1:])
    pe = E_CHARGE * float(np.sum(shell * weight) / np.sum(weight))
    a = 1.657
    kappa = 0.637
    ip = 1.0e5
    length = TWOPI * a * np.sqrt((1.0 + kappa ** 2) / 2.0)
    bp = MU0 * abs(ip) / length
    expected = 2.0 * MU0 * pe / (bp * bp)
    got = beta_parts(ip, 0.5, rho, ne, te, ni, ti, a, kappa)
    assert abs(got["beta_p"] - expected) / expected < 1.0e-12
    line = bp_line(1.2, ip, 0.5, rho, ne, te, ni, ti, a, kappa)
    assert line.startswith("bp t=1.200 ")
    assert f"beta_p={got['beta_p']:.9e}" in line
    flipped = beta_parts(-ip, 0.5, rho, ne, te, ni, ti, a, kappa)
    assert flipped["beta_p"] == got["beta_p"]
    for before, after in zip(saved, (rho, te, ne, ni, ti)):
        assert np.array_equal(before, after)
