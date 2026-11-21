"""The ITER dina equilibrium uses the ptoke stencil, not a second SI derivation."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.equilibrium.dina_picard import (
    COEF,
    EPS2,
    EU_CM,
    NR,
    NZ,
    OMEGA_EQUIL,
    OMEGA_EQUIL2,
    R0_DISK_CM,
    Z0_DISK_CM,
    current_density,
    disk_boundary,
    disk_current,
    fp,
    interp_quadratic,
    omega_of,
    one2_mesh,
    operator_stencil,
    pff_tokk,
    pp_calc,
    require_iter_grid,
    separatrix_shells,
    solve_dirichlet,
    virtual_field,
    _tokk_ai,
)


def test_grid_integers_are_the_parf2_pair():
    assert (NR, NZ) == (65, 129)
    with pytest.raises(ValueError, match="parf2"):
        require_iter_grid(65, 65)
    require_iter_grid(65, 129)


def test_omega_stays_one_through_equil_and_drops_at_3_5_seconds():
    # 1.2 s switches the disk to a free boundary. omega stays 1 until equil2.
    assert omega_of(1.199) == OMEGA_EQUIL == 1.0
    assert omega_of(1.2) == OMEGA_EQUIL
    assert omega_of(3.5) == OMEGA_EQUIL
    assert omega_of(3.5 + 1.0e-6) == OMEGA_EQUIL2 == 0.33


def test_pp_uses_the_literal_200e_6_and_copies_the_axis():
    te = np.array([10.0, 8.0, 4.0])
    ti = np.array([10.0, 8.0, 4.0])
    ne = np.array([1.0e19, 0.8e19, 0.4e19])
    ha = np.array([0.0, 0.5, 0.5])
    psi = np.array([2.0, 2.0, 4.0])
    pp = pp_calc(te, ti, ne, ha, psi, rs0=620.0)
    p = (te + ti) * (ne / 1.0e19) * 200.0e-6
    expect = -(p[1] - p[0]) / (ha[1] * psi[1]) * 2.0 * np.pi * 620.0
    assert pp[1] == pytest.approx(expect)
    assert pp[0] == pytest.approx(pp[1])
    assert 200.0e-6 == pytest.approx(200.0 * 1.0e-6)


def test_pff_matches_the_tokk_line():
    # A straight c20 = ai**2 has derivative 2 ai, so tok1/dkof = 2 ai / s
    # after the quadratic fit on three knots.
    ai = np.array([0.0, 0.5, 1.0])
    c2 = np.array([1.0, 1.0, 1.0])
    psi = np.array([0.0, -0.25, -1.0])  # c20 = -c2*psi = ai**2
    pp = np.array([0.2, 0.2, 0.2])
    s = np.array([1.0, 2.0, 2.0])
    vi = np.array([0.0, 3.0, 4.0])
    c3 = np.array([1.0, 0.5, 0.5])
    rs0 = 620.0
    pff = pff_tokk(pp, psi, c2, c3, s, vi, ai, rs0)
    c20 = -c2 * psi
    aak, bbk, _ = interp_quadratic(c20, ai)
    dkof = COEF
    tok1 = dkof * (2.0 * aak[1] * ai[1] + bbk[1]) / s[1]
    expect = -2.0 * s[1] / (c3[1] * 2.0 * np.pi * rs0) * (
        tok1 / dkof + pp[1] * vi[1] / (rs0 * s[1])
    )
    assert pff[1] == pytest.approx(expect)
    assert pff[0] == pytest.approx(pff[1])


def test_tokk_mesh_is_one2():
    a, ha = one2_mesh(50)
    ai = _tokk_ai(a)
    assert ha[1] == pytest.approx(0.013701213395610194)
    assert ai[1] == pytest.approx(0.5 * ha[1])
    assert ai[1] == pytest.approx(6.850606697805097e-3)
    assert a[-1] == pytest.approx(1.0)
    assert float(np.sum(ha[1:])) == pytest.approx(1.0)
    r_s, z_s, ha_s, a_s = separatrix_shells(
        (np.array([6.0, 8.0, 6.0, 4.0]), np.array([0.0, 1.0, 2.0, 1.0])),
        6.2, 0.0,
    )
    assert a_s.size == 50
    assert ha_s[1] == pytest.approx(ha[1])
    assert r_s.shape[0] == 50


def test_axis_tok1_keeps_the_live_derivative():
    # ha is the ONE2 cell width. ai(2)=0.5*ha(2) is the midpoint.
    # c20=ai**2 has derivative 2*ai, twice c20/(0.5*ha).
    knot = np.linspace(0.0, 1.0, 5)
    ha = np.zeros(5)
    ha[1:] = np.diff(knot)
    ai = np.zeros(5)
    ai[1:] = 0.5 * (knot[1:] + knot[:-1])
    c2 = np.ones(5)
    psi = -(ai ** 2)
    pp = np.full(5, 0.2)
    s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    vi = np.array([0.0, 3.0, 4.0, 5.0, 6.0])
    c3 = np.full(5, 0.5)
    rs0 = 620.0
    pff = pff_tokk(pp, psi, c2, c3, s, vi, ai, rs0, ha)
    c20 = -c2 * psi
    aak, bbk, _ = interp_quadratic(c20, ai)
    dkof = COEF
    live = dkof * (2.0 * aak[1] * ai[1] + bbk[1]) / s[1]
    halved = dkof * c20[1] / (0.5 * s[1] * ha[1])
    tok1 = (
        -pff[1] * (c3[1] * 2.0 * np.pi * rs0) / (2.0 * s[1])
        - pp[1] * vi[1] / (rs0 * s[1])
    ) * dkof
    assert tok1 == pytest.approx(live)
    assert live == pytest.approx(2.0 * halved)


def test_five_point_solve_recovers_a_manufactured_flux():
    R = np.linspace(300.0, 800.0, 9)
    Z = np.linspace(-400.0, 400.0, 11)
    rr, zz = np.meshgrid(R, Z, indexing="ij")
    psi = 0.01 * (rr - 500.0) ** 2 + 0.002 * zz ** 2 + 3.0
    sib = np.zeros_like(psi)
    sib[1:-1, 1:-1] = operator_stencil(psi, R, Z)[1:-1, 1:-1]
    boundary = np.array(psi, copy=True)
    boundary[1:-1, 1:-1] = 0.0
    solved = solve_dirichlet(R, Z, sib, boundary)
    assert solved == pytest.approx(psi, rel=1e-8, abs=1e-8)
    # A constant is in the kernel: zero source, constant boundary.
    edge = np.full_like(psi, 4.0)
    assert solve_dirichlet(R, Z, np.zeros_like(psi), edge) == pytest.approx(4.0, abs=1e-8)


def test_disk_current_and_boundary_follow_ptoke0():
    R = np.linspace(400.0, 800.0, 17)
    Z = np.linspace(-200.0, 200.0, 15)
    tpl = 50.0
    f, al1 = disk_current(R, Z, tpl)
    dR = R[1] - R[0]
    dZ = Z[1] - Z[0]
    assert float(np.sum(f) * COEF * dR * dZ) == pytest.approx(tpl)
    dist = np.hypot(R[:, None] - R0_DISK_CM, Z[None, :] - Z0_DISK_CM)
    assert np.all(f[dist > EU_CM] == 0.0)
    assert np.any(f[dist <= EU_CM] != 0.0)
    edge = disk_boundary(R, Z, tpl)
    expect = tpl * fp(R0_DISK_CM, R[0], Z0_DISK_CM, Z[0]) / (2.0 * np.pi)
    assert edge[0, 0] == pytest.approx(expect)
    assert al1 > 0.0


def test_virtual_field_is_added_to_psi_not_a_mask():
    R = np.array([400.0, 500.0, 600.0])
    Z = np.array([-10.0, 0.0, 20.0])
    psi = np.zeros((3, 3))
    out = virtual_field(psi, R, Z, brad=0.2, bvert=-0.4, rref=500.0, zref=5.0)
    assert out[1, 2] == pytest.approx(0.2 * (20.0 - 5.0) + (-0.4) * 500.0 ** 2 / (2.0 * 500.0))
    assert EPS2 == pytest.approx(1.0e-5)


def test_cur_den_p_formula():
    R = np.array([400.0, 620.0, 800.0])
    psix = np.zeros((3, 3))
    inside = np.ones_like(psix, dtype=bool)
    poa = np.array([0.0, 1.0])
    pp = np.array([2.0, 2.0])
    pff = np.array([4.0, 4.0])
    f = current_density(R, psix, inside, poa, pp, pff, rs0=620.0)
    # psix = 0 hits the first table knot, so pprime = 2, fprime = 4.
    # The box edge is left at 0, as cur_dens starts at the first interior node.
    assert f[1, 1] == pytest.approx(-2.0 * 620.0 / 620.0 - 0.5 * 4.0 * 620.0 / 620.0)
    assert f[0, 1] == 0.0
