"""Print-only boundary diagnostics. No discharge."""

import numpy as np

from cedes.dina import a_dina
from cedes.dina.bdiag import (
    N_THETA, beta_parts, bp_line, bv_req, ext_lines, field_at, field_grad_at, sread_lines,
    surface_points, theta_mean,
)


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


def test_field_grad_vacuum_polynomial():
    em, RR, ZZ = _grid()
    psi = RR ** 4 - 4.0 * RR ** 2 * ZZ ** 2
    r, z = 6.2, 0.2
    got = field_grad_at(em, psi, r, z)
    expect = {
        "BZ": 4.0 * r ** 2 - 8.0 * z ** 2,
        "BR": 8.0 * r * z,
        "dBZdR": 8.0 * r,
        "dBZdZ": -16.0 * z,
        "dBRdR": 8.0 * z,
        "dBRdZ": 8.0 * r,
    }
    for key, value in expect.items():
        scale = max(abs(value), 1.0)
        assert abs(got[key] - value) / scale <= 1.0e-4
    deriv = max(abs(got[k]) for k in ("dBZdR", "dBZdZ", "dBRdR", "dBRdZ"))
    assert abs(got["curl"]) <= 1.0e-4 * deriv
    assert abs(got["div"]) <= 1.0e-4 * deriv


def test_field_grad_uniform():
    em, RR, _ZZ = _grid()
    b0 = 0.35
    psi = 0.5 * b0 * RR ** 2
    got = field_grad_at(em, psi, 6.0, 0.4)
    assert abs(got["BZ"] - b0) < 1.0e-9
    assert abs(got["BR"]) < 1.0e-9
    for key in ("dBZdR", "dBZdZ", "dBRdR", "dBRdZ"):
        assert abs(got[key]) < 1.0e-9
    assert abs(got["n"]) < 1.0e-9


def test_field_grad_matches_field_at():
    em, RR, ZZ = _grid()
    psi = 0.2 * RR ** 2 + 0.15 * ZZ * RR
    got = field_grad_at(em, psi, 5.88, 0.0)
    bz, br = field_at(em, psi, 5.88, 0.0)
    assert got["BZ"] == bz
    assert got["BR"] == br


def test_field_grad_nan_outside():
    em, RR, _ZZ = _grid()
    psi = RR ** 2
    for r, z in ((float("nan"), 0.0), (20.0, 0.0)):
        got = field_grad_at(em, psi, r, z)
        assert all(np.isnan(value) for value in got.values())


def test_ext_lines_split_linear():
    from types import SimpleNamespace

    rng = np.random.default_rng(7)
    nR, nZ, n_act, n = 12, 12, 3, 5
    R = np.linspace(4.0, 8.0, nR)
    Z = np.linspace(-2.0, 2.0, nZ)
    G = rng.normal(size=(n, nR, nZ))
    em = SimpleNamespace(R=R, Z=Z, n_active=n_act, G=G)
    current = rng.normal(size=n)
    geo = SimpleNamespace(r_cur=5.5, z_cur=0.1, R_axis=6.0, Z_axis=0.0, R_geo=5.9)
    lines = ext_lines(em, 1.2, current, geo, 5.6, 0.2)
    assert len(lines) == 4
    assert lines[0].startswith("exc t=1.200")
    assert lines[1].startswith("ex t=1.200 part=tot")
    assert lines[2].startswith("ex t=1.200 part=act")
    assert lines[3].startswith("ex t=1.200 part=ves")

    def nums(line):
        out = {}
        for tok in line.split():
            if "=" not in tok:
                continue
            key, value = tok.split("=", 1)
            try:
                out[key] = float(value)
            except ValueError:
                continue
        return out

    tot, act, ves = nums(lines[1]), nums(lines[2]), nums(lines[3])
    from cedes.dina.machine import psi_conductors

    active = np.zeros(n)
    active[:n_act] = current[:n_act]
    vessel = np.zeros(n)
    vessel[n_act:] = current[n_act:]
    raw = {
        "tot": field_grad_at(em, psi_conductors(em, current), 5.6, 0.2),
        "act": field_grad_at(em, psi_conductors(em, active), 5.6, 0.2),
        "ves": field_grad_at(em, psi_conductors(em, vessel), 5.6, 0.2),
    }
    printed = {"tot": tot, "act": act, "ves": ves}
    for key in ("BZ", "BR", "dBZdR", "dBZdZ", "dBRdR", "dBRdZ"):
        total = raw["act"][key] + raw["ves"][key]
        scale = max(abs(raw["tot"][key]), abs(total), 1.0)
        assert abs(raw["tot"][key] - total) / scale <= 1.0e-10
        for name in ("tot", "act", "ves"):
            assert printed[name][key] == float(f"{raw[name][key]:.9e}")


def _tok(line):
    out = {}
    for tok in line.split():
        if "=" not in tok:
            continue
        key, value = tok.split("=", 1)
        out[key] = value
    return out


def _uniform_em(b0):
    em, RR, _ZZ = _grid()
    psi = 0.5 * b0 * RR ** 2
    em.G = np.zeros((2,) + RR.shape, dtype=np.float64)
    em.G[0] = psi
    em.n_active = 1
    return em


def test_bv_req_formula():
    import math

    R, Ip, a, beta_p, li = 6.2, 50000.0, 1.2, 1.5, 0.8
    expect = 1.0e-7 * Ip / R * (math.log(8.0 * R / a) + beta_p + li / 2.0 - 1.5)
    assert bv_req(R, Ip, a, beta_p, li) == expect
    assert math.isnan(bv_req(0.0, Ip, a, beta_p, li))
    assert math.isnan(bv_req(-1.0, Ip, a, beta_p, li))
    assert math.isnan(bv_req(R, Ip, 0.0, beta_p, li))
    got = bv_req(6.155402655, 73800.0, 1.568785375, 3.216516728, 0.9164815846)
    target = 6.739552513e-03
    assert abs(got - target) / target <= 1.0e-9


def test_sread_uniform_req():
    Ip, a, beta_p, li = 73800.0, 1.568785375, 3.216516728, 0.9164815846
    b0 = -bv_req(6.5, Ip, a, beta_p, li)
    assert b0 < 0.0
    em = _uniform_em(b0)
    lines = sread_lines(em, 1.2, np.array([1.0, 0.0]), 7.0, 0.2, Ip, a, beta_p, li)
    seg = [_tok(ln) for ln in lines if ln.startswith("sv t=") and "seg=seg" in ln]
    sve = _tok(next(ln for ln in lines if ln.startswith("sve t=") and "seg=seg" in ln))
    assert seg[-1]["R"] == "7.000000000e+00"
    assert int(sve["nreq"]) == 1
    assert abs(float(sve["Req"]) - 6.5) <= 1.0e-3


def test_sread_no_req():
    Ip, a, beta_p, li = 73800.0, 1.568785375, 3.216516728, 0.9164815846
    b0 = -0.5 * bv_req(8.5, Ip, a, beta_p, li)
    em = _uniform_em(b0)
    lines = sread_lines(em, 1.2, np.array([1.0, 0.0]), 7.0, 0.2, Ip, a, beta_p, li)
    for ln in lines:
        if not ln.startswith("sve t="):
            continue
        sve = _tok(ln)
        assert int(sve["nreq"]) == 0
        assert np.isnan(float(sve["Req"]))


def test_sread_chord_inside_limiter():
    em = _uniform_em(-0.01)
    lines = sread_lines(em, 1.2, np.array([1.0, 0.0]), 7.0, 0.2, 73800.0, 1.5, 1.0, 0.8)
    chord = [_tok(ln) for ln in lines if ln.startswith("sv t=") and "seg=chord" in ln]
    assert chord
    radii = [float(row["R"]) for row in chord]
    assert min(radii) >= 3.5 - 1.0e-12
    assert max(radii) <= 8.5 + 1.0e-12
    sve = _tok(next(ln for ln in lines if ln.startswith("sve t=") and "seg=chord" in ln))
    assert abs(float(sve["Rin"]) - 3.5) <= 0.01
    assert abs(float(sve["Rout"]) - 8.5) <= 0.01


def test_sread_split_linear():
    from cedes.dina.machine import psi_conductors

    em, RR, _ZZ = _grid()
    rng = np.random.default_rng(3)
    n_act, n = 3, 5
    em.G = rng.normal(size=(n,) + RR.shape)
    em.n_active = n_act
    current = rng.normal(size=n)
    lines = sread_lines(em, 1.2, current, 6.4, 0.2, 73800.0, 1.5, 1.2, 0.8)
    active = np.zeros(n)
    active[:n_act] = current[:n_act]
    vessel = np.zeros(n)
    vessel[n_act:] = current[n_act:]
    psi = {
        "tot": psi_conductors(em, current),
        "act": psi_conductors(em, active),
        "ves": psi_conductors(em, vessel),
    }
    checked = 0
    for ln in lines:
        if not ln.startswith("sv t="):
            continue
        row = _tok(ln)
        raw = {
            name: field_grad_at(em, psi[name], float(row["R"]), 0.2)["BZ"]
            for name in ("tot", "act", "ves")
        }
        total = raw["act"] + raw["ves"]
        scale = max(abs(raw["tot"]), abs(total), 1.0)
        assert abs(raw["tot"] - total) / scale <= 1.0e-10
        assert float(row["BZtot"]) == float(f"{raw['tot']:.9e}")
        assert float(row["BZact"]) == float(f"{raw['act']:.9e}")
        assert float(row["BZves"]) == float(f"{raw['ves']:.9e}")
        checked += 1
    assert checked > 10
