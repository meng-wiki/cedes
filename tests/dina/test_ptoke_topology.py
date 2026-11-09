"""X-point selection must ignore a private-flux peak on the divertor target."""

import numpy as np

from cedes.dina.machine import build_em
from cedes.dina.ptoke import boundary_geometry, core_mask
from cedes.io.adapters.dina_scenario import load_scenario


def _em():
    sc = load_scenario("/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka")
    return build_em(
        "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat",
        sc.turns, cache_dir="/tmp/cedes-em-cache",
    )


def test_private_flux_is_not_the_boundary():
    em = _em()
    psi = 5.0 * np.exp(-((em.RR - 6.2) ** 2 + em.ZZ ** 2) / 1.5)
    psi = psi + 1.5 * np.exp(-((em.RR - 5.0) ** 2 + (em.ZZ + 4.3) ** 2) / 0.04)
    # A saddle about 2.5 m below the axis, below the private-flux peak.
    i = int(np.argmin(np.abs(em.R - 5.6)))
    j = int(np.argmin(np.abs(em.Z + 2.6)))
    assert em.inside[i, j]
    psi[i, j] = 0.50
    psi[i + 1, j] = 0.51
    psi[i - 1, j] = 0.51
    psi[i, j + 1] = 0.49
    psi[i, j - 1] = 0.49
    geo = boundary_geometry(em, psi)
    assert geo is not None and geo.diverted
    mask = core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)
    ip = int(np.argmin(np.abs(em.R - 5.0)))
    jp = int(np.argmin(np.abs(em.Z + 4.3)))
    assert not bool(mask[ip, jp])


def test_limiter_only_matches_the_closed_surface():
    em = _em()
    psi = 4.0 * np.exp(-((em.RR - 6.2) ** 2 / 1.8 + em.ZZ ** 2 / 2.5))
    geo = boundary_geometry(em, psi)
    assert geo is not None and not geo.diverted
    # The old wall-maximum boundary on a single hill.
    from cedes.dina.ptoke import _contour_points, _wall_psi
    psi_wall, _pw = _wall_psi(em, psi)
    pts = _contour_points(em, psi, psi_wall)
    rmin = min(p[0] for p in pts)
    rmax = max(p[0] for p in pts)
    assert abs(geo.Rmin - rmin) <= 1.0e-12
    assert abs(geo.Rmax - rmax) <= 1.0e-12


def test_xpoint_newton():
    """A saddle two cells away of a quadratic flux is recovered to 1 µm."""
    from cedes.dina.ptoke import track_saddle
    em = _em()
    rx, zx = 5.5, -2.5
    tilt_r, tilt_z = 0.01, 0.02
    r_star = rx - tilt_r / 2.0
    z_star = zx + tilt_z / 2.0
    psi = (
        (em.RR - rx) ** 2 - (em.ZZ - zx) ** 2
        + tilt_r * (em.RR - rx) + tilt_z * (em.ZZ - zx)
    )
    found = track_saddle(em, psi, r_star + 2.0 * em.dR, z_star, 1.0)
    assert found is not None
    assert abs(found[0] - r_star) <= 1.0e-6
    assert abs(found[1] - z_star) <= 1.0e-6


def test_topology_frozen_in_step():
    """A 1e-6·span wobble of the X-point value does not flip a frozen decision."""
    em = _em()
    psi = 5.0 * np.exp(-((em.RR - 6.2) ** 2 + em.ZZ ** 2) / 1.5)
    i = int(np.argmin(np.abs(em.R - 5.6)))
    j = int(np.argmin(np.abs(em.Z + 2.6)))
    psi[i, j] = 0.50
    psi[i + 1, j] = 0.51
    psi[i - 1, j] = 0.51
    psi[i, j + 1] = 0.49
    psi[i, j - 1] = 0.49
    geo = boundary_geometry(em, psi)
    assert geo is not None and geo.diverted
    span = max(geo.psi_a - geo.psi_b, 1.0e-6)
    freeze = {"diverted": True, "x": (geo.x_r, geo.x_z)}
    flags = []
    for k in range(20):
        trial = np.array(psi, copy=True)
        trial[i, j] = geo.psi_b + ((-1) ** k) * 1.0e-6 * span
        got = boundary_geometry(em, trial, prev=geo, freeze=freeze)
        assert got is not None
        flags.append(bool(got.diverted))
    assert flags == [True] * 20


def test_zcur_continuous():
    """Fractional cells follow a 1 mm shift; the cell mask can jump by a centimetre."""
    from cedes.dina.ptoke import _paint, boundary_geometry, current_center
    em = _em()
    rho = np.linspace(0.0, 1.0, 21)

    def shift_scan(a_r, a_z, power):
        rho2 = ((em.RR - 6.2) / a_r) ** 2 + (em.ZZ / a_z) ** 2
        psi0 = np.where(em.inside, 1.2 - rho2, -rho2)
        jprof = np.ones_like(rho) if power == 0 else rho ** power
        old, new = [], []
        for n in range(51):
            psi = np.empty_like(psi0)
            for i in range(em.nR):
                psi[i] = np.interp(em.Z - 0.001 * n, em.Z, psi0[i])
            geo = boundary_geometry(em, psi)
            assert geo is not None
            jo, _t = _paint(em, psi, geo, jprof, rho, frac=False)
            jn, _t = _paint(em, psi, geo, jprof, rho, frac=True)
            old.append(current_center(em, jo)[1])
            new.append(current_center(em, jn)[1])
        return np.diff(old), np.diff(new)

    _broad_old, broad_new = shift_scan(1.5, 1.4 * 1.5, 0)
    # 8×8 subcells quantize a boundary cell at about 2 mm on this ellipse.
    assert np.max(np.abs(broad_new - 0.001)) <= 3.0e-3
    edge_old, _edge_new = shift_scan(1.8, 0.8, 4)
    assert np.max(np.abs(edge_old)) > 0.01
