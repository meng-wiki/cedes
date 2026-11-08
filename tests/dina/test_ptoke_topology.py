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
