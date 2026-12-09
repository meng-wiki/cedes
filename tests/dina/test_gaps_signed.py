"""Signed divertor gaps, the g1 and g2 part of g_gaps_rus.f."""

import numpy as np

from cedes.dina.ptoke import (
    EqResult, _signed_div_gap, gaps, separatrix_points_upstream, separatrix_polylines,
    signed_div_pair,
)
from tests.dina.test_ptoke_topology import _em

_AXIS = (6.2, 0.5)
_G1 = (4.223, -3.792)
_G2 = (5.565, -4.404)
# Former 15MA defaults. Callers pass the scenario points; these tests keep the same four.
_POINTS = np.array([
    [4.223, -3.792],
    [5.565, -4.404],
    [7.5095, 2.9971],
    [5.3315, 4.5804],
])


def _fortran_znak(u, v, rg, zg, r_axis, z_axis, k):
    """g_gaps_rus.f:203-214, literally."""
    vecpro = (u - r_axis) * (zg - z_axis) - (v - z_axis) * (rg - r_axis)
    s_vecpro = -1.0 if vecpro < 0.0 else 1.0
    p = float(k) - 1.5
    return (p / abs(p)) * s_vecpro


def test_sign_matches_fortran():
    r_axis, z_axis = _AXIS
    for k, (rg, zg) in ((1, _G1), (2, _G2)):
        for direction in (+1.0, -1.0):
            u = rg + direction * 0.05
            leg = np.array([[u, zg - 0.2], [u, zg + 0.2]])
            got = _signed_div_gap([leg], rg, zg, r_axis, z_axis, k, 1.0)
            znak = _fortran_znak(u, zg, rg, zg, r_axis, z_axis, k)
            assert abs(abs(got) - 0.05) <= 1.0e-9
            assert abs(got - 0.05 * znak) <= 1.0e-9
            # Foot moved to larger R is + for g1 and − for g2.
            assert (got > 0.0) == (direction > 0.0 if k == 1 else direction < 0.0)


def test_long_segment_skipped():
    # The near foot sits on a segment longer than 2·delta0, so it is ignored.
    far = np.array([[0.2, 0.0], [0.2, 0.05]])
    long = np.array([[-2.0, 0.01], [2.0, 0.01]])
    got = _signed_div_gap([far, long], 0.0, 0.0, 6.2, 0.5, 1, 0.1)
    assert abs(abs(got) - 0.2) <= 1.0e-9


def test_polyline_no_wall_points():
    em = _em()
    psi = 5.0 * np.exp(-((em.RR - 6.2) ** 2 + em.ZZ ** 2) / 1.5)
    psi = psi + 1.5 * np.exp(-((em.RR - 5.0) ** 2 + (em.ZZ + 4.3) ** 2) / 0.04)
    i = int(np.argmin(np.abs(em.R - 5.6)))
    j = int(np.argmin(np.abs(em.Z + 2.6)))
    psi[i, j] = 0.50
    psi[i + 1, j] = 0.51
    psi[i - 1, j] = 0.51
    psi[i, j + 1] = 0.49
    psi[i, j - 1] = 0.49
    from cedes.dina.ptoke import boundary_geometry
    geo = boundary_geometry(em, psi)
    assert geo is not None and geo.x_low and np.isfinite(geo.psi_sep)
    polys = separatrix_polylines(em, psi, geo.psi_sep, geo.x_r, geo.x_z)
    from matplotlib.path import Path
    verts = np.column_stack([em.limiter_R, em.limiter_Z])
    if not np.allclose(verts[0], verts[-1]):
        verts = np.vstack([verts, verts[0]])
    wall = Path(verts)
    reach = 2.0 * float(np.hypot(em.dR, em.dZ))
    near_segments = 0
    for poly in polys:
        assert np.all(wall.contains_points(poly))
        near = np.hypot(poly[:, 0] - geo.x_r, poly[:, 1] - geo.x_z) <= reach
        near_segments += int(np.sum(near[:-1] | near[1:]))
        on_target = np.hypot(poly[:, 0] - 5.0, poly[:, 1] + 4.3) < 0.25
        assert not np.any(on_target)
    assert near_segments >= 3


def _field_gaps(em, core, rx, zx):
    psi = 2.0 * core - 0.02 * ((em.RR - rx) ** 2 - (em.ZZ - zx) ** 2)
    level = float(2.0 * np.exp(-((rx - 6.2) ** 2 + (zx - 0.3) ** 2) / 1.5))
    geo = EqResult(
        psi=psi, R_axis=6.2, Z_axis=0.3, Rmin=4.5, Rmax=8.0, a=1.75, kappa=1.6,
        R_geo=6.25, diverted=False, psi_b=0.0, psi_a=float(np.max(psi)),
        confined=True, j=np.zeros_like(psi), x_low=True, x_r=rx, x_z=zx, psi_sep=level,
    )
    return gaps(em, geo, _POINTS)


def test_signed_pair_no_side_effect():
    em = _em()
    psi = 5.0 * np.exp(-((em.RR - 6.2) ** 2 + em.ZZ ** 2) / 1.5)
    i = int(np.argmin(np.abs(em.R - 5.6)))
    j = int(np.argmin(np.abs(em.Z + 2.6)))
    psi[i, j] = 0.50
    psi[i + 1, j] = 0.51
    psi[i - 1, j] = 0.51
    psi[i, j + 1] = 0.49
    psi[i, j - 1] = 0.49
    from cedes.dina.ptoke import boundary_geometry
    geo = boundary_geometry(em, psi)
    assert geo is not None and geo.x_low
    before = geo.sep_n
    g1, g2, _info = signed_div_pair(em, geo, _POINTS, "clip")
    assert geo.sep_n == before
    assert np.isfinite(g1) and np.isfinite(g2)
    out = gaps(em, geo, _POINTS, signed=True, mode="clip")
    assert out[0] == g1 and out[1] == g2


def test_upstream_first_vertex_skipped():
    poly = np.array([[0.0, 0.0], [5.0, 0.0]])
    near = _signed_div_gap([poly], 0.1, 0.2, 6.0, 1.0, 1, 0.1, first=0)
    far = _signed_div_gap([poly], 0.1, 0.2, 6.0, 1.0, 1, 0.1, first=1)
    assert abs(abs(near) - float(np.hypot(0.1, 0.2))) <= 1.0e-9
    assert abs(near) != abs(far)


def test_sep_cut_above_zup():
    em = _em()
    from matplotlib.path import Path
    arr = separatrix_points_upstream(em, np.array(em.RR), 4.5, 0.0)
    assert arr.shape[0] > 2
    assert np.all(arr[:, 1] <= 0.99 * em.dZ)
    verts = np.column_stack([em.limiter_R, em.limiter_Z])
    if not np.allclose(verts[0], verts[-1]):
        verts = np.vstack([verts, verts[0]])
    wall = Path(verts)
    assert not np.all(wall.contains_points(arr))


def test_upstream_no_clip_continuous():
    """An unclipped 15° leg moves smoothly; cutting it at a wall makes one jump."""
    rg, zg = 5.565, -4.404
    ang = np.deg2rad(15.0)
    direction = np.array([np.cos(ang), np.sin(ang)])
    normal = np.array([-direction[1], direction[0]])
    centre = np.array([rg, zg])
    smooth = []
    for n in range(21):
        offset = 0.01 * n
        mid = centre + offset * normal
        seg = np.vstack([mid - 2.0 * direction, mid + 2.0 * direction])
        smooth.append(_signed_div_gap([seg], rg, zg, 6.2, 0.5, 2, 5.0))
    assert np.all(np.abs(np.diff(smooth)) <= 0.03)
    clipped = []
    for n in range(21):
        offset = -0.10 + 0.01 * n
        mid = centre + offset * normal
        if offset <= 0.0:
            seg = np.vstack([mid - 2.0 * direction, mid])
        else:
            # The foot lies outside the wall, so the kept end is 20 cm away.
            seg = np.vstack([mid - 2.0 * direction, centre + 0.20 * normal])
        clipped.append(_signed_div_gap([seg], rg, zg, 6.2, 0.5, 2, 5.0))
    assert np.max(np.abs(np.diff(clipped))) > 0.03


def test_g5_on_separatrix():
    em = _em()
    rho2 = ((em.RR - 6.2) / 1.6) ** 2 + (em.ZZ / 2.2) ** 2
    psi = np.where(em.inside, 1.2 - rho2, -rho2)
    from cedes.dina.ptoke import boundary_geometry, gaps as gap_fn
    geo = boundary_geometry(em, psi)
    assert geo is not None and not geo.diverted
    plain = gap_fn(em, geo, _POINTS, signed=False)
    on_sep = gap_fn(em, geo, _POINTS, signed=False, g5_sep=True)
    assert np.isfinite(on_sep[3])
    assert on_sep[3] < plain[3]


def test_gap_continuous():
    em = _em()
    core = np.exp(-((em.RR - 6.2) ** 2 + (em.ZZ - 0.3) ** 2) / 1.5)
    # Ten 1 cm steps of Z_x. The leg stays on one side of the gap point.
    values = [_field_gaps(em, core, 5.4, -2.50 + 0.01 * n)[:2] for n in range(11)]
    arr = np.asarray(values)
    assert np.all(np.isfinite(arr))
    assert np.all(np.abs(np.diff(arr, axis=0)) <= 0.03)
    # The same field with the leg on either side of the inner-target point.
    pos = _field_gaps(em, core, 4.7, -3.05)
    neg = _field_gaps(em, core, 4.7, -2.90)
    assert pos[0] > 0.0 and neg[0] < 0.0
