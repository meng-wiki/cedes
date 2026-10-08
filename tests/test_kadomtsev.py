"""Kadomtsev reconnection: conservation laws, q ≥ 1 after the crash, profile mixing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from cedes.cde.sawtooth import flatten, helical_flux, kadomtsev, q_half
from cedes.transport.prescribed import KineticState, kinetic_at

PHI_B = 0.5


def _u(q0=0.8, q_edge=4.0, sign=1.0, n=65):
    """u on the uniform ρ mesh for q(ρ) = q0 + (q_edge - q0) ρ², exact on half nodes."""
    rho = np.linspace(0.0, 1.0, n)
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])
    q = q0 + (q_edge - q0) * rho_h ** 2
    du = rho_h * PHI_B / (np.pi * q)
    psi = np.concatenate([[0.0], np.cumsum(du * h)])
    return rho, sign * (psi - psi[-1] + 0.3)


def _chi_exact(q0=0.8, q_edge=4.0, n=200001):
    """Helical flux of the same q profile on a very fine mesh."""
    r = np.linspace(0.0, 1.0, n)
    dchi = r * PHI_B / np.pi * (1.0 / (q0 + (q_edge - q0) * r ** 2) - 1.0)
    chi = np.concatenate([[0.0], np.cumsum(0.5 * (dchi[1:] + dchi[:-1]) * np.diff(r))])
    return r, chi


def test_no_crash_above_threshold():
    rho, u = _u(q0=0.98)
    u_new, rmix, _, hit = kadomtsev(rho, u, PHI_B, q_thr=0.97)
    assert not hit and rmix == 0.0 and np.array_equal(u_new, u)


def test_mixing_radius_matches_helical_flux():
    rho, u = _u()
    _, rmix, rho1, hit = kadomtsev(rho, u, PHI_B)
    r, chi = _chi_exact()
    i1 = int(np.argmax(chi))
    j = i1 + int(np.nonzero(chi[i1:] <= 0.0)[0][0])
    assert hit
    assert abs(rho1 - r[i1]) < 5e-3
    assert abs(rmix - r[j]) < 5e-3
    assert rmix > rho1


def test_crash_conserves_outside_and_lifts_q():
    for sign in (1.0, -1.0):
        rho, u = _u(sign=sign)
        u_new, rmix, _, hit = kadomtsev(rho, u, PHI_B)
        assert hit
        out = rho >= rmix
        # u outside the mixing radius, hence enclosed current there, Ip and the edge value, unchanged.
        assert np.array_equal(u_new[out], u[out])
        _, q_new = q_half(rho, u_new, PHI_B)
        assert np.all(q_new >= 1.0 - 1e-12)
        assert q_new[0] >= 0.97


def test_reconnected_surfaces_keep_helical_flux_and_area():
    rho, u = _u(n=257)
    u_new, rmix, rho1, hit = kadomtsev(rho, u, PHI_B)
    r, chi = _chi_exact()
    chi_new = helical_flux(rho, u_new - u[0], PHI_B)
    i1 = int(np.argmax(chi))
    inner_r, inner_c = r[: i1 + 1], chi[: i1 + 1]
    outer_r, outer_c = r[i1:], chi[i1:]
    jmax = int(np.nonzero(outer_c <= 0.0)[0][0])
    for k in np.nonzero((rho > 0.02) & (rho < rmix - 0.02))[0]:
        c = chi_new[k]
        assert chi[0] - 1e-9 <= c <= chi[i1] + 1e-9
        ra = np.interp(c, inner_c, inner_r)
        rb = np.interp(c, outer_c[:jmax + 1][::-1], outer_r[:jmax + 1][::-1])
        # The merged surface encloses the toroidal flux between its two parents.
        assert abs((rb ** 2 - ra ** 2) - rho[k] ** 2) < 2e-3


def test_flatten_conserves_volume_integral():
    rho = np.linspace(0.0, 1.0, 65)
    V = 2.0 * rho ** 2
    f = (1.0 - rho ** 2) ** 1.5
    g = flatten(f, V, rho, 0.3)
    dV = np.diff(V, prepend=0.0)
    assert abs(np.sum(g * dV) - np.sum(f * dV)) < 1e-12
    inner = rho < 0.2
    assert np.ptp(g[inner]) < 0.02 * np.ptp(f[inner]) + 1e-3
    assert np.allclose(g[rho > 0.45], f[rho > 0.45], atol=1e-4)


def test_kinetic_at_uses_ne_shape_and_keeps_anchor():
    rho = np.linspace(0.0, 1.0, 65)
    ne_shape = 0.4 + 0.6 * np.where(rho < 0.2, 0.9, (1.0 - rho ** 2))
    geo = SimpleNamespace(rho=rho, s=rho, q=np.full_like(rho, 2.0), Phi_b=0.3)
    knobs = {
        "te_edge": 20.0, "ne_edge_frac": 0.4, "alpha_ne": 2.0, "beta_ne": 1.0,
        "ti_over_te": 0.6, "zeff": 2.5, "z_imp": 5.0, "te_scale": 1.0, "te_offset": 0.0,
        "ne_scale": 1.0, "ne_offset": 0.0, "te0_override": float("nan"),
        "ne0_override": float("nan"), "blend_ms": 5.0, "te_shape": "analytic",
    }
    st = KineticState(2.0, 1.0, 500.0, 1e19, 1.0, 0.0, ne_shape=ne_shape)
    out = kinetic_at(rho, rho, 100.0, {"Te_eV": 650.0, "ne": 1.2e19}, knobs, geo, 1.0, 0.0, 1.0,
                     st, (rho, np.zeros_like(rho)), True, 0.1)
    assert abs(np.interp(0.1, rho, out["ne"]) - 1.2e19) < 1e6
    assert np.allclose(out["ne"] / out["ne0"], ne_shape)
    assert out["state"].ne_shape is ne_shape


def test_shear_trigger():
    from cedes.cde.sawtooth import shear_at_q1
    rho, u = _u(q0=0.8)
    rho_h, q = q_half(rho, u, PHI_B)
    # q = q0 + kρ² gives s1 = 2kρ1² = 2(1 - q0) on the q = 1 surface.
    assert abs(shear_at_q1(rho_h, q) - 0.4) < 0.01
    assert not kadomtsev(rho, u, PHI_B, s_crit=0.5)[3]
    assert kadomtsev(rho, u, PHI_B, s_crit=0.3)[3]
