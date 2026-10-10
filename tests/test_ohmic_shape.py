"""Ohmic power-balance Te shape against closed-form cylinder solutions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from cedes.constants import E_CHARGE, PI
from cedes.transport.ohmic_shape import (
    chi_amplitude, conduction_metric, enclosed_ohmic_power, normalised, ohmic_shape,
    relax, theta_from_power,
)
from cedes.transport.prescribed import KineticState, kinetic_at

R0, A = 3.0, 0.5
RHO = np.linspace(0.0, 1.0, 65)


def _cylinder(j=1.0e6, sigma=2.0e7, ne=1.0e19):
    """Large-aspect-ratio cylinder: V = 2π²R0a²ρ², |∇ρ| = 1/a, uniform j."""
    V = 2.0 * PI ** 2 * R0 * A ** 2 * RHO ** 2
    I_enc = j * PI * A ** 2 * RHO ** 2
    # q is arbitrary here; G = ∮R|∇ψ|dl is chosen so V'<|∇ρ|²> = 4π²R0ρ.
    q = np.full_like(RHO, 2.0)
    Phi_b = 1.0
    G = np.where(RHO > 0, 4.0 * PI ** 2 * R0 * RHO * RHO * Phi_b / (2.0 * PI ** 2 * q), 0.0)
    return SimpleNamespace(
        rho=RHO, V=V, I_enc=I_enc, q=q, G=G, Phi_b=Phi_b,
        inv_r2=np.full_like(RHO, 1.0 / R0 ** 2),
    ), np.full_like(RHO, sigma), np.full_like(RHO, ne)


def test_metric_is_cylinder_value():
    geo, _, _ = _cylinder()
    metric = conduction_metric(geo.rho, geo.q, geo.G, geo.Phi_b)
    assert np.allclose(metric, 4.0 * PI ** 2 * R0 * RHO, rtol=1e-12)


def test_enclosed_power_uniform_current():
    j, sigma = 1.0e6, 2.0e7
    geo, sig, _ = _cylinder(j, sigma)
    P = enclosed_ohmic_power(geo.V, geo.I_enc, sig, geo.inv_r2)
    # <j/R>²/(σ<R⁻²>) = j²/σ for R = R0.
    assert np.allclose(P, j ** 2 / sigma * geo.V, rtol=1e-10, atol=1e-6)


def test_theta_uniform_source_constant_chi():
    """Q uniform, χ and n constant: Θ = Q a² (1-ρ²) / (4 e n)."""
    j, sigma, ne = 1.0e6, 2.0e7, 1.0e19
    geo, sig, n = _cylinder(j, sigma, ne)
    sh = ohmic_shape(geo, n, sig, chi_c=0.0, f_rad=0.0)
    Q = j ** 2 / sigma
    ref = Q * A ** 2 * (1.0 - RHO ** 2) / (4.0 * E_CHARGE * ne)
    assert np.max(np.abs(sh.theta - ref)) / ref[0] < 2e-4
    assert np.allclose(sh.dtheta[1:], -Q * A ** 2 * RHO[1:] / (2.0 * E_CHARGE * ne), rtol=1e-10)
    f = normalised(sh.theta)
    assert abs(f[0] - 1.0) < 1e-14 and f[-1] == 0.0


def test_theta_linear_in_power_and_radiation_only_rescales():
    geo, sig, n = _cylinder()
    a = ohmic_shape(geo, n, sig, chi_c=2.0, f_rad=0.0)
    b = ohmic_shape(geo, n, sig, chi_c=2.0, f_rad=0.4)
    assert np.allclose(b.theta, 0.6 * a.theta, rtol=1e-12)
    assert np.allclose(normalised(a.theta), normalised(b.theta), rtol=1e-12)
    # χ rising faster toward the edge moves the temperature drop inward: more peaked.
    c = ohmic_shape(geo, n, sig, chi_c=4.0, f_rad=0.0)
    assert np.all(normalised(c.theta)[1:-1] < normalised(a.theta)[1:-1])


def test_chi_amplitude_reproduces_anchor():
    geo, sig, n = _cylinder()
    sh = ohmic_shape(geo, n, sig, chi_c=1.0, f_rad=0.3)
    te_edge, te_ts, rho_ts = 20.0, 700.0, 0.07
    C = chi_amplitude(sh.theta, RHO, rho_ts, te_ts, te_edge)
    te = te_edge + sh.theta / C
    assert abs(np.interp(rho_ts, RHO, te) - te_ts) < 1e-9


def test_theta_with_nonuniform_density_matches_quadrature():
    P = RHO ** 2
    ne = 1.0e19 * (1.0 - 0.6 * RHO ** 2)
    g = 1.0 + 2.0 * RHO ** 2
    metric = RHO.copy()
    theta, _ = theta_from_power(RHO, P, ne, g, metric)
    fine = np.linspace(0.0, 1.0, 20001)
    integ = fine / (E_CHARGE * 1.0e19 * (1.0 - 0.6 * fine ** 2) * (1.0 + 2.0 * fine ** 2))
    ref0 = np.trapezoid(integ, fine)
    assert abs(theta[0] - ref0) / ref0 < 1e-3


def test_relax_limits():
    a, b = np.zeros(4), np.ones(4)
    assert np.allclose(relax(a, b, 1.0, 0.0), b)
    assert np.allclose(relax(None, b, 1.0, 10.0), b)
    mid = relax(a, b, 10.0, 10.0)
    assert np.allclose(mid, 1.0 - np.exp(-1.0))


def test_kinetic_at_ohmic_shape_hits_thomson_point():
    shape = (1.0 - RHO ** 2) ** 1.3
    geo = SimpleNamespace(rho=RHO, s=RHO, q=np.full_like(RHO, 2.0), Phi_b=0.3)
    knobs = {
        "te_edge": 20.0, "ne_edge_frac": 0.4, "alpha_ne": 2.0, "beta_ne": 1.0,
        "ti_over_te": 0.6, "zeff": 2.5, "z_imp": 5.0, "te_scale": 1.0, "te_offset": 0.0,
        "ne_scale": 1.0, "ne_offset": 0.0, "te0_override": float("nan"),
        "ne0_override": float("nan"), "blend_ms": 5.0, "te_shape": "ohmic",
    }
    st = KineticState(2.0, 1.0, 500.0, 1e19, 1.0, 0.0, te_shape=shape)
    ts = {"Te_eV": 650.0, "ne": 1.2e19}
    out = kinetic_at(RHO, RHO, 100.0, ts, knobs, geo, 1.0, 0.0, 1.0, st,
                     (RHO, np.zeros_like(RHO)), True, 0.3)
    assert abs(np.interp(0.3, RHO, out["Te"]) - 650.0) < 1e-9
    assert abs(out["Te_ts"] - 650.0) < 1e-12
    assert np.allclose(out["Te"], 20.0 + (out["te0"] - 20.0) * shape)
    assert out["state"].te_shape is shape
