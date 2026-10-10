"""Circular flux surfaces have closed-form line integrals."""

from __future__ import annotations

import numpy as np

from cedes.constants import MU0, PI, TWOPI
from cedes.equilibrium.profiles import make_profile
from cedes.equilibrium.surfaces import build_surface_geometry


def test_circular_integrals_and_trapped_fraction():
    R0, a = 10.0, 0.10
    R = np.linspace(R0 - 0.25, R0 + 0.25, 81)
    Z = np.linspace(-0.25, 0.25, 81)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    r2 = (RR - R0) ** 2 + ZZ ** 2
    psi_A, psi_B = 1.0, 0.0
    psi = psi_A + (psi_B - psi_A) * r2 / a ** 2
    spec = make_profile([0.0, 1.0], [0.0, 0.0], [0.0, 0.0], 1.0, 5.0)
    geo = build_surface_geometry(psi, R, Z, R0, 0.0, psi_A, psi_B, False, spec, 1.0)
    s = np.asarray(geo["s"])
    # Skip the axis node, where the ray radius is extrapolated.
    m = (s > 0.2) & (s < 0.9)
    r = a * s[m]
    dpsi = abs(psi_B - psi_A)
    sqrt = np.sqrt(R0 ** 2 - r ** 2)
    q_ref = 5.0 * a ** 2 / (2.0 * dpsi * sqrt)
    V_ref = 2.0 * np.pi ** 2 * R0 * r ** 2
    inv_ref = 1.0 / (R0 * sqrt)
    D_ref = dpsi * 2.0 * r ** 2 / a ** 2 * TWOPI / sqrt
    q = np.asarray(geo["q"])[m]
    V = np.asarray(geo["V"])[m]
    inv = np.asarray(geo["inv_r2"])[m]
    D = np.asarray(geo["D"])[m]
    assert np.max(np.abs(q - q_ref) / q_ref) < 0.005
    assert np.max(np.abs(V - V_ref) / V_ref) < 0.005
    assert np.max(np.abs(inv - inv_ref) / inv_ref) < 0.005
    assert np.max(np.abs(D - D_ref) / D_ref) < 0.005
    # ∮ R|∇ψ| dl with |∇ψ| = 2Δψ r/a² and ∮R dl = 2πR0 r.
    G_ref = dpsi * 2.0 * r ** 2 / a ** 2 * TWOPI * R0
    G = np.asarray(geo["G"])[m]
    assert np.max(np.abs(G - G_ref) / G_ref) < 0.005
    # Edge inverse aspect ratio is a/R0 = 0.01. Collisionless circular limit ≈ 1.46 √ε.
    eps = float(np.asarray(geo["eps"])[-1])
    ft = float(np.asarray(geo["f_t"])[-1])
    assert abs(eps - a / R0) / (a / R0) < 0.02
    assert abs(ft - 1.46 * np.sqrt(eps)) / (1.46 * np.sqrt(eps)) < 0.05
    # The same edge also has to satisfy the cylinder diffusivity identity
    # once σ is constant: K/C = 1/(μ0 σ a_geom²) is checked algebraically
    # in test_cde; here K must stay positive.
    assert float(np.asarray(geo["K"])[-1]) > 0.0
    assert MU0 > 0.0 and PI > 0.0


def test_ray_roots_hit_the_requested_flux():
    """The safeguarded Newton lands on ψ_N = s² to round-off on every ray."""
    import jax.numpy as jnp
    from cedes.equilibrium.interp import sample
    from cedes.equilibrium.surfaces import flux_surfaces
    R = np.linspace(0.2, 1.6, 57)
    Z = np.linspace(-1.0, 1.0, 81)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    # Shaped, shifted surfaces: elongation 1.6, Shafranov-like shift.
    x = (RR - 0.85) + 0.08 * ((ZZ / 1.6) ** 2)
    psi = 1.0 - (x ** 2 + (ZZ / 1.6) ** 2) / 0.45 ** 2
    R_s, Z_s, s, psiN = flux_surfaces(jnp.asarray(psi), R, Z, 0.85, 0.0, 1.0, 0.0, False)
    p = np.asarray(sample(jnp.asarray(psi), R, Z, R_s, Z_s)[0])
    got = (p - 1.0) / (0.0 - 1.0)
    want = np.asarray(psiN)[:, None] * np.ones((1, R_s.shape[1]))
    assert np.max(np.abs(got[1:] - want[1:])) < 1e-11
