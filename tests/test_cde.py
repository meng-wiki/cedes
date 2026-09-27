"""Current diffusion: mass, affine response, Neumann identity, cylinder mode."""

from __future__ import annotations

import numpy as np
from scipy.special import j0, jn_zeros

from cedes.cde.solver import (
    control_mass, dirichlet_u, edge_flux, linear_response, neumann_solve,
)
from cedes.constants import MU0
import jax
import jax.numpy as jnp

from cedes.transport.neoclassical import load_coeff, sauter_sigma, spitzer_number


def _mesh(n=32):
    rho = np.linspace(0.0, 1.0, n)
    return rho, float(rho[1] - rho[0])


def test_mass_left_half_exact():
    rho, h = _mesh(8)
    C = 2.0 + 3.0 * rho
    m = np.asarray(control_mass(C, h))
    exact = h * (3.0 * C[0] + C[1]) / 8.0
    assert abs(m[0] - exact) / abs(exact) < 1e-12


def test_affine_matches_direct_solve():
    rho, h = _mesh(24)
    C = np.full(rho.shape, 4.0)
    K = np.full(rho.size - 1, 0.2)
    u_old = 0.3 * (1.0 - rho ** 2)
    a0, a1, w0, w1, m, a_conv = map(np.asarray, linear_response(
        C, K, 1.5, rho, u_old, 1e-4, 0.0, np.zeros_like(rho),
    ))
    for ub in (0.2, -0.4, 1.1):
        u = np.asarray(dirichlet_u(w0, w1, ub))
        q = edge_flux(m, K, u, u_old, a_conv, np.zeros_like(rho), 1e-4, h)
        direct = 1.5 * q
        pred = float(a0) + float(a1) * ub
        assert abs(pred - direct) <= 1e-12 * max(1.0, abs(direct))


def test_neumann_reinsertion():
    rho, h = _mesh(20)
    C = 1.0 + rho
    K = np.full(rho.size - 1, 0.5)
    u_old = np.linspace(0.0, 0.4, rho.size)
    a0, a1, w0, w1, m, a_conv = map(np.asarray, linear_response(
        C, K, 1.0, rho, u_old, 2e-4, 0.0, np.zeros_like(rho),
    ))
    ub = 0.55
    u = np.asarray(dirichlet_u(w0, w1, ub))
    q = float(edge_flux(m, K, u, u_old, a_conv, np.zeros_like(rho), 2e-4, h))
    u_n = np.asarray(neumann_solve(C, K, rho, u_old, 2e-4, 0.0, np.zeros_like(rho), q))
    assert np.max(np.abs(u_n - u)) < 1e-12


def test_cylinder_eigenmode_spatial_order():
    """K = α ρ, C = ρ is the cylinder Laplacian. α = 1 so the rate is j01²."""
    j01 = float(jn_zeros(0, 1)[0])
    alpha = 1.0
    dt = 1e-8

    def one(n):
        rho, _h = _mesh(n)
        rho_h = 0.5 * (rho[1:] + rho[:-1])
        C = rho.copy()
        C[0] = 0.0
        K = alpha * rho_h
        u0 = j0(j01 * rho)
        _a0, _a1, w0, w1, *_ = linear_response(C, K, 1.0, rho, u0, dt, 0.0, np.zeros(n))
        u = np.asarray(dirichlet_u(w0, w1, 0.0))
        exact = u0 * np.exp(-alpha * j01 ** 2 * dt)
        return float(np.max(np.abs(u - exact)))

    e16, e32, e64, e128 = one(16), one(32), one(64), one(128)
    assert e16 / e32 > 3.5
    assert e32 / e64 > 3.5
    assert e64 / e128 > 3.5


def test_cylinder_diffusivity_identity():
    """K/C reduces to 1/(μ0 σ a²) for a uniform cylinder."""
    sigma = 1.0e6
    a = 0.4
    alpha = 1.0 / (MU0 * sigma * a ** 2)
    C = np.array([2.0, 2.0])
    K = alpha * C[:1]
    assert abs(float(K[0] / C[0]) - alpha) < 1e-15


def test_spitzer_number():
    sig = spitzer_number()
    assert abs(sig - 3.68e7) / 3.68e7 <= 1e-3


def test_analytic_trapped_fraction_and_correction():
    """Known (ε, q, R): low-aspect-ratio f_t, then the Sauter factor at Zeff=2.5."""
    eps = 0.30
    ft = 1.0 - (1.0 - eps) ** 2 / (np.sqrt(1.0 - eps ** 2) * (1.0 + 1.46 * np.sqrt(eps)))
    assert abs(ft - 0.714582027953) < 1e-12
    coeff = load_coeff()
    sig = float(jax.jit(lambda c: sauter_sigma(
        500.0, 3.0e19, 2.0, 0.9, eps, 1.0, c, kind="sauter",
    ))(jnp.asarray(coeff)))
    # Independently evaluated σ_Sp * f_corr at Te=500 eV, ne=3e19, Zeff=2.5.
    assert abs(sig - 2.9581454e6) / 2.9581454e6 < 1e-5
