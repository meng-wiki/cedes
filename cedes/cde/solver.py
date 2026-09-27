"""Lumped-mass current diffusion for u = -σ ψ on uniform ρ_tor nodes.

The unknown is the vector u_0 … u_{N-1}. The edge value u_N = u_b is a
Dirichlet datum. Mass comes from two-point Gauss quadrature of a piecewise
linear C on each half-interval, the diffusion term is implicit, and the
compression term is explicit. The map u_b → I_p is exactly affine, so the
equilibrium only needs the two solves that produce a0 and a1.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from cedes.constants import MU0, TWOPI


def control_mass(C, h: float):
    """∫_cv C dρ. Exact for C linear between nodes."""
    C = jnp.asarray(C)
    n_node = C.shape[0]
    xi = 0.25 / jnp.sqrt(3.0)
    f_left = jnp.array([0.25 - xi, 0.25 + xi])
    f_right = jnp.array([0.75 - xi, 0.75 + xi])
    C0, C1 = C[:-1], C[1:]

    def half(frac):
        Cv = C0[:, None] + (C1 - C0)[:, None] * frac[None, :]
        return jnp.sum(Cv, axis=1) * (h / 4.0)

    m = jnp.zeros(n_node)
    m = m.at[:-1].add(half(f_left))
    m = m.at[1:].add(half(f_right))
    return m


def compression(m, rho, u_old, beta, h):
    """Explicit a_j. Zero on axis, one-sided at the edge."""
    u = jnp.asarray(u_old)
    mid = m[1:-1] * beta * rho[1:-1] * (u[2:] - u[:-2]) / (2.0 * h)
    edge = m[-1] * beta * rho[-1] * (u[-1] - u[-2]) / h
    return jnp.concatenate([jnp.zeros(1), mid, jnp.array([edge])])


def thomas(lower, diag, upper, rhs):
    """Solve a tridiagonal system. ``lower[0]`` and ``upper[-1]`` are unused."""
    lower = jnp.asarray(lower)
    diag = jnp.asarray(diag)
    upper = jnp.asarray(upper)
    rhs = jnp.asarray(rhs)
    n = diag.shape[0]
    c0 = upper[0] / diag[0]
    d0 = rhs[0] / diag[0]

    def fwd(carry, i):
        c_prev, d_prev = carry
        den = diag[i] - lower[i] * c_prev
        c = upper[i] / den
        d = (rhs[i] - lower[i] * d_prev) / den
        return (c, d), (c, d)

    _last, cd = lax.scan(fwd, (c0, d0), jnp.arange(1, n))
    c_prime = jnp.concatenate([jnp.array([c0]), cd[0]])
    d_prime = jnp.concatenate([jnp.array([d0]), cd[1]])

    def bwd(x_next, i):
        x = d_prime[i] - c_prime[i] * x_next
        return x, x

    x_last = d_prime[-1]
    _x, xs = lax.scan(bwd, x_last, jnp.arange(n - 2, -1, -1))
    return jnp.concatenate([xs[::-1], jnp.array([x_last])])


def _system(m, K_half, dt, h):
    """Tridiagonal coefficients of the implicit diffusion step, size N."""
    kh = jnp.asarray(K_half)
    n = kh.shape[0]
    left = jnp.concatenate([jnp.zeros(1), kh[:-1]])
    diag = m[:n] / dt + (kh + left) / h
    upper = jnp.concatenate([-kh[:-1] / h, jnp.zeros(1)])
    lower = jnp.concatenate([jnp.zeros(1), -kh[:-1] / h])
    return lower, diag, upper


def linear_response(C, K_half, F_edge, rho, u_old, dt, beta, s_source):
    """Return a0, a1 such that I_p = a0 + a1 u_b, plus the two basis solves.

    ``s_source`` is s_j on every node, including the edge. It is zero when
    there is no non-inductive current.
    """
    C = jnp.asarray(C)
    rho = jnp.asarray(rho)
    u_old = jnp.asarray(u_old)
    s_source = jnp.asarray(s_source)
    h = rho[1] - rho[0]
    m = control_mass(C, h)
    a_conv = compression(m, rho, u_old, beta, h)
    lower, diag, upper = _system(m, K_half, dt, h)
    n = diag.shape[0]
    rhs0 = m[:n] / dt * u_old[:n] + a_conv[:n] - s_source[:n]
    rhs1 = jnp.zeros(n).at[-1].set(K_half[-1] / h)
    w0 = thomas(lower, diag, upper, rhs0)
    w1 = thomas(lower, diag, upper, rhs1)
    # I_p = F (a0_Q + a1_Q u_b); a0, a1 already include F.
    a1 = F_edge * (m[-1] / dt + K_half[-1] * (1.0 - w1[-1]) / h)
    a0 = F_edge * (
        -m[-1] * u_old[-1] / dt
        - K_half[-1] * w0[-1] / h
        - a_conv[-1]
        + s_source[-1]
    )
    return a0, a1, w0, w1, m, a_conv


def dirichlet_u(w0, w1, u_b):
    """Interior solution and the edge value."""
    u_int = w0 + u_b * w1
    return jnp.concatenate([u_int, jnp.array([u_b])])


def edge_flux(m, K_half, u, u_old, a_conv, s_source, dt, h):
    """Q at the outer boundary, from the edge control-volume balance."""
    q_in = K_half[-1] * (u[-1] - u[-2]) / h
    return m[-1] * (u[-1] - u_old[-1]) / dt + q_in - a_conv[-1] + s_source[-1]


def neumann_solve(C, K_half, rho, u_old, dt, beta, s_source, q_edge):
    """Same step with Q_{N+1/2} prescribed. Returns u on all nodes."""
    C = jnp.asarray(C)
    u_old = jnp.asarray(u_old)
    rho = jnp.asarray(rho)
    s_source = jnp.asarray(s_source)
    h = rho[1] - rho[0]
    m = control_mass(C, h)
    a_conv = compression(m, rho, u_old, beta, h)
    kh = jnp.asarray(K_half)
    n_node = m.shape[0]
    # Unknowns are u_0 .. u_N. The last equation is the prescribed flux.
    lower = jnp.zeros(n_node)
    diag = jnp.zeros(n_node)
    upper = jnp.zeros(n_node)
    rhs = jnp.zeros(n_node)
    # j = 0 .. N-1 : diffusion between unknowns, no Dirichlet.
    diag = diag.at[0].set(m[0] / dt + kh[0] / h)
    upper = upper.at[0].set(-kh[0] / h)
    rhs = rhs.at[0].set(m[0] / dt * u_old[0] + a_conv[0] - s_source[0])
    def mid(j):
        return (
            -kh[j - 1] / h,
            m[j] / dt + (kh[j] + kh[j - 1]) / h,
            -kh[j] / h,
            m[j] / dt * u_old[j] + a_conv[j] - s_source[j],
        )
    js = jnp.arange(1, n_node - 1)
    lo, di, up, rh = jax.vmap(mid)(js)
    lower = lower.at[js].set(lo)
    diag = diag.at[js].set(di)
    upper = upper.at[js].set(up)
    rhs = rhs.at[js].set(rh)
    # Edge: m (u_N - u_old)/dt = q_edge - K (u_N - u_{N-1})/h + a - s
    # (m/dt + K/h) u_N - (K/h) u_{N-1} = m/dt u_old + q_edge + a - s
    lower = lower.at[-1].set(-kh[-1] / h)
    diag = diag.at[-1].set(m[-1] / dt + kh[-1] / h)
    rhs = rhs.at[-1].set(
        m[-1] / dt * u_old[-1] + q_edge + a_conv[-1] - s_source[-1]
    )
    return thomas(lower, diag, upper, rhs)


def init_from_current(u_b, I_half, F_half, K_half, h):
    """u_j = u_b - Σ_{k=j}^{N-1} I_{k+1/2} h / (F K), so Ampère holds."""
    incr = I_half * h / jnp.maximum(F_half * K_half, 1e-18)
    tail = jnp.cumsum(incr[::-1])[::-1]
    u_int = u_b - tail
    return jnp.concatenate([u_int, jnp.array([u_b])])


def ffprime_nodes(F, Q_half, Q_edge, V, inv_r2, pprime, s_nodes):
    """FF' from control-volume differences of the enclosed current.

    Q_half has length N (intervals 0..N-1). Q at -1/2 is 0 and Q at N+1/2
    is ``Q_edge``. ΔI is signed, so no extra sign is applied.
    """
    F = jnp.asarray(F)
    V = jnp.asarray(V)
    F_half = 0.5 * (F[:-1] + F[1:])
    I_half = F_half * Q_half
    I_edge = F[-1] * Q_edge
    I_left = jnp.concatenate([jnp.zeros(1), I_half])
    I_right = jnp.concatenate([I_half, jnp.array([I_edge])])
    dI = I_right - I_left
    V_half = 0.5 * (V[:-1] + V[1:])
    V_left = jnp.concatenate([jnp.zeros(1), V_half])
    V_right = jnp.concatenate([V_half, jnp.array([V[-1]])])
    dV = jnp.maximum(V_right - V_left, 1e-18)
    j_over_r = TWOPI * dI / dV
    ff = MU0 * (j_over_r - pprime) / jnp.maximum(inv_r2, 1e-8)
    sm = jnp.concatenate([
        ff[:1],
        0.25 * ff[:-2] + 0.5 * ff[1:-1] + 0.25 * ff[2:],
        ff[-1:],
    ])
    return jnp.where(s_nodes < 0.15, sm, ff)


def half_fluxes(K_half, u, h):
    return K_half * (u[1:] - u[:-1]) / h


linear_response_jit = jax.jit(linear_response)
init_from_current_jit = jax.jit(init_from_current)
neumann_solve_jit = jax.jit(neumann_solve)
ffprime_nodes_jit = jax.jit(ffprime_nodes)
