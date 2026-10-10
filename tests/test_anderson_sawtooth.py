"""Anderson acceleration on toy fixed points, and the sawtooth q₀ clamp."""

from __future__ import annotations

import numpy as np

from cedes.cde.sawtooth import clamp, mixing_radius, q_half
from cedes.numerics.anderson import Anderson
from cedes.transport.ohmic_shape import mixing_factor


def _iterate(G, x0, accel, n):
    x = x0.copy()
    for k in range(n):
        gx = G(x)
        if np.linalg.norm(gx - x) < 1e-10:
            return x, k
        x = accel.step(x, gx) if accel is not None else gx
    return x, n


def test_linear_contraction_much_faster_than_picard():
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    A = Q @ np.diag(np.linspace(0.5, 0.95, 20)) @ Q.T
    b = rng.normal(size=20)
    G = lambda x: A @ x + b
    x_star = np.linalg.solve(np.eye(20) - A, b)
    _, n_picard = _iterate(G, np.zeros(20), None, 2000)
    x_aa, n_aa = _iterate(G, np.zeros(20), Anderson(m=20, beta=1.0), 200)
    assert np.allclose(x_aa, x_star, atol=1e-8)
    assert n_aa < n_picard / 5


def test_linear_map_where_picard_diverges():
    # Eigenvalues beyond -1: plain substitution oscillates and grows.
    A = np.diag([-1.6, -1.2, 0.3, 0.8])
    b = np.array([1.0, -2.0, 0.5, 3.0])
    G = lambda x: A @ x + b
    x_star = np.linalg.solve(np.eye(4) - A, b)
    x = np.zeros(4)
    for _ in range(30):
        x = G(x)
    assert np.linalg.norm(x - x_star) > 1e3
    x_aa, n = _iterate(G, np.zeros(4), Anderson(m=4, beta=0.5), 60)
    assert np.allclose(x_aa, x_star, atol=1e-8) and n < 60


def test_nonlinear_map():
    G = lambda x: np.cos(x) + 0.1 * np.sin(np.roll(x, 1))
    x_aa, n = _iterate(G, np.zeros(10), Anderson(m=4, beta=1.0), 50)
    assert np.linalg.norm(G(x_aa) - x_aa) < 1e-9
    _, n_picard = _iterate(G, np.zeros(10), None, 500)
    assert n < n_picard


def _peaked_u(q0=0.8, q_edge=4.0, Phi_b=0.5):
    """u on the uniform ρ mesh for q(ρ) = q0 + (q_edge - q0) ρ²."""
    rho = np.linspace(0.0, 1.0, 65)
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])
    q = q0 + (q_edge - q0) * rho_h ** 2
    du = rho_h * Phi_b / (np.pi * q)
    u = np.concatenate([[0.0], np.cumsum(du * h)])
    return rho, u - u[-1] + 0.3, Phi_b


def test_q_half_inverts_construction():
    rho, u, Phi_b = _peaked_u()
    rho_h, q = q_half(rho, u, Phi_b)
    assert np.allclose(q, 0.8 + 3.2 * rho_h ** 2, rtol=1e-12)
    assert abs(mixing_radius(rho_h, q, 1.0) - np.sqrt(0.2 / 3.2)) < 1e-3


def test_clamp_conserves_current_and_lifts_q0():
    rho, u, Phi_b = _peaked_u()
    u_new, rmix, hit = clamp(rho, u, Phi_b, q_thr=0.97, q_after=1.0)
    assert hit and 0.2 < rmix < 0.3
    rho_h, q_old = q_half(rho, u, Phi_b)
    _, q_new = q_half(rho, u_new, Phi_b)
    assert q_new[0] >= 0.97 and np.all(q_new >= 1.0 - 1e-12)
    out = rho_h > rmix
    # Gradient, hence enclosed current, is untouched outside the mixing radius; edge value too.
    assert np.allclose(np.diff(u_new)[out], np.diff(u)[out], rtol=0, atol=1e-15)
    assert u_new[-1] == u[-1]
    assert np.allclose(q_new[out], q_old[out])
    # Inside, q is flat at q_after.
    assert np.allclose(q_new[rho_h < rmix - 0.02], 1.0)


def test_clamp_noop_above_threshold():
    rho, u, Phi_b = _peaked_u(q0=0.98)
    u_new, rmix, hit = clamp(rho, u, Phi_b, q_thr=0.97, q_after=1.0)
    assert not hit and rmix > 0.0
    assert np.array_equal(u_new, u)
    rho, u, Phi_b = _peaked_u(q0=1.2)
    _, rmix, hit = clamp(rho, u, Phi_b)
    assert not hit and rmix == 0.0


def test_mixing_factor_flattens_inside_only():
    rho = np.linspace(0.0, 1.0, 65)
    f = mixing_factor(rho, 0.3, 5.0)
    assert abs(f[0] - 5.0) < 1e-6 and abs(f[-1] - 1.0) < 1e-9
    assert np.all(mixing_factor(rho, 0.0, 5.0) == 1.0)


def test_vs_kick_adds_open_loop_voltage():
    from cedes.control.vs_pid import PidState, vs_voltage
    cfg = {"kp": 0.0, "ki": 0.0, "kd": 0.0, "start_ms": 0.0, "kick_v": [[10.0, 0.0], [11.0, 30.0]]}
    v0, st = vs_voltage(PidState(), 0.0, 9.0, 1.0, cfg)
    v1, st = vs_voltage(st, 0.0, 12.0, 1.0, cfg)
    assert v0 == 0.0 and v1 == 30.0 and st.voltage == 0.0
