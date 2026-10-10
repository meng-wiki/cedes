"""Sawtooth q₀ clamp on the current-diffusion variable u.

On the uniform ρ_tor mesh dψ/dρ = ρ Φ_b / (π q), so at fixed geometry the
safety factor of the diffusion solution is q = ρ Φ_b / (π |du/dρ|).

``clamp``: when q on the innermost half node falls below ``q_thr``, every half
interval inside the outermost q = ``q_after`` crossing has its gradient scaled
by q/q_after, and u is rebuilt inward from that radius. The edge value, the
gradient outside the mixing radius, and so the enclosed current there and Ip,
are unchanged; q becomes q_after inside. This is a crash-time flattening in
the spirit of the q = 1 reconnection picture (Kadomtsev 1975) without the
helical-flux bookkeeping.
"""

from __future__ import annotations

import numpy as np

MODES = ("off", "clamp", "kadomtsev")


def q_half(rho, u, Phi_b: float) -> tuple[np.ndarray, np.ndarray]:
    """ρ and q on the half nodes."""
    rho = np.asarray(rho, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    h = float(rho[1] - rho[0])
    rho_h = 0.5 * (rho[1:] + rho[:-1])
    grad = np.abs(np.diff(u)) / h
    return rho_h, rho_h * float(Phi_b) / (np.pi * np.maximum(grad, 1e-300))


def mixing_radius(rho_h, q, q_level: float) -> float:
    """Outermost ρ where q crosses ``q_level`` from below, 0 if q stays above."""
    below = np.nonzero(np.asarray(q) < q_level)[0]
    if below.size == 0:
        return 0.0
    k = int(below[-1])
    if k + 1 >= len(q):
        return float(rho_h[-1])
    q0, q1 = float(q[k]), float(q[k + 1])
    w = (q_level - q0) / (q1 - q0) if q1 != q0 else 0.0
    return float(rho_h[k] + w * (rho_h[k + 1] - rho_h[k]))


def clamp(rho, u, Phi_b: float, q_thr: float = 0.97, q_after: float = 1.0):
    """Return (u_new, rho_mix, triggered)."""
    rho = np.asarray(rho, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    rho_h, q = q_half(rho, u, Phi_b)
    rmix = mixing_radius(rho_h, q, q_after)
    if q[0] >= q_thr or rmix <= 0.0:
        return u.copy(), rmix, False
    h = float(rho[1] - rho[0])
    d = np.diff(u) / h
    inside = (rho_h < rmix) & (q < q_after)
    d_new = np.where(inside, d * q / q_after, d)
    k_out = int(np.nonzero(inside)[0][-1]) + 1
    u_new = u.copy()
    for j in range(k_out - 1, -1, -1):
        u_new[j] = u_new[j + 1] - d_new[j] * h
    return u_new, rmix, True
