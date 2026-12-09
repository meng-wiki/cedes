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

``kadomtsev``: at the same trigger, complete reconnection conserving helical
and toroidal flux (Kadomtsev, Sov. J. Plasma Phys. 1 (1975) 389); Te and ne
shapes are mixed to their volume averages inside the mixing radius.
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


def helical_flux(rho, psi, Phi_b: float):
    """χ = ψ - Φ/(2π) for the m = n = 1 resonance, with ψ increasing outward.

    dχ/dρ = (ρ Φ_b / π)(1/q - 1): χ peaks on the q = 1 surface.
    """
    rho = np.asarray(rho, dtype=np.float64)
    return np.asarray(psi, dtype=np.float64) - float(Phi_b) * rho ** 2 / (2.0 * np.pi)


def shear_at_q1(rho_h, q) -> float:
    """Magnetic shear s₁ = ρ dq/dρ on the outermost q = 1 crossing (0 if none)."""
    r1 = mixing_radius(rho_h, q, 1.0)
    if r1 <= 0.0:
        return 0.0
    dq = np.gradient(np.asarray(q, dtype=np.float64), np.asarray(rho_h, dtype=np.float64))
    return float(r1 * np.interp(r1, rho_h, dq))


def kadomtsev(rho, u, Phi_b: float, q_thr: float = 0.97, rho1_min: float = 0.0,
              s_crit: float = 0.0, n_fine: int = 4001, n_level: int = 1201,
              trigger: str = "axis"):
    """Complete reconnection inside the mixing radius (Kadomtsev 1975).

    Surfaces of equal helical flux χ on either side of the q = 1 radius,
    ρ_a < ρ_1 < ρ_b, merge into one surface that keeps their χ and encloses
    the toroidal flux between them, ρ_new² = ρ_b² - ρ_a². The mixing radius
    is where χ returns to its axis value. Outside it u is untouched, so the
    enclosed current there, Ip and the edge value are conserved. Returns
    (u_new, rho_mix, rho_1, triggered).

    Trigger: q₀ < ``q_thr`` and, optionally, shear at q = 1 above ``s_crit``,
    the simplest of the Porcelli-type conditions (Porcelli, Boucher and
    Rosenbluth, PPCF 38 (1996) 2163).
    """
    from scipy.interpolate import PchipInterpolator

    rho = np.asarray(rho, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    rho_h, q = q_half(rho, u, Phi_b)
    q_gate = float(np.min(q)) if trigger == "qmin" else float(q[0])
    if q_gate >= q_thr:
        return u.copy(), 0.0, 0.0, False
    r1_mesh = mixing_radius(rho_h, q, 1.0)
    if s_crit > 0.0 and shear_at_q1(rho_h, q) < s_crit:
        return u.copy(), 0.0, r1_mesh, False
    s = 1.0 if u[-1] >= u[0] else -1.0
    psi = s * u
    fine = np.linspace(0.0, 1.0, n_fine)
    chi = helical_flux(fine, PchipInterpolator(rho, psi)(fine), Phi_b)
    # χ peaks on the q = 1 surface; search one mesh cell around the mesh estimate.
    h = float(rho[1] - rho[0])
    i1 = int(np.argmax(np.where(fine <= r1_mesh + h, chi, -np.inf)))
    rho1 = float(fine[i1])
    if i1 == 0 or rho1 < rho1_min:
        return u.copy(), 0.0, rho1, False
    chi0 = float(chi[0])
    below = np.nonzero(chi[i1:] <= chi0)[0]
    if below.size == 0:
        return u.copy(), 0.0, rho1, False
    j = i1 + int(below[0])
    rmix = float(np.interp(chi0, [chi[j], chi[j - 1]], [fine[j], fine[j - 1]]))
    inner_chi = np.maximum.accumulate(chi[: i1 + 1])
    outer_chi = np.minimum.accumulate(chi[i1: j + 1])
    levels = np.linspace(float(chi[i1]), chi0, n_level)
    rho_a = np.interp(levels, inner_chi, fine[: i1 + 1])
    rho_b = np.interp(levels, outer_chi[::-1], fine[i1: j + 1][::-1])
    area = np.maximum.accumulate(np.maximum(rho_b ** 2 - rho_a ** 2, 0.0))
    area[-1] = rmix ** 2
    inside = rho < rmix
    c = np.interp(rho[inside] ** 2, area, levels)
    psi_new = psi.copy()
    psi_new[inside] = c + float(Phi_b) * rho[inside] ** 2 / (2.0 * np.pi)
    u_new = s * psi_new
    # Interpolation on the coarse mesh can leave q a hair below 1 next to the axis.
    u_new, _, _ = clamp(rho, u_new, Phi_b, q_thr=np.inf, q_after=1.0)
    return u_new, rmix, rho1, True


def flatten(f, V, rho, rho_mix: float, width: float = 0.02):
    """Mix ``f`` to its volume average inside ρ_mix, conserving ∫ f dV exactly.

    A tanh edge of ``width`` keeps the derivative (and so p') finite.
    """
    f = np.asarray(f, dtype=np.float64)
    if rho_mix <= 0.0:
        return f.copy()
    dV = np.diff(np.asarray(V, dtype=np.float64), prepend=0.0)
    w = 0.5 * (1.0 - np.tanh((np.asarray(rho) - float(rho_mix)) / width))
    A = float(np.sum(w * f * dV) / max(float(np.sum(w * dV)), 1e-300))
    return (1.0 - w) * f + w * A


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
