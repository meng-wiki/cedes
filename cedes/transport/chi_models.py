"""Electron and ion thermal diffusivities on the ρ_tor faces.

Bohm/gyro-Bohm follows the public Erba form (PPCF 39, 261, 1997). The ion
neoclassical piece is Chang–Hinton, Phys. Fluids 25, 1493 (1982), with the
impurity and Pfirsch–Schlüter terms of Phys. Fluids 29, 3314 (1986). Every χ
is in m²/s and lives on the half-nodes.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from cedes.constants import E_CHARGE

A_H = 1.008
M_P = 1.67262192369e-27
# χ_gB = sqrt(A_H m_p / e) * sqrt(T_eV) * |∂_r T_eV| / B², which is ρ_s² c_s / L_T.
GB_PREF = math.sqrt(A_H * M_P / E_CHARGE)
# Braginskii ion-ion collision frequency, SI:
# ν_ii = 4 √π n Z⁴ e⁴ lnΛ / [3 (4πε₀)² √m (2 T)³ᐟ²], T in joule.
_EPS0 = 8.8541878128e-12
_NU_II = (
    4.0 * math.sqrt(math.pi) * E_CHARGE ** 4
    / (3.0 * (4.0 * math.pi * _EPS0) ** 2)
)


def _face(y):
    return 0.5 * (y[:-1] + y[1:])


def smooth_121(chi):
    """One 1-2-1 pass. End faces are kept."""
    chi = jnp.asarray(chi)
    if chi.shape[0] < 3:
        return chi
    mid = 0.25 * chi[:-2] + 0.5 * chi[1:-1] + 0.25 * chi[2:]
    return jnp.concatenate([chi[:1], mid, chi[-1:]])


def _limit(chi_e, chi_i, rho, chi_min, chi_max, rho_mix, saw_mult):
    rho_f = _face(rho)
    mult = jnp.where(rho_f < rho_mix, saw_mult, 1.0)
    chi_e = smooth_121(chi_e) * mult
    chi_i = smooth_121(chi_i) * mult
    return jnp.clip(chi_e, chi_min, chi_max), jnp.clip(chi_i, chi_min, chi_max)


def chang_hinton_k2(eps, nustar, alpha, delta_prime=0.0):
    """Dimensionless K₂. χ_i = ε^{-3/2} q² ρ_i² ν_ii K₂.

    Banana–plateau numerator: 0.66 (1+1.54 α) is the large-aspect banana
    piece and (1.88 √ε − 1.54 ε) (1+3.75 α) is the 1982 finite-aspect
    correction. The denominator connects that piece to the plateau.
    The second term is the Pfirsch–Schlüter correction, with the impurity
    factor of the 1986 paper. Δ′ is the Shafranov shift; 0 is the circle.
    """
    e = jnp.clip(jnp.asarray(eps), 1.0e-6, 0.99)
    mu = jnp.maximum(jnp.asarray(nustar), 0.0)
    a = jnp.maximum(jnp.asarray(alpha), 0.0)
    num = 0.66 * (1.0 + 1.54 * a) + (1.88 * jnp.sqrt(e) - 1.54 * e) * (1.0 + 3.75 * a)
    den = 1.0 + 1.03 * jnp.sqrt(mu) + 0.31 * mu
    k_bp = num / den
    imp = 1.0 + 1.33 * a * (1.0 + 0.60 * a) / (1.0 + 1.79 * a)
    nu_hat = mu * e ** 1.5
    k_ps = (0.59 * nu_hat / (1.0 + 0.74 * nu_hat)) * imp
    dp = jnp.asarray(delta_prime)
    g1 = (1.0 + 1.5 * (e ** 2 + e * dp) + 0.375 * e ** 3 * dp) / (1.0 + 0.5 * e * dp)
    root = jnp.sqrt(jnp.maximum(1.0 - e * e, 0.0))
    g2 = root * (1.0 + 0.5 * e * dp) / (1.0 + dp * (root - 1.0) / e)
    return k_bp * g1 + k_ps * (g1 - g2)


def nu_ii(n_i, T_eV, ln_lambda, A=A_H, Z=1.0):
    """Ion-ion collision frequency [s⁻¹]. T is in eV, n in m⁻³."""
    m = float(A) * M_P
    T = E_CHARGE * jnp.maximum(jnp.asarray(T_eV), 1.0)
    n = jnp.maximum(jnp.asarray(n_i), 1.0)
    return _NU_II * n * (float(Z) ** 4) * ln_lambda / (math.sqrt(m) * (2.0 * T) ** 1.5)


def chi_i_neo_ch(rho, Ti, ne, q, R, eps, F, ln_lambda, n_h_frac, alpha_I):
    """Chang–Hinton χ_i on the faces. ``ln_lambda`` is nodal, same log as σ."""
    Ti_f = jnp.maximum(_face(Ti), 1.0)
    n_h = jnp.maximum(n_h_frac * _face(ne), 1.0)
    q_f = jnp.maximum(_face(q), 0.05)
    R_f = jnp.maximum(_face(R), 0.05)
    e = jnp.clip(_face(eps), 1.0e-4, 0.99)
    B = jnp.maximum(jnp.abs(_face(F)) / R_f, 1.0e-6)
    lnL = jnp.maximum(_face(ln_lambda), 1.0)
    m = A_H * M_P
    v_ti = jnp.sqrt(2.0 * E_CHARGE * Ti_f / m)
    rho_i = jnp.sqrt(2.0 * m * Ti_f / E_CHARGE) / B
    nu = nu_ii(n_h, Ti_f, lnL, A=A_H, Z=1.0)
    nustar = nu * q_f * R_f / (e ** 1.5 * v_ti)
    k2 = chang_hinton_k2(e, nustar, alpha_I, 0.0)
    return e ** (-1.5) * q_f ** 2 * rho_i ** 2 * nu * k2


def _bgb_raw(rho, V, M, Te, ne, q, R, F, a_minor, c_b, c_gb, alpha_b, alpha_gb, s_edge):
    h = rho[1] - rho[0]
    d_nT = (ne[1:] * Te[1:] - ne[:-1] * Te[:-1]) / h
    d_T = (Te[1:] - Te[:-1]) / h
    Vp = jnp.maximum(jnp.diff(V) / h, 1.0e-18)
    sqrt_g = jnp.sqrt(jnp.maximum(_face(M) / Vp, 0.0))
    n_f = jnp.maximum(_face(ne), 1.0)
    T_f = jnp.maximum(_face(Te), 1.0)
    q_f = _face(q)
    B = jnp.maximum(jnp.abs(_face(F)) / jnp.maximum(_face(R), 0.05), 1.0e-6)
    t_edge = jnp.maximum(Te[-1], 1.0)
    t_08 = jnp.interp(0.8, rho, Te)
    ratio = jnp.maximum((t_08 - t_edge) / t_edge, 0.0)
    # s_edge is 0 or 1. 0⁰ = 1, so the factor drops out when s_edge is 0.
    factor = ratio ** s_edge
    # p_e = e n T, so the e in χ_B = a q² |∂_r p_e| / (e n B) cancels.
    chi_b = a_minor * q_f ** 2 * jnp.abs(d_nT) * sqrt_g / (n_f * B) * factor
    chi_gb = GB_PREF * jnp.sqrt(T_f) * jnp.abs(d_T) * sqrt_g / B ** 2
    return chi_b, chi_gb


def chi_bgb(rho, V, M, Te, ne, Ti, q, R, eps, F, ln_lambda, a_minor,
            c_b, c_gb, alpha_b, alpha_gb, s_edge, c_i, chi_min, chi_max,
            rho_mix, saw_mult, n_h_frac, alpha_I, neo: bool):
    """Face χ_e, χ_i for the Bohm/gyro-Bohm model."""
    chi_b, chi_gb = _bgb_raw(
        rho, V, M, Te, ne, q, R, F, a_minor, c_b, c_gb, alpha_b, alpha_gb, s_edge,
    )
    chi_e = c_b * alpha_b * chi_b + c_gb * alpha_gb * chi_gb
    anom_i = c_i * (2.0 * c_b * alpha_b * chi_b + 0.5 * c_gb * alpha_gb * chi_gb)
    if neo:
        chi_n = chi_i_neo_ch(rho, Ti, ne, q, R, eps, F, ln_lambda, n_h_frac, alpha_I)
    else:
        chi_n = jnp.zeros_like(chi_e)
    return _limit(chi_e, anom_i + chi_n, rho, chi_min, chi_max, rho_mix, saw_mult)


def chi_scaled(rho, V, M, Te, ne, Ti, q, R, eps, F, ln_lambda, chi_amp, chi_c,
               c_i, chi_min, chi_max, rho_mix, saw_mult, n_h_frac, alpha_I, neo: bool):
    """χ_e = C(t) (1 + c ρ²), χ_i = c_i C g + χ_i^neo."""
    del V, M, Te
    rho_f = _face(rho)
    g = jnp.maximum(1.0 + chi_c * rho_f ** 2, 0.05)
    amp = jnp.maximum(chi_amp, 1.0e-6)
    chi_e = amp * g
    if neo:
        chi_n = chi_i_neo_ch(rho, Ti, ne, q, R, eps, F, ln_lambda, n_h_frac, alpha_I)
    else:
        chi_n = jnp.zeros_like(chi_e)
    return _limit(chi_e, c_i * amp * g + chi_n, rho, chi_min, chi_max, rho_mix, saw_mult)


def tau_scaling(kind: str, Ip_A: float, B_T: float, R: float, a: float, kappa: float,
                n_m3: float, P_W: float, A: float = A_H, H: float = 1.0) -> float:
    """Energy confinement time [s]. ``iter89p`` or ``neo_alcator``.

    ITER89-P: 0.048 A^0.5 Ip^0.85 R^1.2 a^0.3 κ^0.5 n20^0.1 B^0.2 P^-0.5
    with Ip in MA, P in MW. Neo-Alcator: 0.07 n20 a R² q_cyl,
    q_cyl = 5 a² B / (R Ip_MA).
    """
    ip_ma = max(abs(float(Ip_A)) / 1.0e6, 1.0e-6)
    n20 = max(float(n_m3) / 1.0e20, 1.0e-6)
    p_mw = max(float(P_W) / 1.0e6, 1.0e-6)
    bb = max(abs(float(B_T)), 1.0e-6)
    rr = max(float(R), 1.0e-3)
    aa = max(float(a), 1.0e-3)
    kk = max(float(kappa), 0.2)
    if kind == "iter89p":
        tau = (0.048 * A ** 0.5 * ip_ma ** 0.85 * rr ** 1.2 * aa ** 0.3
               * kk ** 0.5 * n20 ** 0.1 * bb ** 0.2 * p_mw ** (-0.5))
    elif kind == "neo_alcator":
        q_cyl = 5.0 * aa ** 2 * bb / (rr * ip_ma)
        tau = 0.07 * n20 * aa * rr ** 2 * q_cyl
    else:
        raise ValueError(f"confinement scaling must be iter89p or neo_alcator, got {kind!r}")
    return float(H) * float(tau)
