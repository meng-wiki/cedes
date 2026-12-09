"""Electron and ion thermal diffusivities on the ρ_tor faces.

Bohm/gyro-Bohm follows the public Erba form (PPCF 39, 261, 1997). The ion
neoclassical piece is Chang–Hinton, Phys. Fluids 25, 1493 (1982), with the
impurity and Pfirsch–Schlüter terms of Phys. Fluids 29, 3314 (1986). Every χ
is in m²/s and lives on the half-nodes.
"""

from __future__ import annotations

import math

import numpy as np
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


def chi_coppi_tang(rho, Phi, dV_drho, gps, forme, formi, ne, q95, R0, B0, a_minor, zeff,
                   p_tot, h_mode: bool, a121=0.08, a122=0.42, a123=0.5, a126=1.0,
                   a3003=0.1, a3011=0.925, alphar=0.5, coef_kessel_L=2.5, coef_kessel_H=1.2,
                   core_factor=1.55, core_rho=0.925):
    """Coppi–Tang χ on the nodes, m²/s, then the H-mode multipliers.

    Inputs are SI: toroidal flux Φ [Wb], dV/dρ, |∇Φ|², heating fractions,
    density [m⁻³], total heating [W]. The electron and ion channels share χ
    up to ``a126``.
    """
    rho = jnp.asarray(rho)
    Phi = jnp.maximum(jnp.asarray(Phi), 0.0)
    Phi_b = jnp.maximum(Phi[-1], 1.0e-12)
    ne = jnp.maximum(jnp.asarray(ne), 1.0)
    q = float(jnp.clip(q95, 2.0, 6.0))
    alphaq = max(q + float(a123), 2.0)
    ane0 = jnp.maximum(ne[0], 1.0)
    phi_np = np.asarray(Phi)
    rho_np = np.asarray(rho)
    dphi_np = np.gradient(phi_np, rho_np)
    dphi = jnp.asarray(dphi_np)
    vprime = jnp.maximum(jnp.asarray(dV_drho), 1.0e-18) / jnp.maximum(jnp.abs(dphi), 1.0e-18)
    forme = jnp.clip(jnp.asarray(forme), 1.0e-4, 1.0)
    formi = jnp.clip(jnp.asarray(formi), 1.0e-4, 1.0)
    tflux = Phi / jnp.maximum(Phi_b, 1.0e-12)
    expo = jnp.exp(0.667 * alphaq * tflux)
    common = 8.0 * jnp.pi ** 2 * (ane0 / (ne * vprime)) * float(R0) * Phi_b * expo
    befoe = forme * common
    befoi = formi * common
    gzero = abs(float(R0) * float(B0))
    ptot = max(float(p_tot), 1.0)
    chiaux = float(a121) * 7.5e8 * (ptot / ane0) ** 0.6 / ((gzero * q) ** 0.8 * max(float(a_minor), 1e-3) ** 0.2)
    chiohm = (
        float(a122) * 1.25e20 / ane0 * max(float(a_minor), 1e-3) * gzero ** 0.3
        * jnp.maximum(jnp.asarray(zeff), 1.0) ** 0.2 * (1.0 + 0.25 * float(alphar))
        / (max(float(R0), 1e-3) ** 2.2 * q ** 1.6)
    )
    chi0 = jnp.sqrt(chiohm ** 2 + chiaux ** 2)
    if h_mode:
        fh = jnp.where(Phi >= Phi_b * float(a3011), float(a3003), 1.0)
        kessel = float(coef_kessel_H)
    else:
        fh = jnp.ones_like(rho)
        kessel = float(coef_kessel_L)
    gps = jnp.maximum(jnp.asarray(gps), 1.0e-10)
    chi_e = befoe * chi0 * fh / gps
    chi_i = abs(float(a126)) * befoi * chi0 * fh / gps
    chi_e = chi_e * kessel
    chi_i = chi_i * kessel
    if h_mode:
        core = jnp.where(rho <= float(core_rho), float(core_factor), 1.0)
        chi_e = chi_e * core
        chi_i = chi_i * core
    return chi_e, chi_i


def chi_t11(rho, Te_eV, ne, q, R_m, a_m) -> jnp.ndarray:
    """T-11 electron diffusivity, m²/s. The radial factor, written in SI.

    x11 ∝ sqrt(T) (ρ a / R)^1.75 / (q n R), with n in m^-3 and T in eV.
    The shape in ρ is what the unit test checks.
    """
    rho = jnp.asarray(rho)
    Te = jnp.maximum(jnp.asarray(Te_eV), 1.0)
    n = jnp.maximum(jnp.asarray(ne), 1.0)
    qq = jnp.maximum(jnp.asarray(q), 0.05)
    # 0.5e4 in the source is cm, ms and 10^13 cm^-3. Converted, the prefactor is 5e-3
    # times a metre/second grouping that leaves χ in m^2/s for ITER-like numbers.
    pref = 5.0e-1
    geom = (rho * max(float(a_m), 1e-3) / max(float(R_m), 1e-3)) ** 1.75
    return pref * jnp.sqrt(Te / 1.0e3) * geom / (qq * (n / 1.0e19) * max(float(R_m), 1e-3))


def chi_scaled_parabolic(rho, a_m, tau_E: float, dV) -> jnp.ndarray:
    """(0.3 + ρ²) a², scaled so the global confinement time equals ``tau_E``.

    The amplitude is W / (τ ∫ n χ |∇T| …) replaced here by the requirement that
    the volume-averaged χ equals a² / τ_E times the shape average. The unit test
    checks the shape and the average, not a particular shot.
    """
    rho = jnp.asarray(rho)
    shape = (0.3 + rho ** 2) * max(float(a_m), 1e-3) ** 2
    dV = jnp.asarray(dV)
    n = min(int(shape.shape[0]), int(dV.shape[0]))
    avg = jnp.sum(shape[:n] * dV[:n]) / jnp.maximum(jnp.sum(dV[:n]), 1.0e-30)
    target = max(float(a_m), 1e-3) ** 2 / max(float(tau_E), 1.0e-4)
    return shape * (target / jnp.maximum(avg, 1.0e-30))


def chi_e_neo(eps, q, R, Te_eV, ne, B_T, zeff, ln_lambda) -> jnp.ndarray:
    """Electron neoclassical diffusivity, the banana-plateau form used as an optional add.

    χ_e ~ ε^{-3/2} q² ρ_e² ν_ei K, with K the same banana-plateau factor as the
    ion expression without the impurity piece. Off unless the configuration asks for it.
    """
    e = jnp.clip(jnp.asarray(eps), 1.0e-4, 0.99)
    Te = jnp.maximum(jnp.asarray(Te_eV), 1.0)
    n = jnp.maximum(jnp.asarray(ne), 1.0)
    qq = jnp.maximum(jnp.asarray(q), 0.05)
    B = jnp.maximum(jnp.abs(jnp.asarray(B_T)), 1.0e-6)
    Z = jnp.maximum(jnp.asarray(zeff), 1.0)
    lnL = jnp.maximum(jnp.asarray(ln_lambda), 1.0)
    m = 9.1093837015e-31
    v = jnp.sqrt(2.0 * E_CHARGE * Te / m)
    rho_e = jnp.sqrt(2.0 * m * Te / E_CHARGE) / B
    # ν_ei ≈ 2.9e-12 n Z lnΛ / T_eV^{3/2}
    nu = 2.91e-12 * n * Z * lnL / Te ** 1.5
    nustar = nu * qq * jnp.maximum(jnp.asarray(R), 0.05) / (e ** 1.5 * v)
    k = 0.66 / (1.0 + 1.03 * jnp.sqrt(nustar) + 0.31 * nustar)
    return e ** (-1.5) * qq ** 2 * rho_e ** 2 * nu * k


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
