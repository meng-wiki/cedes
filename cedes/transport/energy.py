"""Electron and ion energy equations on the uniform ρ_tor mesh.

Unknowns are T_e and T_i on nodes 0…N−1 (eV). Node N is the Dirichlet edge.
Density is given. The discrete balance is the control-volume form in the
temperature-transport plan: backward-Euler capacity and compression work,
implicit conduction and exchange, ohmic heating from the inductive current,
and an explicit toroidal-flux compression term.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax

from cedes.cde.solver import thomas
from cedes.constants import E_CHARGE, PI, TWOPI
from cedes.transport.chi_models import chi_bgb, chi_scaled
from cedes.transport.neoclassical import sauter_sigma, sauter_sigma_profile

A_H = 1.008
A_B = 10.81
M_E = 9.1093837015e-31
M_P = 1.67262192369e-27
# k_ei = 3 (m_e/m_p) e n_e Σ_Z n_e lnΛ / (1.09e16 (T_keV)^{3/2})
_EXCHANGE = 3.0 * M_E / M_P * E_CHARGE / 1.09e16
_BREMS = 5.35e-37


def species(zeff: float, z_imp: float) -> tuple[float, float, float, float]:
    """n_H/n_e, n_B/n_e, n_i/n_e and Σ_Z = Σ n_s Z_s² / (A_s n_e).

    Hydrogen plus one impurity charge state. No deuterium or tritium.
    """
    z = float(z_imp)
    zeff = float(zeff)
    n_h = (z - zeff) / (z - 1.0)
    n_b = (zeff - 1.0) / (z * (z - 1.0))
    n_i = n_h + n_b
    sigma_z = n_h / A_H + n_b * z * z / A_B
    return n_h, n_b, n_i, sigma_z


def alpha_I(zeff: float, z_imp: float) -> float:
    """n_B Z_B² / n_H. Equals 3 for Z_eff = 2.5 and Z = 5."""
    n_h, n_b, _n_i, _s = species(zeff, z_imp)
    return n_b * float(z_imp) ** 2 / n_h


def floor_density(ne, V, frac: float, abs_floor: float = 1.0e17):
    """n^T = max(n, f <n>_V, 10^17). The chord is 0 at ρ = 1; without a floor the last χ vanishes."""
    ne = jnp.asarray(ne)
    dV = jnp.diff(jnp.asarray(V), prepend=0.0)
    mean = jnp.sum(ne * dV) / jnp.maximum(jnp.sum(dV), 1.0e-30)
    level = jnp.maximum(float(frac) * mean, abs_floor)
    return jnp.maximum(ne, level)


def coulomb_log(Te, ne, coeff):
    """Same lnΛ as ``sauter_sigma``: offset − ln(√n / T), floored."""
    c = jnp.asarray(coeff)
    Te = jnp.maximum(jnp.asarray(Te), 1.0)
    ne = jnp.maximum(jnp.asarray(ne), 1.0)
    return jnp.maximum(c[5] - jnp.log(jnp.sqrt(ne) / Te), c[6])


def exchange_coeff(Te, ne, sigma_z, ln_lambda):
    """W m⁻³ eV⁻¹. n in m⁻³, T in eV."""
    Te = jnp.maximum(jnp.asarray(Te), 1.0)
    ne = jnp.maximum(jnp.asarray(ne), 1.0)
    return _EXCHANGE * ne * ne * sigma_z * ln_lambda / (Te / 1000.0) ** 1.5


def bremsstrahlung(Te, ne, zeff):
    """NRL bremsstrahlung in W m⁻³. T in eV, n in m⁻³."""
    return _BREMS * zeff * jnp.asarray(ne) ** 2 * jnp.sqrt(jnp.maximum(jnp.asarray(Te), 1.0) / 1000.0)


def brems_derivative(Te, ne, zeff):
    """∂Q_br/∂T_e. Positive."""
    Te = jnp.maximum(jnp.asarray(Te), 1.0)
    return bremsstrahlung(Te, ne, zeff) / (2.0 * Te)


def line_radiation(Te, ne, n_b, t_table, l_table):
    """n_e n_B L_B(T). ``l_table`` is W m³ so the product is W m⁻³. Returns Q and ∂Q/∂T."""
    Te = jnp.asarray(Te)
    slope = jnp.gradient(jnp.asarray(l_table), jnp.asarray(t_table))
    lz = jnp.interp(Te, t_table, l_table)
    dl = jnp.interp(Te, t_table, slope)
    nb = jnp.asarray(n_b)
    n = jnp.asarray(ne)
    return n * nb * lz, n * nb * dl


def metric_nodes(rho, q, G, Phi_b):
    """V' <|∇ρ|²> = 2 π² q G / (ρ Φ_b), zero on the axis."""
    rho = jnp.asarray(rho)
    return jnp.where(
        rho > 0.0,
        2.0 * PI ** 2 * jnp.asarray(q) * jnp.asarray(G) / (jnp.maximum(rho, 1.0e-30) * jnp.maximum(Phi_b, 1.0e-12)),
        0.0,
    )


def cell_volume(V_half):
    """ΔV_j = V_{j+1/2} − V_{j−1/2}, with V_{−1/2} = 0."""
    V_half = jnp.asarray(V_half)
    left = jnp.concatenate([jnp.zeros(1), V_half[:-1]])
    return V_half - left


def ohmic_density(V, I_ind, sigma, inv_r2):
    """Half-interval Q_OH and the cell power.

    Q matches ``enclosed_ohmic_power``. Cell j receives half of each adjacent
    interval; the outer half of the last interval is not in a cell. Returns
    ``(q_face, P_cell, edge_half)`` and ``sum(P_cell) + edge_half`` is the
    enclosed total.
    """
    dV = jnp.maximum(jnp.diff(jnp.asarray(V)), 1.0e-18)
    jr = TWOPI * jnp.diff(jnp.asarray(I_ind)) / dV
    sig_h = 0.5 * (sigma[:-1] + sigma[1:])
    ir2 = 0.5 * (jnp.asarray(inv_r2)[:-1] + jnp.asarray(inv_r2)[1:])
    q = jr ** 2 / jnp.maximum(sig_h * ir2, 1.0e-30)
    half = 0.5 * q * dV
    power = jnp.concatenate([half[:1], half[:-1] + half[1:]])
    return q, power, half[-1]


def compression_power(rho, V, n, T, beta):
    """Explicit β term, watts in each cell. Zero on the axis.

    B_j = β { (3/2) e [(ρ V' n T)_{j+1/2} − (ρ V' n T)_{j−1/2}]
              + e n_j T_j [(ρ V')_{j+1/2} − (ρ V')_{j−1/2}] }.
    The edge cell uses its own two faces; the outer face sees the boundary value.
    """
    h = rho[1] - rho[0]
    dV = jnp.diff(V)
    rho_f = 0.5 * (rho[:-1] + rho[1:])
    n_f = 0.5 * (n[:-1] + n[1:])
    T_f = 0.5 * (T[:-1] + T[1:])
    r_face = rho_f * dV / h
    s_face = r_face * n_f * T_f
    d_s = s_face[1:] - s_face[:-1]
    d_r = r_face[1:] - r_face[:-1]
    interior = 1.5 * E_CHARGE * d_s + E_CHARGE * n[1:-1] * T[1:-1] * d_r
    return jnp.concatenate([jnp.zeros(1), beta * interior])


def conduction_power(K, T):
    """Cell conduction, watts: K_right (T_j − T_{j+1}) + K_left (T_j − T_{j−1}).

    ``K`` has one entry per face (length N). ``T`` includes the edge node.
    """
    right = K * (T[:-1] - T[1:])
    left_flux = K[:-1] * (T[1:-1] - T[:-2])
    left = jnp.concatenate([jnp.zeros(1), left_flux])
    return right + left


def _bands(K):
    """Scalar tridiagonal of ``conduction_power`` on the unknowns. The last upper entry multiplies T_edge."""
    lower = jnp.concatenate([jnp.zeros(1), -K[:-1]])
    upper = -K
    diag = K + jnp.concatenate([jnp.zeros(1), K[:-1]])
    return lower, diag, upper


def thomas2(lower, diag, upper, rhs):
    """Block-tridiagonal solve. Each block is 2×2; ``lower[0]`` and ``upper[-1]`` are unused."""
    lower = jnp.asarray(lower)
    diag = jnp.asarray(diag)
    upper = jnp.asarray(upper)
    rhs = jnp.asarray(rhs)
    n = diag.shape[0]

    def inv2(m):
        a, b = m[0, 0], m[0, 1]
        c, d = m[1, 0], m[1, 1]
        det = a * d - b * c
        return jnp.array([[d, -b], [-c, a]]) / det

    inv0 = inv2(diag[0])
    c0 = inv0 @ upper[0]
    d0 = inv0 @ rhs[0]

    def fwd(carry, i):
        c_prev, d_prev = carry
        den = diag[i] - lower[i] @ c_prev
        inv = inv2(den)
        c = inv @ upper[i]
        d = inv @ (rhs[i] - lower[i] @ d_prev)
        return (c, d), (c, d)

    _last, cd = lax.scan(fwd, (c0, d0), jnp.arange(1, n))
    c_prime = jnp.concatenate([c0[None, :, :], cd[0]], axis=0)
    d_prime = jnp.concatenate([d0[None, :], cd[1]], axis=0)

    def bwd(y_next, i):
        y = d_prime[i] - c_prime[i] @ y_next
        return y, y

    y_last = d_prime[-1]
    _y, ys = lax.scan(bwd, y_last, jnp.arange(n - 2, -1, -1))
    return jnp.concatenate([jnp.flip(ys, axis=0), y_last[None, :]], axis=0)


def _radiation(Te, ne, n_b, zeff, t_table, l_table, rad_mode: str):
    zeros = jnp.zeros_like(Te)
    if rad_mode == "none":
        return zeros, zeros
    q = bremsstrahlung(Te, ne, zeff)
    qp = brems_derivative(Te, ne, zeff)
    if rad_mode == "brems_line":
        ql, dql = line_radiation(Te, ne, n_b, t_table, l_table)
        q = q + ql
        qp = qp + dql
    return q, qp


def _chi_faces(rho, V, M, Te, ne, Ti, q, R, eps, F, lnL, a_minor, p, chi_e_fixed, chi_i_fixed,
               chi_model: str, neo: bool):
    """``p`` is the traced parameter bundle. Returns χ_e, χ_i on faces."""
    if chi_model == "fixed":
        return chi_e_fixed, chi_i_fixed
    if chi_model == "scaled_shape":
        return chi_scaled(
            rho, V, M, Te, ne, Ti, q, R, eps, F, lnL, p["chi_amp"], p["chi_c"],
            p["c_i"], p["chi_min"], p["chi_max"], p["rho_mix"], p["saw_mult"],
            p["n_h"], p["alpha_i"], neo,
        )
    return chi_bgb(
        rho, V, M, Te, ne, Ti, q, R, eps, F, lnL, a_minor,
        p["c_b"], p["c_gb"], p["alpha_b"], p["alpha_gb"], p["s_edge"],
        p["c_i"], p["chi_min"], p["chi_max"], p["rho_mix"], p["saw_mult"],
        p["n_h"], p["alpha_i"], neo,
    )


def _face_kappa(n_face, chi, M, h):
    return E_CHARGE * n_face * chi * M / h


def _solve_cells(K_e, K_i, K_pc_e, K_pc_i, dV_new, dV_old, n_e, n_i, n_e_old, n_i_old,
                 Te, Ti, Te_time, Ti_time, Te_edge, Ti_edge, dt, theta, time_weight, k_ei, q_rad, q_rad_p,
                 p_oh, B_e, B_i, exchange_scale, ti_mode: str, ti_ratio, conv_rate, conv_factor,
                 src_e=None, src_i=None, with_sources: bool = False):
    """One linearised solve. ``Te`` is the coefficient state; ``Te_time`` is the start of the step."""
    n = K_e.shape[0]
    inv_dt = time_weight / jnp.maximum(dt, 1.0e-12)
    Te_s = Te.at[-1].set(Te_edge)
    Ti_s = Ti.at[-1].set(Ti_edge)
    Te_k = Te_time.at[-1].set(Te_edge)
    Ti_k = Ti_time.at[-1].set(Ti_edge)
    k = exchange_scale * k_ei[:n] * dV_new
    # Positive radiation slope is implicit; a negative slope stays explicit.
    q_imp = jnp.maximum(q_rad_p[:n], 0.0)
    q_exp = jnp.where(q_rad_p[:n] > 0.0, q_rad[:n] - q_rad_p[:n] * Te_s[:n], q_rad[:n])

    def capacity(n_new, n_old):
        a_new = (1.5 * E_CHARGE * dV_new * n_new + E_CHARGE * n_new * (dV_new - dV_old)) * inv_dt
        a_old = 1.5 * E_CHARGE * dV_old * n_old * inv_dt
        return a_new, a_old

    ae, ae_old = capacity(n_e[:n], n_e_old[:n])
    ai, ai_old = capacity(n_i[:n], n_i_old[:n])
    lo_e, di_e, up_e = _bands(theta * K_e + K_pc_e)
    lo_i, di_i, up_i = _bands(theta * K_i + K_pc_i)
    # (1−θ) explicit conduction and the Pereverzev explicit piece.
    rhs_e = (
        p_oh + B_e + ae_old * Te_k[:n]
        - (1.0 - theta) * conduction_power(K_e, Te_k)
        + conduction_power(K_pc_e, Te_s)
        - dV_new * q_exp
    )
    rhs_i = (
        B_i + ai_old * Ti_k[:n]
        - (1.0 - theta) * conduction_power(K_i, Ti_k)
        + conduction_power(K_pc_i, Ti_s)
    )
    if with_sources:
        # src_* is watts in each cell, the same unit as p_oh and B_e.
        rhs_e = rhs_e + src_e
        rhs_i = rhs_i + src_i
    # Move the known edge out of the last upper entry.
    rhs_e = rhs_e.at[-1].add(-(up_e[-1]) * Te_edge)
    rhs_i = rhs_i.at[-1].add(-(up_i[-1]) * Ti_edge)
    up_e = up_e.at[-1].set(0.0)
    up_i = up_i.at[-1].set(0.0)
    # Exchange, temperature difference implicit, coefficient at T*.
    di_e = di_e + ae + theta * k + dV_new * q_imp
    di_i = di_i + ai + theta * k
    rhs_e = rhs_e - (1.0 - theta) * k * (Te_k[:n] - Ti_k[:n])
    rhs_i = rhs_i - (1.0 - theta) * k * (Ti_k[:n] - Te_k[:n])
    rate_e, rate_i = conv_rate[:n], conv_rate[n:]
    rhs_e, lo_e, di_e, up_e = _apply_upwind(rhs_e, lo_e, di_e, up_e, rate_e, conv_factor, Te_edge)
    rhs_i, lo_i, di_i, up_i = _apply_upwind(rhs_i, lo_i, di_i, up_i, rate_i, conv_factor, Ti_edge)
    if ti_mode == "ratio":
        # Ti = r Te, so k (Te − Ti) = k (1 − r) Te and the ion row is not solved.
        di_e = di_e + theta * k * (1.0 - ti_ratio) - theta * k
        rhs_e = rhs_e  # the (1−θ) piece above still uses the starred ion temperature
        te_int = thomas(lo_e, di_e, up_e, rhs_e)
        ti_int = ti_ratio * te_int
    else:
        lower = jnp.zeros((n, 2, 2)).at[:, 0, 0].set(lo_e).at[:, 1, 1].set(lo_i)
        upper = jnp.zeros((n, 2, 2)).at[:, 0, 0].set(up_e).at[:, 1, 1].set(up_i)
        diag = jnp.zeros((n, 2, 2))
        diag = diag.at[:, 0, 0].set(di_e).at[:, 0, 1].set(-theta * k)
        diag = diag.at[:, 1, 0].set(-theta * k).at[:, 1, 1].set(di_i)
        rhs = jnp.stack([rhs_e, rhs_i], axis=1)
        sol = thomas2(lower, diag, upper, rhs)
        te_int, ti_int = sol[:, 0], sol[:, 1]
    return te_int, ti_int


def _apply_upwind(rhs, lower, diag, upper, rate, factor, t_edge):
    coef_here = factor * E_CHARGE * jnp.where(rate >= 0.0, rate, 0.0)
    coef_out = factor * E_CHARGE * jnp.where(rate < 0.0, rate, 0.0)
    diag = diag + coef_here
    upper = upper + coef_out
    diag = diag.at[1:].add(-coef_out[:-1])
    lower = lower.at[1:].add(-coef_here[:-1])
    rhs = rhs.at[-1].add(-coef_out[-1] * t_edge)
    return rhs, lower, diag, upper


def _particle_rate(dV_new, dV_old, n_new, n_old, rho, V, n_beta, dt, beta):
    """Outward particle rate [s⁻¹] through each face, from the continuity statement with no source."""
    n = dV_new.shape[0]
    increase = (dV_new * n_new[:n] - dV_old * n_old[:n]) / jnp.maximum(dt, 1.0e-12)
    h = rho[1] - rho[0]
    dV = jnp.diff(V)
    rho_f = 0.5 * (rho[:-1] + rho[1:])
    n_f = 0.5 * (n_beta[:-1] + n_beta[1:])
    r_face = rho_f * dV / h * n_f
    jump = jnp.concatenate([r_face[:1], r_face[1:] - r_face[:-1]])
    increase = increase - beta * jump
    # Face j is the right face of cell j. The outward rate is minus the particles gained inside it.
    return -jnp.cumsum(increase)


def energy_step(
    rho, V, V_half, q, G, F, inv_r2, R_geo, eps, Phi_b, a_minor, I_ind,
    ne_new, Te_old, Ti_old, ne_old, V_half_old, dt, beta, Te_edge, Ti_edge,
    zeff, sigma_z, n_i_frac, n_b_frac, n_h_frac, alpha_i, coeff, sigma_scale,
    params, q_preset, chi_e_fixed, chi_i_fixed, lz_T, lz_L,
    *,
    n_inner: int, n_sub: int, ti_mode: str, rad_mode: str, chi_model: str,
    resistivity_kind: str, preset_q: bool, conv: bool, neo: bool, freeze_k: bool,
    with_sources: bool = False, profile_species: bool = False,
    q_e_src=None, q_i_src=None, n_i_node=None, sigma_node=None, zeff_node=None, ft_node=None,
):
    """Advance T one frozen geometry. Returns Te, Ti (with the edge), σ(Te), and diagnostics."""
    h = rho[1] - rho[0]
    n = rho.shape[0] - 1
    M = metric_nodes(rho, q, G, Phi_b)
    M_face = 0.5 * (M[:-1] + M[1:])
    V_half_new = V_half
    ne0 = ne_old
    Vh0 = V_half_old
    p = params

    def substep(s, carry):
        Te, Ti, ne_o, Vh_o, res = carry
        w = (s + 1.0) / float(n_sub)
        ne_t = ne0 + w * (ne_new - ne0)
        Vh_t = Vh0 + w * (V_half_new - Vh0)
        dt_s = dt / float(n_sub)

        def inner(i, c):
            Te_s, Ti_s, _res = c
            Te_s = Te_s.at[-1].set(Te_edge)
            Ti_s = Ti_s.at[-1].set(Ti_edge)
            lnL = coulomb_log(Te_s, ne_t, coeff)
            if profile_species:
                sigma = sauter_sigma_profile(
                    Te_s, ne_t, q, R_geo, jnp.maximum(eps, 1.0e-3), sigma_scale, coeff,
                    zeff_node, None if ft_node is None else ft_node,
                )
            else:
                sigma = sauter_sigma(
                    Te_s, ne_t, q, R_geo, jnp.maximum(eps, 1.0e-3), sigma_scale, coeff, kind=resistivity_kind,
                )
            if preset_q:
                q_oh = q_preset
                dV_node = jnp.maximum(jnp.diff(V), 1.0e-18)
                half = 0.5 * q_oh * dV_node
                p_oh = jnp.concatenate([half[:1], half[:-1] + half[1:]])
                edge_half = half[-1]
            else:
                q_oh, p_oh, edge_half = ohmic_density(V, I_ind, sigma, inv_r2)
            chi_e, chi_i = _chi_faces(
                rho, V, M, Te_s, ne_t, Ti_s, q, R_geo, eps, F, lnL, a_minor, p,
                chi_e_fixed, chi_i_fixed, chi_model, neo,
            )
            n_ef = 0.5 * (ne_t[:-1] + ne_t[1:])
            if profile_species:
                n_if = 0.5 * (n_i_node[:-1] + n_i_node[1:])
            else:
                n_if = n_i_frac * n_ef
            K_e = _face_kappa(n_ef, chi_e, M_face, h)
            K_i = _face_kappa(n_if, chi_i, M_face, h)
            K_pc_e = _face_kappa(n_ef, p["pereverzev"], M_face, h)
            K_pc_i = _face_kappa(n_if, p["pereverzev"], M_face, h)
            sig_ex = sigma_node if profile_species else sigma_z
            z_rad = zeff_node if profile_species else zeff
            n_b_rad = n_i_node if profile_species else n_b_frac * ne_t
            if freeze_k:
                ln_k = coulomb_log(Te_old, ne_t, coeff)
                k_ei = exchange_coeff(Te_old, ne_t, sig_ex, ln_k)
            else:
                k_ei = exchange_coeff(Te_s, ne_t, sig_ex, lnL)
            q_rad, q_rp = _radiation(Te_s, ne_t, n_b_rad if not profile_species else n_b_frac * ne_t,
                                     z_rad, lz_T, lz_L, rad_mode)
            dV_new = cell_volume(Vh_t)
            dV_old = cell_volume(Vh_o)
            # Geometric factors use the frozen (new) volume; n and T are the substep's old state.
            if profile_species:
                n_i_o = n_i_node
                n_i_t = n_i_node
            else:
                n_i_o = n_i_frac * ne_o
                n_i_t = n_i_frac * ne_t
            B_e = compression_power(rho, V, ne_o, Te, beta) * p["beta_use"]
            B_i = compression_power(rho, V, n_i_o, Ti, beta) * p["beta_use"]
            rate_e = jnp.zeros_like(K_e)
            rate_i = rate_e
            if conv:
                rate_e = _particle_rate(dV_new, dV_old, ne_t, ne_o, rho, V, ne_o, dt_s, beta * p["beta_use"])
                rate_i = n_i_frac * _particle_rate(
                    dV_new, dV_old, ne_t, ne_o, rho, V, ne_o, dt_s, beta * p["beta_use"],
                )
            te_i, ti_i = _solve_cells(
                K_e, K_i, K_pc_e, K_pc_i, dV_new, dV_old, ne_t, n_i_t, ne_o, n_i_o,
                Te_s, Ti_s, Te, Ti, Te_edge, Ti_edge, dt_s, p["theta"], p["time_weight"], k_ei, q_rad, q_rp,
                p_oh, B_e, B_i, p["exchange_scale"], ti_mode, p["ti_ratio"],
                jnp.concatenate([rate_e, rate_i]), p["conv_factor"] if conv else 0.0,
                src_e=None if not with_sources else q_e_src * dV_new,
                src_i=None if not with_sources else q_i_src * dV_new,
                with_sources=with_sources,
            )
            te_f = jnp.maximum(te_i, p["floor"])
            ti_f = jnp.maximum(ti_i, p["floor"])
            Te_n = jnp.concatenate([te_f, jnp.array([Te_edge])])
            Ti_n = jnp.concatenate([ti_f, jnp.array([Ti_edge])])
            res_e = jnp.max(jnp.abs(Te_n[:n] - Te_s[:n]) / jnp.maximum(Te_n[:n], 1.0))
            res_i = jnp.max(jnp.abs(Ti_n[:n] - Ti_s[:n]) / jnp.maximum(Ti_n[:n], 1.0))
            # Diagnostics of this linearisation, overwritten by later inner iterations.
            Ke_phys = _face_kappa(n_ef, chi_e, M_face, h)
            Ki_phys = _face_kappa(n_if, chi_i, M_face, h)
            p_edge = (
                (Ke_phys[-1] + K_pc_e[-1]) * (Te_n[-2] - Te_edge) - K_pc_e[-1] * (Te_s[-2] - Te_edge)
                + (Ki_phys[-1] + K_pc_i[-1]) * (Ti_n[-2] - Ti_edge) - K_pc_i[-1] * (Ti_s[-2] - Ti_edge)
            )
            p_ei = jnp.sum(k_ei[:n] * (Te_n[:n] - Ti_n[:n]) * dV_new)
            q_imp = jnp.maximum(q_rp[:n], 0.0)
            q_exp = jnp.where(q_rp[:n] > 0.0, q_rad[:n] - q_rp[:n] * Te_s[:n], q_rad[:n])
            p_rad = jnp.sum((q_exp + q_imp * Te_n[:n]) * dV_new)
            info = {
                "p_oh": jnp.sum(p_oh), "p_oh_full": jnp.sum(p_oh) + edge_half, "p_ei": p_ei,
                "p_rad": p_rad, "p_edge": p_edge, "temp_res": jnp.maximum(res_e, res_i),
                "chi_e": chi_e, "chi_i": chi_i, "q_oh": q_oh, "sigma": sigma,
                "chi_e_mid": jnp.interp(0.5, 0.5 * (rho[:-1] + rho[1:]), chi_e),
                "chi_i_mid": jnp.interp(0.5, 0.5 * (rho[:-1] + rho[1:]), chi_i),
            }
            return Te_n, Ti_n, info

        Te, Ti, info = lax.fori_loop(0, n_inner, inner, (Te, Ti, _empty_info(rho)))
        return Te, Ti, ne_t, Vh_t, info

    Te, Ti, _ne, _Vh, info = lax.fori_loop(
        0, n_sub, substep, (Te_old, Ti_old, ne_old, V_half_old, _empty_info(rho)),
    )
    return Te, Ti, info["sigma"], info


def _empty_info(rho):
    zf = jnp.zeros(rho.shape[0] - 1)
    return {
        "p_oh": jnp.array(0.0), "p_oh_full": jnp.array(0.0), "p_ei": jnp.array(0.0),
        "p_rad": jnp.array(0.0), "p_edge": jnp.array(0.0), "temp_res": jnp.array(0.0),
        "chi_e": zf, "chi_i": zf, "q_oh": zf, "sigma": jnp.zeros_like(rho),
        "chi_e_mid": jnp.array(0.0), "chi_i_mid": jnp.array(0.0),
    }


def _pack(p: dict) -> dict:
    """Traced scalars. Boolean structure stays in the static arguments."""
    def f(name, default=0.0):
        return jnp.asarray(p.get(name, default), dtype=jnp.float64)
    return {
        "c_b": f("c_b", 1.0), "c_gb": f("c_gb", 1.0), "alpha_b": f("alpha_b", 8.0e-5),
        "alpha_gb": f("alpha_gb", 3.5e-2), "s_edge": f("s_edge", 1.0), "c_i": f("c_i", 1.0),
        "chi_min": f("chi_min", 0.1), "chi_max": f("chi_max", 100.0), "saw_mult": f("saw_mult", 1.0),
        "rho_mix": f("rho_mix", 0.0), "neo": f("neo", 1.0), "chi_amp": f("chi_amp", 1.0),
        "chi_c": f("chi_c", 0.0), "pereverzev": f("pereverzev", 0.0), "theta": f("theta", 1.0),
        "time_weight": f("time_weight", 1.0), "exchange_scale": f("exchange_scale", 1.0),
        "freeze_k": f("freeze_k", 0.0), "beta_use": f("beta_use", 1.0), "floor": f("floor", 5.0),
        "ti_ratio": f("ti_ratio", 0.6), "conv_factor": f("conv_factor", 2.5),
        "n_h": f("n_h", 0.625), "alpha_i": f("alpha_i", 3.0),
    }


_energy_step = jax.jit(
    energy_step,
    static_argnames=(
        "n_inner", "n_sub", "ti_mode", "rad_mode", "chi_model", "resistivity_kind",
        "preset_q", "conv", "neo", "freeze_k", "with_sources", "profile_species",
    ),
)


def run_energy(
    rho, V, V_half, q, G, F, inv_r2, R_geo, eps, Phi_b, a_minor, I_ind,
    ne_new, Te_old, Ti_old, ne_old, V_half_old, dt, beta, Te_edge, Ti_edge,
    zeff, z_imp, coeff, sigma_scale, settings: dict, *,
    preset_q=None, chi_e_fixed=None, chi_i_fixed=None, lz_T=None, lz_L=None,
    time_weight: float = 1.0, exchange_scale: float = 1.0, freeze_k: bool = False,
    beta_on: bool = True, n_inner: int | None = None, n_sub: int | None = None,
    ti_mode: str | None = None, rad_mode: str | None = None, chi_model: str | None = None,
    conv: bool | None = None, resistivity_kind: str = "sauter",
    q_e_src=None, q_i_src=None, n_i_node=None, sigma_node=None, zeff_node=None, ft_node=None,
):
    """Host wrapper. Arrays in, numpy arrays out."""
    import numpy as np
    n_h, n_b, n_i, sigma_z = species(zeff, z_imp)
    rho_a = np.asarray(rho, dtype=np.float64)
    n = rho_a.shape[0] - 1
    zeros_f = np.zeros(n, dtype=np.float64)
    params = _pack({
        **settings,
        "time_weight": time_weight,
        "exchange_scale": exchange_scale,
        "freeze_k": 1.0 if freeze_k else 0.0,
        "beta_use": 1.0 if beta_on else 0.0,
        "n_h": n_h,
        "alpha_i": alpha_I(zeff, z_imp),
        "neo": 1.0 if settings.get("neo", True) else 0.0,
        "floor": settings.get("floor_eV", settings.get("floor", 5.0)),
        "ti_ratio": settings.get("ti_ratio", settings.get("ti_over_te", 0.6)),
        "pereverzev": settings.get("pereverzev", 0.0),
        "theta": settings.get("theta", 1.0),
        "conv_factor": settings.get("conv_factor", 2.5),
        "chi_amp": settings.get("chi_amp", 1.0),
        "chi_c": settings.get("chi_c", 0.0),
        "rho_mix": settings.get("rho_mix", 0.0),
    })
    if lz_T is None:
        lz_T = np.zeros(2)
        lz_L = np.zeros(2)
    Te, Ti, sigma, info = _energy_step(
        jnp.asarray(rho_a), jnp.asarray(V), jnp.asarray(V_half), jnp.asarray(q), jnp.asarray(G),
        jnp.asarray(F), jnp.asarray(inv_r2), jnp.asarray(R_geo), jnp.asarray(eps),
        float(Phi_b), float(a_minor), jnp.asarray(I_ind),
        jnp.asarray(ne_new), jnp.asarray(Te_old), jnp.asarray(Ti_old), jnp.asarray(ne_old),
        jnp.asarray(V_half_old), float(dt), float(beta), float(Te_edge), float(Ti_edge),
        float(zeff), float(sigma_z), float(n_i), float(n_b), float(n_h), float(alpha_I(zeff, z_imp)),
        jnp.asarray(coeff), float(sigma_scale), params,
        jnp.asarray(zeros_f if preset_q is None else preset_q),
        jnp.asarray(zeros_f if chi_e_fixed is None else chi_e_fixed),
        jnp.asarray(zeros_f if chi_i_fixed is None else chi_i_fixed),
        jnp.asarray(lz_T), jnp.asarray(lz_L),
        n_inner=int(n_inner if n_inner is not None else settings.get("n_inner", 3)),
        n_sub=int(n_sub if n_sub is not None else settings.get("n_sub", 1)),
        ti_mode=str(ti_mode or settings.get("ti", "evolve")),
        rad_mode=str(rad_mode or settings.get("radiation", "brems")),
        chi_model=str(chi_model or settings.get("chi_model", "bgb")),
        resistivity_kind=str(resistivity_kind),
        preset_q=bool(preset_q is not None),
        conv=bool(settings.get("conv", False) if conv is None else conv),
        neo=bool(settings.get("neo", True)),
        freeze_k=bool(freeze_k),
        with_sources=q_e_src is not None,
        profile_species=zeff_node is not None,
        q_e_src=jnp.zeros(n) if q_e_src is None else jnp.asarray(q_e_src),
        q_i_src=jnp.zeros(n) if q_i_src is None else jnp.asarray(q_i_src),
        n_i_node=jnp.zeros(n + 1) if n_i_node is None else jnp.asarray(n_i_node),
        sigma_node=jnp.zeros(n + 1) if sigma_node is None else jnp.asarray(sigma_node),
        zeff_node=jnp.zeros(n + 1) if zeff_node is None else jnp.asarray(zeff_node),
        ft_node=jnp.zeros(n + 1) if ft_node is None else jnp.asarray(ft_node),
    )
    out = {k: np.asarray(v) for k, v in info.items()}
    return np.asarray(Te), np.asarray(Ti), np.asarray(sigma), out


def steady_init(
    rho, V, V_half, q, G, F, inv_r2, R_geo, eps, Phi_b, a_minor, I_ind, ne,
    Te_edge, Ti_edge, zeff, z_imp, coeff, sigma_scale, settings: dict, *,
    Te_guess=None, max_iter: int = 40, relax: float = 0.5, tol: float = 1.0e-4,
    resistivity_kind: str = "sauter",
):
    """Damped Picard of the steady balance. Returns Te, Ti, sigma, converged, iterations."""
    import numpy as np
    rho_a = np.asarray(rho, dtype=np.float64)
    if Te_guess is None:
        Te = float(Te_edge) + 400.0 * (1.0 - rho_a ** 2)
    else:
        Te = np.asarray(Te_guess, dtype=np.float64).copy()
    Te[-1] = float(Te_edge)
    Ti = 0.6 * Te
    Ti[-1] = float(Ti_edge)
    sigma = np.ones_like(rho_a)
    res = 1.0
    it = 0
    ne_a = np.asarray(ne, dtype=np.float64)
    Vh = np.asarray(V_half, dtype=np.float64)
    for it in range(1, max_iter + 1):
        Te_s, Ti_s, sigma, _info = run_energy(
            rho, V, V_half, q, G, F, inv_r2, R_geo, eps, Phi_b, a_minor, I_ind,
            ne_a, Te, Ti, ne_a, Vh, 1.0, 0.0, Te_edge, Ti_edge, zeff, z_imp, coeff, sigma_scale,
            settings, time_weight=0.0, beta_on=False, n_inner=1, n_sub=1, resistivity_kind=resistivity_kind,
        )
        Te_n = np.maximum((1.0 - relax) * Te + relax * Te_s, float(settings.get("floor_eV", 5.0)))
        Ti_n = np.maximum((1.0 - relax) * Ti + relax * Ti_s, float(settings.get("floor_eV", 5.0)))
        Te_n[-1] = float(Te_edge)
        Ti_n[-1] = float(Ti_edge)
        res = float(np.max(np.abs(Te_n - Te) / np.maximum(Te_n, 1.0)))
        Te, Ti = Te_n, Ti_n
        if res < tol:
            break
    return Te, Ti, sigma, bool(res < tol), int(it)
