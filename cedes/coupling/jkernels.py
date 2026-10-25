"""JAX twins of the numpy pieces of one discharge step.

Formulas are copied from the host functions. PCHIP slopes are ``slopes_fc``
(the Fritsch–Carlson form of ``_slopes_np``), not ``_slopes_jax``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from cedes.constants import E_CHARGE, MU0, PI, TWOPI
from cedes.equilibrium.profiles import N_S, eval_fc, resample_jax, slopes_fc

N_KNOT = 17
N_FINE = 4001
N_LEVEL = 1201
M_AND = 4


def pad_knots(kr, ky, n: int = N_KNOT):
    """Pad knots with ρ>1 copies of the edge value so ``jnp.interp`` stays strictly increasing.

    Points with ρ≤1 never land on a pad. The pad slope is zero because the value
    equals the edge knot.
    """
    import numpy as np
    kr = np.asarray(kr, dtype=np.float64).ravel()
    ky = np.asarray(ky, dtype=np.float64).ravel()
    if kr.size < 2 or kr.size > n:
        raise ValueError(f"knot count {kr.size} is outside 2..{n}")
    if np.any(np.diff(kr) <= 1e-12):
        raise AssertionError("Thomson knots are not strictly increasing")
    out_r = np.empty(n, dtype=np.float64)
    out_y = np.empty(n, dtype=np.float64)
    m = int(kr.size)
    out_r[:m] = kr
    out_y[:m] = ky
    edge = float(ky[-1])
    for k in range(m, n):
        out_r[k] = 1.0 + (k - m + 1) * 1.0e-3
        out_y[k] = edge
    return out_r, out_y


def on_rho_knots(rho, kr, ky):
    """Piecewise-linear profile and d/dρ. Flat inside the first knot, matching ``ChordProfiles.on_rho``."""
    rho = jnp.asarray(rho, dtype=jnp.float64)
    kr = jnp.asarray(kr, dtype=jnp.float64)
    ky = jnp.asarray(ky, dtype=jnp.float64)
    y = jnp.interp(rho, kr, ky)
    y = jnp.where(rho < kr[0], ky[0], y)
    dkr = jnp.diff(kr)
    slopes = jnp.where(dkr > 1.0e-12, jnp.diff(ky) / dkr, 0.0)
    idx = jnp.clip(jnp.searchsorted(kr, rho, side="right") - 1, 0, slopes.size - 1)
    d = slopes[idx]
    d = jnp.where((rho <= kr[0]) | (rho >= kr[-1]), 0.0, d)
    # Pads sit past ρ=1 with the edge value, so the segment that contains ρ=1 has slope 0,
    # which is what the unpadded chord does by the ``rho >= kr[-1]`` cut.
    return y, d


def gs_pprime(dp, rho, s_nodes, t_ms, q, Phi_b, s_geo, sign_ip, t0_ms, blend_ms, s_ck, pprime_ck):
    Phi = jnp.maximum(Phi_b, 1e-12)
    grad = jnp.where(rho > 0.0, -sign_ip * dp * PI * q / (rho * Phi), 0.0)
    grad = grad.at[0].set(grad[1])
    p_kin = resample_jax(s_geo, grad, s_nodes)
    w = jnp.clip((t_ms - t0_ms) / jnp.maximum(blend_ms, 1e-6), 0.0, 1.0)
    p_ck = resample_jax(s_ck, pprime_ck, s_nodes)
    return (1.0 - w) * p_ck + w * p_kin, p_kin, w


def kinetic_ts(rho, s_nodes, s_geo, q, Phi_b, t_ms, te_kr, te_ky, ne_kr, ne_ky, s_ck, pprime_ck,
               sign_ip, t0_ms, knobs_blend, te_scale, te_offset, ne_scale, ne_offset,
               te_edge, ti_over_te, zeff, z_imp, rho_ts):
    """``_kinetic_ts_interp`` from knots that the host built once this step."""
    Te, dTe = on_rho_knots(rho, te_kr, te_ky)
    ne, dne = on_rho_knots(rho, ne_kr, ne_ky)
    Te = te_scale * Te + te_offset
    dTe = te_scale * dTe
    ne = ne_scale * ne + ne_offset
    dne = ne_scale * dne
    ne_floor = 1.0e17
    dTe = jnp.where(Te > te_edge, dTe, 0.0)
    dne = jnp.where(ne > ne_floor, dne, 0.0)
    Te = jnp.maximum(Te, te_edge)
    ne = jnp.maximum(ne, ne_floor)
    z = z_imp
    ni = (z - zeff) / (z - 1.0)
    nz = (zeff - 1.0) / (z * (z - 1.0))
    factor = 1.0 + ti_over_te * (ni + nz)
    dp = E_CHARGE * factor * (dne * Te + ne * dTe)
    pprime, p_kin, w = gs_pprime(
        dp, rho, s_nodes, t_ms, q, Phi_b, s_geo, sign_ip, t0_ms, knobs_blend, s_ck, pprime_ck)
    return {
        "Te": Te, "ne": ne, "pprime": pprime, "te0": Te[0], "ne0": ne[0],
        "Te_ts": jnp.interp(rho_ts, rho, Te), "ne_ts": jnp.interp(rho_ts, rho, ne),
        "factor": factor, "blend": w,
    }


def _chi_shape(rho, c):
    return jnp.maximum(1.0 + c * rho ** 2, 0.05)


def _mixing(rho, rho_mix, factor):
    width = 0.03
    raw = 1.0 + (factor - 1.0) * 0.5 * (1.0 - jnp.tanh((rho - rho_mix) / width))
    return jnp.where((rho_mix <= 0.0) | (factor == 1.0), jnp.ones_like(rho), raw)


def ohmic_arrays(rho, V, I_enc, sigma, inv_r2, q, G, Phi_b, ne, chi_c, f_rad, rho_mix, chi_mix, i_ni_enc, p_aux):
    """``ohmic_shape`` without the Python ``None`` branches. Pass zeros to switch a term off."""
    I_ind = jnp.abs(I_enc) - i_ni_enc
    dV = jnp.maximum(jnp.diff(V), 1e-18)
    jr = TWOPI * jnp.diff(I_ind) / dV
    sig_h = 0.5 * (sigma[1:] + sigma[:-1])
    ir2_h = 0.5 * (inv_r2[1:] + inv_r2[:-1])
    q_oh = jr ** 2 / jnp.maximum(sig_h * ir2_h, 1e-30)
    p_enc = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), jnp.cumsum(q_oh * dV)])
    g = _chi_shape(rho, chi_c) * _mixing(rho, rho_mix, chi_mix)
    metric = jnp.where(rho > 0.0, 2.0 * PI ** 2 * q * G / (rho * jnp.maximum(Phi_b, 1e-12)), 0.0)
    p_heat = p_enc + p_aux
    den = E_CHARGE * jnp.maximum(ne, 1.0) * g * metric
    integrand = jnp.where(rho > 0.0, (1.0 - f_rad) * p_heat / jnp.maximum(den, 1e-300), 0.0)
    seg = 0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(rho)
    theta = jnp.concatenate([jnp.cumsum(seg[::-1])[::-1], jnp.zeros(1, dtype=jnp.float64)])
    return theta, -integrand, p_enc, p_enc[-1]


def normalised(theta):
    return theta / jnp.maximum(theta[0], 1e-300)


def relax(f_old, f_new, dt_ms, tau_ms, has_old):
    w = 1.0 - jnp.exp(-dt_ms / jnp.maximum(tau_ms, 1e-30))
    lagged = f_old + w * (f_new - f_old)
    return jnp.where((~has_old) | (tau_ms <= 0.0), f_new, lagged)


def chi_amplitude(theta, rho, rho_ts, te_ts, te_edge):
    th = jnp.interp(rho_ts, rho, theta)
    return th / jnp.maximum(te_ts - te_edge, 1e-6)


def peaking(rho, V, te):
    del rho
    dV = jnp.diff(V, prepend=0.0)
    avg = jnp.sum(te * dV) / jnp.maximum(jnp.sum(dV), 1e-18)
    return te[0] / jnp.maximum(avg, 1e-12)


def shape_of_lcfs(R, Z, R_A, Z_A):
    del R_A, Z_A
    R_in = jnp.min(R)
    R_out = jnp.max(R)
    Z_min = jnp.min(Z)
    Z_max = jnp.max(Z)
    a = 0.5 * (R_out - R_in)
    R_geo = 0.5 * (R_in + R_out)
    kappa = (Z_max - Z_min) / jnp.maximum(R_out - R_in, 1e-8)
    Ru = R[jnp.argmax(Z)]
    Rl = R[jnp.argmin(Z)]
    return {
        "a": a, "R_geo": R_geo, "kappa": kappa,
        "delta_u": (R_geo - Ru) / jnp.maximum(a, 1e-8),
        "delta_l": (R_geo - Rl) / jnp.maximum(a, 1e-8),
        "R_in": R_in, "R_out": R_out, "Z_min": Z_min, "Z_max": Z_max,
    }


def beta_poloidal(p_avg, length, Ip):
    return 2.0 * MU0 * p_avg * length ** 2 / (MU0 * Ip) ** 2


def internal_inductance(bp2_avg, bp2_integral, length, Ip, R_A, R_geo):
    ba2 = (MU0 * jnp.abs(Ip) / jnp.maximum(length, 1e-8)) ** 2
    li1 = bp2_avg / jnp.maximum(ba2, 1e-18)
    den = (MU0 * Ip) ** 2
    li2 = 2.0 * bp2_integral / jnp.maximum(den * jnp.abs(R_A), 1e-18)
    li3 = 2.0 * bp2_integral / jnp.maximum(den * jnp.abs(R_geo), 1e-18)
    return li1, li2, li3


def shaped_enclosed(enc_shape, I):
    y = jnp.asarray(enc_shape, dtype=jnp.float64)
    d = jnp.diff(y, prepend=0.0)
    span = y[-1] - y[0]
    scaled = I * (y - y[0]) / jnp.maximum(span, 1e-300)
    dpos = jnp.maximum(d, 0.0)
    mixed = I * jnp.cumsum(dpos) / jnp.maximum(jnp.sum(dpos), 1e-300)
    return jnp.where(jnp.all(d >= 0.0), scaled, mixed)


def _edge_dI(rho, enc):
    edges = jnp.concatenate([jnp.zeros(1), 0.5 * (rho[1:] + rho[:-1]), jnp.ones(1)])
    return jnp.diff(jnp.interp(edges, rho, enc))


def shaped_source(rho, F, enc_shape, I):
    enc = shaped_enclosed(enc_shape, I)
    dI = _edge_dI(rho, enc)
    return dI / jnp.where(jnp.abs(F) > 1e-8, F, 1e-8)


def area_fraction(V, R_geo):
    R = jnp.maximum(R_geo, 1e-6)
    S = jnp.maximum.accumulate(jnp.maximum(V / (TWOPI * R), 0.0))
    return S / jnp.maximum(S[-1], 1e-30)


def poloidal_area(V, R_geo):
    return V[-1] / (TWOPI * jnp.maximum(R_geo[-1], 1e-6))


def uniform_source(rho, F, V, R_geo, I):
    edges = jnp.concatenate([jnp.zeros(1), 0.5 * (rho[1:] + rho[:-1]), jnp.ones(1)])
    frac = area_fraction(V, R_geo)
    dI = I * jnp.diff(jnp.interp(edges, rho, frac))
    return dI / jnp.where(jnp.abs(F) > 1e-8, F, 1e-8)


def gaussian_pair(rho, F, I, rho0, width):
    fine = jnp.linspace(0.0, 1.0, 2001)
    dens = jnp.exp(-0.5 * ((fine - rho0) / jnp.maximum(width, 1e-3)) ** 2)
    cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (dens[1:] + dens[:-1]) * jnp.diff(fine))])
    cum = cum / jnp.maximum(cum[-1], 1e-300)
    enc = I * jnp.interp(rho, fine, cum)
    edges = jnp.concatenate([jnp.zeros(1), 0.5 * (rho[1:] + rho[:-1]), jnp.ones(1)])
    dI = I * jnp.diff(jnp.interp(edges, fine, cum))
    src = dI / jnp.where(jnp.abs(F) > 1e-8, F, 1e-8)
    return enc, src


def sigma_pair(rho, F, V, R_geo, sigma, I):
    f = area_fraction(V, R_geo)
    dS = jnp.diff(f, prepend=0.0)
    w = jnp.maximum(sigma, 0.0) * dS
    enc = I * jnp.cumsum(w) / jnp.maximum(jnp.sum(w), 1e-300)
    dI = _edge_dI(rho, enc)
    return enc, dI / jnp.where(jnp.abs(F) > 1e-8, F, 1e-8)


def ff_blend(ff_cde, s, ff_ck_s, w, t_next, t_h, hold, ff_hold_s):
    """2D FF' blend, then the 20 ms negative-edge clip. ``hold`` forces the frozen shape."""
    w_use = jnp.where(hold, 0.0, w)
    src = jnp.where(hold, ff_hold_s, ff_ck_s)
    blended = (1.0 - w_use) * src + w_use * ff_cde
    ff = jnp.where(w_use >= 1.0, ff_cde, blended)
    clip = jnp.isfinite(t_h) & (t_next < t_h + 20.0)
    return jnp.where(clip & (s > 0.8) & (ff < 0.0), 0.0, ff)


def ip_boundary(a0, a1, u_b, delta, in_window, i_target, w):
    ub_out = u_b + delta
    a0_out = a0 + a1 * delta
    a0_in = (1.0 - w) * (a0 + a1 * delta) + w * i_target
    a1_in = (1.0 - w) * a1
    ub_in = (1.0 - w) * (u_b + delta) + w * (i_target - a0) / jnp.where(jnp.abs(a1) < 1e-8, 1.0, a1)
    a0p = jnp.where(in_window, a0_in, a0_out)
    a1p = jnp.where(in_window, a1_in, a1)
    ub1 = jnp.where(in_window, ub_in, ub_out)
    return a0p, a1p, ub1, ub1 - u_b


def vs_full(Z_A, p):
    """``vs_voltage`` from the ``law`` vector. Returns (voltage including kick, pid array)."""
    active, z_ref, dead, kp, ki, kd, sign, vmax = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
    alpha, dt_ms, use_deriv = p[8], p[9], p[10]
    slew_lo, slew_hi = p[11], p[12]
    integral, error, deriv0, extra = p[13], p[14], p[15], p[16]
    e = z_ref - Z_A
    e = jnp.where(jnp.abs(e) < dead, 0.0, e)
    dt = jnp.where(dt_ms > 0.0, dt_ms, 1.0)
    deriv = jnp.where(use_deriv > 0.5, deriv0 + alpha * ((e - error) / dt - deriv0), 0.0)
    integ_new = integral + e * dt_ms * 1.0e-3
    raw = sign * (kp * e + ki * integ_new + kd * deriv)
    hold = ((raw > vmax) & (sign * e > 0.0)) | ((raw < -vmax) & (sign * e < 0.0))
    integ = jnp.where(hold, integral, integ_new)
    v = sign * (kp * e + ki * integ + kd * deriv)
    v = jnp.clip(v, -vmax, vmax)
    v = jnp.clip(v, slew_lo, slew_hi)
    lim = vmax / jnp.maximum(jnp.abs(ki), 1e-30)
    integ = jnp.where(ki != 0.0, jnp.clip(integ, -lim, lim), integ)
    on = active > 0.5
    voltage = jnp.where(on, v + extra, 0.0)
    pid = jnp.where(on, jnp.array([integ, e, deriv, v, 0.0]), jnp.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    return voltage, pid


def q_half(rho, u, Phi_b):
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])
    grad = jnp.abs(jnp.diff(u)) / h
    return rho_h, rho_h * Phi_b / (jnp.pi * jnp.maximum(grad, 1e-300))


def mixing_radius(rho_h, q, level):
    below = q < level
    idx = jnp.arange(q.size)
    k = jnp.max(jnp.where(below, idx, 0))
    last = k >= q.size - 1
    k1 = jnp.minimum(k + 1, q.size - 1)
    q0, q1 = q[k], q[k1]
    w = jnp.where(q1 != q0, (level - q0) / (q1 - q0), 0.0)
    r = jnp.where(last, rho_h[-1], rho_h[k] + w * (rho_h[k1] - rho_h[k]))
    return jnp.where(jnp.any(below), r, 0.0)


def shear_at_q1(rho_h, q):
    r1 = mixing_radius(rho_h, q, 1.0)
    dq = jnp.gradient(q, rho_h)
    return jnp.where(r1 <= 0.0, 0.0, r1 * jnp.interp(r1, rho_h, dq))


def flatten_profile(f, V, rho, rho_mix, width=0.02):
    dV = jnp.diff(V, prepend=0.0)
    w = 0.5 * (1.0 - jnp.tanh((rho - rho_mix) / width))
    A = jnp.sum(w * f * dV) / jnp.maximum(jnp.sum(w * dV), 1e-300)
    mixed = (1.0 - w) * f + w * A
    return jnp.where(rho_mix <= 0.0, f, mixed)


def clamp_u(rho, u, Phi_b, q_thr, q_after):
    rho_h, q = q_half(rho, u, Phi_b)
    rmix = mixing_radius(rho_h, q, q_after)
    h = rho[1] - rho[0]
    d = jnp.diff(u) / h
    inside = (rho_h < rmix) & (q < q_after)
    d_new = jnp.where(inside, d * q / jnp.maximum(q_after, 1e-30), d)
    idx = jnp.arange(d.size)
    k_last = jnp.max(jnp.where(inside, idx, -1))
    k_out = k_last + 1
    trigger = (q[0] < q_thr) & (rmix > 0.0) & (k_last >= 0)

    def step(u_above, j):
        uj = jnp.where(j < k_out, u_above - d_new[j] * h, u[j])
        return uj, uj

    _c, us = lax.scan(step, u[-1], jnp.arange(u.size - 2, -1, -1))
    u_new = jnp.concatenate([us[::-1], u[-1:]])
    return jnp.where(trigger, u_new, u), rmix, trigger


def kadomtsev_u(rho, u, Phi_b, q_thr, rho1_min, s_crit):
    """Kadomtsev complete reconnection. PCHIP slopes match ``_slopes_np`` / scipy's rule."""
    rho_h, q = q_half(rho, u, Phi_b)
    r1_mesh = mixing_radius(rho_h, q, 1.0)
    s1 = shear_at_q1(rho_h, q)
    sign = jnp.where(u[-1] >= u[0], 1.0, -1.0)
    psi = sign * u
    fine = jnp.linspace(0.0, 1.0, N_FINE)
    psi_f = eval_fc(fine, rho, psi, slopes_fc(rho, psi))
    chi = psi_f - Phi_b * fine ** 2 / (2.0 * jnp.pi)
    h = rho[1] - rho[0]
    i1 = jnp.argmax(jnp.where(fine <= r1_mesh + h, chi, -jnp.inf))
    rho1 = fine[i1]
    chi0 = chi[0]
    after = (jnp.arange(N_FINE) >= i1) & (chi <= chi0)
    j = jnp.min(jnp.where(after, jnp.arange(N_FINE), N_FINE - 1))
    has_below = jnp.any(after)
    j_m = jnp.maximum(j, 1)
    rmix = jnp.interp(chi0, jnp.array([chi[j_m], chi[j_m - 1]]), jnp.array([fine[j_m], fine[j_m - 1]]))
    idx = jnp.arange(N_FINE)
    acc = jnp.maximum.accumulate(jnp.where(idx <= i1, chi, -1.0e300))
    xp_in = jnp.where(idx <= i1, acc, acc[i1] + (idx - i1).astype(jnp.float64))
    fp_in = jnp.where(idx <= i1, fine, fine[i1])
    # Outward running minimum from i1 through j, stored backwards so xp increases.
    def omin(carry, i):
        cmin = jnp.where(i < i1, chi[i1], jnp.where(i == i1, chi[i], jnp.minimum(carry, chi[i])))
        return cmin, cmin

    _c, outer = lax.scan(omin, chi[0], idx)
    m = j - i1 + 1
    ks = jnp.arange(N_FINE)
    src = jnp.clip(j - ks, 0, N_FINE - 1)
    gathered = outer[src]
    xp_out = jnp.where(ks < m, gathered, gathered[0] + ks.astype(jnp.float64))
    fp_out = jnp.where(ks < m, fine[src], fine[i1])
    levels = jnp.linspace(chi[i1], chi0, N_LEVEL)
    rho_a = jnp.interp(levels, xp_in, fp_in)
    rho_b = jnp.interp(levels, xp_out, fp_out)
    area = jnp.maximum.accumulate(jnp.maximum(rho_b ** 2 - rho_a ** 2, 0.0))
    area = area.at[-1].set(rmix ** 2)
    c = jnp.interp(rho ** 2, area, levels)
    psi_new = jnp.where(rho < rmix, c + Phi_b * rho ** 2 / (2.0 * jnp.pi), psi)
    u_rec = sign * psi_new
    u_cl, _rm, _tr = clamp_u(rho, u_rec, Phi_b, jnp.float64(jnp.inf), 1.0)
    ok = (q[0] < q_thr) & ~((s_crit > 0.0) & (s1 < s_crit)) & (i1 > 0) & (rho1 >= rho1_min) & has_below & (j > 0)
    u_out = jnp.where(ok, u_cl, u)
    rho_q1 = jnp.where(q[0] >= q_thr, 0.0, jnp.where((s_crit > 0.0) & (s1 < s_crit), r1_mesh, rho1))
    rho_mix = jnp.where(ok, rmix, 0.0)
    return u_out, rho_mix, rho_q1, ok, s1


def anderson_init(n, m=M_AND):
    z = jnp.zeros((m, n), dtype=jnp.float64)
    return {
        "dF": z, "dG": z, "n": jnp.int32(0),
        "f_prev": jnp.zeros((n,), dtype=jnp.float64),
        "g_prev": jnp.zeros((n,), dtype=jnp.float64),
        "has_prev": jnp.bool_(False),
        "best": jnp.float64(jnp.inf),
        "n_restart": jnp.int32(0),
    }


def anderson_reset(hist):
    z = jnp.zeros_like(hist["dF"])
    return {**hist, "dF": z, "dG": z, "n": jnp.int32(0), "has_prev": jnp.bool_(False)}


def _push(buf, col, n, do):
    m = buf.shape[0]
    shifted = jnp.concatenate([buf[1:], col[None, :]], axis=0)
    placed = buf.at[jnp.clip(n, 0, m - 1)].set(col)
    full = n >= m
    out = jnp.where(do & full, shifted, jnp.where(do, placed, buf))
    n2 = jnp.where(do, jnp.where(full, jnp.int32(m), n + jnp.int32(1)), n)
    return out, n2


def _lstsq_k(k, dF, dG, f, gx, beta, cond_max):
    F = dF[:k].T
    G = dG[:k].T
    sv = jnp.linalg.svd(F, compute_uv=False)
    ratio = sv[0] / jnp.where(sv[-1] <= 0.0, 1.0, sv[-1])
    bad = (sv[-1] <= 0.0) | (ratio > cond_max)

    def solve(Fm, Gm):
        gamma = jnp.linalg.lstsq(Fm, f, rcond=None)[0]
        return gx - Gm @ gamma - (1.0 - beta) * (f - Fm @ gamma)

    full = solve(F, G)
    one = solve(F[:, -1:], G[:, -1:])
    return jnp.where(bad, one, full), bad


def anderson_step(hist, x, gx, beta, restart_growth, cond_max, m=M_AND):
    """One Anderson update. History layout matches ``Anderson.step`` (drop, then append, then solve).

    ``m`` is the history depth. The default is ``M_AND`` so the full-vector outer
    iteration keeps its previous compile.
    """
    m = int(m)
    f = gx - x
    nf = jnp.linalg.norm(f)
    restart = nf > restart_growth * hist["best"]
    hist = lax.cond(restart, anderson_reset, lambda h: h, hist)
    n_restart = hist["n_restart"] + restart.astype(jnp.int32)
    best = jnp.minimum(hist["best"], nf)
    dF, n = _push(hist["dF"], f - hist["f_prev"], hist["n"], hist["has_prev"])
    dG, n = _push(hist["dG"], gx - hist["g_prev"], hist["n"], hist["has_prev"])
    hist = {**hist, "dF": dF, "dG": dG, "n": n, "f_prev": f, "g_prev": gx,
            "has_prev": jnp.bool_(True), "best": best, "n_restart": n_restart}

    def k_solve(k):
        def run(_):
            step, bad = _lstsq_k(k, hist["dF"], hist["dG"], f, gx, beta, cond_max)
            newest_f = hist["dF"][k - 1]
            newest_g = hist["dG"][k - 1]
            dF2 = hist["dF"].at[0].set(newest_f)
            dG2 = hist["dG"].at[0].set(newest_g)
            hist2 = {**hist, "dF": jnp.where(bad, dF2, hist["dF"]),
                     "dG": jnp.where(bad, dG2, hist["dG"]),
                     "n": jnp.where(bad, jnp.int32(1), hist["n"])}
            return step, hist2
        return run

    picard = x + beta * f
    branches = [lambda _: (picard, hist)] + [k_solve(k) for k in range(1, m + 1)]
    return lax.switch(jnp.clip(hist["n"], 0, m), branches, None)
