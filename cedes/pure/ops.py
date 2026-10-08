"""Traced counterparts of the host-side NumPy kernels used by one step.

Each function mirrors a host function (named in its docstring) on fixed-size
arrays, with branches as ``jnp.where``/``lax.cond``. Tests compare them with
the host versions on real equilibria.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from cedes.constants import E_CHARGE, MU0, PI, TWOPI


def _safe(x, eps=1e-30):
    return jnp.where(jnp.abs(x) < eps, eps, x)


# --------------------------------------------------------------------------- PCHIP

def pchip_slopes(x, y):
    """``profiles._slopes_np``: Fritsch–Carlson interior slopes, one-sided ends."""
    h = jnp.diff(x)
    d = jnp.diff(y) / jnp.maximum(h, 1e-30)
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    den = (w1 / jnp.maximum(jnp.abs(d[:-1]), 1e-30) * jnp.sign(d[:-1] + 1e-30)
           + w2 / jnp.maximum(jnp.abs(d[1:]), 1e-30) * jnp.sign(d[1:] + 1e-30))
    interior = jnp.where(d[1:] * d[:-1] <= 0.0, 0.0, (w1 + w2) / _safe(den))
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    m0 = jnp.where(m0 * d[0] <= 0.0, 0.0,
                   jnp.where((d[0] * d[1] <= 0.0) & (jnp.abs(m0) > 3.0 * jnp.abs(d[0])), 3.0 * d[0], m0))
    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    mn = jnp.where(mn * d[-1] <= 0.0, 0.0,
                   jnp.where((d[-1] * d[-2] <= 0.0) & (jnp.abs(mn) > 3.0 * jnp.abs(d[-1])), 3.0 * d[-1], mn))
    return jnp.concatenate([m0[None], interior, mn[None]])


def pchip(x, y, xq):
    """``profiles.resample`` for strictly increasing ``x``."""
    m = pchip_slopes(x, y)
    s = jnp.clip(xq, x[0], x[-1])
    i = jnp.clip(jnp.searchsorted(x, s, side="right") - 1, 0, x.shape[0] - 2)
    h = jnp.diff(x)
    hi = h[i]
    t = (s - x[i]) / jnp.maximum(hi, 1e-30)
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y[i] + (t3 - 2 * t2 + t) * hi * m[i]
            + (-2 * t3 + 3 * t2) * y[i + 1] + (t3 - t2) * hi * m[i + 1])


def gradient_uniform(f, h):
    """``np.gradient(f, x, edge_order=2)`` on a uniform mesh."""
    mid = (f[2:] - f[:-2]) / (2.0 * h)
    first = (-3.0 * f[0] + 4.0 * f[1] - f[2]) / (2.0 * h)
    last = (3.0 * f[-1] - 4.0 * f[-2] + f[-3]) / (2.0 * h)
    return jnp.concatenate([first[None], mid, last[None]])


# --------------------------------------------------------------------------- geometry

def geometry_from_raw(raw, psi_A, psi_B):
    """``geometry.geometry_from_equilibrium`` after the traced surface integrals."""
    n = raw["rho"].shape[0]
    rho_s = jnp.clip(raw["rho"], 0.0, 1.0).at[0].set(0.0).at[-1].set(1.0)

    def mono(prev, r):
        r = jnp.where(r <= prev, jnp.minimum(1.0, prev + 1e-6), r)
        return r, r

    _, tail = lax.scan(mono, rho_s[0], rho_s[1:])
    rho_s = jnp.concatenate([rho_s[:1], tail]).at[-1].set(1.0)
    rho = jnp.linspace(0.0, 1.0, n)
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])

    def onto(xs, y, xq):
        return pchip(xs, y, xq)

    def u(name):
        return onto(rho_s, raw[name], rho)

    def ratio(y, p):
        m = rho_s > 1e-6
        r = jnp.where(m, y / jnp.maximum(rho_s, 1e-8) ** p, 0.0)
        return jnp.where(m, r, r[jnp.argmax(m)])

    kr, vr, dr, gr, ir = (ratio(raw["K"], 1), ratio(raw["V"], 2), ratio(raw["D"], 2),
                          ratio(raw["G"], 2), ratio(raw["I_enc"], 2))
    K = (onto(rho_s, kr, rho) * rho).at[0].set(0.0)
    V = jnp.maximum(onto(rho_s, vr, rho) * rho ** 2, 0.0)
    D = jnp.maximum(onto(rho_s, dr, rho) * rho ** 2, 0.0)
    G = jnp.maximum(onto(rho_s, gr, rho) * rho ** 2, 0.0)
    I_enc = jnp.maximum(onto(rho_s, ir, rho) * rho ** 2, 0.0)
    kr_u = onto(rho_s, kr, rho)
    kr_u = kr_u.at[0].set(kr_u[1])
    K_half = jnp.maximum(onto(rho, kr_u, rho_h) * rho_h, 0.0)
    V_half = jnp.maximum(onto(rho, V / jnp.maximum(rho, h) ** 2, rho_h) * rho_h ** 2, 0.0)
    i_over = jnp.where(rho > 0, I_enc / jnp.maximum(rho, h) ** 2, I_enc[1] / h ** 2)
    I_half = jnp.maximum(onto(rho, i_over, rho_h) * rho_h ** 2, 0.0)
    R_geo = 0.5 * (u("R_in") + u("R_out"))
    q = jnp.abs(u("q"))
    psiN = jnp.clip(raw["psiN"], 0.0, 1.0)
    q95 = jnp.interp(0.95, psiN, jnp.abs(raw["q"]))
    dV = jnp.maximum(jnp.diff(raw["V"], prepend=0.0), 0.0)
    vol = jnp.sum(dV)
    bp2 = jnp.sum(raw["Bp2"] * dV) / jnp.maximum(vol, 1e-18)
    return {
        "rho": rho, "h": h, "s": onto(rho_s, raw["s"], rho),
        "F": u("F"), "q": q, "K": K, "K_half": K_half, "V": V, "V_half": V_half, "D": D, "G": G,
        "I_enc": I_enc, "I_half": I_half, "inv_r2": jnp.maximum(u("inv_r2"), 1e-8),
        "eps": jnp.maximum(u("eps"), 0.0), "ft": jnp.clip(u("f_t"), 0.0, 0.99),
        "R_geo_s": R_geo, "Phi_b": raw["Phi_b"], "psi_A": psi_A, "psi_B": psi_B,
        "q0": q[0], "q95": q95,
        "R_in": raw["R_in"][-1], "R_out": raw["R_out"][-1],
        "Z_min": raw["Z_min"][-1], "Z_max": raw["Z_max"][-1],
        "L": raw["L"][-1], "Bp2_vol": bp2, "volume": vol,
        "lcfs_R": raw["lcfs_R"], "lcfs_Z": raw["lcfs_Z"], "monotonic": raw["monotonic"],
    }


def shape_of_lcfs(R, Z):
    """``globals.shape_of_lcfs``."""
    R_in, R_out, Z_min, Z_max = jnp.min(R), jnp.max(R), jnp.min(Z), jnp.max(Z)
    a = 0.5 * (R_out - R_in)
    R_geo = 0.5 * (R_in + R_out)
    kappa = (Z_max - Z_min) / jnp.maximum(R_out - R_in, 1e-8)
    Ru, Rl = R[jnp.argmax(Z)], R[jnp.argmin(Z)]
    return {"a": a, "R_geo": R_geo, "kappa": kappa,
            "delta_u": (R_geo - Ru) / jnp.maximum(a, 1e-8), "delta_l": (R_geo - Rl) / jnp.maximum(a, 1e-8),
            "R_in": R_in, "R_out": R_out}


def beta_poloidal(p_avg, length, Ip):
    return 2.0 * MU0 * p_avg * length ** 2 / (MU0 * Ip) ** 2


def internal_inductance(bp2_avg, bp2_integral, length, Ip, R_A, R_geo):
    ba2 = (MU0 * jnp.abs(Ip) / jnp.maximum(length, 1e-8)) ** 2
    den = (MU0 * Ip) ** 2
    return (bp2_avg / jnp.maximum(ba2, 1e-18),
            2.0 * bp2_integral / jnp.maximum(den * jnp.abs(R_A), 1e-18),
            2.0 * bp2_integral / jnp.maximum(den * jnp.abs(R_geo), 1e-18))


# --------------------------------------------------------------------------- profiles

def analytic_shape(rho, core, edge, alpha, beta):
    """``prescribed._shape``."""
    base = jnp.maximum(1.0 - rho ** alpha, 0.0)
    return edge + (core - edge) * base ** beta


def analytic_dshape(rho, core, edge, alpha, beta):
    """``prescribed._dshape``."""
    base = jnp.maximum(1.0 - rho ** alpha, 0.0)
    safe_base = jnp.where(base <= 0.0, 1.0, base)
    safe_rho = jnp.where(rho <= 0.0, 1.0, rho)
    deriv = beta * safe_base ** (beta - 1.0) * (-alpha * safe_rho ** (alpha - 1.0))
    deriv = jnp.where(base <= 0.0, 0.0, deriv)
    deriv = jnp.where((rho <= 0.0) & (alpha > 1.0), 0.0, deriv)
    deriv = jnp.where(jnp.isfinite(deriv), deriv, 0.0)
    return (core - edge) * deriv


def shape_derivative(rho, f):
    """``ohmic_shape.shape_derivative``."""
    return gradient_uniform(f, rho[1] - rho[0]).at[0].set(0.0)


def pressure_factor(ti_over_te, zeff, z_imp):
    ni = (z_imp - zeff) / (z_imp - 1.0)
    nz = (zeff - 1.0) / (z_imp * (z_imp - 1.0))
    return 1.0 + ti_over_te * (ni + nz)


def kinetic(geo, t_ms, ts_te, ts_ne, kn, te0_prev, ne0_prev, te_shape, ne_shape, ne_has,
            s_ck, pprime_ck, t0_ms, sign_ip, inside, rho_ts):
    """``prescribed.kinetic_at`` for ``te_shape: ohmic`` without overrides."""
    rho = geo["rho"]
    te_edge, ne_frac = kn["te_edge"], kn["ne_edge_frac"]
    alpha_n, beta_n = kn["alpha_ne"], kn["beta_ne"]
    factor = pressure_factor(kn["ti_over_te"], kn["zeff"], kn["z_imp"])
    te_ts = kn["te_scale"] * ts_te + kn["te_offset"]
    ne_ts = kn["ne_scale"] * ts_ne + kn["ne_offset"]
    anchor = inside & (rho_ts <= 0.9)
    f_ts = jnp.interp(rho_ts, rho, te_shape)
    got_te = anchor & (f_ts >= 1e-8)
    te0 = jnp.where(got_te, te_edge + (te_ts - te_edge) / jnp.maximum(f_ts, 1e-8), te0_prev)
    f_n = jnp.maximum(1.0 - rho_ts ** alpha_n, 0.0) ** beta_n
    denom = jnp.where(ne_has, jnp.interp(rho_ts, rho, ne_shape), ne_frac + (1.0 - ne_frac) * f_n)
    ne0 = jnp.where(anchor, ne_ts / jnp.maximum(denom, 1e-8), ne0_prev)
    ne_edge = ne_frac * ne0
    Te = te_edge + (te0 - te_edge) * te_shape
    dTe = (te0 - te_edge) * shape_derivative(rho, te_shape)
    ne = jnp.where(ne_has, ne0 * ne_shape, analytic_shape(rho, ne0, ne_edge, alpha_n, beta_n))
    dne = jnp.where(ne_has, ne0 * shape_derivative(rho, ne_shape),
                    analytic_dshape(rho, ne0, ne_edge, alpha_n, beta_n))
    dp = E_CHARGE * factor * (dne * Te + ne * dTe)
    Phi = jnp.maximum(geo["Phi_b"], 1e-12)
    grad = jnp.where(rho > 0, -sign_ip * dp * PI * geo["q"] / jnp.where(rho > 0, rho, 1.0) / Phi, 0.0)
    grad = grad.at[0].set(grad[1])
    # p' is tabulated on the geometry's s nodes (host: kinetic_at(rho, geo.s, ...)).
    p_kin = grad
    w = jnp.clip((t_ms - t0_ms) / jnp.maximum(kn["blend_ms"], 1e-6), 0.0, 1.0)
    p_ck = pchip(s_ck, pprime_ck, geo["s"])
    pprime = (1.0 - w) * p_ck + w * p_kin
    te_at_ts = jnp.where(got_te, te_ts, jnp.interp(rho_ts, rho, Te))
    ne_at_ts = jnp.where(anchor, ne_ts, jnp.interp(rho_ts, rho, ne))
    return {"Te": Te, "ne": ne, "pprime": pprime, "te0": te0, "ne0": ne0, "rho_ts": rho_ts,
            "Te_ts": te_at_ts, "ne_ts": ne_at_ts, "te_target": te_ts, "ne_target": ne_ts}


def mixing_factor(rho, rho_mix, factor, width=0.03):
    """``ohmic_shape.mixing_factor``."""
    on = (rho_mix > 0.0) & (factor != 1.0)
    return jnp.where(on, 1.0 + (factor - 1.0) * 0.5 * (1.0 - jnp.tanh((rho - rho_mix) / width)), 1.0)


def ohmic_shape(geo, ne, sigma, chi_c, f_rad, rho_mix, chi_mix):
    """``ohmic_shape.ohmic_shape`` without auxiliary heating or non-inductive current."""
    rho = geo["rho"]
    I = jnp.abs(geo["I_enc"])
    V = geo["V"]
    dV = jnp.maximum(jnp.diff(V), 1e-18)
    jr = TWOPI * jnp.diff(I) / dV
    sig_h = 0.5 * (sigma[1:] + sigma[:-1])
    ir2_h = 0.5 * (geo["inv_r2"][1:] + geo["inv_r2"][:-1])
    q_oh = jr ** 2 / jnp.maximum(sig_h * ir2_h, 1e-30)
    p_enc = jnp.concatenate([jnp.zeros(1), jnp.cumsum(q_oh * dV)])
    g = jnp.maximum(1.0 + chi_c * rho ** 2, 0.05) * mixing_factor(rho, rho_mix, chi_mix)
    pos = rho > 0
    metric = jnp.where(pos, 2.0 * PI ** 2 * geo["q"] * geo["G"] / jnp.where(pos, rho, 1.0)
                       / jnp.maximum(geo["Phi_b"], 1e-12), 0.0)
    den = E_CHARGE * jnp.maximum(ne, 1.0) * g * metric
    integrand = jnp.where(pos, (1.0 - f_rad) * p_enc / jnp.maximum(den, 1e-300), 0.0)
    seg = 0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(rho)
    theta = jnp.concatenate([jnp.cumsum(seg[::-1])[::-1], jnp.zeros(1)])
    return {"theta": theta, "p_enc": p_enc, "p_ohm": p_enc[-1], "g": g}


def relax(f_old, f_new, dt_ms, tau_ms):
    w = jnp.where(tau_ms > 0.0, 1.0 - jnp.exp(-dt_ms / jnp.maximum(tau_ms, 1e-30)), 1.0)
    return f_old + w * (f_new - f_old)


def flatten(f, V, rho, rho_mix, width=0.02):
    """``sawtooth.flatten``."""
    dV = jnp.diff(V, prepend=0.0)
    w = 0.5 * (1.0 - jnp.tanh((rho - rho_mix) / width))
    A = jnp.sum(w * f * dV) / jnp.maximum(jnp.sum(w * dV), 1e-300)
    return jnp.where(rho_mix > 0.0, (1.0 - w) * f + w * A, f)


def chi_amplitude(theta, rho, rho_ts, te_ts, te_edge):
    return jnp.interp(rho_ts, rho, theta) / jnp.maximum(te_ts - te_edge, 1e-6)


def peaking(V, te):
    dV = jnp.diff(V, prepend=0.0)
    return te[0] / jnp.maximum(jnp.sum(te * dV) / jnp.maximum(jnp.sum(dV), 1e-18), 1e-12)


# --------------------------------------------------------------------------- sawtooth

def q_half(rho, u, Phi_b):
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])
    grad = jnp.abs(jnp.diff(u)) / h
    return rho_h, rho_h * Phi_b / (jnp.pi * jnp.maximum(grad, 1e-300))


def mixing_radius(rho_h, q, level):
    """``sawtooth.mixing_radius``: outermost upward crossing of ``level`` (0 if none)."""
    n = q.shape[0]
    below = q < level
    k = jnp.where(jnp.any(below), n - 1 - jnp.argmax(below[::-1]), -1)
    kk = jnp.clip(k, 0, n - 2)
    q0, q1 = q[kk], q[kk + 1]
    w = jnp.where(q1 != q0, (level - q0) / jnp.where(q1 != q0, q1 - q0, 1.0), 0.0)
    inner = rho_h[kk] + w * (rho_h[kk + 1] - rho_h[kk])
    return jnp.where(k < 0, 0.0, jnp.where(k + 1 >= n, rho_h[-1], inner))


def clamp(rho, u, Phi_b, q_thr, q_after):
    """``sawtooth.clamp``: returns (u_new, rho_mix, triggered)."""
    h = rho[1] - rho[0]
    rho_h, q = q_half(rho, u, Phi_b)
    rmix = mixing_radius(rho_h, q, q_after)
    hit = (q[0] < q_thr) & (rmix > 0.0)
    d = jnp.diff(u) / h
    inside = (rho_h < rmix) & (q < q_after)
    d_new = jnp.where(inside, d * q / q_after, d)
    n_h = inside.shape[0]
    k_out = jnp.where(jnp.any(inside), n_h - jnp.argmax(inside[::-1]), 0)
    # u_j = u_kout - Σ_{i=j}^{kout-1} d_new_i h for j < kout.
    idx = jnp.arange(n_h)
    tail = jnp.cumsum(jnp.where(idx < k_out, d_new, 0.0)[::-1])[::-1] * h
    u_k = u[k_out]
    rebuilt = jnp.concatenate([u_k - tail, u[-1:]])
    u_new = jnp.where(jnp.arange(u.shape[0]) < k_out, rebuilt, u)
    return jnp.where(hit, u_new, u), rmix, hit


def shear_at_q1(rho_h, q):
    r1 = mixing_radius(rho_h, q, 1.0)
    # np.gradient with the default first-order edges on the uniform half mesh.
    hh = rho_h[1] - rho_h[0]
    dq = jnp.concatenate([((q[1] - q[0]) / hh)[None], (q[2:] - q[:-2]) / (2.0 * hh), ((q[-1] - q[-2]) / hh)[None]])
    return jnp.where(r1 > 0.0, r1 * jnp.interp(r1, rho_h, dq), 0.0)


def kadomtsev(rho, u, Phi_b, q_thr, rho1_min, s_crit, n_fine=4001, n_level=1201):
    """``sawtooth.kadomtsev``: returns (u_new, rho_mix, rho_1, triggered)."""
    h = rho[1] - rho[0]
    rho_h, q = q_half(rho, u, Phi_b)
    r1_mesh = mixing_radius(rho_h, q, 1.0)
    shear_fail = (s_crit > 0.0) & (shear_at_q1(rho_h, q) < s_crit)
    ok = (q[0] < q_thr) & ~shear_fail
    s = jnp.where(u[-1] >= u[0], 1.0, -1.0)
    psi = s * u
    fine = jnp.linspace(0.0, 1.0, n_fine)
    chi = pchip(rho, psi, fine) - Phi_b * fine ** 2 / (2.0 * jnp.pi)
    i1 = jnp.argmax(jnp.where(fine <= r1_mesh + h, chi, -jnp.inf))
    rho1 = fine[i1]
    ok = ok & (i1 > 0) & (rho1 >= rho1_min)
    chi0 = chi[0]
    idx = jnp.arange(n_fine)
    after = (idx >= i1) & (chi <= chi0)
    ok = ok & jnp.any(after)
    j = jnp.maximum(jnp.argmax(after), 1)
    rmix = jnp.interp(chi0, jnp.stack([chi[j], chi[j - 1]]), jnp.stack([fine[j], fine[j - 1]]))
    # Inner branch (0..i1) made non-decreasing, outer (i1..j) non-increasing.
    inner_chi = lax.cummax(jnp.where(idx <= i1, chi, -jnp.inf))
    outer_chi = lax.cummin(jnp.where(idx >= i1, chi, jnp.inf))
    levels = jnp.linspace(chi[i1], chi0, n_level)
    big = 1e300
    # np.interp on the inner branch: xp = inner_chi[:i1+1] increasing; beyond i1 hold.
    xp_in = jnp.where(idx <= i1, inner_chi, big + idx)
    rho_a = jnp.interp(levels, xp_in, jnp.where(idx <= i1, fine, fine[i1]))
    # Outer branch reversed: xp = outer_chi[i1..j] reversed, increasing.
    sel = (idx >= i1) & (idx <= j)
    xp_out = jnp.where(sel, outer_chi, jnp.where(idx < i1, big + idx, -big - (n_fine - idx)))
    order = jnp.argsort(xp_out)
    rho_b = jnp.interp(levels, xp_out[order], jnp.where(sel, fine, jnp.where(idx < i1, fine[i1], fine[j]))[order])
    area = lax.cummax(jnp.maximum(rho_b ** 2 - rho_a ** 2, 0.0)).at[-1].set(rmix ** 2)
    c = jnp.interp(rho ** 2, area, levels)
    inside = rho < rmix
    psi_new = jnp.where(inside, c + Phi_b * rho ** 2 / (2.0 * jnp.pi), psi)
    u_new, _, _ = clamp(rho, s * psi_new, Phi_b, jnp.inf, 1.0)
    rho1_out = jnp.where(q[0] < q_thr, jnp.where(shear_fail, r1_mesh, rho1), 0.0)
    return jnp.where(ok, u_new, u), jnp.where(ok, rmix, 0.0), rho1_out, ok


# --------------------------------------------------------------------------- VS and Ip fit

PID_FIELDS = ("integral", "error", "deriv", "voltage", "fresh")


def vs_voltage(pid, Z_A, t_ms, dt_ms, vs):
    """``vs_pid.vs_voltage`` (``vs`` is a dict of floats; pid a 5-vector)."""
    integral, error, deriv_prev, voltage, fresh = pid[0], pid[1], pid[2], pid[3], pid[4] > 0.5
    active = t_ms >= vs["start_ms"]
    e = vs["z_ref"] - Z_A
    e = jnp.where(jnp.abs(e) < vs["dead"], 0.0, e)
    use_deriv = ~(fresh | (dt_ms <= 0))
    raw = (e - error) / jnp.where(dt_ms > 0, dt_ms, 1.0)
    alpha = dt_ms / (vs["tau_ms"] + dt_ms)
    deriv = jnp.where(use_deriv, deriv_prev + alpha * (raw - deriv_prev), 0.0)
    integ = integral + e * dt_ms * 1.0e-3
    cmd = vs["sign"] * (vs["kp"] * e + vs["ki"] * integ + vs["kd"] * deriv)
    cmd = jnp.clip(cmd, -vs["vmax"], vs["vmax"])
    dv = vs["slew"] * dt_ms
    cmd = jnp.where(use_deriv, jnp.clip(cmd, voltage - dv, voltage + dv), cmd)
    integ = jnp.where(vs["ki"] != 0.0, jnp.clip(integ, -vs["vmax"] / jnp.maximum(jnp.abs(vs["ki"]), 1e-300),
                                               vs["vmax"] / jnp.maximum(jnp.abs(vs["ki"]), 1e-300)), integ)
    new = jnp.stack([integ, e, deriv, cmd, jnp.zeros(())])
    v = jnp.where(active, cmd + vs["kick"], 0.0)
    return v, jnp.where(active, new, jnp.array([0.0, 0.0, 0.0, 0.0, 1.0]))


def vs_law(pid, t_ms, dt_ms, vs):
    """``vs_pid.law``: the parameter vector of ``vs_pid.command``."""
    integral, error, deriv, voltage, fresh = pid[0], pid[1], pid[2], pid[3], pid[4] > 0.5
    use_deriv = ~(fresh | (dt_ms <= 0))
    dv = vs["slew"] * dt_ms
    return jnp.stack([
        (t_ms >= vs["start_ms"]).astype(jnp.float64), vs["z_ref"], vs["dead"], vs["kp"], vs["ki"], vs["kd"],
        vs["sign"], vs["vmax"], jnp.where(use_deriv, dt_ms / (vs["tau_ms"] + dt_ms), 0.0), dt_ms,
        use_deriv.astype(jnp.float64), jnp.where(use_deriv, voltage - dv, -jnp.inf),
        jnp.where(use_deriv, voltage + dv, jnp.inf), integral, error, deriv, vs["kick"],
    ])


def fit_update(fs, x_prev, e_prev, have, err, dt_ms):
    """``ip_fit.fit_update``."""
    x0 = jnp.where(have, x_prev, jnp.clip(fs["x_init"], fs["lo"], fs["hi"]))
    e0 = jnp.where(have, e_prev, err)
    a = jnp.where(fs["tf_ms"] > 0, dt_ms / (fs["tf_ms"] + dt_ms), 1.0)
    e_f = e0 + a * (err - e0)
    dx = fs["sign"] * fs["kp"] * ((e_f - e0) + e_f * dt_ms / jnp.maximum(fs["ti_ms"], 1e-6))
    lim = fs["rate"] * dt_ms
    x = jnp.clip(x0 + jnp.clip(dx, -lim, lim), fs["lo"], fs["hi"])
    return x, e_f


# --------------------------------------------------------------------------- Anderson

def anderson_init(n, m):
    return {"dF": jnp.zeros((m, n)), "dG": jnp.zeros((m, n)), "count": jnp.int32(0),
            "f_prev": jnp.zeros(n), "g_prev": jnp.zeros(n), "has_prev": False,
            "best": jnp.asarray(jnp.inf)}


def anderson_step(st, x, gx, beta, restart_growth=4.0, cond_max=1e10):
    """``numerics.anderson.Anderson.step`` with fixed-size history (newest last)."""
    m = st["dF"].shape[0]
    f = gx - x
    nf = lax.stop_gradient(jnp.linalg.norm(f))
    reset = nf > restart_growth * st["best"]
    count = jnp.where(reset, 0, st["count"])
    has_prev = st["has_prev"] & ~reset
    best = jnp.minimum(st["best"], nf)
    dF, dG = st["dF"], st["dG"]
    push = has_prev
    new_dF = jnp.concatenate([dF[1:], (f - st["f_prev"])[None]])
    new_dG = jnp.concatenate([dG[1:], (gx - st["g_prev"])[None]])
    dF = jnp.where(push, new_dF, dF)
    dG = jnp.where(push, new_dG, dG)
    count = jnp.where(push, jnp.minimum(count + 1, m), count)
    live = jnp.arange(m) >= m - count
    Fm = jnp.where(live[:, None], dF, 0.0).T
    Gm = jnp.where(live[:, None], dG, 0.0).T
    # Only decisions depend on the singular values; their derivative is undefined for the
    # empty (zero) columns, so no tangent goes through them.
    sv = jnp.linalg.svd(lax.stop_gradient(Fm), compute_uv=False)
    smin = jnp.min(jnp.where(jnp.arange(m) < count, sv, jnp.inf))
    bad = (count > 1) & ((smin <= 0.0) | (sv[0] / jnp.maximum(smin, 1e-300) > cond_max))
    live = jnp.where(bad, jnp.arange(m) == m - 1, live)
    count = jnp.where(bad, 1, count)
    Fm = jnp.where(live[None, :], dF.T, 0.0)
    Gm = jnp.where(live[None, :], dG.T, 0.0)
    # The mixing coefficients are treated as constants under differentiation: the tangent of
    # the iterate then follows the step map, and at the fixed point it is the same.
    gamma = lax.stop_gradient(jnp.linalg.lstsq(Fm, f, rcond=None)[0])
    x_acc = gx - Gm @ gamma - (1.0 - beta) * (f - Fm @ gamma)
    x_new = jnp.where(count > 0, x_acc, x + beta * f)
    return x_new, {"dF": dF, "dG": dG, "count": count, "f_prev": f, "g_prev": gx,
                   "has_prev": True, "best": best}
