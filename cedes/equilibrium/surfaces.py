"""Closed flux surfaces by ray bisection, then the line integrals the current
diffusion equation needs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, vmap

from cedes.constants import MU0, PI, TWOPI
from cedes.equilibrium.interp import sample
from cedes.equilibrium.profiles import N_S, evaluate

N_THETA = 128
N_BISECT = 40
N_MARCH = 256
R_TOL = 1e-13
_THETA = np.linspace(0.0, TWOPI, N_THETA, endpoint=False)
_COS, _SIN = np.cos(_THETA), np.sin(_THETA)
_XI, _WI = np.polynomial.legendre.leggauss(16)


def _rmax(R_A, Z_A, ct, st, R, Z):

    def hit(edge, vel, pos):
        t = jnp.where(jnp.abs(vel) < 1e-14, 1e30, (edge - pos) / vel)
        return jnp.where(t > 1e-8, t, 1e30)

    return 0.999 * jnp.min(jnp.stack([
        hit(R[0], ct, R_A), hit(R[-1], ct, R_A),
        hit(Z[0], st, Z_A), hit(Z[-1], st, Z_A),
    ]))


def _psiN(psi, R, Z, rq, zq, psi_A, psi_B):
    p = sample(psi, R, Z, rq, zq)[0]
    den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
    return (p - psi_A) / den


def _bisect(psi, R, Z, R_A, Z_A, ct, st, r_hi, target, psi_A, psi_B, r_lo=0.0, r0=None):
    """Radius on the ray where |ψ_N| reaches ``target``, inside [r_lo, r_hi].

    Newton on ψ_N(r) with the analytic gradient of the bicubic, safeguarded by
    the bisection bracket: a step that leaves the bracket is replaced by the
    midpoint, so the iteration never does worse than bisection. It stops when
    the step is below ``R_TOL`` (bisection to N_BISECT halvings of a ~1 m ray
    has the same resolution).
    """
    den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
    lo0 = jnp.asarray(r_lo, dtype=jnp.float64)
    hi0 = jnp.asarray(r_hi, dtype=jnp.float64)
    r_start = 0.5 * (lo0 + hi0) if r0 is None else jnp.clip(r0, lo0, hi0)

    def cond(s):
        _r, _lo, _hi, step, it = s
        # target = 0 is the axis; the caller replaces that radius.
        return (it < N_BISECT) & (step > R_TOL) & (jnp.abs(target) > 1e-6)

    def body(s):
        r, lo, hi, _step, it = s
        p, pR, pZ = sample(psi, R, Z, R_A + r * ct, Z_A + r * st)
        val = (p - psi_A) / den
        slope = (pR * ct + pZ * st) / den
        below = jnp.abs(val) < jnp.abs(target)
        lo = jnp.where(below, r, lo)
        hi = jnp.where(below, hi, r)
        r_n = r - (val - target) / jnp.where(jnp.abs(slope) < 1e-30, 1e-30, slope)
        ok = (r_n >= lo) & (r_n <= hi) & jnp.isfinite(r_n)
        r_n = jnp.where(ok, r_n, 0.5 * (lo + hi))
        return r_n, lo, hi, jnp.abs(r_n - r), it + 1

    r, _lo, _hi, _step, _it = lax.while_loop(
        cond, body, (r_start, lo0, hi0, jnp.asarray(jnp.inf), jnp.int32(0)))
    return r


def _bisect_counted(psi, R, Z, R_A, Z_A, ct, st, r_hi, target, psi_A, psi_B, r_lo=0.0, r0=None):
    """Same safeguarded Newton as ``_bisect``, returning the while_loop counter."""
    den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
    lo0 = jnp.asarray(r_lo, dtype=jnp.float64)
    hi0 = jnp.asarray(r_hi, dtype=jnp.float64)
    r_start = 0.5 * (lo0 + hi0) if r0 is None else jnp.clip(r0, lo0, hi0)

    def cond(s):
        _r, _lo, _hi, step, it = s
        return (it < N_BISECT) & (step > R_TOL) & (jnp.abs(target) > 1e-6)

    def body(s):
        r, lo, hi, _step, it = s
        p, pR, pZ = sample(psi, R, Z, R_A + r * ct, Z_A + r * st)
        val = (p - psi_A) / den
        slope = (pR * ct + pZ * st) / den
        below = jnp.abs(val) < jnp.abs(target)
        lo = jnp.where(below, r, lo)
        hi = jnp.where(below, hi, r)
        r_n = r - (val - target) / jnp.where(jnp.abs(slope) < 1e-30, 1e-30, slope)
        ok = (r_n >= lo) & (r_n <= hi) & jnp.isfinite(r_n)
        r_n = jnp.where(ok, r_n, 0.5 * (lo + hi))
        return r_n, lo, hi, jnp.abs(r_n - r), it + 1

    _r, _lo, _hi, _step, it = lax.while_loop(
        cond, body, (r_start, lo0, hi0, jnp.asarray(jnp.inf), jnp.int32(0)))
    return it


def _first_crossing(psi, R, Z, R_A, Z_A, ct, st, r_box, target, psi_A, psi_B):
    """Bracket of the first point along the ray where ψ_N reaches ``target``.

    Past an X-point ψ_N falls back below 1 and crosses it again further out,
    so bisection on [0, r_box] can land on the far crossing. Which crossing it
    finds flips with small changes in ψ.
    """
    r = jnp.linspace(0.0, 1.0, N_MARCH + 1)[1:] * r_box
    vals = vmap(lambda rr: _psiN(psi, R, Z, R_A + rr * ct, Z_A + rr * st, psi_A, psi_B))(r)
    above = vals >= target
    k = jnp.argmax(above)
    found = jnp.any(above)
    hi = jnp.where(found, r[k], r_box)
    lo = jnp.where(found & (k > 0), r[jnp.maximum(k - 1, 0)], 0.0)
    return lo, hi, r, vals


def _march_guess(r, vals, r_b, v_b, target):
    """Bracket and secant guess for ψ_N = ``target`` from the march samples inside r_b."""
    n = r.size
    k = jnp.sum((r < r_b) & (jnp.abs(vals) < jnp.abs(target)))
    lo = jnp.where(k > 0, r[jnp.maximum(k - 1, 0)], 0.0)
    v_lo = jnp.where(k > 0, vals[jnp.maximum(k - 1, 0)], 0.0)
    in_march = (k < n) & (r[jnp.minimum(k, n - 1)] < r_b)
    hi = jnp.where(in_march, r[jnp.minimum(k, n - 1)], r_b)
    v_hi = jnp.where(in_march, vals[jnp.minimum(k, n - 1)], v_b)
    dv = jnp.where(jnp.abs(v_hi - v_lo) < 1e-30, 1e-30, v_hi - v_lo)
    guess = jnp.clip(lo + (target - v_lo) / dv * (hi - lo), lo, hi)
    return lo, hi, guess


def flux_surfaces(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted):
    """``R_s, Z_s`` with shape (N_S, N_THETA). Outer surface stops at ψ_N=0.995
    when the plasma is diverted, so the ray does not cross the X-point."""
    s = jnp.linspace(0.0, 1.0, N_S)
    edge = jnp.where(diverted, 0.995, 1.0)
    psiN = s ** 2 * edge

    def one_theta(ct, st):
        r_box = _rmax(R_A, Z_A, ct, st, R, Z)
        lo, hi, r_m, v_m = _first_crossing(psi, R, Z, R_A, Z_A, ct, st, r_box, edge, psi_A, psi_B)
        r_b = _bisect(psi, R, Z, R_A, Z_A, ct, st, hi, edge, psi_A, psi_B, r_lo=lo)

        def one_s(pN):
            # The march already brackets every inner surface; Newton starts
            # from the secant between the two samples around it.
            lo_s, hi_s, guess = _march_guess(r_m, v_m, r_b, edge, pN)
            r = _bisect(psi, R, Z, R_A, Z_A, ct, st, hi_s, pN, psi_A, psi_B, r_lo=lo_s, r0=guess)
            r = jnp.where(pN < 1e-6, r_b * jnp.sqrt(jnp.maximum(pN, 0.0)), r)
            return R_A + r * ct, Z_A + r * st

        Rs, Zs = vmap(one_s)(psiN)
        return Rs, Zs

    # Host constants: traced cos/sin would be fused into, and recomputed in,
    # every interpolation of the march.
    R_s, Z_s = vmap(one_theta)(_COS, _SIN)
    return R_s.T, Z_s.T, s, psiN


def flux_surfaces_warm(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted, r_prev):
    """Same surfaces as ``flux_surfaces``, starting from the previous radii.

    ``r_prev`` has shape (N_S, N_THETA) and is the radius relative to the axis.
    Every ray and every surface has to pass the bracket check; otherwise the
    whole batch falls back to the cold march. The returned bool is that fallback.
    """
    s = jnp.linspace(0.0, 1.0, N_S)
    edge = jnp.where(diverted, 0.995, 1.0)
    psiN = s ** 2 * edge
    r_th = jnp.swapaxes(r_prev, 0, 1)

    def psi_at(ct, st, rr):
        return _psiN(psi, R, Z, R_A + rr * ct, Z_A + rr * st, psi_A, psi_B)

    def checks(ct, st, radii):
        r_box = _rmax(R_A, Z_A, ct, st, R, Z)
        delta = r_box / jnp.float64(N_MARCH)
        r_e0 = radii[-1]
        vm = psi_at(ct, st, jnp.maximum(r_e0 - delta, 0.0))
        vp = psi_at(ct, st, r_e0 + delta)
        inward = vmap(lambda j: psi_at(ct, st, r_e0 * j / 16.0))(jnp.arange(1, 16, dtype=jnp.float64))
        edge_ok = (
            (vm < edge) & (vp >= edge) & (r_e0 > delta) & (r_e0 + delta < r_box) & jnp.all(inward < edge)
        )

        def one(pN, r_guess):
            lo = jnp.clip(r_guess - delta, 0.0, r_e0)
            hi = jnp.clip(r_guess + delta, 0.0, r_e0)
            # Bicubic ψ_N(0) sits above the first surfaces. Those are collapsed, as on the cold march.
            collapsed = pN <= psi_at(ct, st, jnp.float64(0.0))
            bracket = (psi_at(ct, st, lo) < pN) & (psi_at(ct, st, hi) >= pN) & (hi > lo)
            return bracket | collapsed | (pN < 1.0e-6)

        inner_ok = vmap(one)(psiN, radii).at[-1].set(edge_ok)
        return jnp.all(inner_ok), delta, r_box

    ok_th, delta_th, _rbox = vmap(checks)(_COS, _SIN, r_th)
    all_ok = jnp.all(ok_th)

    def warm(_):
        def one_theta(ct, st, radii, delta):
            r_e0 = radii[-1]
            lo_e = jnp.maximum(r_e0 - delta, 0.0)
            hi_e = r_e0 + delta
            r_b = _bisect(
                psi, R, Z, R_A, Z_A, ct, st, hi_e, edge, psi_A, psi_B, r_lo=lo_e, r0=r_e0)

            def one_s(pN, r_guess):
                lo = jnp.clip(r_guess - delta, 0.0, r_b)
                hi = jnp.clip(r_guess + delta, 0.0, r_b)
                r = _bisect(
                    psi, R, Z, R_A, Z_A, ct, st, hi, pN, psi_A, psi_B, r_lo=lo, r0=r_guess)
                r = jnp.where(pN < 1.0e-6, r_b * jnp.sqrt(jnp.maximum(pN, 0.0)), r)
                r = jnp.where(pN <= psi_at(ct, st, jnp.float64(0.0)), jnp.float64(0.0), r)
                return R_A + r * ct, Z_A + r * st

            return vmap(one_s)(psiN, radii)

        Rs, Zs = vmap(one_theta)(_COS, _SIN, r_th, delta_th)
        return Rs.T, Zs.T

    def cold(_):
        Rc, Zc, _s, _p = flux_surfaces(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted)
        return Rc, Zc

    R_s, Z_s = lax.cond(all_ok, warm, cold, None)
    return R_s, Z_s, s, psiN, jnp.logical_not(all_ok)


def flux_newton_counts(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted):
    """Newton iteration counts inside ``flux_surfaces``.

    Returns ``(inner, edge)`` with shapes ``(N_S, N_THETA)`` and ``(N_THETA,)``.
    The radius update is the same safeguarded Newton; only the counter is kept.
    """
    s = jnp.linspace(0.0, 1.0, N_S)
    edge = jnp.where(diverted, 0.995, 1.0)
    psiN = s ** 2 * edge

    def one_theta(ct, st):
        r_box = _rmax(R_A, Z_A, ct, st, R, Z)
        lo, hi, r_m, v_m = _first_crossing(psi, R, Z, R_A, Z_A, ct, st, r_box, edge, psi_A, psi_B)
        r_b = _bisect(psi, R, Z, R_A, Z_A, ct, st, hi, edge, psi_A, psi_B, r_lo=lo)
        it_edge = _bisect_counted(psi, R, Z, R_A, Z_A, ct, st, hi, edge, psi_A, psi_B, r_lo=lo)

        def one_s(pN):
            lo_s, hi_s, guess = _march_guess(r_m, v_m, r_b, edge, pN)
            return _bisect_counted(
                psi, R, Z, R_A, Z_A, ct, st, hi_s, pN, psi_A, psi_B, r_lo=lo_s, r0=guess)

        return vmap(one_s)(psiN), it_edge

    inner, edge_it = vmap(one_theta)(_COS, _SIN)
    return inner.T, edge_it


def _lagrange0(y1, y2, y3, x1, x2, x3):
    """Quadratic in x, evaluated at 0."""
    l1 = (x2 * x3) / ((x1 - x2) * (x1 - x3))
    l2 = (x1 * x3) / ((x2 - x1) * (x2 - x3))
    l3 = (x1 * x2) / ((x3 - x1) * (x3 - x2))
    return l1 * y1 + l2 * y2 + l3 * y3


def _surface_integrals(psi, R, Z, R_s, Z_s, F, psi_A, psi_B):
    n_rho = R_s.shape[0]

    def one(k):
        rs, zs = R_s[k], Z_s[k]
        rsp, zsp = jnp.roll(rs, -1), jnp.roll(zs, -1)
        rsm, zsm = jnp.roll(rs, 1), jnp.roll(zs, 1)
        dR = 0.5 * (rsp - rsm)
        dZ = 0.5 * (zsp - zsm)
        dl = jnp.hypot(dR, dZ)
        pR, pZ = sample(psi, R, Z, rs, zs)[1:]
        gpsi = jnp.maximum(jnp.hypot(pR, pZ), 1e-6)
        r = jnp.maximum(rs, 1e-6)
        Bp = gpsi / r
        Bt = F[k] / r
        B = jnp.sqrt(Bp ** 2 + Bt ** 2)
        w = r * dl / gpsi
        W = jnp.maximum(jnp.sum(w), 1e-30)
        A = jnp.sum(dl / (r * gpsi))
        D = jnp.sum(gpsi / r * dl)
        G = jnp.sum(r * gpsi * dl)
        V = PI * jnp.abs(jnp.sum(r ** 2 * dZ))
        q = F[k] * A / TWOPI
        B2 = jnp.sum(B ** 2 * w) / W
        Bmax = jnp.max(B)
        lam_max = 1.0 / jnp.maximum(Bmax, 1e-8)
        xi = jnp.asarray(_XI)
        wi = jnp.asarray(_WI)
        lam = 0.5 * lam_max * (xi + 1.0)
        wgt = 0.5 * lam_max * wi

        def integrand(la):
            root = jnp.sqrt(jnp.maximum(1.0 - la * B, 0.0))
            avg = jnp.sum(root * w) / W
            return la / jnp.maximum(avg, 1e-12)

        integral = jnp.sum(wgt * vmap(integrand)(lam))
        f_t = 1.0 - 0.75 * B2 * integral
        return {
            "q": q, "V": V, "D": D, "G": G, "A": A,
            "inv_r2": jnp.sum(w / r ** 2) / W,
            "B2": B2, "f_t": f_t,
            "R_in": jnp.min(rs), "R_out": jnp.max(rs),
            "Z_min": jnp.min(zs), "Z_max": jnp.max(zs),
            "Bp2": jnp.sum(Bp ** 2 * w) / W,
            "L": jnp.sum(dl),
            "eps": (jnp.max(rs) - jnp.min(rs)) / jnp.maximum(jnp.max(rs) + jnp.min(rs), 1e-8),
        }

    return vmap(one)(jnp.arange(n_rho))


def _inner_fix(surf, s, R_A, g: int = 6, frac: float = 0.3):
    """Inner surfaces whose traced contour collapsed onto the axis take near-axis scalings from surface ``g``.

    A surface k < g is collapsed when L_k / s_k < ``frac`` · L_g / s_g. Near the axis q, ⟨1/R²⟩ and ⟨B²⟩
    are constant, V, D, G and ⟨B_p²⟩ scale with s², L, ε and the minor radius with s, f_t with √s.
    """
    L = surf["L"]
    k = jnp.arange(L.size)
    ref = L[g] / s[g]
    bad = (k >= 1) & (k < g) & (L / jnp.maximum(s, 1e-12) < frac * ref)
    r1 = s / s[g]
    scal = {"q": 0, "inv_r2": 0, "B2": 0, "A": 0, "V": 2, "D": 2, "G": 2, "Bp2": 2, "L": 1, "eps": 1, "f_t": 0.5}
    out = dict(surf)
    for key, pw in scal.items():
        out[key] = jnp.where(bad, surf[key][g] * r1 ** pw, surf[key])
    for key in ("R_in", "R_out"):
        out[key] = jnp.where(bad, R_A + (surf[key][g] - R_A) * r1, surf[key])
    return out


def _axis_fix(surf, s, F_edge, R_A):
    x = s ** 2
    keys_even = ("q", "inv_r2", "B2", "eps", "Bp2")
    out = dict(surf)
    for key in keys_even:
        y0 = _lagrange0(surf[key][1], surf[key][2], surf[key][3], x[1], x[2], x[3])
        out[key] = surf[key].at[0].set(y0)
    for key in ("V", "D", "G", "A", "L"):
        out[key] = surf[key].at[0].set(0.0)
    out["f_t"] = surf["f_t"].at[0].set(0.0)
    out["R_in"] = surf["R_in"].at[0].set(R_A)
    out["R_out"] = surf["R_out"].at[0].set(R_A)
    # F is supplied by the caller on this mesh; keep index 0 as F_edge's axis value.
    return out


def build_surface_geometry(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted, spec, lam,
                           r_prev=None, geom_warm=False):
    """Line integrals on the √ψ_N mesh, plus ρ_tor and the diffusion coefficient K.

    ``geom_warm`` starts the ray roots from ``r_prev`` and falls back to the cold
    march when any bracket fails. The default leaves the cold path unchanged.
    """
    if geom_warm:
        R_s, Z_s, s, psiN, fell = flux_surfaces_warm(
            psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted, r_prev)
    else:
        R_s, Z_s, s, psiN = flux_surfaces(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted)
        fell = jnp.bool_(False)
    # F(ψ) from FF', with λ included. p is carried for β_p.
    grid = jnp.linspace(0.0, 1.0, 256)
    _pp, ff = evaluate(spec, jnp.sqrt(grid))
    ff = ff * lam
    dpsiN = grid[1] - grid[0]
    integ = jnp.cumsum((0.5 * (ff[1:] + ff[:-1]))[::-1])[::-1] * dpsiN
    integ = jnp.concatenate([integ, jnp.zeros(1)])
    dpsi = psi_A - psi_B
    F2 = spec.F_edge ** 2 + 2.0 * integ * dpsi
    F_grid = jnp.sign(spec.F_edge) * jnp.sqrt(jnp.maximum(F2, 0.0))
    F = jnp.interp(psiN, grid, F_grid)
    surf = _surface_integrals(psi, R, Z, R_s, Z_s, F, psi_A, psi_B)
    surf = _inner_fix(surf, s, R_A)
    surf = _axis_fix(surf, s, spec.F_edge, R_A)
    F = F.at[0].set(_lagrange0(F[1], F[2], F[3], s[1] ** 2, s[2] ** 2, s[3] ** 2))
    dpsi_abs = jnp.abs(psi_B - psi_A)
    q = jnp.abs(surf["q"])
    # Φ = 2π |ψ_B-ψ_A| ∫ q dψ_N, ψ_N = s² * edge_fraction
    trap = jnp.concatenate([
        jnp.zeros(1),
        jnp.cumsum(0.5 * (q[1:] + q[:-1]) * jnp.diff(psiN)),
    ])
    Phi = TWOPI * dpsi_abs * trap
    Phi_b = jnp.maximum(Phi[-1], 1e-12)
    rho = jnp.sqrt(jnp.maximum(Phi / Phi_b, 0.0))
    rho = jnp.maximum.accumulate(rho)
    rho = rho.at[0].set(0.0).at[-1].set(1.0)
    D = surf["D"]
    K = jnp.zeros_like(rho)
    nz = rho > 1e-8
    K = jnp.where(
        nz,
        PI * q * D / (MU0 * jnp.maximum(jnp.abs(F), 1e-8) * rho * Phi_b),
        0.0,
    )
    mono = jnp.all(jnp.diff(rho) > 1e-8)
    return {
        "R_s": R_s, "Z_s": Z_s, "s": s, "psiN": psiN, "F": F, "q": q,
        "V": surf["V"], "D": D, "G": surf["G"], "K": K, "rho": rho, "Phi": Phi, "Phi_b": Phi_b,
        "inv_r2": surf["inv_r2"], "B2": surf["B2"], "f_t": jnp.clip(surf["f_t"], 0.0, 0.99),
        "eps": surf["eps"], "R_in": surf["R_in"], "R_out": surf["R_out"],
        "Z_min": surf["Z_min"], "Z_max": surf["Z_max"],
        "Bp2": surf["Bp2"], "L": surf["L"], "I_enc": D / MU0,
        "monotonic": mono, "lcfs_R": R_s[-1], "lcfs_Z": Z_s[-1],
        "geom_fallback": fell, "r_rel": jnp.hypot(R_s - R_A, Z_s - Z_A),
    }


build_surface_geometry_jit = jax.jit(build_surface_geometry)
