"""One free-boundary step as a single ``jax.jit`` (``solver.engine: jax``).

The outer iteration is the host ``_outer_loop``: Anderson, then damped Picard,
half-step backtrack, one retry from the committed state when the extrapolated
start has no surface, then the accept gate and its strict Newton. ``gmres``
here uses CGS2. The host engine stays on modified Gram–Schmidt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from cedes.constants import E_CHARGE, MU0, TWOPI
from cedes.cde.solver import dirichlet_u, edge_flux, ffprime_nodes, half_fluxes, linear_response
from cedes.coupling.reduced import broyden_propose, broyden_secant, h_reset_now
from cedes.coupling.jkernels import (
    N_KNOT,
    anderson_init,
    anderson_reset,
    anderson_step,
    area_fraction,
    beta_poloidal,
    chi_amplitude,
    ff_blend,
    flatten_profile,
    gaussian_pair,
    internal_inductance,
    ip_boundary,
    kadomtsev_u,
    kinetic_ts,
    ohmic_arrays,
    pad_knots,
    peaking,
    poloidal_area,
    shaped_enclosed,
    shaped_source,
    shape_of_lcfs,
    sigma_pair,
    uniform_source,
    vs_full,
    clamp_u,
)
from cedes.coupling.jstate import JState, apply_jstate, to_jstate
from cedes.coupling.step import (
    StepError,
    StepRecord,
    _ip_scale,
    _locate,
    _locate_full,
    _locate_pinned,
    _locate_pinned_full,
    _mono_diag,
    _prepare,
)
from cedes.equilibrium.boundary import plasma_halfplanes
from cedes.equilibrium.critical import _dilate
from cedes.equilibrium.geometry import geometry_arrays
from cedes.equilibrium.interp import sample_psi
from cedes.equilibrium.newton import newton_krylov
from cedes.equilibrium.profiles import N_S, ProfileSpec, resample_jax
from cedes.equilibrium.residual import (
    external_flux, frozen_topology, limiter_excluded_close, make_coupled_eval,
    make_coupled_eval_compact,
)
from cedes.equilibrium.surfaces import N_THETA, build_surface_geometry
from cedes.transport.neoclassical import sauter_sigma


@dataclass(frozen=True)
class StepStatic:
    """Hashable compile key. Numeric knobs that change every step stay in ``params``."""

    nR: int
    nZ: int
    n_s: int
    n_e: int
    n_y: int
    n_lim: int
    n_ch: int
    n_k: int
    n_U: int
    vs_mode: str
    saw_mode: str
    fit_profile: str
    resistivity: str
    picard_only: bool
    freeze_mask: bool
    continuity: bool
    gmres_restart: int
    orth: str
    has_channels: bool
    stall_exit: bool = False
    implicit_ff: bool = False
    outer_reduce: str = "off"
    geom_warm: bool = False
    trace_outer: bool = False
    newton_mode: str = "newton"
    compact: bool = False
    mask_mode: str = "hard"


def _topo_on(static: StepStatic) -> bool:
    """Compact residual or a live fractional mask. Rescue (frozen mask) stays on the old tree."""
    return bool(static.compact) or (static.mask_mode == "frac" and not static.freeze_mask)


def _s_fix(n):
    return jnp.linspace(0.0, 1.0, n)


def _blank_ev(static: StepStatic):
    """Fixed-shape trial. Unused slots stay zero; ``pre_ok`` says the frozen map ran."""
    nR, nZ, ns, ne, ny = static.nR, static.nZ, static.n_s, static.n_e, static.n_y
    n_lim, n_ch = static.n_lim, static.n_ch
    n_grid = nR * nZ
    n_base = ne - 11
    n_x = n_grid + n_base + ns + 1
    z = jnp.float64
    i = jnp.int32

    def f():
        return jnp.zeros((), dtype=z)

    def b():
        return jnp.zeros((), dtype=jnp.bool_)

    ev = {
        "psi_pl": jnp.zeros((nR, nZ), dtype=z),
        "I_e": jnp.zeros((ne,), dtype=z),
        "Iy": jnp.zeros((ny,), dtype=z),
        "ff": jnp.zeros((ns,), dtype=z),
        "u": jnp.zeros((ns,), dtype=z),
        "s": jnp.zeros((ns,), dtype=z),
        "pprime": jnp.zeros((ns,), dtype=z),
        "ff_gs": jnp.zeros((ns,), dtype=z),
        "w0": jnp.zeros((ns - 1,), dtype=z),
        "w1": jnp.zeros((ns - 1,), dtype=z),
        "mass": jnp.zeros((ns,), dtype=z),
        "a_conv": jnp.zeros((ns,), dtype=z),
        "s_src": jnp.zeros((ns,), dtype=z),
        "K_half": jnp.zeros((ns - 1,), dtype=z),
        "F": jnp.zeros((ns,), dtype=z),
        "V": jnp.zeros((ns,), dtype=z),
        "inv_r2": jnp.zeros((ns,), dtype=z),
        "rho": jnp.zeros((ns,), dtype=z),
        "q": jnp.zeros((ns,), dtype=z),
        "I_enc": jnp.zeros((ns,), dtype=z),
        "R_geo": jnp.zeros((ns,), dtype=z),
        "eps": jnp.zeros((ns,), dtype=z),
        "Te": jnp.zeros((ns,), dtype=z),
        "ne": jnp.zeros((ns,), dtype=z),
        "theta": jnp.zeros((ns,), dtype=z),
        "mask": jnp.zeros((nR, nZ), dtype=jnp.bool_),
        "lim": jnp.zeros((n_lim,), dtype=jnp.bool_),
        "lcfs_R": jnp.zeros((128,), dtype=z),
        "lcfs_Z": jnp.zeros((128,), dtype=z),
        "surf_rho": jnp.zeros((ns,), dtype=z),
        "surf_s": jnp.zeros((ns,), dtype=z),
        "surf_q": jnp.zeros((ns,), dtype=z),
        "surf_F": jnp.zeros((ns,), dtype=z),
        "surf_L": jnp.zeros((ns,), dtype=z),
        "s_ch": jnp.zeros((n_ch,), dtype=z),
        "x": jnp.zeros((n_x,), dtype=z),
        "pid": jnp.zeros((5,), dtype=z),
        "lam": f(), "Ip": f(), "Ip_1d": f(), "R_A": f(), "Z_A": f(),
        "psi_A": f(), "psi_B": f(), "f_RA": f(), "f_ZA": f(), "f_psiA": f(), "f_psiB": f(),
        "resid": f(), "rms": f(), "v_rec": f(), "delta": f(), "a0": f(), "a1": f(),
        "Phi_b": f(), "h": f(), "q0": f(), "q95": f(), "volume": f(), "L": f(),
        "Bp2": f(), "p_ohm": f(), "te0": f(), "ne0": f(), "rho_ts": f(),
        "Te_ts": f(), "ne_ts": f(), "F_edge": f(),
        "n_newton": jnp.zeros((), dtype=i),
        "n_gmres": jnp.zeros((), dtype=i),
        "n_eval": jnp.zeros((), dtype=i),
        "strict": b(), "converged": b(), "has_axis": b(), "pre_ok": b(),
        "diverted": b(),
    }
    if _topo_on(static):
        ev["x_pts"] = jnp.zeros((4, 3), dtype=z)
        ev["x_cand"] = jnp.zeros((4,), dtype=jnp.bool_)
        ev["x_ok"] = jnp.zeros((4,), dtype=jnp.bool_)
        ev["cand"] = jnp.zeros((nR, nZ), dtype=jnp.bool_)
    if static.compact:
        ev["psi_tot"] = jnp.zeros((nR, nZ), dtype=z)
    return ev


def _sizes(static: StepStatic):
    n_grid = static.nR * static.nZ
    n_int = (static.nR - 2) * (static.nZ - 2)
    n_base = static.n_e - 11
    n_prefix = n_grid + n_base + static.n_s
    return n_grid, n_int, n_base, n_prefix, n_prefix + 1


@partial(jax.jit, static_argnames=("static",))
def step_core(js: JState, params, tables, solver, static: StepStatic):
    """One discharge step. ``status`` 0 is a commit; 1–7 are the host ``StepError`` codes."""
    n_grid, n_int, n_base, n_prefix, n_x = _sizes(static)
    ns = static.n_s
    s_fix = _s_fix(ns)
    blank = _blank_ev(static)
    sign = js.sign_ip
    dt_ms = params["dt"]
    dt_s = dt_ms * 1.0e-3

    def scale_of():
        sc_psi = jnp.maximum(jnp.abs(js.psi_A - js.psi_B), 1e-6)
        sc_i = jnp.sqrt(jnp.mean(js.I_e[11:] ** 2))
        sc_i = jnp.maximum(sc_i, jnp.maximum(0.01 * jnp.abs(js.ip), 1.0e2))
        sc_ff = jnp.maximum(jnp.sqrt(jnp.mean(js.ffprime ** 2)), 1e-6)
        sc_v = jnp.maximum(params["vmax"], 1.0)
        return jnp.concatenate([
            jnp.full((n_grid,), sc_psi), jnp.full((n_base,), sc_i),
            jnp.full((ns,), sc_ff), jnp.array([sc_v]),
        ])

    scale = scale_of()

    def on_fix(s, ff):
        return resample_jax(s, ff, s_fix)

    def pack(psi, i_unk, s, ff, v):
        return jnp.concatenate([jnp.ravel(psi), jnp.ravel(i_unk), on_fix(s, ff), jnp.array([v])]) / scale

    def unpack(x):
        y = x * scale
        psi = y[:n_grid].reshape((static.nR, static.nZ))
        i_e = js.I_e.at[11:].set(y[n_grid:n_grid + n_base])
        i_e = i_e.at[:static.n_k].set(params["I_known"])
        ff = y[n_grid + n_base:n_prefix]
        return psi, i_e, ff, y[-1]

    def blocks(f):
        cur = f[n_grid:n_grid + n_base]
        return jnp.array([
            jnp.sqrt(jnp.mean(f[:n_grid] ** 2)),
            jnp.sqrt(jnp.mean(cur ** 2)),
            jnp.sqrt(jnp.mean(f[n_grid + n_base:n_prefix] ** 2)),
        ])

    def ni_of(geo_s, rho, F, V, R_geo, sigma, K_half, h):
        """Enclosed non-inductive current and its control-volume source. Zeros when unused."""
        I = params["i_ni"]
        if static.fit_profile == "none":
            z = jnp.zeros((ns,), dtype=jnp.float64)
            return z, z
        if static.fit_profile == "current":
            q = half_fluxes(K_half, js.u, h)
            mid = 0.5 * (q[1:] + q[:-1])
            enc_shape = jnp.concatenate([jnp.zeros(1), mid, q[-1:]])
            enc_shape = enc_shape * jnp.where(q[-1] >= 0.0, 1.0, -1.0)
            return shaped_enclosed(enc_shape, I), shaped_source(rho, F, enc_shape, I)
        if static.fit_profile == "sigma":
            return sigma_pair(rho, F, V, R_geo, sigma, I)
        if static.fit_profile == "uniform":
            enc = I * area_fraction(V, R_geo)
            return enc, uniform_source(rho, F, V, R_geo, I)
        return gaussian_pair(rho, F, I, params["ni_rho0"], params["ni_width"])

    def ff_of(u, frozen):
        qh = half_fluxes(frozen["K_half"], u, frozen["h"])
        qe = edge_flux(frozen["mass"], frozen["K_half"], u, js.u, frozen["a_conv"],
                       frozen["s_src"], dt_s, frozen["h"])
        ff = ffprime_nodes(frozen["F"], qh, qe, frozen["V"], frozen["inv_r2"],
                           frozen["pprime"], frozen["s"])
        ck = resample_jax(s_fix, params["ff_ck"], frozen["s"])
        held = resample_jax(s_fix, params["ff_hold"], frozen["s"])
        return ff_blend(
            ff, frozen["s"], ck, params["w_ff"], params["t_next"], js.t_handover_ms,
            params["hold_ff"], held,
        )

    def after_newton(frozen, extras, nrm, k, ng, n_ev, done, x, V_e, force_strict):
        ev = dict(blank)
        for key in ("s", "pprime", "ff_gs", "w0", "w1", "mass", "a_conv", "s_src", "K_half",
                    "F", "V", "inv_r2", "rho", "q", "I_enc", "R_geo", "eps", "Te", "ne",
                    "theta", "mask", "lim", "lcfs_R", "lcfs_Z", "surf_rho", "surf_s",
                    "surf_q", "surf_F", "surf_L", "s_ch"):
            ev[key] = frozen[key]
        ev["f_RA"] = frozen["f_RA"]
        ev["f_ZA"] = frozen["f_ZA"]
        ev["f_psiA"] = frozen["f_psiA"]
        ev["f_psiB"] = frozen["f_psiB"]
        ev["a0"] = frozen["a0"]
        ev["a1"] = frozen["a1"]
        ev["Phi_b"] = frozen["Phi_b"]
        ev["h"] = frozen["h"]
        ev["q0"] = frozen["q0"]
        ev["q95"] = frozen["q95"]
        ev["volume"] = frozen["volume"]
        ev["L"] = frozen["L"]
        ev["Bp2"] = frozen["Bp2"]
        ev["p_ohm"] = frozen["p_ohm"]
        ev["te0"] = frozen["te0"]
        ev["ne0"] = frozen["ne0"]
        ev["rho_ts"] = frozen["rho_ts"]
        ev["Te_ts"] = frozen["Te_ts"]
        ev["ne_ts"] = frozen["ne_ts"]
        ev["F_edge"] = frozen["F_edge"]
        ev["diverted"] = frozen["diverted"]
        ev["pre_ok"] = jnp.bool_(True)
        ev["x"] = x
        Ip = extras["Ip"]
        lam = extras["lam"]
        rms = nrm / jnp.sqrt(jnp.float64(n_int + 1 + n_base))
        has = extras["has_axis"]
        finite = jnp.isfinite(Ip)
        strict_ok = has & finite & (done | (rms <= 2.5e-5))
        usable = strict_ok if force_strict else (strict_ok | (has & finite))
        ev["psi_pl"] = extras["psi_pl"]
        ev["Iy"] = extras["Iy"]
        ev["lam"] = lam
        ev["Ip"] = Ip
        ev["Ip_1d"] = extras["Ip_1d"]
        ev["R_A"] = extras["R_A"]
        ev["Z_A"] = extras["Z_A"]
        ev["psi_A"] = extras["psi_A"]
        ev["psi_B"] = extras["psi_B"]
        ev["resid"] = nrm
        ev["rms"] = rms
        ev["has_axis"] = has
        ev["converged"] = done
        ev["strict"] = strict_ok
        ev["n_newton"] = k
        ev["n_gmres"] = ng
        ev["n_eval"] = n_ev
        i_new = extras["I_e"]
        if static.n_k:
            i_new = i_new.at[params["known"]].set(params["I_known"])
        ev["I_e"] = i_new
        bad_a1 = params["in_window"] & (jnp.abs(frozen["a1"]) < 1e-8)
        u_b = -sign * extras["psi_B"]
        _a0, _a1, ub1, delta = ip_boundary(
            frozen["a0"], frozen["a1"], u_b, params["delta"], params["in_window"],
            params["i_target"], params["w_ip"])
        ev["u"] = dirichlet_u(frozen["w0"], frozen["w1"], ub1)
        ev["ff"] = ff_of(ev["u"], frozen)
        ev["delta"] = delta
        lam_bad = jnp.abs(lam - 1.0) > params["lam_tol"]
        # Usable-but-λ on a strict pass is a hard StepError. An inexact pass only rejects the trial.
        hard = (bad_a1 | (usable & lam_bad)) if force_strict else bad_a1
        code = jnp.where(bad_a1, jnp.int32(7), jnp.where(~usable, jnp.int32(3), jnp.where(lam_bad, jnp.int32(1), jnp.int32(0))))
        if force_strict:
            code = jnp.where(bad_a1, jnp.int32(7), jnp.where(~usable, jnp.int32(3), jnp.where(lam_bad, jnp.int32(8), jnp.int32(0))))
            hard = bad_a1 | (usable & lam_bad)
        accepted = code == 0
        v_rec = params["v_phys"]
        pid = params["pid0"]
        V_out = V_e
        Z = extras["Z_A"]
        if static.vs_mode == "outer":
            v_new, pid_new = vs_full(Z, params["law"])
            # The committed voltage is the one this trial was evaluated at, not the next guess.
            v_rec = x[-1] * scale[-1]
            pid = pid_new
            del v_new
        elif static.vs_mode == "newton":
            v_cmd, pid_new = vs_full(Z, params["law"])
            v_rec = v_cmd
            pid = pid_new
            V_out = jnp.where(accepted, V_e.at[11].set(v_cmd / params["vs_turns"]), V_e)
        elif static.vs_mode == "hold":
            v_cmd = extras["v_vs"]
            v_rec = v_cmd
            pid = jnp.array([0.0, 0.0, 0.0, v_cmd, 1.0])
            V_out = jnp.where(accepted, V_e.at[11].set(v_cmd / params["vs_turns"]), V_e)
        ev["v_rec"] = v_rec
        ev["pid"] = pid
        if _topo_on(static):
            ev["x_pts"] = frozen["x_pts"]
            ev["x_cand"] = frozen["x_cand"]
            ev["x_ok"] = frozen["x_ok"]
            ev["cand"] = frozen["cand"]
        if static.compact:
            ev["psi_tot"] = frozen["psi_tot"]
        return ev, code, hard, ng, n_ev, jnp.where(accepted, k, jnp.int32(0)), V_out, accepted

    def newton_call(frozen, psi_g, iy_g, lam_g, V_e, x, force_strict):
        psi_s = jnp.maximum(
            MU0 * jnp.abs(params["ip_scale"]) * jnp.maximum(frozen["f_RA"], 0.3) / TWOPI, 1e-4)
        s_u = s_fix
        spec = ProfileSpec(
            s_nodes=s_u,
            pprime=resample_jax(frozen["s"], frozen["pprime"], s_u),
            ffprime=resample_jax(frozen["s"], frozen["ff_gs"], s_u),
            Ip_target=params["ip_scale"],
            F_edge=js.F_edge,
        )
        a0u, a1u, _ub, _d = ip_boundary(
            frozen["a0"], frozen["a1"], jnp.float64(0.0), params["delta"], params["in_window"],
            params["i_target"], params["w_ip"])
        max_iter = params["newton_max"]
        if not force_strict:
            max_iter = jnp.where(params["outer_newton"] == 0, params["newton_max"], params["outer_newton"])
        vs = None
        vs_hold = False
        if static.vs_mode in ("newton", "hold"):
            vs = (11, params["vs_turns"], params["law"])
            vs_hold = static.vs_mode == "hold"
        spec_fn = None
        if static.implicit_ff:
            def spec_fn(psi_B):
                ub = -sign * psi_B
                _a0, _a1, ub1, _d = ip_boundary(
                    frozen["a0"], frozen["a1"], ub, params["delta"], params["in_window"],
                    params["i_target"], params["w_ip"])
                uu = dirichlet_u(frozen["w0"], frozen["w1"], ub1)
                ffn = ff_of(uu, frozen)
                return ProfileSpec(
                    s_nodes=s_u, pprime=spec.pprime,
                    ffprime=resample_jax(frozen["s"], ffn, s_u),
                    Ip_target=spec.Ip_target, F_edge=spec.F_edge,
                )
        args = (
            tables, spec, solver,
            params["known"], params["unknown"], tables.M_ee, tables.M_ey,
            js.I_e, params["I_known"], js.Iy, V_e, params["R_e"],
            psi_s, dt_s, a0u, a1u, sign,
            static.n_U, static.n_k, static.n_e, 13, static.n_y, static.nR - 2, static.nZ - 2,
            frozen["f_RA"], frozen["f_ZA"], frozen["f_psiA"], frozen["f_psiB"],
            frozen["mask"], frozen["diverted"], jnp.zeros((4, 3)),
        )
        kw = dict(vs=vs, lim_ok=frozen["lim"], vs_hold=vs_hold, spec_fn=spec_fn)
        n_cfb = jnp.int32(0)
        n_lmiss = jnp.int32(0)
        use_frac = static.mask_mode == "frac" and not static.freeze_mask
        if static.compact:
            topo = frozen_topology(
                frozen["psi_tot"], jnp.zeros_like(js.I_e), tables, frozen["f_RA"], frozen["f_ZA"],
                frozen["x_pts"], frozen["x_cand"], frozen["x_ok"], frozen["lim"],
                frozen["mask"], tables.inside_limiter, sign, mask_mode=static.mask_mode if use_frac else "hard",
            )
            eval_c, _pack_c, _pred_c = make_coupled_eval_compact(*args, topo=topo, **kw)
            eval_f, _pack, predict = make_coupled_eval(*args, cand=topo["cand"], frac=use_frac, **kw)

            def eval_fn(xx):
                return lax.cond(topo["over"], eval_f, eval_c, xx)

            n_cfb = topo["over"].astype(jnp.int32)
        elif use_frac:
            eval_fn, _pack, predict = make_coupled_eval(*args, cand=frozen["cand"], frac=True, **kw)
        else:
            eval_fn, _pack, predict = make_coupled_eval(*args, **kw)
        x0 = _pack(psi_g, lam_g, predict(iy_g))
        _x, _F, extras, nrm, k, ng, done, _rh, n_ev = newton_krylov(
            eval_fn, x0, n_int, max_iter, params["newton_tol"],
            restart=static.gmres_restart, orth=static.orth, mode=static.newton_mode,
        )
        if static.compact and force_strict:
            psi_end = extras["psi_pl"] + external_flux(tables, extras["I_e"][:13], extras["I_e"][13:])
            samples = tables.limiter_samples
            signed_k = sign * sample_psi(
                psi_end, tables.R, tables.Z,
                samples[topo["lim_k"], 0], samples[topo["lim_k"], 1],
            )
            max_signed = jnp.max(jnp.where(topo["lim_keep"], signed_k, -1.0e30))
            missed = limiter_excluded_close(
                psi_end, tables, frozen["lim"], topo["lim_k"], topo["lim_keep"],
                sign * max_signed, sign,
            )
            n_lmiss = jnp.where(topo["over"], jnp.int32(0), missed.astype(jnp.int32))
        ev, code, hard, ng, n_ev, nn, V_out, accepted = after_newton(
            frozen, extras, nrm, k, ng, n_ev, done, x, V_e, force_strict)
        return ev, code, hard, ng, n_ev, nn, V_out, accepted, extras["n_gmres_full"], n_cfb, n_lmiss

    def frozen_from_ev(ev):
        return {key: ev[key] for key in (
            "s", "pprime", "ff_gs", "w0", "w1", "mass", "a_conv", "s_src", "K_half",
            "F", "V", "inv_r2", "rho", "q", "I_enc", "R_geo", "eps", "Te", "ne",
            "theta", "mask", "lim", "lcfs_R", "lcfs_Z", "surf_rho", "surf_s",
            "surf_q", "surf_F", "surf_L", "s_ch",
        )} | {
            "f_RA": ev["f_RA"], "f_ZA": ev["f_ZA"], "f_psiA": ev["f_psiA"], "f_psiB": ev["f_psiB"],
            "a0": ev["a0"], "a1": ev["a1"], "Phi_b": ev["Phi_b"], "h": ev["h"],
            "q0": ev["q0"], "q95": ev["q95"], "volume": ev["volume"], "L": ev["L"],
            "Bp2": ev["Bp2"], "p_ohm": ev["p_ohm"], "te0": ev["te0"], "ne0": ev["ne0"],
            "rho_ts": ev["rho_ts"], "Te_ts": ev["Te_ts"], "ne_ts": ev["ne_ts"],
            "F_edge": ev["F_edge"], "diverted": ev["diverted"],
        } | ({
            "x_pts": ev["x_pts"], "x_cand": ev["x_cand"], "x_ok": ev["x_ok"], "cand": ev["cand"],
        } if _topo_on(static) else {}) | ({
            "psi_tot": ev["psi_tot"],
        } if static.compact else {})

    def _side(n_call, n_fb, n_full, r_rel, r_ok, n_cfb=0, n_lmiss=0):
        return {
            "n_gcall": jnp.asarray(n_call, dtype=jnp.int32),
            "n_gfb": jnp.asarray(n_fb, dtype=jnp.int32),
            "n_gfull": jnp.asarray(n_full, dtype=jnp.int32),
            "n_cfb": jnp.asarray(n_cfb, dtype=jnp.int32),
            "n_lmiss": jnp.asarray(n_lmiss, dtype=jnp.int32),
            "r_rel": r_rel,
            "r_ok": jnp.asarray(r_ok, dtype=jnp.bool_),
        }

    def map_then(x, iy_g, lam_g, V_e, force_strict, pre_ev, r_prev):
        r_blank = jnp.zeros((ns, N_THETA), dtype=jnp.float64)
        if force_strict:
            psi_g, _ie, _ff, _v = unpack(x)
            ev, code, hard, ng, ne, nn, V_out, accepted, n_full, n_cfb, n_lmiss = newton_call(
                frozen_from_ev(pre_ev), psi_g, iy_g, lam_g, V_e, x, True)
            return ev, code, hard, ng, ne, nn, V_out, accepted, _side(0, 0, n_full, r_prev, False, n_cfb, n_lmiss)
        psi_it, i_it, ff_y, v = unpack(x)
        V_use = V_e
        if static.vs_mode == "outer":
            V_use = V_e.at[11].set(v / params["vs_turns"])
        psi_ext = external_flux(tables, i_it[:13], i_it[13:])
        psi = psi_it + psi_ext

        if _topo_on(static):
            def free_loc(_):
                return _locate_full(psi, tables, sign)

            def pin_loc(_):
                return _locate_pinned_full(psi, tables, sign, params["lim_pin"])

            loc = lax.cond(params["pin_valid"], pin_loc, free_loc, None)
            (has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, lim_ok,
             x_pts, x_cand, x_ok) = loc
        else:
            def free_loc(_):
                return _locate(psi, tables, sign)

            def pin_loc(_):
                return _locate_pinned(psi, tables, sign, params["lim_pin"])

            loc = lax.cond(params["pin_valid"], pin_loc, free_loc, None)
            has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, lim_ok = loc
            x_pts = x_cand = x_ok = None
        if static.freeze_mask:
            mask = params["mask_pin"]

        def reject(code, surf, called):
            ev = dict(blank)
            ev["surf_rho"] = surf["surf_rho"]
            ev["surf_s"] = surf["surf_s"]
            ev["surf_q"] = surf["surf_q"]
            ev["surf_F"] = surf["surf_F"]
            ev["surf_L"] = surf["surf_L"]
            ev["F_edge"] = js.F_edge
            ev["f_psiA"] = psi_A
            ev["f_psiB"] = psi_B
            ev["ff_gs"] = ff_y
            z = jnp.int32(0)
            return ev, code, False, z, z, z, V_use, False, _side(called, 0, 0, r_blank, False)

        def build(_):
            spec_g = ProfileSpec(
                s_nodes=s_fix, pprime=jnp.zeros((ns,), dtype=jnp.float64),
                ffprime=resample_jax(s_fix, ff_y, s_fix), Ip_target=jnp.float64(1.0), F_edge=js.F_edge,
            )
            raw = build_surface_geometry(
                psi, tables.R, tables.Z, R_A, Z_A, psi_A, psi_B, diverted, spec_g, jnp.float64(1.0),
                r_prev=r_prev, geom_warm=static.geom_warm,
            )
            geo = geometry_arrays(raw, js.F_edge)
            kin = kinetic_ts(
                geo["rho"], geo["s"], geo["s"], geo["q"], geo["Phi_b"], params["t_kin"],
                params["te_kr"], params["te_ky"], params["ne_kr"], params["ne_ky"],
                js.s_ck, js.pprime_ck, sign, js.t0_ms, params["blend_ms"],
                params["te_scale"], params["te_offset"], params["ne_scale"], params["ne_offset"],
                params["te_edge"], params["ti_over_te"], params["zeff"], params["z_imp"],
                jnp.float64(0.0),
            )
            # ρ of the single Thomson point, clipped. The chord knots were built on the host.
            den = jnp.where(jnp.abs(psi_B - psi_A) > 1e-12, psi_B - psi_A, 1e-12)
            psi_ts = sample_psi(psi, tables.R, tables.Z, params["Rts"], params["Zts"])
            psiN_ts = jnp.clip((psi_ts - psi_A) / den, 0.0, 1.0)
            rho_ts = jnp.interp(jnp.sqrt(psiN_ts), geo["s"], geo["rho"])
            Te_ts = jnp.interp(rho_ts, geo["rho"], kin["Te"])
            ne_ts = jnp.interp(rho_ts, geo["rho"], kin["ne"])
            sigma = sauter_sigma(
                kin["Te"], kin["ne"], geo["q"], geo["R_geo_s"], jnp.maximum(geo["eps"], 1e-3),
                params["sigma_scale"], params["coeff"], kind=static.resistivity,
            )
            enc, src = ni_of(geo["s"], geo["rho"], geo["F"], geo["V"], geo["R_geo_s"], sigma,
                             geo["K_half"], geo["h"])
            theta, _grad, _penc, p_ohm = ohmic_arrays(
                geo["rho"], geo["V"], geo["I_enc"], sigma, geo["inv_r2"], geo["q"], geo["G"],
                geo["Phi_b"], kin["ne"], params["chi_c"], params["f_rad"], params["rho_mix"],
                params["chi_mix"], enc, jnp.zeros_like(enc),
            )
            beta_cde = ((geo["Phi_b"] - js.Phi_b) / jnp.maximum(dt_s, 1e-6)) / (2.0 * jnp.maximum(js.Phi_b, 1e-12))
            C = 2.0 * sigma * geo["rho"] * geo["Phi_b"] / jnp.maximum(geo["F"] ** 2, 1e-8)
            a0, a1, w0, w1, mass, a_conv = linear_response(
                C, geo["K_half"], geo["F"][-1], geo["rho"], js.u, dt_s, beta_cde, src)
            s_ch = jnp.zeros((static.n_ch,), dtype=jnp.float64)
            if static.has_channels:
                psi_ch = sample_psi(psi, tables.R, tables.Z, params["ch_R"], params["ch_Z"])
                s_ch = jnp.sqrt(jnp.maximum((psi_ch - psi_A) / den, 0.0))
            ff_gs = resample_jax(s_fix, ff_y, geo["s"])
            frozen = {
                "s": geo["s"], "pprime": kin["pprime"], "ff_gs": ff_gs,
                "w0": w0, "w1": w1, "mass": mass, "a_conv": a_conv, "s_src": src,
                "K_half": geo["K_half"], "F": geo["F"], "V": geo["V"], "inv_r2": geo["inv_r2"],
                "rho": geo["rho"], "q": geo["q"], "I_enc": geo["I_enc"], "R_geo": geo["R_geo_s"],
                "eps": geo["eps"], "Te": kin["Te"], "ne": kin["ne"], "theta": theta,
                "mask": mask, "lim": lim_ok, "lcfs_R": geo["lcfs_R"], "lcfs_Z": geo["lcfs_Z"],
                "surf_rho": geo["surf_rho"], "surf_s": geo["surf_s"], "surf_q": geo["surf_q"],
                "surf_F": geo["surf_F"], "surf_L": geo["surf_L"], "s_ch": s_ch,
                "f_RA": R_A, "f_ZA": Z_A, "f_psiA": psi_A, "f_psiB": psi_B,
                "a0": a0, "a1": a1, "Phi_b": geo["Phi_b"], "h": geo["h"],
                "q0": geo["q0"], "q95": geo["q95"], "volume": geo["volume"], "L": geo["L"],
                "Bp2": geo["Bp2_vol"], "p_ohm": p_ohm, "te0": kin["te0"], "ne0": kin["ne0"],
                "rho_ts": rho_ts, "Te_ts": Te_ts, "ne_ts": ne_ts,
                "F_edge": js.F_edge, "diverted": diverted,
            }
            if _topo_on(static):
                if static.mask_mode == "frac" and not static.freeze_mask:
                    half = plasma_halfplanes(tables.R, tables.Z, x_pts, x_ok, R_A, Z_A)
                    cand = _dilate(mask, 1) & (tables.inside_limiter > 0.5) & half
                else:
                    cand = mask
                frozen["x_pts"] = x_pts
                frozen["x_cand"] = x_cand
                frozen["x_ok"] = x_ok
                frozen["cand"] = cand
            if static.compact:
                frozen["psi_tot"] = psi

            def bad_geom(_):
                ev, code, hard, ng, ne, nn, V_out, accepted, _side0 = reject(jnp.int32(2), frozen, 1)
                side = _side(1, raw["geom_fallback"], 0, raw["r_rel"], True)
                return ev, code, hard, ng, ne, nn, V_out, accepted, side

            def ok_geom(_):
                ev, code, hard, ng, ne, nn, V_out, accepted, n_full, n_cfb, n_lmiss = newton_call(
                    frozen, psi_it, iy_g, lam_g, V_use, x, False)
                side = _side(1, raw["geom_fallback"], n_full, raw["r_rel"], True, n_cfb, n_lmiss)
                return ev, code, hard, ng, ne, nn, V_out, accepted, side

            return lax.cond(geo["monotonic"], ok_geom, bad_geom, None)

        def no_axis(_):
            return reject(jnp.int32(6), blank, 0)

        return lax.cond(has, build, no_axis, None)

    # ---- outer iteration ----
    ff_s0 = jnp.where(js.ff_fp_ok, s_fix, js.s_ff)
    ff_y0 = jnp.where(js.ff_fp_ok, js.ff_fp, js.ffprime)
    v0 = jnp.where(static.vs_mode == "outer", params["v_phys"], jnp.float64(0.0))
    x_now = pack(js.psi_pl, js.I_e[11:], ff_s0, ff_y0, v0)
    r_ex = dt_ms / jnp.maximum(js.dt_prev, 1e-9)
    prev = js.x_prev / scale[:n_prefix]
    x_ex = x_now.at[:n_prefix].set(x_now[:n_prefix] + r_ex * (x_now[:n_prefix] - prev))
    iy_ex = js.Iy + r_ex * (js.Iy - js.Iy_prev)
    extrapolated = params["extrapolate"] & js.x_prev_ok
    x_start0 = jnp.where(extrapolated, x_ex, x_now)
    iy_start0 = jnp.where(extrapolated, iy_ex, js.Iy)

    n_red = ns if static.vs_mode != "outer" else ns + 1
    if static.vs_mode != "outer":
        red = slice(n_grid + n_base, n_prefix)
    else:
        red = jnp.arange(n_grid + n_base, n_prefix + 1)

    def empty_pass(x_start, iy_start, swapped, V_e, n_gmres, n_eval, n_lam, n_geom,
                   n_gcall, n_gfb, n_gfull, n_cfb, n_lmiss):
        return {
            "ok": jnp.bool_(False), "fail": jnp.bool_(True), "hard": jnp.bool_(False),
            "code": jnp.int32(0), "at_start": jnp.bool_(False), "stash": jnp.bool_(False),
            "stall_res": jnp.float64(jnp.inf), "stall_ev": blank, "stall_nn": jnp.int32(0),
            "ev": blank, "res": jnp.float64(jnp.inf), "n_outer": jnp.int32(0),
            "n_newton": jnp.int32(0), "n_gmres": n_gmres, "n_eval": n_eval,
            "n_lam": n_lam, "n_geom": n_geom,
            "n_gcall": n_gcall, "n_gfb": n_gfb, "n_gfull": n_gfull,
            "n_cfb": n_cfb, "n_lmiss": n_lmiss,
            "r_rel": jnp.zeros((ns, N_THETA)), "r_ok": jnp.bool_(False),
            "H": jnp.zeros((n_red, n_red)),
            "tr_res": jnp.full((32,), jnp.inf), "tr_dip": jnp.full((32,), jnp.inf),
            "tr_dax": jnp.full((32,), jnp.inf), "tr_nmask": jnp.zeros((32,), dtype=jnp.int32),
            "tr_rpsi": jnp.full((32,), jnp.inf), "tr_rcur": jnp.full((32,), jnp.inf),
            "tr_rff": jnp.full((32,), jnp.inf), "tr_nflip": jnp.zeros((32,), dtype=jnp.int32),
            "tr_lim": jnp.full((32,), -1, dtype=jnp.int32), "tr_strict": jnp.zeros((32,), dtype=jnp.int32),
            "picard": jnp.bool_(False),
            "x_start": x_start, "iy_start": iy_start, "swapped": swapped, "V_e": V_e,
            "has_reject": jnp.bool_(False), "rej_lam": jnp.float64(0.0),
            "rej_resid": jnp.float64(0.0), "rej_rms": jnp.float64(0.0),
            "rej_Ip": jnp.float64(0.0), "rej_nn": jnp.int32(0),
            "rej_psiA": jnp.float64(0.0), "rej_psiB": jnp.float64(0.0),
            "rej_ff": jnp.zeros((ns,), dtype=jnp.float64),
            "rej_rho": jnp.zeros((ns,), dtype=jnp.float64),
            "rej_s": jnp.zeros((ns,), dtype=jnp.float64),
            "rej_q": jnp.zeros((ns,), dtype=jnp.float64),
            "rej_F": jnp.zeros((ns,), dtype=jnp.float64),
            "rej_L": jnp.zeros((ns,), dtype=jnp.float64),
        }

    def one_attempt(x_start, iy_start, use_anderson, V_e, n_gmres, n_eval, n_lam, n_geom,
                    n_gcall, n_gfb, n_gfull, n_cfb, n_lmiss, r_rel, r_ok, picard):
        hist0 = anderson_init(n_red, m=8) if static.outer_reduce == "anderson" else anderson_init(n_x)
        carry = {
            "x": x_start, "x_good": x_start, "iy": iy_start, "lam": js.lam,
            "has_prev": jnp.bool_(False), "ev": blank, "best_ev": blank,
            "best_res": jnp.float64(jnp.inf), "best_ok": jnp.bool_(False),
            "res": jnp.float64(jnp.inf), "k": jnp.int32(0), "n_back": jnp.int32(0),
            "n_newton": jnp.int32(0), "n_gmres": n_gmres, "n_eval": n_eval,
            "n_lam": n_lam, "n_geom": n_geom,
            "n_gcall": n_gcall, "n_gfb": n_gfb, "n_gfull": n_gfull,
            "n_cfb": n_cfb, "n_lmiss": n_lmiss,
            "hist": hist0, "V_e": V_e,
            "stop": jnp.bool_(False), "ok": jnp.bool_(False), "fail": jnp.bool_(False),
            "hard": jnp.bool_(False), "code": jnp.int32(0), "at_start": jnp.bool_(False),
            "stash": jnp.bool_(False), "n_outer": jnp.int32(0),
            "has_reject": jnp.bool_(False), "rej_ev": blank,
        }
        if static.stall_exit:
            carry["res_hist"] = jnp.full((32,), jnp.inf)
            carry["early"] = jnp.bool_(False)
        if static.geom_warm:
            carry["r_rel"] = r_rel
            carry["r_ok"] = r_ok
        if static.outer_reduce == "broyden":
            fresh = -params["a_beta"] * jnp.eye(n_red)
            carry["H"] = jnp.where(js.H_ok, js.H_outer, fresh)
            carry["y_prev"] = jnp.zeros((n_red,))
            carry["r_prev"] = jnp.zeros((n_red,))
            carry["y_now"] = jnp.zeros((n_red,))
            carry["r_now"] = jnp.zeros((n_red,))
            carry["has_r"] = jnp.bool_(False)
        if static.trace_outer:
            carry["tr_res"] = jnp.full((32,), jnp.inf)
            carry["tr_dip"] = jnp.full((32,), jnp.inf)
            carry["tr_dax"] = jnp.full((32,), jnp.inf)
            carry["tr_nmask"] = jnp.zeros((32,), dtype=jnp.int32)
            carry["tr_rpsi"] = jnp.full((32,), jnp.inf)
            carry["tr_rcur"] = jnp.full((32,), jnp.inf)
            carry["tr_rff"] = jnp.full((32,), jnp.inf)
            carry["tr_nflip"] = jnp.zeros((32,), dtype=jnp.int32)
            carry["tr_lim"] = jnp.full((32,), -1, dtype=jnp.int32)
            carry["tr_strict"] = jnp.zeros((32,), dtype=jnp.int32)

        def cond(c):
            return (c["k"] < params["outer_max"]) & (~c["stop"]) & (~c["fail"]) & (~c["ok"])

        def body(c):
            r_in = c["r_rel"] if static.geom_warm else js.r_surf
            ev, code, hard, ng, ne, nn, V_out, accepted, side = map_then(
                c["x"], c["iy"], c["lam"], c["V_e"], False, c["ev"], r_in)
            c["n_gmres"] = c["n_gmres"] + ng
            c["n_eval"] = c["n_eval"] + ne
            c["n_gcall"] = c["n_gcall"] + side["n_gcall"]
            c["n_gfb"] = c["n_gfb"] + side["n_gfb"]
            c["n_gfull"] = c["n_gfull"] + side["n_gfull"]
            c["n_cfb"] = c["n_cfb"] + side["n_cfb"]
            c["n_lmiss"] = c["n_lmiss"] + side["n_lmiss"]
            if static.geom_warm:
                c["r_rel"] = jnp.where(side["r_ok"], side["r_rel"], c["r_rel"])
                c["r_ok"] = c["r_ok"] | side["r_ok"]
            c["V_e"] = V_out
            c["code"] = code
            c["hard"] = hard
            moved = jnp.max(jnp.abs(c["x"] - c["x_good"])) > 0.0
            geom = (code == 2) | (code == 6)
            lam_soft = code == 1

            def on_reject(c):
                c["n_lam"] = c["n_lam"] + lam_soft.astype(jnp.int32)
                c["n_geom"] = c["n_geom"] + geom.astype(jnp.int32)
                c["has_reject"] = jnp.bool_(True)
                c["rej_ev"] = ev
                back = (lam_soft | geom) & moved & (c["n_back"] < 3) & (~hard)

                def do_back(c):
                    c["n_back"] = c["n_back"] + 1
                    c["x"] = 0.5 * (c["x"] + c["x_good"])
                    c["hist"] = anderson_reset(c["hist"])
                    if static.outer_reduce == "broyden":
                        c["has_r"] = jnp.bool_(False)
                        c["H"] = -params["a_beta"] * jnp.eye(n_red)
                    return c

                def give_up(c):
                    c["fail"] = jnp.bool_(True)
                    c["at_start"] = ~moved
                    c["stash"] = c["best_ok"]
                    return c

                return lax.cond(back, do_back, give_up, c)

            def on_ok(c):
                gx_v = jnp.float64(0.0)
                if static.vs_mode == "outer":
                    gx_v, _pid = vs_full(ev["Z_A"], params["law"])
                gx = pack(ev["psi_pl"], ev["I_e"][11:], ev["s"], ev["ff"], gx_v)
                res = jnp.max(blocks(gx - c["x"]))
                better = res < c["best_res"]
                c["best_ev"] = jax.tree.map(lambda a, b: jnp.where(better, a, b), ev, c["best_ev"])
                c["best_res"] = jnp.where(better, res, c["best_res"])
                c["best_ok"] = jnp.bool_(True)
                d_ip = jnp.float64(jnp.inf)
                d_ax = jnp.float64(jnp.inf)
                d_ip = jnp.where(c["has_prev"], jnp.abs(ev["Ip"] - c["ev"]["Ip"]) / jnp.maximum(jnp.abs(ev["Ip"]), 1.0), d_ip)
                d_ax = jnp.where(c["has_prev"], jnp.hypot(ev["R_A"] - c["ev"]["R_A"], ev["Z_A"] - c["ev"]["Z_A"]), d_ax)
                if static.trace_outer:
                    i = jnp.minimum(c["k"], jnp.int32(31))
                    blk = blocks(gx - c["x"])
                    n_flip = jnp.where(
                        c["has_prev"],
                        jnp.sum(ev["mask"] != c["ev"]["mask"]).astype(jnp.int32),
                        jnp.int32(0),
                    )
                    samples = tables.limiter_samples
                    psi_tr = ev["psi_pl"] + external_flux(tables, ev["I_e"][:13], ev["I_e"][13:])
                    signed = sign * sample_psi(psi_tr, tables.R, tables.Z, samples[:, 0], samples[:, 1])
                    lim_i = jnp.argmax(jnp.where(ev["lim"], signed, -1.0e30)).astype(jnp.int32)
                    c["tr_res"] = c["tr_res"].at[i].set(res)
                    c["tr_dip"] = c["tr_dip"].at[i].set(d_ip)
                    c["tr_dax"] = c["tr_dax"].at[i].set(d_ax)
                    c["tr_nmask"] = c["tr_nmask"].at[i].set(jnp.sum(ev["mask"]).astype(jnp.int32))
                    c["tr_rpsi"] = c["tr_rpsi"].at[i].set(blk[0])
                    c["tr_rcur"] = c["tr_rcur"].at[i].set(blk[1])
                    c["tr_rff"] = c["tr_rff"].at[i].set(blk[2])
                    c["tr_nflip"] = c["tr_nflip"].at[i].set(n_flip)
                    c["tr_lim"] = c["tr_lim"].at[i].set(lim_i)
                    c["tr_strict"] = c["tr_strict"].at[i].set(ev["strict"].astype(jnp.int32))
                if static.outer_reduce == "broyden" and use_anderson:
                    y_red = c["x"][red]
                    r_red = gx[red] - y_red
                    c["H"] = broyden_secant(c["H"], y_red, r_red, c["y_prev"], c["r_prev"], c["has_r"])
                    c["y_now"] = y_red
                    c["r_now"] = r_red
                c["ev"] = ev
                c["iy"] = ev["Iy"]
                c["lam"] = ev["lam"]
                c["has_prev"] = jnp.bool_(True)
                c["x_good"] = c["x"]
                c["res"] = res
                c["n_newton"] = c["n_newton"] + nn
                converged = (res < params["outer_tol"]) & ((c["k"] == 0) | ((d_ip < params["ip_tol"]) & (d_ax < params["axis_tol"])))

                def do_conv(c):
                    def already(c):
                        c["ok"] = jnp.bool_(True)
                        c["stop"] = jnp.bool_(True)
                        c["n_outer"] = c["k"] + 1
                        return c

                    def polish(c):
                        r_in = c["r_rel"] if static.geom_warm else js.r_surf
                        ev2, code2, hard2, ng2, ne2, nn2, V2, acc2, side2 = map_then(
                            c["x"], ev["Iy"], ev["lam"], c["V_e"], True, ev, r_in)
                        c["n_gmres"] = c["n_gmres"] + ng2
                        c["n_eval"] = c["n_eval"] + ne2
                        c["n_gfull"] = c["n_gfull"] + side2["n_gfull"]
                        c["n_cfb"] = c["n_cfb"] + side2["n_cfb"]
                        c["n_lmiss"] = c["n_lmiss"] + side2["n_lmiss"]
                        c["V_e"] = V2
                        c["code"] = code2
                        c["hard"] = hard2
                        c["has_reject"] = c["has_reject"] | (~acc2)

                        def took(c):
                            c["ev"] = ev2
                            c["n_newton"] = c["n_newton"] + nn2
                            c["ok"] = jnp.bool_(True)
                            c["stop"] = jnp.bool_(True)
                            c["n_outer"] = c["k"] + 2
                            return c

                        def missed(c):
                            # A strict pass that is not usable fails the attempt. λ on that pass is already hard.
                            c["fail"] = jnp.bool_(True)
                            c["rej_ev"] = ev2
                            c["stash"] = jnp.bool_(False)
                            return c

                        return lax.cond(acc2, took, missed, c)

                    return lax.cond(ev["strict"], already, polish, c)

                def do_step(c):
                    if static.outer_reduce == "off":
                        if use_anderson:
                            x_new, hist = anderson_step(
                                c["hist"], c["x"], gx, params["a_beta"], jnp.float64(4.0), jnp.float64(1.0e10))
                            c["x"] = x_new
                            c["hist"] = hist
                        else:
                            c["x"] = c["x"] + params["p_beta"] * (gx - c["x"])
                    else:
                        y_red = c["x"][red]
                        gy_red = gx[red]
                        if static.outer_reduce == "broyden" and use_anderson:
                            y_new, H_new = broyden_propose(
                                c["H"], c["y_now"], c["r_now"], c["r_prev"], c["has_r"], params["a_beta"])
                            c["H"] = H_new
                            c["y_prev"] = c["y_now"]
                            c["r_prev"] = c["r_now"]
                            c["has_r"] = jnp.bool_(True)
                        elif use_anderson:
                            y_new, hist = anderson_step(
                                c["hist"], y_red, gy_red, params["a_beta"],
                                jnp.float64(4.0), jnp.float64(1.0e10), m=8)
                            c["hist"] = hist
                        else:
                            y_new = y_red + params["p_beta"] * (gy_red - y_red)
                        c["x"] = gx.at[red].set(y_new)
                    c["k"] = c["k"] + 1
                    if static.stall_exit:
                        # k counts finished outer rounds. Stop when the last three
                        # did not beat 0.8 times the best residual before them, and
                        # that earlier best is already inside outer_accept. The
                        # committed value is still the minimum-residual stash.
                        n = c["k"]
                        hist = c["res_hist"].at[n - 1].set(c["res"])
                        c["res_hist"] = hist

                        def consider(c):
                            idx = jnp.arange(32)
                            prior = jnp.min(jnp.where(idx < n - 3, c["res_hist"], jnp.inf))
                            last3 = jnp.min(jnp.where((idx >= n - 3) & (idx < n), c["res_hist"], jnp.inf))
                            stall = (last3 >= 0.8 * prior) & (prior <= params["outer_accept"])

                            def halt(c):
                                c["stop"] = jnp.bool_(True)
                                c["stash"] = c["best_ok"]
                                c["early"] = jnp.bool_(True)
                                c["n_outer"] = c["k"]
                                return c

                            return lax.cond(stall, halt, lambda c: c, c)

                        c = lax.cond(n >= 4, consider, lambda c: c, c)
                    return c

                return lax.cond(converged, do_conv, do_step, c)

            return lax.cond(accepted & (~hard), on_ok, on_reject, c)

        c = lax.while_loop(cond, body, carry)
        ended = (~c["ok"]) & (~c["fail"])
        c["stash"] = c["stash"] | (ended & c["best_ok"])
        c["n_outer"] = jnp.where(ended, params["outer_max"], c["n_outer"])
        out = empty_pass(
            x_start, iy_start, jnp.bool_(False), c["V_e"], c["n_gmres"], c["n_eval"],
            c["n_lam"], c["n_geom"], c["n_gcall"], c["n_gfb"], c["n_gfull"], c["n_cfb"], c["n_lmiss"])
        out["ok"] = c["ok"]
        out["fail"] = c["fail"]
        out["hard"] = c["hard"]
        out["code"] = c["code"]
        out["at_start"] = c["at_start"]
        out["stash"] = c["stash"]
        out["stall_res"] = c["best_res"]
        out["stall_ev"] = c["best_ev"]
        out["stall_nn"] = c["n_newton"]
        out["ev"] = c["ev"]
        out["res"] = c["res"]
        out["n_outer"] = c["n_outer"]
        out["n_newton"] = c["n_newton"]
        out["picard"] = jnp.bool_(picard)
        out["has_reject"] = c["has_reject"]
        out["rej_lam"] = c["rej_ev"]["lam"]
        out["rej_resid"] = c["rej_ev"]["resid"]
        out["rej_rms"] = c["rej_ev"]["rms"]
        out["rej_Ip"] = c["rej_ev"]["Ip"]
        out["rej_nn"] = c["rej_ev"]["n_newton"]
        out["rej_psiA"] = c["rej_ev"]["f_psiA"]
        out["rej_psiB"] = c["rej_ev"]["f_psiB"]
        out["rej_ff"] = c["rej_ev"]["ff_gs"]
        out["rej_rho"] = c["rej_ev"]["surf_rho"]
        out["rej_s"] = c["rej_ev"]["surf_s"]
        out["rej_q"] = c["rej_ev"]["surf_q"]
        out["rej_F"] = c["rej_ev"]["surf_F"]
        out["rej_L"] = c["rej_ev"]["surf_L"]
        if static.geom_warm:
            out["r_rel"] = c["r_rel"]
            out["r_ok"] = c["r_ok"]
        if static.outer_reduce == "broyden":
            out["H"] = c["H"]
        if static.trace_outer:
            out["tr_res"] = c["tr_res"]
            out["tr_dip"] = c["tr_dip"]
            out["tr_dax"] = c["tr_dax"]
            out["tr_nmask"] = c["tr_nmask"]
            out["tr_rpsi"] = c["tr_rpsi"]
            out["tr_rcur"] = c["tr_rcur"]
            out["tr_rff"] = c["tr_rff"]
            out["tr_nflip"] = c["tr_nflip"]
            out["tr_lim"] = c["tr_lim"]
            out["tr_strict"] = c["tr_strict"]
        return out

    def one_pass(x_start, iy_start, use_anderson, swapped, V_e, n_gmres, n_eval, n_lam, n_geom,
                 n_gcall, n_gfb, n_gfull, n_cfb, n_lmiss, r_rel, r_ok, picard):
        a = one_attempt(
            x_start, iy_start, use_anderson, V_e, n_gmres, n_eval, n_lam, n_geom,
            n_gcall, n_gfb, n_gfull, n_cfb, n_lmiss, r_rel, r_ok, picard)
        geom = (a["code"] == 2) | (a["code"] == 6)
        need = a["fail"] & (~a["hard"]) & a["at_start"] & geom & extrapolated & (~swapped)

        def retry(a):
            b = one_attempt(
                x_now, js.Iy, use_anderson, a["V_e"], a["n_gmres"], a["n_eval"], a["n_lam"], a["n_geom"],
                a["n_gcall"], a["n_gfb"], a["n_gfull"], a["n_cfb"], a["n_lmiss"], a["r_rel"], a["r_ok"], picard)
            b["swapped"] = jnp.bool_(True)
            b["x_start"] = x_now
            b["iy_start"] = js.Iy
            take_a = a["stash"] & (~b["stash"] | (a["stall_res"] <= b["stall_res"]))
            b["stash"] = a["stash"] | b["stash"]
            b["stall_res"] = jnp.where(take_a, a["stall_res"], b["stall_res"])
            b["stall_ev"] = jax.tree.map(lambda p, q: jnp.where(take_a, p, q), a["stall_ev"], b["stall_ev"])
            b["stall_nn"] = jnp.where(take_a, a["stall_nn"], b["stall_nn"])
            # The reject that killed the retry is the one the host keeps; a swapped success still
            # remembers the first failure only if the retry itself did not reject.
            b["has_reject"] = b["has_reject"] | a["has_reject"]
            return b

        def keep(a):
            a["swapped"] = swapped
            a["x_start"] = x_start
            a["iy_start"] = iy_start
            return a

        return lax.cond(need, retry, keep, a)

    z_i = jnp.int32(0)
    V0 = params["V_e"]
    if static.picard_only:
        passed = one_pass(
            x_start0, iy_start0, False, jnp.bool_(False), V0, z_i, z_i, z_i, z_i,
            z_i, z_i, z_i, z_i, z_i, js.r_surf, js.r_surf_ok, True)
        anderson = empty_pass(
            x_start0, iy_start0, jnp.bool_(False), V0, z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_i, z_i)
        # Picard-only: the single pass is the whole iteration. Pretend Anderson did not run.
        anderson = passed
        picard_pass = empty_pass(
            x_start0, iy_start0, jnp.bool_(False), V0, passed["n_gmres"], passed["n_eval"],
            passed["n_lam"], passed["n_geom"], passed["n_gcall"], passed["n_gfb"], passed["n_gfull"],
            passed["n_cfb"], passed["n_lmiss"])
    else:
        anderson = one_pass(
            x_start0, iy_start0, True, jnp.bool_(False), V0, z_i, z_i, z_i, z_i,
            z_i, z_i, z_i, z_i, z_i, js.r_surf, js.r_surf_ok, False)
        skip = anderson["ok"] | anderson["hard"] | ((~anderson["fail"]) & (anderson["res"] <= params["outer_accept"]))

        def run_p(a):
            return one_pass(
                a["x_start"], a["iy_start"], False, a["swapped"], a["V_e"],
                a["n_gmres"], a["n_eval"], a["n_lam"], a["n_geom"],
                a["n_gcall"], a["n_gfb"], a["n_gfull"], a["n_cfb"], a["n_lmiss"], a["r_rel"], a["r_ok"], True)

        def skip_p(a):
            return empty_pass(
                a["x_start"], a["iy_start"], a["swapped"], a["V_e"],
                a["n_gmres"], a["n_eval"], a["n_lam"], a["n_geom"],
                a["n_gcall"], a["n_gfb"], a["n_gfull"], a["n_cfb"], a["n_lmiss"])

        picard_pass = lax.cond(skip, skip_p, run_p, anderson)

    def choose_source():
        """Pick the committed trial: converged pass, last residual under the gate, else the best stall."""
        a, p = anderson, picard_pass
        # Hard λ / a1 aborts the step. Picard does not run after Anderson's hard failure (skip above).
        hard = a["hard"] | (p["hard"] & ~a["ok"])
        code = jnp.where(a["hard"], a["code"], p["code"])
        ev_a_ok = a["ok"]
        ev_p_ok = p["ok"] & ~a["ok"] & ~a["hard"]
        a_ret = (~a["fail"]) & ~a["ok"] & ~a["hard"]
        p_ret = p["ok"] | ((~p["fail"]) & ~a["ok"] & ~a["hard"] & ~skip_ran_flag(p))
        # Returned (not raised) passes, strict < so an equal residual keeps Anderson.
        a_cand = (~a["fail"]) & ~a["hard"] & ~a["ok"]
        p_cand = (~p["fail"]) & ~p["hard"] & ~p["ok"] & ~a["ok"] & ~a["hard"]
        use_p_cand = p_cand & (~a_cand | (p["res"] < a["res"]))
        use_a_cand = a_cand & ~use_p_cand
        have_cand = use_a_cand | use_p_cand
        cand_res = jnp.where(use_p_cand, p["res"], a["res"])
        cand_ok_gate = have_cand & (cand_res <= params["outer_accept"])
        # Stalls.
        a_st = a["stash"]
        p_st = p["stash"] & ~a["hard"]
        use_p_st = p_st & (~a_st | (p["stall_res"] < a["stall_res"]))
        use_a_st = a_st & ~use_p_st
        st_res = jnp.where(use_p_st, p["stall_res"], a["stall_res"])
        st_ok = (use_a_st | use_p_st) & (st_res <= params["outer_accept"]) & ~cand_ok_gate & ~ev_a_ok & ~ev_p_ok & ~hard
        commit = ev_a_ok | ev_p_ok | cand_ok_gate | st_ok
        return hard, code, commit, ev_a_ok, ev_p_ok, use_a_cand, use_p_cand, use_a_st, use_p_st, cand_ok_gate, st_ok

    def skip_ran_flag(p):
        # A skipped Picard pass is marked fail without a code. It must not become a candidate.
        return p["fail"] & (p["code"] == 0) & ~p["has_reject"] & ~p["ok"]

    hard, hcode, commit, ev_a_ok, ev_p_ok, use_a_cand, use_p_cand, use_a_st, use_p_st, cand_gate, st_gate = choose_source()

    def take(flag_a_ev, flag_p_ev, flag_a_st, flag_p_st):
        ev = anderson["ev"]
        ev = jax.tree.map(lambda a, b: jnp.where(flag_p_ev, b, a), ev, picard_pass["ev"])
        ev = jax.tree.map(lambda a, b: jnp.where(flag_a_st, b, a), ev, anderson["stall_ev"])
        ev = jax.tree.map(lambda a, b: jnp.where(flag_p_st, b, a), ev, picard_pass["stall_ev"])
        return ev

    ev = take(ev_a_ok | use_a_cand, ev_p_ok | use_p_cand, use_a_st & st_gate, use_p_st & st_gate)
    # Counts: gmres/eval/λ/geom sum every attempt. Newton iterations are only the attempt we commit,
    # plus a strict polish. A hard failure keeps the sum so the host retry can add it.
    n_gmres = jnp.where(picard_pass["n_gmres"] > anderson["n_gmres"], picard_pass["n_gmres"], anderson["n_gmres"])
    # Picard pass already includes Anderson's counts when it ran; a skip copies them. Take the picard
    # figure when it is at least Anderson's (it always is if the pass was threaded).
    n_gmres = picard_pass["n_gmres"]
    n_eval = picard_pass["n_eval"]
    n_lam = picard_pass["n_lam"]
    n_geom = picard_pass["n_geom"]
    n_gcall = picard_pass["n_gcall"]
    n_gfb = picard_pass["n_gfb"]
    n_gfull = picard_pass["n_gfull"]
    n_cfb = picard_pass["n_cfb"]
    n_lmiss = picard_pass["n_lmiss"]
    use_p_mem = (ev_p_ok | use_p_cand | (use_p_st & st_gate)) & ~ev_a_ok
    r_last = jnp.where(use_p_mem, picard_pass["r_rel"], anderson["r_rel"])
    r_last_ok = jnp.where(use_p_mem, picard_pass["r_ok"], anderson["r_ok"])
    H_last = jnp.where(use_p_mem, picard_pass["H"], anderson["H"])
    if static.trace_outer:
        tr_res = jnp.where(use_p_mem, picard_pass["tr_res"], anderson["tr_res"])
        tr_dip = jnp.where(use_p_mem, picard_pass["tr_dip"], anderson["tr_dip"])
        tr_dax = jnp.where(use_p_mem, picard_pass["tr_dax"], anderson["tr_dax"])
        tr_nmask = jnp.where(use_p_mem, picard_pass["tr_nmask"], anderson["tr_nmask"])
        tr_rpsi = jnp.where(use_p_mem, picard_pass["tr_rpsi"], anderson["tr_rpsi"])
        tr_rcur = jnp.where(use_p_mem, picard_pass["tr_rcur"], anderson["tr_rcur"])
        tr_rff = jnp.where(use_p_mem, picard_pass["tr_rff"], anderson["tr_rff"])
        tr_nflip = jnp.where(use_p_mem, picard_pass["tr_nflip"], anderson["tr_nflip"])
        tr_lim = jnp.where(use_p_mem, picard_pass["tr_lim"], anderson["tr_lim"])
        tr_strict = jnp.where(use_p_mem, picard_pass["tr_strict"], anderson["tr_strict"])
    nn = jnp.where(ev_a_ok | use_a_cand, anderson["n_newton"], jnp.int32(0))
    nn = jnp.where(ev_p_ok | use_p_cand, picard_pass["n_newton"], nn)
    nn = jnp.where(use_a_st & st_gate, anderson["stall_nn"], nn)
    nn = jnp.where(use_p_st & st_gate, picard_pass["stall_nn"], nn)
    n_outer = jnp.where(ev_a_ok | use_a_cand, anderson["n_outer"], jnp.int32(0))
    n_outer = jnp.where(ev_p_ok | use_p_cand, picard_pass["n_outer"], n_outer)
    n_outer = jnp.where(st_gate, params["outer_max"], n_outer)
    res_out = jnp.where(ev_a_ok | use_a_cand, anderson["res"], jnp.float64(jnp.inf))
    res_out = jnp.where(ev_p_ok | use_p_cand, picard_pass["res"], res_out)
    res_out = jnp.where(use_a_st & st_gate, anderson["stall_res"], res_out)
    res_out = jnp.where(use_p_st & st_gate, picard_pass["stall_res"], res_out)
    picard_flag = (ev_p_ok | use_p_cand | (use_p_st & st_gate)) & ~ev_a_ok
    outer_conv = ev_a_ok | ev_p_ok
    # Strict polish for a stalled accept. A converged pass already polished inside the attempt.
    need_strict = commit & ~outer_conv & ~ev["strict"] & ev["pre_ok"]

    def polish(ev, n_gmres, n_eval, nn, n_outer, V_e, n_gfull, n_cfb, n_lmiss):
        ev2, code2, hard2, ng2, ne2, nn2, V2, acc2, side2 = map_then(
            ev["x"], ev["Iy"], ev["lam"], V_e, True, ev, r_last)
        n_gmres = n_gmres + ng2
        n_eval = n_eval + ne2
        n_gfull = n_gfull + side2["n_gfull"]
        n_cfb = n_cfb + side2["n_cfb"]
        n_lmiss = n_lmiss + side2["n_lmiss"]
        geom = (code2 == 2) | (code2 == 6)

        def took(ev2):
            return (ev2, n_gmres, n_eval, nn + nn2, n_outer + 1, V2,
                    jnp.int32(0), jnp.bool_(False), n_gfull, n_cfb, n_lmiss)

        def missed(ev2):
            # Non-geometry rejection keeps the inexact trial. Geometry becomes a hard StepError.
            status = jnp.where(hard2, code2, jnp.where(geom, jnp.int32(2), jnp.int32(0)))
            ev_keep = jax.tree.map(lambda a, b: jnp.where(status == 0, a, b), ev, ev2)
            return ev_keep, n_gmres, n_eval, nn, n_outer, V2, status, status != 0, n_gfull, n_cfb, n_lmiss

        return lax.cond(acc2, took, missed, ev2)

    V_e = picard_pass["V_e"]

    def no_polish(ev, n_gmres, n_eval, nn, n_outer, V_e, n_gfull, n_cfb, n_lmiss):
        return ev, n_gmres, n_eval, nn, n_outer, V_e, jnp.int32(0), jnp.bool_(False), n_gfull, n_cfb, n_lmiss

    ev, n_gmres, n_eval, nn, n_outer, V_e, st_polish, polish_bad, n_gfull, n_cfb, n_lmiss = lax.cond(
        need_strict, polish, no_polish, ev, n_gmres, n_eval, nn, n_outer, V_e, n_gfull, n_cfb, n_lmiss)

    # Reject text: the later pass wins when it actually rejected.
    has_rej = anderson["has_reject"]
    rej = anderson
    use_p_rej = picard_pass["has_reject"]
    has_rej = has_rej | use_p_rej

    def rej_field(name):
        return jnp.where(use_p_rej, picard_pass[name], anderson[name])

    status = jnp.where(hard, jnp.where(hcode == 8, jnp.int32(1), hcode), jnp.int32(0))
    status = jnp.where(polish_bad, st_polish, status)
    status = jnp.where(status == 8, jnp.int32(1), status)
    status = jnp.where((~commit) & (status == 0), jnp.int32(3), status)

    # ---- finish (only meaningful when status becomes 0; still traced) ----
    u = ev["u"]
    ff = ev["ff"]
    saw_hit = jnp.bool_(False)
    rho_mix = params["rho_mix"]
    rho_q1 = jnp.float64(0.0)
    s1 = jnp.float64(0.0)
    locked = params["t_next"] < js.saw_until_ms - 1e-9
    if static.saw_mode == "clamp":
        u2, rmix, hit = clamp_u(ev["rho"], u, ev["Phi_b"], params["saw_q_thr"], params["saw_q_after"])
        hit = hit & ~locked
        u = jnp.where(hit, u2, u)
        rho_mix = jnp.where(hit, rmix, rho_mix)
        saw_hit = hit
    elif static.saw_mode == "kadomtsev":
        u2, rmix, rho_q1_v, hit, s1_v = kadomtsev_u(
            ev["rho"], u, ev["Phi_b"], params["saw_q_thr"], params["saw_rho1"], params["saw_s_crit"])
        hit = hit & ~locked
        u = jnp.where(hit, u2, u)
        rho_mix = jnp.where(hit, rmix, rho_mix)
        rho_q1 = jnp.where(hit, rho_q1_v, 0.0)
        s1 = jnp.where(hit, s1_v, 0.0)
        saw_hit = hit
        ff2 = ff_of(u, frozen_from_ev(ev))
        ff = jnp.where(hit, ff2, ff)
    te = js.te_shape
    ne = js.ne_shape
    te_ok = js.te_ok
    ne_ok = js.ne_ok
    if static.saw_mode == "kadomtsev":
        te_f = flatten_profile(te, ev["V"], ev["rho"], rho_mix)
        te_f = te_f / jnp.maximum(te_f[0], 1e-30)
        rho_an = _s_fix(ns)
        frac = params["ne_edge_frac"]
        analytic = frac + (1.0 - frac) * jnp.maximum(1.0 - rho_an ** params["alpha_ne"], 0.0) ** params["beta_ne"]
        base = jnp.where(ne_ok, ne, analytic)
        ne_f = flatten_profile(base, ev["V"], ev["rho"], rho_mix)
        te = jnp.where(saw_hit & te_ok, te_f, te)
        ne = jnp.where(saw_hit, ne_f, ne)
        ne_ok = ne_ok | saw_hit
    shape = shape_of_lcfs(ev["lcfs_R"], ev["lcfs_Z"], ev["R_A"], ev["Z_A"])
    factor = 1.0 + params["ti_over_te"] * (
        (params["z_imp"] - params["zeff"]) / (params["z_imp"] - 1.0)
        + (params["zeff"] - 1.0) / (params["z_imp"] * (params["z_imp"] - 1.0))
    )
    p_prof = E_CHARGE * factor * ev["ne"] * ev["Te"]
    dV = jnp.diff(ev["V"], prepend=0.0)
    p_avg = jnp.sum(p_prof * dV) / jnp.maximum(jnp.sum(dV), 1e-12)
    w_th = 1.5 * jnp.sum(p_prof * dV)
    tau_e = 1.0e3 * w_th / jnp.maximum(ev["p_ohm"] + params["p_ec"], 1.0)
    chi0 = chi_amplitude(ev["theta"], ev["rho"], ev["rho_ts"], ev["Te_ts"], params["te_edge"])
    te_peak = peaking(ev["rho"], ev["V"], ev["Te"])
    bp = beta_poloidal(p_avg, ev["L"], ev["Ip"])
    li1, li2, li3 = internal_inductance(
        ev["Bp2"], ev["Bp2"] * jnp.maximum(ev["volume"], 0.0), ev["L"], ev["Ip"], ev["R_A"], shape["R_geo"])
    vloop = TWOPI * (u[-1] - js.u[-1]) / dt_s
    dI = jnp.diff(ev["I_enc"], prepend=0.0)
    p_ohm_cv = jnp.sum(TWOPI * (u - js.u) / dt_s * dI)
    s_pol = poloidal_area(ev["V"], ev["R_geo"])
    ff_fp = on_fix(ev["s"], ev["ff"])
    drop_extrap = saw_hit & (static.saw_mode == "kadomtsev")
    x_prev = jnp.concatenate([jnp.ravel(js.psi_pl), js.I_e[11:], on_fix(ff_s0, ff_y0)])
    clear_kad = drop_extrap
    # Ip range, then continuity. Both are StepErrors and are not retried as an outer failure.
    in_range = (params["ip_lo"] <= jnp.abs(ev["Ip"])) & (jnp.abs(ev["Ip"]) <= params["ip_hi"])
    status = jnp.where((status == 0) & ~in_range, jnp.int32(4), status)
    ip0 = js.ip + jnp.where(
        params["in_window"] & params["have_tgt_prev"],
        sign * (params["i_target"] - params["i_target_prev"]), 0.0)
    rout1 = shape["R_out"]
    rout0 = jnp.where(jnp.isfinite(params["rout_prev"]), params["rout_prev"], rout1)
    limit = 0.005 * jnp.abs(ip0) * jnp.maximum(dt_ms / 0.25, 1.0)
    cont_ok = (jnp.abs(ev["Ip"] - ip0) <= limit) & (jnp.abs(rout1 - rout0) <= 0.01)
    if static.continuity:
        status = jnp.where((status == 0) & ~outer_conv & ~cont_ok, jnp.int32(5), status)
    # Commit cache: what the next host step would recompute from this state.
    psi_c = ev["psi_pl"]
    I_c = ev["I_e"]
    psi_tot = psi_c + external_flux(tables, I_c[:13], I_c[13:])
    has2, RA2, ZA2, pA2, pB2, div2, _m2, _pn2, lim2 = _locate(psi_tot, tables, sign)
    samples = tables.limiter_samples
    flux_l = sample_psi(psi_tot, tables.R, tables.Z, samples[:, 0], samples[:, 1])
    signed = sign * flux_l
    scored = jnp.where(lim2, signed, -1.0e30)
    new_idx = jnp.argmax(scored).astype(jnp.int32)
    prev_idx = params["lim_idx"]
    span = jnp.abs(pA2 - pB2)
    old_flux = jnp.where((prev_idx >= 0) & (prev_idx < signed.size), signed[prev_idx], -1.0e30)
    keep = params["pin_valid"] & (prev_idx >= 0) & (new_idx != prev_idx) & ((signed[new_idx] - old_flux) < 2.0e-3 * span)
    lim_c = jnp.where(keep, params["lim_pin"], lim2)
    idx_c = jnp.where(keep, prev_idx, new_idx)
    spec_c = ProfileSpec(
        s_nodes=s_fix, pprime=jnp.zeros((ns,), dtype=jnp.float64),
        ffprime=on_fix(ev["s"], ff), Ip_target=jnp.float64(1.0), F_edge=js.F_edge,
    )
    raw_c = build_surface_geometry(
        psi_tot, tables.R, tables.Z, RA2, ZA2, pA2, pB2, div2, spec_c, jnp.float64(1.0),
        r_prev=r_last, geom_warm=static.geom_warm,
    )
    n_gcall = n_gcall + jnp.int32(1)
    n_gfb = n_gfb + raw_c["geom_fallback"].astype(jnp.int32)
    geo_c = geometry_arrays(raw_c, js.F_edge)
    den_c = jnp.where(jnp.abs(pB2 - pA2) > 1e-12, pB2 - pA2, 1e-12)
    rho_c = jnp.zeros((static.n_ch,), dtype=jnp.float64)
    if static.has_channels:
        psi_ch = sample_psi(psi_tot, tables.R, tables.Z, params["ch_R"], params["ch_Z"])
        s_ch_c = jnp.sqrt(jnp.maximum((psi_ch - pA2) / den_c, 0.0))
        rho_i = jnp.interp(jnp.clip(s_ch_c, 0.0, 1.0), geo_c["s"], geo_c["rho"])
        rho_c = jnp.where(s_ch_c <= 1.0, rho_i, jnp.nan)
    rout_c = shape_of_lcfs(geo_c["lcfs_R"], geo_c["lcfs_Z"], RA2, ZA2)["R_out"]
    cache_ok = has2 & geo_c["monotonic"] & (status == 0)
    lim_idx_state = jnp.where(params["pin_valid"], params["lim_idx"], js.lim_idx)
    lim_ok_state = jnp.where(params["pin_valid"], params["lim_pin"], js.lim_ok)
    lim_ok_ok = jnp.where(params["pin_valid"], jnp.bool_(True), js.lim_ok_ok)
    saw_until = jnp.where(saw_hit, params["t_next"] + params["saw_period"], js.saw_until_ms)
    if static.outer_reduce == "broyden":
        H_out = H_last
        H_ok_out = (~saw_hit) & (~picard_flag)
    else:
        H_out = js.H_outer
        H_ok_out = jnp.bool_(False)
    if static.geom_warm:
        r_out = jnp.where(cache_ok, raw_c["r_rel"], js.r_surf)
        r_ok_out = cache_ok
    else:
        r_out = js.r_surf
        r_ok_out = jnp.bool_(False)
    js_out = replace(
        js,
        t_ms=params["t_next"], dt_prev=dt_ms,
        psi_pl=ev["psi_pl"], psi_pl_prev=js.psi_pl,
        I_e=ev["I_e"], Iy=ev["Iy"], Iy_prev=js.Iy,
        u=u, s_ff=ev["s"], ffprime=ff, pid=ev["pid"], lam=ev["lam"], Phi_b=ev["Phi_b"],
        te0=ev["te0"], ne0=ev["ne0"], R_A=ev["R_A"], Z_A=ev["Z_A"],
        psi_A=ev["psi_A"], psi_B=ev["psi_B"], ip=ev["Ip"],
        fit_x=params["fit_x"], fit_err=params["fit_err"], rho_mix=rho_mix,
        ip_bc_delta=ev["delta"], lim_idx=lim_idx_state,
        saw_until_ms=saw_until, t_cq_ms=params["t_cq"],
        x_prev=jnp.where(clear_kad, jnp.zeros_like(x_prev), x_prev),
        x_prev_ok=jnp.where(clear_kad, jnp.bool_(False), jnp.bool_(True)),
        ff_fp=jnp.where(clear_kad, jnp.zeros_like(ff_fp), ff_fp),
        ff_fp_ok=jnp.where(clear_kad, jnp.bool_(False), jnp.bool_(True)),
        te_shape=te, te_ok=te_ok, ne_shape=ne, ne_ok=ne_ok,
        lim_ok=lim_ok_state, lim_ok_ok=lim_ok_ok,
        lim_ok_c=jnp.where(cache_ok, lim_c, js.lim_ok_c),
        lim_idx_c=jnp.where(cache_ok, idx_c, js.lim_idx_c),
        rho_ch_c=jnp.where(cache_ok, rho_c, js.rho_ch_c),
        rout_c=jnp.where(cache_ok, rout_c, js.rout_c),
        has_c=cache_ok,
        ip_tgt=params["ip_tgt"], ip_tgt_dot=params["ip_tgt_dot"],
        H_outer=H_out, H_ok=H_ok_out, r_surf=r_out, r_surf_ok=r_ok_out,
    )
    # A failed step must not look like a commit. The host raises and keeps the previous state.
    js_out = jax.tree.map(lambda new, old: jnp.where(status == 0, new, old), js_out, js)
    rho_mix_rec = jnp.where(saw_hit | (static.saw_mode == "clamp"), rho_mix, 0.0)
    info = {
        "status": status, "n_outer": n_outer, "outer_conv": outer_conv, "outer_res": res_out,
        "picard": picard_flag, "n_newton": nn, "n_lam": n_lam, "n_geom": n_geom,
        "n_gmres": n_gmres, "n_eval": n_eval, "n_gmres_last": ev["n_gmres"],
        "n_newton_last": ev["n_newton"], "converged": ev["converged"],
        "best_ok": (use_a_cand | use_p_cand | ev_a_ok | ev_p_ok) & ~hard,
        "best_res": jnp.where(use_p_cand, picard_pass["res"], anderson["res"]),
        "has_reject": has_rej, "reject_code": jnp.where(use_p_rej, picard_pass["code"], anderson["code"]),
        "rej_lam": rej_field("rej_lam"), "rej_resid": rej_field("rej_resid"),
        "rej_rms": rej_field("rej_rms"), "rej_Ip": rej_field("rej_Ip"), "rej_nn": rej_field("rej_nn"),
        "rej_psiA": rej_field("rej_psiA"), "rej_psiB": rej_field("rej_psiB"),
        "rej_ff": rej_field("rej_ff"), "rej_rho": rej_field("rej_rho"), "rej_s": rej_field("rej_s"),
        "rej_q": rej_field("rej_q"), "rej_F": rej_field("rej_F"), "rej_L": rej_field("rej_L"),
        "saw": saw_hit, "rho_mix": rho_mix_rec, "rho_q1": rho_q1, "s1": s1,
        "v_vs": ev["v_rec"], "vloop": vloop, "p_ohm": p_ohm_cv, "chi0": chi0, "te_peak": te_peak,
        "beta_p": bp, "li1": li1, "li2": li2, "li3": li3, "tau_e": tau_e,
        "R_in": shape["R_in"], "R_out": shape["R_out"], "a": shape["a"], "kappa": shape["kappa"],
        "delta_u": shape["delta_u"], "delta_l": shape["delta_l"], "s_pol": s_pol,
        "rout0": rout0, "ip0": ip0, "v_miss": TWOPI * (ev["delta"] - js.ip_bc_delta) / dt_s,
        "F_edge": js.F_edge,
        "n_geom_call": n_gcall, "n_geom_fallback": n_gfb, "n_gmres_full": n_gfull,
        "n_compact_fb": n_cfb, "n_lim_miss": n_lmiss,
    }
    if static.trace_outer:
        info["tr_res"] = tr_res
        info["tr_dip"] = tr_dip
        info["tr_dax"] = tr_dax
        info["tr_nmask"] = tr_nmask
        info["tr_rpsi"] = tr_rpsi
        info["tr_rcur"] = tr_rcur
        info["tr_rff"] = tr_rff
        info["tr_nflip"] = tr_nflip
        info["tr_lim"] = tr_lim
        info["tr_strict"] = tr_strict
    return js_out, ev, info


def _reject_text(info) -> str:
    code = int(np.asarray(info["reject_code"]))
    if code == 1 or code == 8:
        return f"current multiplier λ={float(np.asarray(info['rej_lam'])):.3f} left the trusted range"
    if code == 6:
        return "no magnetic axis in the step map"
    if code == 2:
        from types import SimpleNamespace
        geo = SimpleNamespace(
            surf_rho=np.asarray(info["rej_rho"]), surf_s=np.asarray(info["rej_s"]),
            surf_q=np.asarray(info["rej_q"]), surf_F=np.asarray(info["rej_F"]),
            surf_L=np.asarray(info["rej_L"]), F_edge=float(np.asarray(info["F_edge"])),
        )
        return "rho_tor is not monotonic (" + _mono_diag(
            geo, np.asarray(info["rej_ff"]), float(np.asarray(info["rej_psiA"])),
            float(np.asarray(info["rej_psiB"]))) + ")"
    if code == 3:
        return (
            f"equilibrium did not converge (resid {float(np.asarray(info['rej_resid'])):.3e}, "
            f"rms {float(np.asarray(info['rej_rms'])):.3e}, "
            f"Ip {float(np.asarray(info['rej_Ip'])):.4e}, "
            f"lam {float(np.asarray(info['rej_lam'])):.4f}, "
            f"n {int(np.asarray(info['rej_nn']))})"
        )
    if code == 7:
        return "Ip boundary needs a non-zero current-diffusion response a1"
    return ""


def _raise_status(status: int, info, state) -> None:
    if status == 0:
        return
    if status == 1:
        raise StepError(f"current multiplier λ={float(np.asarray(info['rej_lam'])):.3f} left the trusted range")
    if status == 7:
        raise StepError("Ip boundary needs a non-zero current-diffusion response a1")
    if status == 2:
        raise StepError(_reject_text(info) or "rho_tor is not monotonic")
    if status == 6:
        raise StepError("no magnetic axis in the step map")
    if status == 4:
        lo = float(np.asarray(info.get("ip_lo", np.nan)))
        hi = float(np.asarray(info.get("ip_hi", np.nan)))
        Ip = float(np.asarray(info.get("Ip", np.nan)))
        raise StepError(f"plasma current {Ip:.3e} A is outside {lo / 1e3:.0f}–{hi / 1e3:.0f} kA")
    if status == 5:
        raise StepError(
            f"rescue step jumped Ip {float(state.ip):.4e}→{float(np.asarray(info['Ip'])):.4e} A "
            f"or R_out {float(np.asarray(info['rout0'])):.4f}→{float(np.asarray(info['R_out'])):.4f} m"
        )
    detail = ""
    text = _reject_text(info) if bool(np.asarray(info["has_reject"])) else ""
    if text:
        detail = f": {text}"
    residual = ""
    if bool(np.asarray(info["best_ok"])):
        residual = f" (residual {float(np.asarray(info['best_res'])):.3e})"
    raise StepError("outer iteration did not converge" + residual + detail)


def _fit_profile(spec) -> str:
    if spec is None:
        return "none"
    if spec.scalar == "eccd":
        name = str(getattr(spec, "profile", "uniform"))
        return name if name in ("current", "sigma", "uniform", "gauss") else "gauss"
    if spec.scalar == "i_ni":
        return "gauss"
    return "none"


def _as_f(v):
    return np.asarray(v, dtype=np.float64)


def _on(cfg, name) -> bool:
    v = cfg.get("solver", name, default=False)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "on", "true", "yes")
    return bool(v)


def advance_jax(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms, extrapolate=True, voltages=None):
    """Host shell: ``_prepare`` once, then ``step_core``. ``advance`` keeps this signature."""
    import time
    from cedes.coupling.step import run_mode

    t0 = time.perf_counter()

    if run_mode(cfg) == "predictive":
        raise ValueError("jax engine does not run predictive mode in this round")
    ctx = _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms, voltages)
    if ctx.ohmic:
        raise ValueError("jax engine does not re-anchor ohmic Te in this round")
    if ctx.bootstrap is not None:
        raise ValueError("jax engine does not run bootstrap in this round")
    if ctx.ni_src:
        raise ValueError("jax engine does not run ni_source in this round")
    if ctx.p_ec_w > 0.0:
        raise ValueError("jax engine does not run ECRH power in this round")
    if ctx.knobs.get("ts_chord") is None:
        raise ValueError("jax engine this round supports transport profiles ts_interp only")
    if int(np.size(ctx.volt_idx)) != 0:
        raise ValueError("jax engine does not drive coil voltages in this round")
    m_and = int(cfg.get("solver", "anderson_m", default=4))
    if m_and != 4:
        raise ValueError(f"jax engine this round needs anderson_m 4, got {m_and}")
    n_y = int(np.asarray(tables.M_ey).shape[1])
    n_int = (int(solver.nR) - 2) * (int(solver.nZ) - 2)
    if n_y != n_int:
        raise ValueError(f"plasma-current size {n_y} is not the interior {n_int}")
    chord = ctx.knobs["ts_chord"]
    rho_ch = None if ctx.rho_ch_prev is None else np.asarray(ctx.rho_ch_prev, dtype=np.float64)
    te_r, te_y = pad_knots(*chord.knots("te", ctx.t_kin, rho_ch), N_KNOT)
    ne_r, ne_y = pad_knots(*chord.knots("ne", ctx.t_kin, rho_ch), N_KNOT)
    channels = ctx.ts_channels
    if channels is None:
        ch_R = np.zeros((0,), dtype=np.float64)
        ch_Z = np.zeros((0,), dtype=np.float64)
    else:
        ch_R = np.asarray(channels[0], dtype=np.float64)
        ch_Z = np.asarray(channels[1], dtype=np.float64)
    n_lim = int(np.asarray(tables.limiter_samples).shape[0])
    n_ch = int(ch_R.size)
    known = np.asarray(ctx.known, dtype=np.int32).ravel()
    unknown = np.asarray(ctx.unknown, dtype=np.int32).ravel()
    pin = ctx.lim_pin
    pin_valid = pin is not None
    if pin_valid:
        lim_pin = np.asarray(pin[0], dtype=bool)
        lim_idx = np.int32(pin[1])
    else:
        lim_pin = np.zeros((n_lim,), dtype=bool)
        lim_idx = np.int32(-1)
    mask_pin = ctx.mask_pin
    freeze = bool(ctx.freeze_mask) and mask_pin is not None
    if mask_pin is None:
        mask_pin = np.zeros(np.shape(state.psi_pl), dtype=bool)
    law = np.zeros(17, dtype=np.float64)
    if ctx.vs_newton is not None:
        law = np.asarray(ctx.vs_newton[2], dtype=np.float64)
    ipbc = ctx.ipbc or {}
    in_window = bool(ipbc.get("in_window", False)) if ctx.ipbc else False
    i_target = float(ipbc["i_target"]) if in_window and ipbc.get("i_target") is not None else 0.0
    i_prev = ipbc.get("i_target_prev") if ctx.ipbc else None
    have_prev = bool(in_window and i_prev is not None and ipbc.get("i_target") is not None)
    spec = ctx.spec
    fit_x = float("nan") if ctx.fit_st is None else float(ctx.fit_st.x)
    fit_err = float("nan") if ctx.fit_st is None or not np.isfinite(ctx.fit_st.e_f) else float(ctx.fit_st.e_f)
    lo, hi = (1.0e3 * float(x) for x in cfg.get("solver", "ip_range_kA", default=[50.0, 800.0]))
    oni = cfg.get("solver", "outer_newton_iter", default=0)
    oni = 0 if oni in (None, False) else int(oni)
    host_restart = int(cfg.get("solver", "gmres_restart", default=40))
    jax_restart = cfg.get("solver", "jax_gmres_restart", default=None)
    restart = host_restart if jax_restart in (None, False, "") else int(jax_restart)
    forced_restart = getattr(state, "_jax_restart", None)
    if forced_restart is not None:
        restart = int(forced_restart)
    reduce = str(cfg.get("solver", "outer_reduce", default="off") or "off").strip().lower()
    if reduce not in ("off", "anderson", "broyden"):
        reduce = "off"
    newton_mode = str(cfg.get("solver", "newton_mode", default="newton") or "newton").strip().lower()
    if newton_mode not in ("newton", "ptc"):
        newton_mode = "newton"
    mask_mode = str(cfg.get("solver", "mask_mode", default="hard") or "hard").strip().lower()
    if mask_mode not in ("hard", "frac"):
        mask_mode = "hard"
    if freeze:
        mask_mode = "hard"
    static_key = (
        str(ctx.vs_mode), bool(ctx.picard_only), bool(freeze), str(ctx.saw["mode"]),
        _fit_profile(spec), str(cfg.get("cde", "resistivity", default="sauter")),
    )
    prev_key = getattr(state, "_static_key", None)
    dt_ratio = float(dt_ms) / max(float(state.dt_prev), 1e-9)
    reset_h = h_reset_now(prev_key is not None and prev_key != static_key, dt_ratio)
    n_red = N_S if str(ctx.vs_mode) != "outer" else N_S + 1
    static = StepStatic(
        nR=int(solver.nR), nZ=int(solver.nZ), n_s=N_S, n_e=int(np.asarray(state.I_e).size),
        n_y=n_y, n_lim=n_lim, n_ch=n_ch, n_k=int(known.size), n_U=int(unknown.size),
        vs_mode=str(ctx.vs_mode), saw_mode=str(ctx.saw["mode"]), fit_profile=_fit_profile(spec),
        resistivity=str(cfg.get("cde", "resistivity", default="sauter")),
        picard_only=bool(ctx.picard_only), freeze_mask=freeze, continuity=bool(ctx.continuity),
        gmres_restart=restart,
        orth=str(cfg.get("solver", "orth", default="cgs2")),
        has_channels=n_ch > 0,
        stall_exit=str(cfg.get("solver", "stall_exit", default="off")).lower() == "on",
        implicit_ff=_on(cfg, "implicit_ff"),
        outer_reduce=reduce,
        geom_warm=_on(cfg, "geom_warm"),
        trace_outer=_on(cfg, "trace_outer"),
        newton_mode=newton_mode,
        compact=_on(cfg, "compact_residual"),
        mask_mode=mask_mode,
    )
    js = to_jstate(state, n_lim, max(n_ch, 1), n_red=n_red)
    if reset_h:
        js = replace(js, H_ok=np.bool_(False))
    te = ctx.kin_state.te_shape
    ne = ctx.kin_state.ne_shape
    js = replace(
        js,
        te_shape=np.zeros(N_S) if te is None else np.asarray(te, dtype=np.float64),
        te_ok=np.bool_(te is not None),
        ne_shape=np.zeros(N_S) if ne is None else np.asarray(ne, dtype=np.float64),
        ne_ok=np.bool_(ne is not None),
        alpha_te=np.float64(ctx.kin_state.alpha_te),
        beta_te=np.float64(ctx.kin_state.beta_te),
    )
    if n_ch == 0:
        js = replace(js, rho_ch_c=np.zeros((1,), dtype=np.float64))
    pid0 = np.asarray(state.pid.as_array(), dtype=np.float64)
    tgt = ipbc.get("tgt") if ctx.ipbc else None
    params = {
        "dt": np.float64(dt_ms), "t_next": np.float64(ctx.t_next), "t_kin": np.float64(ctx.t_kin),
        "t_cq": np.float64(ctx.t_cq if np.isfinite(ctx.t_cq) else np.nan),
        "outer_max": np.int32(cfg.get("solver", "outer_max_iter", default=8)),
        "newton_max": np.int32(cfg.get("solver", "newton_max_iter", default=8)),
        "outer_newton": np.int32(oni),
        "outer_tol": np.float64(cfg.get("solver", "outer_tol", default=1e-3)),
        "outer_accept": np.float64(cfg.get("solver", "outer_accept", default=1e-2)),
        "ip_tol": np.float64(cfg.get("solver", "outer_ip_tol", default=2e-4)),
        "axis_tol": np.float64(cfg.get("solver", "outer_axis_tol_m", default=1e-4)),
        "lam_tol": np.float64(cfg.get("solver", "lam_tol", default=0.2)),
        "newton_tol": np.float64(cfg.get("solver", "tol", default=1e-8)),
        "te_kr": te_r, "te_ky": te_y, "ne_kr": ne_r, "ne_ky": ne_y,
        "I_known": np.asarray(ctx.I_known, dtype=np.float64),
        "V_e": np.asarray(ctx.V_e, dtype=np.float64),
        "R_e": np.asarray(ctx.R_e, dtype=np.float64),
        "known": known, "unknown": unknown,
        "law": law, "i_ni": np.float64(ctx.i_ni),
        "in_window": np.bool_(in_window), "i_target": np.float64(i_target),
        "i_target_prev": np.float64(0.0 if i_prev is None else i_prev),
        "have_tgt_prev": np.bool_(have_prev),
        "w_ip": np.float64(1.0 if ctx.ipbc is None else ipbc["w"]),
        "delta": np.float64(0.0 if ctx.ipbc is None else ipbc["delta"]),
        "w_ff": np.float64(ctx.w_ff), "hold_ff": np.bool_(False),
        "ff_hold": np.asarray(state.ff_fp if state.ff_fp is not None else state.ffprime, dtype=np.float64),
        "ff_ck": np.zeros(N_S) if state.ff_ck is None else np.asarray(state.ff_ck, dtype=np.float64),
        "extrapolate": np.bool_(bool(extrapolate)),
        "ip_scale": np.float64(_ip_scale(state)),
        "coeff": np.asarray(ctx.coeff, dtype=np.float64),
        "sigma_scale": np.float64(ctx.knobs["sigma_scale"]),
        "ch_R": ch_R if n_ch else np.zeros((1,), dtype=np.float64),
        "ch_Z": ch_Z if n_ch else np.zeros((1,), dtype=np.float64),
        "Rts": np.float64(cfg.get("transport", "ts", "R_m", default=0.8)),
        "Zts": np.float64(cfg.get("transport", "ts", "Z_m", default=-0.02)),
        "vmax": np.float64((ctx.vs_cfg or {}).get("vmax", 150.0) if isinstance(ctx.vs_cfg, dict) else 150.0),
        "vs_turns": np.float64(ctx.vs_turns),
        "pid0": pid0, "v_phys": np.float64(ctx.v_phys),
        "fit_x": np.float64(fit_x), "fit_err": np.float64(fit_err),
        "ip_lo": np.float64(lo), "ip_hi": np.float64(hi),
        "rout_prev": np.float64(ctx.rout_prev),
        "pin_valid": np.bool_(pin_valid), "lim_pin": lim_pin, "lim_idx": lim_idx,
        "mask_pin": np.asarray(mask_pin, dtype=bool),
        "alpha_ne": np.float64(ctx.knobs["alpha_ne"]), "beta_ne": np.float64(ctx.knobs["beta_ne"]),
        "ne_edge_frac": np.float64(ctx.knobs["ne_edge_frac"]),
        "chi_c": np.float64(ctx.knobs["chi_c"]), "f_rad": np.float64(ctx.knobs["f_rad"]),
        "rho_mix": np.float64(ctx.rho_mix), "chi_mix": np.float64(ctx.saw["chi_mix"]),
        "te_scale": np.float64(ctx.knobs["te_scale"]), "te_offset": np.float64(ctx.knobs["te_offset"]),
        "ne_scale": np.float64(ctx.knobs["ne_scale"]), "ne_offset": np.float64(ctx.knobs["ne_offset"]),
        "te_edge": np.float64(ctx.knobs["te_edge"]), "ti_over_te": np.float64(ctx.knobs["ti_over_te"]),
        "zeff": np.float64(ctx.knobs["zeff"]), "z_imp": np.float64(ctx.knobs["z_imp"]),
        "blend_ms": np.float64(ctx.knobs["blend_ms"]),
        "a_beta": np.float64(cfg.get("solver", "anderson_beta", default=0.5)),
        "p_beta": np.float64(cfg.get("solver", "picard_beta", default=0.3)),
        "saw_q_thr": np.float64(ctx.saw["q_thr"]), "saw_q_after": np.float64(ctx.saw["q_after"]),
        "saw_rho1": np.float64(ctx.saw["rho1_min"]), "saw_s_crit": np.float64(ctx.saw["s_crit"]),
        "saw_period": np.float64(ctx.saw["min_period_ms"]),
        "ni_rho0": np.float64(0.0 if spec is None else spec.rho0),
        "ni_width": np.float64(0.2 if spec is None else spec.width),
        "p_ec": np.float64(ctx.p_ec_w),
        "ip_tgt": np.float64(np.nan if not tgt else tgt[0]),
        "ip_tgt_dot": np.float64(np.nan if not tgt else tgt[1]),
    }
    # n_ch 0 still needs a vector the static key agrees with. Shots here have a chord.
    if n_ch == 0:
        static = replace(static, n_ch=1, has_channels=False)

    def once(outer_newton):
        p = dict(params)
        p["outer_newton"] = np.int32(outer_newton)
        return step_core(js, p, tables, solver, static)

    t1 = time.perf_counter()
    js2, ev, info = once(oni)
    extra_g = extra_e = extra_full = extra_call = extra_fb = extra_nt = extra_cfb = extra_lmiss = 0
    if int(np.asarray(info["status"])) in (1, 2, 3, 6, 7) and 0 < oni < 8:
        extra_g = int(np.asarray(info["n_gmres"]))
        extra_e = int(np.asarray(info["n_eval"]))
        extra_full = int(np.asarray(info["n_gmres_full"]))
        extra_call = int(np.asarray(info["n_geom_call"]))
        extra_fb = int(np.asarray(info["n_geom_fallback"]))
        extra_nt = int(np.asarray(info["n_newton"]))
        extra_cfb = int(np.asarray(info["n_compact_fb"]))
        extra_lmiss = int(np.asarray(info["n_lim_miss"]))
        js2, ev, info = once(8)
    jax.block_until_ready(js2.psi_pl)
    t2 = time.perf_counter()
    status = int(np.asarray(info["status"]))
    if status != 0:
        info = dict(info)
        info["Ip"] = ev["Ip"]
        info["ip_lo"] = lo
        info["ip_hi"] = hi
        _raise_status(status, info, state)
    new = apply_jstate(state, js2)
    new.fit_scalar = "" if spec is None else str(spec.scalar)
    new._static_key = static_key
    acc_full = int(getattr(state, "_n_gfull", 0)) + int(np.asarray(info["n_gmres_full"])) + extra_full
    acc_nt = int(getattr(state, "_n_nt", 0)) + int(np.asarray(info["n_newton"])) + extra_nt
    new._n_gfull = acc_full
    new._n_nt = acc_nt
    if forced_restart == 24 or (acc_nt >= 20 and restart <= 16 and acc_full > 0.01 * acc_nt):
        new._jax_restart = 24
    elif forced_restart is not None:
        new._jax_restart = int(forced_restart)
    f = lambda a: float(np.asarray(a))
    Ip = f(ev["Ip"])
    rec = StepRecord(
        t_ms=float(ctx.t_next), Ip=Ip, Ip_1d=f(ev["Ip_1d"]), lam=f(ev["lam"]),
        R_A=f(ev["R_A"]), Z_A=f(ev["Z_A"]),
        R_in=f(info["R_in"]), R_out=f(info["R_out"]), a=f(info["a"]),
        kappa=f(info["kappa"]), delta_u=f(info["delta_u"]), delta_l=f(info["delta_l"]),
        volume=f(ev["volume"]), beta_p=f(info["beta_p"]),
        li1=f(info["li1"]), li2=f(info["li2"]), li3=f(info["li3"]),
        q0=f(ev["q0"]), q95=f(ev["q95"]), te0=f(ev["te0"]), ne0=f(ev["ne0"]),
        rho_ts=f(ev["rho_ts"]), te_ts=f(ev["Te_ts"]), ne_ts=f(ev["ne_ts"]),
        te_target=float(ctx.knobs["te_scale"] * ctx.ts_pt["Te_eV"] + ctx.knobs["te_offset"]),
        ne_target=float(ctx.knobs["ne_scale"] * ctx.ts_pt["ne"] + ctx.knobs["ne_offset"]),
        vloop=f(info["vloop"]), p_ohm=f(info["p_ohm"]), v_vs=f(info["v_vs"]),
        i_vs=float(np.asarray(ev["I_e"])[11]), i13=float(np.asarray(ev["I_e"])[12]),
        i_ves=float(np.sum(np.abs(np.asarray(ev["I_e"])[13:]))), Phi_b=f(ev["Phi_b"]),
        n_newton=int(np.asarray(info["n_newton_last"])), n_gmres=int(np.asarray(info["n_gmres_last"])),
        n_geo=1, converged=bool(np.asarray(info["converged"])),
        chi_c=float(ctx.knobs["chi_c"]), chi0=f(info["chi0"]), te_peak=f(info["te_peak"]),
        tau_e_ms=f(info["tau_e"]), p_oh_shape=f(ev["p_ohm"]), p_ec=float(ctx.p_ec_w),
        fit=fit_x, fit_err=fit_err, fit_scalar="" if spec is None else str(spec.scalar),
        sigma_scale=float(ctx.knobs["sigma_scale"]), i_ni=float(ctx.i_ni),
        i_bs=0.0, f_bs=0.0,
        n_outer=int(np.asarray(info["n_outer"])), outer_conv=bool(np.asarray(info["outer_conv"])),
        outer_res=f(info["outer_res"]), picard=bool(np.asarray(info["picard"])),
        n_newton_tot=int(np.asarray(info["n_newton"])), saw=bool(np.asarray(info["saw"])),
        n_lam_reject=int(np.asarray(info["n_lam"])), n_geom_reject=int(np.asarray(info["n_geom"])),
        w_ff=float(ctx.w_ff), z_ref=float(ctx.z_ref),
        ip_target=float("nan") if not in_window else i_target,
        vs_hold=ctx.vs_mode == "hold", v_miss=f(info["v_miss"]), ip_bc=in_window,
        post_cq=bool(ctx.post_cq),
        rho_mix=f(info["rho_mix"]), rho_q1=f(info["rho_q1"]), s1=f(info["s1"]),
        s_pol=f(info["s_pol"]),
        n_gmres_tot=int(np.asarray(info["n_gmres"])) + extra_g,
        n_eval_tot=int(np.asarray(info["n_eval"])) + extra_e,
        t_shell_ms=0.0, t_core_ms=(t2 - t1) * 1.0e3,
        n_geom=int(np.asarray(info["n_geom_call"])) + extra_call,
        n_geom_fallback=int(np.asarray(info["n_geom_fallback"])) + extra_fb,
        n_gmres_full=int(np.asarray(info["n_gmres_full"])) + extra_full,
        n_mask=int(np.sum(np.asarray(ev["mask"]))),
        lim_idx=int(np.asarray(js2.lim_idx)),
        diverted=bool(np.asarray(ev["diverted"])),
        n_compact_fb=int(np.asarray(info["n_compact_fb"])) + extra_cfb,
        n_lim_miss=int(np.asarray(info["n_lim_miss"])) + extra_lmiss,
    )
    rec.t_shell_ms = ((t1 - t0) + (time.perf_counter() - t2)) * 1.0e3
    if static.trace_outer:
        rec.outer_trace = {
            "t_ms": float(ctx.t_next),
            "res": np.asarray(info["tr_res"], dtype=np.float64),
            "d_ip": np.asarray(info["tr_dip"], dtype=np.float64),
            "d_ax": np.asarray(info["tr_dax"], dtype=np.float64),
            "n_mask": np.asarray(info["tr_nmask"], dtype=np.int32),
            "res_psi": np.asarray(info["tr_rpsi"], dtype=np.float64),
            "res_cur": np.asarray(info["tr_rcur"], dtype=np.float64),
            "res_ff": np.asarray(info["tr_rff"], dtype=np.float64),
            "n_flip": np.asarray(info["tr_nflip"], dtype=np.int32),
            "lim_idx": np.asarray(info["tr_lim"], dtype=np.int32),
            "strict": np.asarray(info["tr_strict"], dtype=np.int32),
        }
    S = float(rec.s_pol) * np.asarray(area_fraction(ev["V"], ev["R_geo"]))
    rec.profile = {
        "rho": np.asarray(ev["rho"], dtype=np.float64),
        "S": S,
        "I_enc": np.asarray(ev["I_enc"], dtype=np.float64),
        "s": np.asarray(ev["s"], dtype=np.float64),
        "Te": np.asarray(ev["Te"], dtype=np.float64),
        "ne": np.asarray(ev["ne"], dtype=np.float64),
    }
    if static.has_channels:
        rec.profile["s_ch"] = np.asarray(ev["s_ch"], dtype=np.float64)
    if rho_ch is not None:
        rec.profile["rho_ch"] = rho_ch
    return new, rec
