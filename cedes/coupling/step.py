"""One implicit step: kinetic profiles, current diffusion, free-boundary equilibrium."""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from cedes.constants import TWOPI
from cedes.cde.solver import (
    dirichlet_u, edge_flux, ffprime_nodes, half_fluxes, linear_response_jit,
)
from cedes.equilibrium.boundary import lcfs_and_mask, limiter_rays
from cedes.equilibrium.critical import find_critical
from cedes.equilibrium.geometry import geometry_from_equilibrium
from cedes.equilibrium.globals import beta_poloidal, internal_inductance, shape_of_lcfs
from cedes.equilibrium.profiles import make_profile
from cedes.equilibrium.residual import external_flux
from cedes.equilibrium.static import solve_coupled
from cedes.equilibrium.interp import sample_psi
from cedes.transport.neoclassical import coeff_from_cfg, sauter_sigma, zeff_of
from cedes.coupling.ip_fit import (
    FitState, enclosed_ni, fit_spec, fit_update, gaussian_source, relative_error,
)
from cedes.transport.ohmic_shape import chi_amplitude, normalised, ohmic_shape, peaking, relax
from cedes.cde.sawtooth import MODES as SAW_MODES, clamp as saw_clamp
from cedes.transport.prescribed import KineticState, kinetic_at, pressure_factor


class StepError(RuntimeError):
    pass


@dataclass
class StepRecord:
    t_ms: float
    Ip: float
    Ip_1d: float
    lam: float
    R_A: float
    Z_A: float
    R_in: float
    R_out: float
    a: float
    kappa: float
    delta_u: float
    delta_l: float
    volume: float
    beta_p: float
    li1: float
    li2: float
    li3: float
    q0: float
    q95: float
    te0: float
    ne0: float
    rho_ts: float
    te_ts: float
    ne_ts: float
    te_target: float
    ne_target: float
    vloop: float
    p_ohm: float
    v_vs: float
    i_vs: float
    i13: float
    i_ves: float
    Phi_b: float
    n_newton: int
    n_gmres: int
    n_geo: int
    converged: bool
    chi_c: float = 0.0
    chi0: float = 0.0
    te_peak: float = 0.0
    tau_e_ms: float = 0.0
    p_oh_shape: float = 0.0
    fit: float = float("nan")
    fit_err: float = float("nan")
    sigma_scale: float = 1.0
    i_ni: float = 0.0
    n_outer: int = 1
    outer_conv: bool = True
    outer_res: float = float("nan")
    picard: bool = False
    n_newton_tot: int = 0
    saw: bool = False
    rho_mix: float = 0.0
    fast: bool = False


_sigma = jax.jit(sauter_sigma, static_argnames=("kind",))


def _locate(psi, tables, sign_ip):
    has, R_A, Z_A, psi_A, xpts, valid = find_critical(
        psi, tables.R, tables.Z, tables.inside_limiter, sign_ip,
        x_search_region=tables.x_search_region,
    )
    lim_ok = limiter_rays(psi, tables.R, tables.Z, tables.limiter_samples, R_A, Z_A, psi_A, sign_ip)
    psi_B, diverted, mask, psiN = lcfs_and_mask(
        psi, tables.R, tables.Z, tables.inside_limiter, tables.limiter_samples,
        has, R_A, Z_A, psi_A, xpts, valid, sign_ip, lim_ok=lim_ok,
    )
    return has, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN, lim_ok


_locate_jit = jax.jit(_locate)
_sample_psi_jit = jax.jit(sample_psi)
_dirichlet_u_jit = jax.jit(dirichlet_u)
_external_flux_jit = jax.jit(external_flux)


def _reduced_resistance(R_phys, turns):
    from cedes.circuits import reduced_resistance
    return reduced_resistance(R_phys, turns)


class _NotAccepted(Exception):
    pass


def advance(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms: float, extrapolate: bool = True,
            ref_out: dict | None = None):
    """Advance ``state`` by ``dt_ms``. Returns the new state and a record.

    ``solver.outer: legacy`` is one geometry pass with FF' lagged a step and a
    partial commit (``commit_mix``). ``solver.outer: anderson`` iterates the
    whole step map (mask, geometry, profiles, σ, current diffusion, Newton) to
    a fixed point in (ψ_pl, unknown conductor currents, FF') and commits it in
    full, so the implicit-Euler circuit equations hold at every step.

    ``ref_out``, when given, receives the frozen map of the committed pass
    (``"pre"``), the reference that ``advance_fast`` linearises around.
    """
    ctx = _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms)
    mode = str(cfg.get("solver", "outer", default="legacy"))
    if mode == "legacy":
        try:
            ev = _evaluate(ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                           np.asarray(state.s_ff), np.asarray(state.ffprime), None, extrapolate)
        except _NotAccepted as exc:
            if extrapolate:
                return advance(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms,
                               extrapolate=False, ref_out=ref_out)
            raise StepError(str(exc)) from exc
        outer = {"n_outer": 1, "outer_conv": True, "outer_res": float("nan"), "picard": False,
                 "n_newton_tot": int(ev["out"].n_newton)}
        mix = float(cfg.get("solver", "commit_mix", default=0.25))
    elif mode == "anderson":
        ev, outer = _outer_loop(ctx, state, extrapolate)
        mix = 1.0
    else:
        raise ValueError(f"solver.outer must be legacy or anderson, got {mode!r}")
    if ref_out is not None:
        ref_out["pre"] = ev["pre"]
    return _finish(ctx, state, ev, outer, mix)


class FastReject(Exception):
    """A linearised step that failed its residual or drift check; redo it in full."""


_GEOMETRY_KEYS = ("R_A", "Z_A", "psi_A", "psi_B", "mask", "diverted", "lim_ok", "geo", "rho_ts", "inside")


def advance_fast(state, ref, tables, solver, experiment, ts, cfg, R_phys, dt_ms: float, lim: dict):
    """One step linearised about the reference state ``ref`` (``solver.fast_forward``).

    Predictor: the mask, axis node and flux-surface geometry are held at the
    last full nonlinear step (``ref``), Φ_b moves at the reference rate, and
    profiles, σ, the Te shape, the current-diffusion response and the VS law
    are re-evaluated on that geometry. The coupled residual F(x; s_k, u_k+1),
    x = (ψ_pl, λ, I_U), is affine in the previous state s_k (conductor
    currents, plasma current elements, u) and the inputs u_k+1 (coil
    currents, VS voltage), so ``predictor_iter`` = 1 Newton step from the
    time-extrapolated state on its ``jax.linearize`` Jacobian is the
    state-space update δx_k+1 = A δx_k + B δu_k+1 with A and B applied
    matrix-free. There is no outer fixed-point iteration; the GS source FF'
    is the last step's fixed point.

    Corrector (``corrector`` passes): the geometry is traced once at the
    predicted equilibrium, Φ_b is relaxed halfway towards it, and the
    residual is solved to the strict acceptance level from the prediction.
    Without it the frozen geometry gives Ip errors of ~1 % per millisecond in
    the 14795 flat top (Φ_b and the diffusion coefficients follow the coil
    drive within a step).

    Raises ``FastReject`` when the Newton residual misses the strict level
    or the step leaves the trust region of the reference: axis shift,
    vertical motion, Ip or λ change, VS voltage, a change of the sawtooth
    clamp, or plasma-mask cells inconsistent with the last frozen mask. The
    caller then redoes the step with ``advance``.
    """
    ctx = _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms)
    g = {k: ref["pre"][k] for k in _GEOMETRY_KEYS}
    s_ff, ff = _ff_start(state)
    # Predictor on the reference geometry with Φ_b moving at the reference
    # rate. ``corrector`` passes then redo the geometry at the predicted
    # equilibrium (one flux-surface trace each) and solve again from the
    # prediction: the geometry, through Φ_b and the diffusion coefficients,
    # changes Ip by up to ~1 % per millisecond in this flat top.
    phi_b = float(state.Phi_b) + ref["dphi_dt"] * dt_ms
    guess = None
    w = float(lim["damping"])
    try:
        pre = _profile_map(ctx, state, g, s_ff, ff, phi_b)
        n_pred = int(lim["predictor_iter"]) if int(lim["corrector"]) > 0 else int(lim["newton_iter"])
        ev = _solve_frozen(ctx, state, pre, None, True, n_pred)
        if ctx.saw["mode"] == "clamp":
            # A change of the sawtooth clamp is the commonest rejection; test it
            # on the prediction before paying for the corrector.
            _u, rmix, hit = saw_clamp(g["geo"].rho, ev["u_new"], g["geo"].Phi_b,
                                      ctx.saw["q_thr"], ctx.saw["q_after"])
            if hit != ref["saw"] or abs(rmix - ref["rho_mix"]) > lim["rho_mix"]:
                raise FastReject("sawtooth clamp changed")
        for _k in range(int(lim["corrector"])):
            o = ev["out"]
            guess = {"psi_pl": o.psi_pl, "Iy": o.Iy, "lam": o.lam}
            g = _geometry_map(ctx, state, o.psi_pl, ev["I_new"], s_ff, ff)
            # Geometry and equilibrium oscillate against each other (the outer
            # map has an eigenvalue near -1), so Φ_b is relaxed halfway.
            phi_b = (1.0 - w) * phi_b + w * float(g["geo"].Phi_b)
            pre = _profile_map(ctx, state, g, s_ff, ff, phi_b)
            ev = _solve_frozen(ctx, state, pre, guess, False, int(lim["newton_iter"]))
    except (_NotAccepted, StepError) as exc:
        raise FastReject(str(exc)) from exc
    phi_b = float(pre["phi_b"])
    out = ev["out"]
    if not ev["strict"]:
        raise FastReject(f"Newton residual {_residual_rms(out):.2e}")
    if np.hypot(out.R_A - ref["R_A"], out.Z_A - ref["Z_A"]) > lim["axis_m"]:
        raise FastReject("axis moved")
    if abs(out.Z_A - ref["Z_A"]) > lim["z_m"]:
        # The frozen geometry changes the vertical response; keep VS motion in full steps.
        raise FastReject("vertical motion")
    if abs(out.Ip - ref["Ip"]) > lim["ip_rel"] * abs(ref["Ip"]):
        raise FastReject("Ip changed")
    if abs(out.lam - ref["lam"]) > lim["lam"]:
        raise FastReject("lambda changed")
    if ctx.vs_mode == "newton":
        from cedes.control.vs_pid import vs_voltage
        _v, pid = vs_voltage(ctx.pid0, float(out.Z_A), ctx.t_next, ctx.dt_ms, ctx.vs_cfg)
        ev["vs"] = (float(out.v_vs), pid)
    if abs(ev.get("vs", (ctx.v_phys,))[0]) > lim["vs_v"]:
        raise FastReject("VS voltage")
    loc = jax.device_get(_locate_jit(jnp.asarray(out.psi), tables, ctx.sign))
    if int(np.sum(np.asarray(loc[6]) != np.asarray(g["mask"]))) > lim["mask_cells"]:
        raise FastReject("plasma mask moved")
    outer = {"n_outer": 0, "outer_conv": True, "outer_res": float("nan"), "picard": False,
             "n_newton_tot": int(out.n_newton)}
    new, rec = _finish(ctx, state, ev, outer, 1.0)
    new.Phi_b = phi_b
    rec.Phi_b = phi_b
    if rec.saw != ref["saw"] or abs(rec.rho_mix - ref["rho_mix"]) > lim["rho_mix"]:
        raise FastReject("sawtooth clamp changed")
    rec.fast = True
    return new, rec


def _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms):
    from types import SimpleNamespace
    from cedes.config import require_alpha, require_beta
    from cedes.control.vs_pid import law, vs_voltage
    from cedes.transport.ts import sample_ts

    sign = float(state.sign_ip)
    I_e = np.asarray(state.I_e, dtype=np.float64).copy()
    t_next = float(state.t_ms) + float(dt_ms)
    v_phys, pid = vs_voltage(state.pid, state.Z_A, t_next, dt_ms, cfg.get("vs_pid", default={}) or {})
    turns = experiment.turns
    V_e = np.zeros_like(I_e)
    V_e[11] = v_phys / max(float(turns[11]), 1.0)
    ts_pt = sample_ts(
        ts, t_next,
        tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)),
        eps_T=float(cfg.get("transport", "ts", "te_rel_err", default=0.10)),
        eps_n=float(cfg.get("transport", "ts", "ne_rel_err", default=0.15)),
        mode=str(cfg.get("transport", "ts", "mode", default="kernel")),
    )
    knobs = _knobs(cfg, t_next)
    coeff = coeff_from_cfg(cfg)
    knobs["zeff"] = zeff_of(coeff)
    spec = fit_spec(cfg, t_next)
    fit_st = None
    i_ni = 0.0
    if spec is not None:
        ip_exp_now = float(experiment.scalar("Ip", float(state.t_ms)))
        err = relative_error(ip_exp_now, float(state.ip), sign)
        prev = None if not np.isfinite(state.fit_x) else FitState(state.fit_x, state.fit_err)
        fit_st = fit_update(spec, prev, err, dt_ms)
        knobs["sigma_scale"] = spec.sigma_base
        if spec.scalar == "chi_shape":
            knobs["chi_c"] = fit_st.x
        elif spec.scalar == "sigma_corr":
            knobs["sigma_scale"] = spec.sigma_base * fit_st.x
        else:
            i_ni = fit_st.x * abs(float(experiment.scalar("Ip", t_next)))
    alpha_te = require_alpha(knobs["alpha_te"], "alpha_te")
    require_alpha(knobs["alpha_ne"], "alpha_ne")
    beta_te = require_beta(knobs["beta_te"], "beta_te")
    ohmic = knobs["te_shape"] == "ohmic"
    f_start = state.te_shape
    if ohmic and f_start is None:
        f_start = _analytic_shape(alpha_te, beta_te)
    saw = _sawtooth_cfg(cfg)
    vs_cfg = cfg.get("vs_pid", default={}) or {}
    vs_mode = _vs_mode(vs_cfg, cfg)
    vs_newton = None
    if vs_mode == "newton":
        vs_newton = (11, max(float(turns[11]), 1.0), law(state.pid, t_next, dt_ms, vs_cfg))
    return SimpleNamespace(
        tables=tables, solver=solver, cfg=cfg, dt_ms=float(dt_ms), sign=sign, t_next=t_next,
        v_phys=v_phys, pid=pid, I_known=experiment.coils_at(t_next), V_e=V_e,
        vs_cfg=vs_cfg, vs_turns=max(float(turns[11]), 1.0), vs_mode=vs_mode, vs_newton=vs_newton,
        pid0=state.pid,
        R_e=_reduced_resistance(R_phys, turns),
        known=np.arange(0, 11, dtype=np.int32), unknown=np.arange(11, I_e.size, dtype=np.int32),
        ts_pt=ts_pt, knobs=knobs, coeff=coeff, spec=spec, fit_st=fit_st, i_ni=i_ni,
        ohmic=ohmic, f_start=f_start, saw=saw,
        rho_mix=float(state.rho_mix) if saw["mode"] != "off" else 0.0,
        kin_state=KineticState(alpha_te, beta_te, state.te0, state.ne0, state.r0, state.t0_ms,
                               te_shape=f_start),
    )


def _evaluate(ctx, state, psi_pl, I_e_iter, ff_s, ff_y, guess, extrapolate, newton_iter=None, pre=None):
    """One pass of the step map at a given (ψ_pl, conductor currents, FF').

    ``pre`` is ``ev["pre"]`` of an earlier pass at the same point: the mask,
    geometry, profiles and current-diffusion response are then reused and
    only the coupled Newton runs again. Raises ``_NotAccepted`` when the
    coupled Newton does not reach a usable root.
    """
    if pre is None:
        pre = _frozen_map(ctx, state, psi_pl, I_e_iter, ff_s, ff_y)
    return _solve_frozen(ctx, state, pre, guess, extrapolate, newton_iter)


def _frozen_map(ctx, state, psi_pl, I_e_iter, ff_s, ff_y):
    """Everything the coupled Newton holds fixed: mask, geometry, profiles, σ, a0/a1."""
    return _profile_map(ctx, state, _geometry_map(ctx, state, psi_pl, I_e_iter, ff_s, ff_y), ff_s, ff_y)


def _geometry_map(ctx, state, psi_pl, I_e_iter, ff_s, ff_y):
    """Axis, LCFS, mask, flux-surface geometry and the TS point's ρ for one ψ_pl."""
    tables, cfg, sign = ctx.tables, ctx.cfg, ctx.sign
    psi_ext = np.asarray(_external_flux_jit(tables, I_e_iter[:13], I_e_iter[13:]))
    psi = np.asarray(psi_pl) + psi_ext
    loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, sign))
    has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, lim_ok = loc
    if not bool(has):
        raise StepError("no magnetic axis in the step map")
    geo = geometry_from_equilibrium(
        jnp.asarray(psi), tables.R, tables.Z, float(R_A), float(Z_A),
        float(psi_A), float(psi_B), bool(diverted),
        make_profile(ff_s, np.zeros_like(ff_y), ff_y, 1.0, state.F_edge),
        1.0,
    )
    if not geo.monotonic:
        raise StepError("rho_tor is not monotonic")
    rho_ts, inside = _rho_ts(psi, tables, float(R_A), float(Z_A), float(psi_A), float(psi_B),
                             mask, geo, cfg)
    g = dict(R_A=float(R_A), Z_A=float(Z_A), psi_A=float(psi_A), psi_B=float(psi_B),
             mask=np.asarray(mask), diverted=np.asarray(diverted), lim_ok=np.asarray(lim_ok),
             geo=geo, rho_ts=rho_ts, inside=inside)
    return g


def _profile_map(ctx, state, g, ff_s, ff_y, phi_b=None):
    """Profiles, σ, Te shape and the current-diffusion response on a given geometry ``g``.

    ``phi_b`` replaces the geometry's toroidal flux in the compression term of
    the current diffusion (the linearised step holds the geometry fixed but
    lets Φ_b keep moving at the reference rate).
    """
    cfg, sign, dt_ms, knobs = ctx.cfg, ctx.sign, ctx.dt_ms, ctx.knobs
    geo, rho_ts, inside = g["geo"], g["rho_ts"], g["inside"]
    psi_A, psi_B = g["psi_A"], g["psi_B"]
    kin_in = ctx.kin_state
    kin = kinetic_at(
        geo.rho, geo.s, ctx.t_next, ctx.ts_pt, knobs, geo, float(psi_A), float(psi_B), sign,
        kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
    )
    sigma = _sigma_of(kin, geo, knobs, ctx.coeff, cfg)
    ni_enc = None
    if ctx.i_ni != 0.0:
        ni_enc = enclosed_ni(geo.rho, ctx.i_ni, ctx.spec.rho0, ctx.spec.width)
    ohm = ohmic_shape(geo, kin["ne"], sigma, knobs["chi_c"], knobs["f_rad"], ni_enc,
                      ctx.rho_mix, ctx.saw["chi_mix"])
    if ctx.ohmic:
        # σ above used the shape of the previous step; re-anchor on the new one.
        f_new = relax(ctx.f_start, normalised(ohm.theta), dt_ms, knobs["te_shape_tau_ms"])
        kin_in = replace(kin_in, te_shape=f_new)
        kin = kinetic_at(
            geo.rho, geo.s, ctx.t_next, ctx.ts_pt, knobs, geo, float(psi_A), float(psi_B), sign,
            kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
        )
        sigma = _sigma_of(kin, geo, knobs, ctx.coeff, cfg)
    C = 2.0 * sigma * geo.rho * geo.Phi_b / np.maximum(geo.F ** 2, 1e-8)
    phi_new = geo.Phi_b if phi_b is None else float(phi_b)
    beta_cde = ((phi_new - state.Phi_b) / max(dt_ms * 1e-3, 1e-6)) / (2.0 * max(state.Phi_b, 1e-12))
    u_old = np.asarray(state.u, dtype=np.float64)
    s_src = np.zeros_like(u_old)
    if ctx.i_ni != 0.0:
        s_src = gaussian_source(geo.rho, geo.F, ctx.i_ni, ctx.spec.rho0, ctx.spec.width)
    a0, a1, w0, w1, mass, a_conv = linear_response_jit(
        jnp.asarray(C), jnp.asarray(geo.K_half), float(geo.F[-1]),
        jnp.asarray(geo.rho), jnp.asarray(u_old), float(dt_ms * 1e-3),
        float(beta_cde), jnp.asarray(s_src),
    )
    a0, a1, w0, w1, mass, a_conv = map(np.asarray, (a0, a1, w0, w1, mass, a_conv))
    ff_gs = _on_geo(np.asarray(ff_s), np.asarray(ff_y), geo.s)
    prof = make_profile(geo.s, kin["pprime"], ff_gs, _ip_scale(state), state.F_edge)
    return dict(g, kin=kin, ohm=ohm, phi_b=phi_new,
                a0=float(a0), a1=float(a1), w0=w0, w1=w1, mass=mass, a_conv=a_conv,
                u_old=u_old, s_src=s_src, prof=prof)


def _solve_frozen(ctx, state, pre, guess, extrapolate, newton_iter):
    tables, cfg, sign, dt_ms = ctx.tables, ctx.cfg, ctx.sign, ctx.dt_ms
    R_A, Z_A, psi_A, psi_B = pre["R_A"], pre["Z_A"], pre["psi_A"], pre["psi_B"]
    geo, kin, ohm, prof = pre["geo"], pre["kin"], pre["ohm"], pre["prof"]
    w0, w1, mass, a_conv = pre["w0"], pre["w1"], pre["mass"], pre["a_conv"]
    u_old, s_src = pre["u_old"], pre["s_src"]
    if guess is None:
        psi_g = np.asarray(state.psi_pl)
        psi_prev_g = np.asarray(state.psi_pl_prev if extrapolate else state.psi_pl)
        iy_prev_g = np.asarray(state.Iy_prev if extrapolate else state.Iy)
        lam_g = float(state.lam)
    else:
        psi_g = psi_prev_g = np.asarray(guess["psi_pl"])
        # Iy_star = 2 Iy - Iy_prev only seeds the conductor-current guess; aim it at the last iterate.
        iy_prev_g = 2.0 * np.asarray(state.Iy) - np.asarray(guess["Iy"])
        lam_g = float(guess["lam"])
    out = solve_coupled(
        tables, prof,
        psi_pl=psi_g, psi_pl_prev=psi_prev_g, lam=lam_g,
        I_e=np.asarray(state.I_e, dtype=np.float64), I_known_next=ctx.I_known, V_e=ctx.V_e, R_e=ctx.R_e,
        Iy=np.asarray(state.Iy), Iy_prev=iy_prev_g,
        idx_known=ctx.known, idx_unknown=ctx.unknown, dt=dt_ms * 1e-3,
        a0=pre["a0"], a1=pre["a1"], sign_ip=sign, n_circ=13,
        boundary={
            "R_A": R_A, "Z_A": Z_A, "psi_A": psi_A, "psi_B": psi_B,
            "mask": pre["mask"], "diverted": pre["diverted"], "lim_ok": pre["lim_ok"],
            "x_pts": np.zeros((4, 3), dtype=np.float64),
        },
        max_iter=int(newton_iter or cfg.get("solver", "newton_max_iter", default=8)),
        tol=float(cfg.get("solver", "tol", default=1e-8)),
        restart=int(cfg.get("solver", "gmres_restart", default=40)),
        R_ref=float(R_A), solver=ctx.solver, vs=ctx.vs_newton,
    )
    rms = _residual_rms(out)
    inexact = newton_iter is not None and out.has_axis and np.isfinite(out.Ip)
    # The separatrix is discontinuous, so the inexact Newton often stalls
    # near ||F||/sqrt(n) ~ 1e-5. Strict convergence is 1e-8; a stall at or
    # below 2.5e-5 is still a usable step (one boundary cell of flux).
    strict_ok = out.has_axis and np.isfinite(out.Ip) and (out.converged or rms <= 2.5e-5)
    if not (strict_ok or inexact):
        raise _NotAccepted(
            f"equilibrium did not converge (resid {out.resid:.3e}, "
            f"rms {rms:.3e}, Ip {out.Ip:.4e}, lam {out.lam:.4f}, n {out.n_newton})"
        )
    if abs(out.lam - 1.0) > 0.2:
        raise StepError(f"current multiplier λ={out.lam:.3f} left the trusted range")
    u_new = np.asarray(_dirichlet_u_jit(w0, w1, -sign * float(out.psi_B)))
    ff_new = _ffprime_from(u_new, geo, mass, a_conv, s_src, u_old, kin["pprime"], dt_ms)
    I_new = np.asarray(out.I_e if out.I_e is not None else state.I_e).copy()
    # Known circuits are prescribed; the Newton already enforces that.
    I_new[:11] = ctx.I_known
    return {
        "out": out, "geo": geo, "kin": kin, "ohm": ohm, "mass": mass, "a_conv": a_conv,
        "s_src": s_src, "u_new": u_new, "ff_new": ff_new, "I_new": I_new,
        "psi_span": abs(float(psi_A) - float(psi_B)), "strict": bool(strict_ok), "pre": pre,
    }


@jax.jit
def _ffprime_jit(K_half, u, mass, u_old, a_conv, s_src, dt, h, F, V, inv_r2, pprime, s):
    q_half = half_fluxes(K_half, u, h)
    q_edge = edge_flux(mass, K_half, u, u_old, a_conv, s_src, dt, h)
    return ffprime_nodes(F, q_half, q_edge, V, inv_r2, pprime, s)


def _ffprime_from(u, geo, mass, a_conv, s_src, u_old, pprime, dt_ms):
    return np.asarray(_ffprime_jit(
        geo.K_half, u, mass, u_old, a_conv, s_src, float(dt_ms * 1e-3), geo.h,
        geo.F, geo.V, geo.inv_r2, pprime, geo.s,
    ))


def _outer_loop(ctx, state, extrapolate):
    """Fixed point of the step map with Anderson acceleration, then damped Picard."""
    from cedes.control.vs_pid import vs_voltage
    from cedes.equilibrium.profiles import N_S
    from cedes.numerics.anderson import Anderson

    cfg = ctx.cfg
    max_it = int(cfg.get("solver", "outer_max_iter", default=8))
    tol = float(cfg.get("solver", "outer_tol", default=1e-3))
    ip_tol = float(cfg.get("solver", "outer_ip_tol", default=2e-4))
    axis_tol = float(cfg.get("solver", "outer_axis_tol_m", default=1e-4))
    accept = float(cfg.get("solver", "outer_accept", default=1e-2))
    # Newton iterations per intermediate pass; the accepted pass is always solved to tolerance.
    n_inner = int(cfg.get("solver", "outer_newton_iter", default=0)) or None
    s_fix = np.linspace(0.0, 1.0, N_S)
    n_psi = int(np.asarray(state.psi_pl).size)
    n_cur = int(ctx.unknown.size)
    n_phys = n_psi + n_cur + N_S
    sc = (max(abs(float(state.psi_A) - float(state.psi_B)), 1e-6),
          # Conductor currents matter through their flux; 1 % of Ip is the natural unit.
          max(float(np.sqrt(np.mean(np.asarray(state.I_e)[11:] ** 2))), 1.0e-2 * abs(float(state.ip)), 1.0e2),
          max(float(np.sqrt(np.mean(np.asarray(state.ffprime) ** 2))), 1e-6),
          max(float(ctx.vs_cfg.get("vmax", 150.0)), 1.0))
    scale = np.concatenate([np.full(n_psi, sc[0]), np.full(n_cur, sc[1]), np.full(N_S, sc[2]), [sc[3]]])

    def pack(psi_pl, I_unk, s, ff, v):
        return np.concatenate([np.ravel(psi_pl), np.ravel(I_unk), _on_geo(s, ff, s_fix), [v]]) / scale

    def unpack(x):
        y = x * scale
        psi_pl = y[:n_psi].reshape(np.shape(state.psi_pl))
        I_e = np.asarray(state.I_e, dtype=np.float64).copy()
        I_e[:11] = ctx.I_known
        I_e[11:] = y[n_psi:n_psi + n_cur]
        return psi_pl, I_e, y[n_psi + n_cur:n_phys], float(y[-1])

    def blocks(f):
        # The coil voltage converges with Z_A (axis criterion); it is not a separate test.
        return (float(np.sqrt(np.mean(f[:n_psi] ** 2))),
                float(np.sqrt(np.mean(f[n_psi:n_psi + n_cur] ** 2))),
                float(np.sqrt(np.mean(f[n_psi + n_cur:n_phys] ** 2))))

    def run_eval(x, guess, n_newton, pre=None):
        psi_pl, I_e_it, ff, v = unpack(x)
        if ctx.vs_mode == "outer":
            ctx.v_phys = v
            ctx.V_e[11] = v / ctx.vs_turns
        ev = _evaluate(ctx, state, psi_pl, I_e_it, s_fix, ff, guess, False, n_newton, pre)
        v_new = 0.0
        if ctx.vs_mode == "outer":
            v_new, pid_new = vs_voltage(ctx.pid0, float(ev["out"].Z_A), ctx.t_next, ctx.dt_ms, ctx.vs_cfg)
            ev["vs"] = (v, pid_new)
        elif ctx.vs_mode == "newton":
            # The Newton already holds the coil voltage on this iterate's Z_A.
            v_newton = float(ev["out"].v_vs)
            _v, pid_new = vs_voltage(ctx.pid0, float(ev["out"].Z_A), ctx.t_next, ctx.dt_ms, ctx.vs_cfg)
            ctx.V_e[11] = v_newton / ctx.vs_turns
            ev["vs"] = (v_newton, pid_new)
        else:
            ev["vs"] = (ctx.v_phys, ctx.pid)
        gx = pack(ev["out"].psi_pl, ev["I_new"][11:], ev["geo"].s, ev["ff_new"], v_new)
        ev["x"] = x
        return ev, gx

    def strict(ev):
        """The same pass with the Newton solved to ``tol`` (mask, geometry and profiles reused)."""
        guess = {"psi_pl": ev["out"].psi_pl, "Iy": ev["out"].Iy, "lam": ev["out"].lam}
        ev_s, _ = run_eval(ev["x"], guess, None, ev["pre"])
        count[0] += int(ev_s["out"].n_newton)
        return ev_s

    def attempt(accel, beta):
        x = x_start.copy()
        ev_prev = None
        res = np.inf
        count[0] = 0
        for k in range(max_it):
            if ev_prev is None:
                guess = {"psi_pl": unpack(x)[0], "Iy": iy_start, "lam": float(state.lam)}
            else:
                guess = {"psi_pl": unpack(x)[0], "Iy": ev_prev["out"].Iy, "lam": ev_prev["out"].lam}
            ev, gx = run_eval(x, guess, n_inner)
            count[0] += int(ev["out"].n_newton)
            res = max(blocks(gx - x))
            d_ip = d_ax = np.inf
            if ev_prev is not None:
                o, p = ev["out"], ev_prev["out"]
                d_ip = abs(o.Ip - p.Ip) / max(abs(o.Ip), 1.0)
                d_ax = float(np.hypot(o.R_A - p.R_A, o.Z_A - p.Z_A))
            ev_prev = ev
            if res < tol and (k == 0 or (d_ip < ip_tol and d_ax < axis_tol)):
                n = k + 1
                if not ev["strict"]:
                    ev = strict(ev)
                    n += 1
                return ev, n, True, res
            x = accel.step(x, gx) if accel is not None else x + beta * (gx - x)
        return ev_prev, max_it, False, res

    # After full commits the trajectory is smooth, so a linear extrapolation in
    # time starts the iteration O(Δt²) from the fixed point.
    x_now = pack(state.psi_pl, np.asarray(state.I_e)[11:], *_ff_start(state),
                 ctx.v_phys if ctx.vs_mode == "outer" else 0.0)
    iy_start = np.asarray(state.Iy)
    x_start = x_now.copy()
    if extrapolate and state.x_prev is not None and np.size(state.x_prev) == n_phys:
        x_prev = np.asarray(state.x_prev) / scale[:n_phys]
        r = ctx.dt_ms / max(float(state.dt_prev), 1e-9)
        x_start[:n_phys] = x_now[:n_phys] + r * (x_now[:n_phys] - x_prev)
        iy_start = np.asarray(state.Iy) + r * (np.asarray(state.Iy) - np.asarray(state.Iy_prev))
    m = int(cfg.get("solver", "anderson_m", default=4))
    a_beta = float(cfg.get("solver", "anderson_beta", default=0.5))
    p_beta = float(cfg.get("solver", "picard_beta", default=0.3))
    count = [0]
    best = None
    for accel, beta, picard in ((Anderson(m=m, beta=a_beta), a_beta, False), (None, p_beta, True)):
        try:
            ev, n, ok, res = attempt(accel, beta)
        except _NotAccepted:
            continue
        if ok:
            return ev, {"n_outer": n, "outer_conv": True, "outer_res": res, "picard": picard,
                        "n_newton_tot": count[0]}
        if best is None or res < best[3]:
            best = (ev, n, picard, res, count[0])
        if res <= accept:
            # Stalled but usable (the mask is piecewise constant in ψ); skip the Picard pass.
            break
    if best is not None and best[3] <= accept:
        ev, n, picard, res, nt = best
        if not ev["strict"]:
            # An intermediate pass stops after outer_newton_iter Newton steps;
            # commit only a pass whose circuit and Ip rows are solved to tol.
            try:
                ev = strict(ev)
                n += 1
                nt += int(ev["out"].n_newton)
            except _NotAccepted:
                pass
        return ev, {"n_outer": n, "outer_conv": False, "outer_res": res, "picard": picard,
                    "n_newton_tot": nt}
    raise StepError("outer iteration did not converge"
                    + ("" if best is None else f" (residual {best[3]:.3e})"))


def _finish(ctx, state, ev, outer, mix):
    out, geo, kin, ohm = ev["out"], ev["geo"], ev["kin"], ev["ohm"]
    ctx.v_phys, ctx.pid = ev.get("vs", (ctx.v_phys, ctx.pid))
    knobs, sign, dt_ms = ctx.knobs, ctx.sign, ctx.dt_ms
    u_old = np.asarray(state.u)
    u_new = ev["u_new"]
    I_new = ev["I_new"]
    dt_s = dt_ms * 1e-3
    vloop = TWOPI * (u_new[-1] - float(u_old[-1])) / dt_s
    dI = np.diff(geo.I_enc, prepend=0.0)
    p_ohm = float(np.sum(TWOPI * (u_new - u_old) / dt_s * dI))
    saw_hit = False
    rho_mix = ctx.rho_mix
    if ctx.saw["mode"] == "clamp":
        u_new, rho_mix, saw_hit = saw_clamp(geo.rho, u_new, geo.Phi_b,
                                            ctx.saw["q_thr"], ctx.saw["q_after"])
    elif ctx.saw["mode"] == "kadomtsev":
        raise NotImplementedError("sawtooth.mode: kadomtsev is not implemented; use clamp or off")
    ff_new = ev["ff_new"] if not saw_hit else _ffprime_from(
        u_new, geo, ev["mass"], ev["a_conv"], ev["s_src"], u_old, kin["pprime"], dt_ms)
    shape = shape_of_lcfs(geo.lcfs_R, geo.lcfs_Z, out.R_A, out.Z_A)
    factor = pressure_factor(knobs["ti_over_te"], knobs["zeff"], knobs["z_imp"])
    from cedes.constants import E_CHARGE
    p_prof = E_CHARGE * factor * kin["ne"] * kin["Te"]
    dV = np.diff(geo.V, prepend=0.0)
    p_avg = float(np.sum(p_prof * dV) / max(float(np.sum(dV)), 1e-12))
    w_th = 1.5 * float(np.sum(p_prof * dV))
    tau_e_ms = 1.0e3 * w_th / max(ohm.p_ohm, 1.0)
    chi0 = chi_amplitude(ohm.theta, geo.rho, float(kin["rho_ts"]), float(kin["Te_ts"]), knobs["te_edge"])
    te_peak = peaking(geo.rho, geo.V, kin["Te"])
    bp = beta_poloidal(p_avg, geo.L, out.Ip)
    bp2_int = geo.Bp2_vol * max(geo.volume, 0.0)
    li1, li2, li3 = internal_inductance(geo.Bp2_vol, bp2_int, geo.L, out.Ip, out.R_A, shape["R_geo"])
    # legacy: the mask is one step behind the Newton solve and a full update makes
    # Ip oscillate, so only ``mix`` of the new state is taken. anderson: mix = 1.
    psi_c = (1.0 - mix) * np.asarray(state.psi_pl) + mix * np.asarray(out.psi_pl)
    iy_c = (1.0 - mix) * np.asarray(state.Iy) + mix * np.asarray(out.Iy)
    I_c = I_new.copy()
    I_c[11:] = (1.0 - mix) * np.asarray(state.I_e)[11:] + mix * I_new[11:]
    ff_old = np.asarray(_on_geo(state.s_ff, state.ffprime, geo.s))
    ff_c = ff_old + mix * (ff_new - ff_old)
    fit_st = ctx.fit_st
    kin_state = kin["state"]
    new = type(state)(
        t_ms=ctx.t_next, psi_pl=psi_c, psi_pl_prev=np.asarray(state.psi_pl),
        I_e=I_c, Iy=iy_c, Iy_prev=np.asarray(state.Iy), lam=float(out.lam),
        u=u_new, Phi_b=float(geo.Phi_b), s_ff=np.asarray(geo.s), ffprime=ff_c,
        s_ck=state.s_ck, pprime_ck=state.pprime_ck, pid=ctx.pid,
        alpha_te=kin_state.alpha_te, beta_te=kin_state.beta_te,
        te0=float(kin["te0"]), ne0=float(kin["ne0"]), r0=state.r0, t0_ms=state.t0_ms,
        R_A=float(out.R_A), Z_A=float(out.Z_A), psi_A=float(out.psi_A), psi_B=float(out.psi_B),
        sign_ip=sign, F_edge=state.F_edge, ip=float(out.Ip),
        yaml_text=state.yaml_text, table_hash=state.table_hash,
        te_shape=kin_state.te_shape,
        fit_x=float("nan") if fit_st is None else fit_st.x,
        fit_err=0.0 if fit_st is None else fit_st.e_f,
        rho_mix=float(rho_mix),
        x_prev=_pack_phys(state) if mix == 1.0 else None,
        dt_prev=float(dt_ms),
        ff_fp=_on_geo(geo.s, ev["ff_new"], _s_fix()) if mix == 1.0 else None,
    )
    rec = StepRecord(
        t_ms=ctx.t_next, Ip=float(out.Ip), Ip_1d=float(out.Ip_1d), lam=float(out.lam),
        R_A=float(out.R_A), Z_A=float(out.Z_A), R_in=shape["R_in"], R_out=shape["R_out"],
        a=shape["a"], kappa=shape["kappa"], delta_u=shape["delta_u"], delta_l=shape["delta_l"],
        volume=float(geo.volume), beta_p=bp, li1=li1, li2=li2, li3=li3,
        q0=float(geo.q0), q95=float(geo.q95), te0=float(kin["te0"]), ne0=float(kin["ne0"]),
        rho_ts=float(kin["rho_ts"]), te_ts=float(kin["Te_ts"]), ne_ts=float(kin["ne_ts"]),
        te_target=float(kin["te_target"]), ne_target=float(kin["ne_target"]),
        vloop=float(vloop), p_ohm=p_ohm, v_vs=float(ctx.v_phys),
        i_vs=float(I_new[11]), i13=float(I_new[12]),
        i_ves=float(np.sum(np.abs(I_new[13:]))), Phi_b=float(geo.Phi_b),
        n_newton=int(out.n_newton), n_gmres=int(out.n_gmres), n_geo=1,
        converged=bool(out.converged),
        chi_c=float(knobs["chi_c"]), chi0=float(chi0), te_peak=float(te_peak),
        tau_e_ms=float(tau_e_ms), p_oh_shape=float(ohm.p_ohm),
        fit=float("nan") if fit_st is None else fit_st.x,
        fit_err=float("nan") if fit_st is None else fit_st.e_f,
        sigma_scale=float(knobs["sigma_scale"]), i_ni=float(ctx.i_ni),
        n_outer=int(outer["n_outer"]), outer_conv=bool(outer["outer_conv"]),
        outer_res=float(outer["outer_res"]), picard=bool(outer["picard"]),
        n_newton_tot=int(outer["n_newton_tot"]), saw=bool(saw_hit), rho_mix=float(rho_mix),
    )
    if not (5.0e4 <= abs(out.Ip) <= 8.0e5):
        raise StepError(f"plasma current {out.Ip:.3e} A is outside 50–800 kA")
    return new, rec


def _s_fix() -> np.ndarray:
    from cedes.equilibrium.profiles import N_S
    return np.linspace(0.0, 1.0, N_S)


def _ff_start(state):
    """(s, FF') the outer iteration starts from: the last fixed point if known."""
    if state.ff_fp is not None and np.size(state.ff_fp) == _s_fix().size:
        return _s_fix(), np.asarray(state.ff_fp)
    return np.asarray(state.s_ff), np.asarray(state.ffprime)


def _pack_phys(state) -> np.ndarray:
    """(ψ_pl, unknown conductor currents, FF' on a fixed s mesh), unscaled."""
    return np.concatenate([np.ravel(state.psi_pl), np.asarray(state.I_e)[11:],
                           _on_geo(*_ff_start(state), _s_fix())])


def _vs_mode(vs_cfg, cfg) -> str:
    """How the VS voltage enters the step: explicit, outer fixed point, or coupled Newton.

    Real VS controllers act within a fraction of a millisecond, and without
    the 25 % commit mix the vertical growth time is only a few ms, so the
    explicit form (voltage from the previous step's Z_A) lags. ``implicit:
    true`` puts the voltage into the outer fixed point, evaluated on each
    iterate's Z_A. ``implicit: newton`` evaluates the law inside the coupled
    Newton instead, so circuit and controller are solved together in every
    pass; the law must then be continuous (no dead band), otherwise a step
    sitting at the band edge has no root. Both need ``solver.outer: anderson``.
    """
    mode = vs_cfg.get("implicit", False)
    if str(cfg.get("solver", "outer", default="legacy")) != "anderson" or mode in (False, None, "false"):
        return "off"
    if mode in (True, "true", "outer"):
        return "outer"
    if mode == "newton":
        return "newton"
    raise ValueError(f"vs_pid.implicit must be false, true (outer) or newton, got {mode!r}")


def _sawtooth_cfg(cfg) -> dict:
    block = cfg.get("sawtooth", default=None) or {}
    if isinstance(block, (str, bool)):
        block = {"mode": block}
    mode = block.get("mode", "off")
    mode = "off" if mode in (None, False) else str(mode)
    if mode not in SAW_MODES:
        raise ValueError(f"sawtooth.mode must be one of {SAW_MODES}, got {mode!r}")
    return {
        "mode": mode,
        "q_thr": float(block.get("q_thr", 0.97)),
        "q_after": float(block.get("q_after", 1.0)),
        "chi_mix": float(block.get("chi_mix", 1.0)) if mode != "off" else 1.0,
    }


def _sigma_of(kin, geo, knobs, coeff, cfg):
    return np.asarray(_sigma(
        kin["Te"], kin["ne"], geo.q, geo.R_geo_s, np.maximum(geo.eps, 1e-3),
        knobs["sigma_scale"], jnp.asarray(coeff),
        kind=str(cfg.get("cde", "resistivity", default="sauter")),
    ))


def _analytic_shape(alpha, beta):
    from cedes.equilibrium.profiles import N_S
    rho = np.linspace(0.0, 1.0, N_S)
    return np.maximum(1.0 - rho ** alpha, 0.0) ** beta


def _residual_rms(out) -> float:
    n_psi = int(np.asarray(out.psi_pl)[1:-1, 1:-1].size)
    n_u = 0 if out.I_e is None else max(int(np.asarray(out.I_e).size) - 11, 0)
    return float(out.resid) / np.sqrt(n_psi + 1 + n_u)


def _ip_scale(state) -> float:
    if abs(float(state.ip)) > 1.0e3:
        return abs(float(state.ip))
    total = float(np.sum(np.asarray(state.Iy)))
    return abs(total) if abs(total) > 1.0e3 else 1.0e5


def _on_geo(s_src, y_src, s_dst):
    from cedes.equilibrium.profiles import resample
    return resample(s_src, y_src, s_dst)


def resample_p(y, s_src, s_dst):
    from cedes.equilibrium.profiles import resample
    return resample(s_src, y, s_dst)


def _knobs(cfg, t_ms):
    def g(name, default):
        return cfg.at("transport", name, t_ms=t_ms, default=default)
    te0 = cfg.get("transport", "te0_override", default=None)
    ne0 = cfg.get("transport", "ne0_override", default=None)
    return {
        "te_scale": g("te_scale", 1.0),
        "te_offset": g("te_offset_eV", 0.0),
        "ne_scale": g("ne_scale", 1.0),
        "ne_offset": g("ne_offset", 0.0),
        "te0_override": float("nan") if te0 in (None, "null") else cfg.at("transport", "te0_override", t_ms=t_ms, default=float("nan")),
        "ne0_override": float("nan") if ne0 in (None, "null") else cfg.at("transport", "ne0_override", t_ms=t_ms, default=float("nan")),
        "alpha_ne": g("alpha_ne", 2.0),
        "beta_ne": g("beta_ne", 1.0),
        "te_edge": g("te_edge_eV", 20.0),
        "ne_edge_frac": g("ne_edge_frac", 0.4),
        "ti_over_te": g("ti_over_te", 0.6),
        "zeff": 2.5,
        "z_imp": float(cfg.get("transport", "impurity_z", default=5)),
        "sigma_scale": g("sigma_scale", 1.0),
        "blend_ms": float(cfg.get("transport", "blend_ms", default=5.0)),
        "alpha_te": g("alpha_te", 2.0),
        "beta_te": g("beta_te", 1.5),
        "te_shape": str(cfg.get("transport", "te_shape", default="analytic")),
        "chi_c": g("chi_shape_c", 3.0),
        "f_rad": g("f_rad", 0.3),
        "te_shape_tau_ms": float(cfg.get("transport", "te_shape_tau_ms", default=10.0)),
    }


def _rho_ts(psi, tables, R_A, Z_A, psi_A, psi_B, mask, geo, cfg):
    Rts = float(cfg.get("transport", "ts", "R_m", default=0.8))
    Zts = float(cfg.get("transport", "ts", "Z_m", default=-0.02))
    psi_ts = float(_sample_psi_jit(jnp.asarray(psi), tables.R, tables.Z, Rts, Zts))
    den = psi_B - psi_A
    psiN = float(np.clip((psi_ts - psi_A) / (den if abs(den) > 1e-12 else 1e-12), 0.0, 1.0))
    s_ts = psiN ** 0.5
    rho = float(np.interp(s_ts, geo.s, geo.rho))
    i = int(np.clip(np.round((Rts - float(tables.R[0])) / float(tables.dR)), 0, tables.R.size - 1))
    j = int(np.clip(np.round((Zts - float(tables.Z[0])) / float(tables.dZ)), 0, tables.Z.size - 1))
    inside = bool(np.asarray(mask)[i, j]) and psiN < 0.999
    return rho, inside
