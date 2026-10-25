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
from cedes.equilibrium.boundary import lcfs_and_mask, limiter_rays, refine_visible
from cedes.equilibrium.critical import find_critical
from cedes.equilibrium.geometry import geometry_from_equilibrium
from cedes.equilibrium.globals import beta_poloidal, internal_inductance, shape_of_lcfs
from cedes.equilibrium.profiles import make_profile
from cedes.equilibrium.residual import external_flux
from cedes.equilibrium.static import solve_coupled
from cedes.equilibrium.interp import sample_psi
from cedes.transport.neoclassical import coeff_from_cfg, sauter_sigma, zeff_of
from cedes.coupling.ip_fit import (
    FitState, area_fraction, clip_gap_bias, enclosed_ni, fit_spec, fit_update, fitted_ni, gap_frozen,
    gap_ip_average, gap_pattern, gap_spec, gap_update, poloidal_area, relative_error,
)
from cedes.transport.ohmic_shape import chi_amplitude, normalised, ohmic_shape, peaking, relax
from cedes.cde.sawtooth import (
    MODES as SAW_MODES, clamp as saw_clamp, flatten, kadomtsev as saw_kadomtsev,
    q_half as saw_q_half, shear_at_q1,
)
from cedes.closure import ec_power, load_closure
from cedes.transport.bootstrap import (
    MODELS as BS_MODELS, bootstrap_jb_jit, control_volume_source, enclosed_current,
)
from cedes.io.experiment import without_ip
from cedes.transport.ni_current import enclosed as ni_enclosed, parse_sources, source as ni_source
from cedes.transport.prescribed import KineticState, kinetic_at, pressure_factor


class StepError(RuntimeError):
    """A step was rejected. ``diag`` carries the rejected equilibrium when it was built.

    ``trial`` is set only when ``contact_remap`` is on and this was the committing
    pass: the geometry and plasma flux of the rejected equilibrium, for one remap retry.
    """

    def __init__(self, message: str = "", diag: dict | None = None, trial=None):
        super().__init__(message)
        self.diag = dict(diag or {})
        self.trial = trial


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
    p_ec: float = 0.0
    fit: float = float("nan")
    fit_err: float = float("nan")
    sigma_scale: float = 1.0
    i_ni: float = 0.0
    i_bs: float = 0.0
    f_bs: float = 0.0
    n_outer: int = 1
    outer_conv: bool = True
    outer_res: float = float("nan")
    picard: bool = False
    n_newton_tot: int = 0
    saw: bool = False
    rho_mix: float = 0.0
    rho_q1: float = 0.0
    s1: float = 0.0
    s_pol: float = 0.0
    n_lam_reject: int = 0
    n_geom_reject: int = 0
    # 2π dδ/dt: loop voltage the circuits do not provide while Ip is an boundary value.
    # A diagnostic, the same kind of quantity as k_σ, not a voltage the supplies apply.
    v_miss: float = 0.0
    ip_bc: bool = False
    post_cq: bool = False
    fit_scalar: str = ""
    # Weight of the current-diffusion FF' during the handover blend (1 = fully the diffusion).
    w_ff: float = 1.0
    # Vertical reference used by this step [m].
    z_ref: float = 0.0
    # Ip target actually used this step [A] (the tracking filter, when it is on).
    ip_target: float = float("nan")
    # Z_A was a boundary value and v_vs is the voltage the circuit needed.
    vs_hold: bool = False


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
    """This outer-iteration trial is not a usable equilibrium. The step itself may still be."""

    def __init__(self, message, lam: bool = False, geom: bool = False, diag: dict | None = None,
                 trial=None):
        super().__init__(message)
        self.lam = bool(lam)
        self.geom = bool(geom)
        self.diag = dict(diag or {})
        # Kept only for a contact remap. Absent (None) on every other rejection.
        self.trial = trial


def first_current_quench(t_ms, ip, drop: float = 0.30, window_ms: float = 2.0):
    """Earliest time at which |IP_EXP| falls by more than ``drop`` within the next ``window_ms``.

    The window looks forward, so a one-sample spike at the start of the collapse
    (14794 at 1376 ms) does not push the detection past the spike. None if the
    trace never falls that fast.
    """
    t = np.asarray(t_ms, dtype=np.float64)
    y = np.abs(np.asarray(ip, dtype=np.float64))
    if t.size < 2:
        return None
    j = np.searchsorted(t, t + float(window_ms) - 1e-6)
    ok = j < t.size
    i = np.nonzero(ok)[0]
    if i.size == 0:
        return None
    base = y[i]
    later = y[j[i]]
    hit = (base > 1.0) & ((base - later) / np.maximum(base, 1.0) > float(drop))
    if not np.any(hit):
        return None
    return float(t[i[int(np.flatnonzero(hit)[0])]])


def ip_boundary(a0, a1, u_b, delta, i_target, w):
    """2D response (a0', a1') and the 1D edge value for one current-diffusion gauge.

    ``i_target`` is None outside the ramp-up window: δ is held and both the
    equilibrium and the diffusion keep the current ``a0 + a1 (u_b + δ)``.
    Inside the window ``w = dt / (τ + dt)`` blends that gauge toward ``I_t``
    (``w = 1`` is the hard Ip boundary). Returns ``(a0', a1', u_b1, δ_new)``.
    """
    u_b = float(u_b)
    delta = float(delta)
    if i_target is None:
        ub1 = u_b + delta
        return float(a0) + float(a1) * delta, float(a1), ub1, ub1 - u_b
    if abs(float(a1)) < 1e-8:
        raise StepError("Ip boundary needs a non-zero current-diffusion response a1")
    wt = float(w)
    a0p = (1.0 - wt) * (float(a0) + float(a1) * delta) + wt * float(i_target)
    a1p = (1.0 - wt) * float(a1)
    ub1 = (1.0 - wt) * (u_b + delta) + wt * (float(i_target) - float(a0)) / float(a1)
    return a0p, a1p, ub1, ub1 - u_b


def track_target(T, Td, m, dt_ms, tau_ms):
    """Critically damped second-order tracking of ``m``; Td in A/ms.

    Implicit in the stiffness and damping, so it is stable for any step.
    """
    w = 1.0 / float(tau_ms)
    d = float(dt_ms)
    Td1 = (float(Td) + d * w * w * (float(m) - float(T))) / (1.0 + 2.0 * w * d + (w * d) ** 2)
    return float(T) + d * Td1, Td1


def _continuity_ip0(ip, sign, ipbc) -> float:
    """Ip the continuity check compares against.

    Inside the Ip-boundary window the target itself moves. Shift the previous
    current by that change so the check measures the departure from the
    prescribed trajectory. The threshold is unchanged.
    """
    ip0 = float(ip)
    if (ipbc is not None and ipbc.get("in_window") and ipbc.get("i_target") is not None
            and ipbc.get("i_target_prev") is not None):
        ip0 += float(sign) * (float(ipbc["i_target"]) - float(ipbc["i_target_prev"]))
    return ip0


def rescue_continuous(ip0, ip1, rout0, rout1, dt_ms: float) -> bool:
    """A rescue-accepted step may not jump the current or the outer radius."""
    limit = 0.005 * abs(float(ip0)) * max(float(dt_ms) / 0.25, 1.0)
    return abs(float(ip1) - float(ip0)) <= limit and abs(float(rout1) - float(rout0)) <= 0.01


def keep_previous_contact(prev_idx: int, new_idx: int, signed_prev: float, signed_new: float,
                          psi_span: float, eps_frac: float = 2.0e-3) -> bool:
    """True when a new limiter sample does not clear the old one by ``eps_frac`` of |ψ_A − ψ_B|."""
    if int(prev_idx) < 0 or int(new_idx) == int(prev_idx):
        return False
    return (float(signed_new) - float(signed_prev)) < float(eps_frac) * abs(float(psi_span))


def _locate_pinned(psi, tables, sign_ip, lim_ok):
    """``_locate`` with the limiter set already chosen. The outer iteration does not switch it."""
    has, R_A, Z_A, psi_A, xpts, valid = find_critical(
        psi, tables.R, tables.Z, tables.inside_limiter, sign_ip,
        x_search_region=tables.x_search_region,
    )
    psi_B, diverted, mask, psiN = lcfs_and_mask(
        psi, tables.R, tables.Z, tables.inside_limiter, tables.limiter_samples,
        has, R_A, Z_A, psi_A, xpts, valid, sign_ip, lim_ok=lim_ok,
    )
    return has, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN, lim_ok


_locate_pinned_jit = jax.jit(_locate_pinned)


def _anderson_solve(ctx, state, cfg, extrapolate):
    """Anderson outer loop, with one tighter Newton retry. The accept gate is unchanged."""
    v_saved = np.array(ctx.V_e, copy=True)
    v_phys = ctx.v_phys
    n_lam, n_geom = int(ctx.n_lam_reject), int(ctx.n_geom_reject)
    try:
        return _outer_loop(ctx, state, extrapolate)
    except StepError:
        # Two Newton steps can miss a fixed point the accept gate would take.
        # One retry evaluates the map more tightly; the gate itself is unchanged.
        n_set = cfg.get("solver", "outer_newton_iter", default=0)
        n_set = 0 if n_set in (None, False) else int(n_set)
        if n_set <= 0 or n_set >= 8:
            raise
        block = ctx.cfg.raw.setdefault("solver", {})
        old_iter = block.get("outer_newton_iter", None)
        block["outer_newton_iter"] = 8
        ctx.V_e[...] = v_saved
        ctx.v_phys, ctx.n_lam_reject, ctx.n_geom_reject = v_phys, n_lam, n_geom
        try:
            return _outer_loop(ctx, state, extrapolate)
        finally:
            if old_iter is None:
                block.pop("outer_newton_iter", None)
            else:
                block["outer_newton_iter"] = old_iter


def _retry_contact_remap(ctx, state, cfg, extrapolate, exc: StepError):
    """One remap of (u, FF') when a contact jump pushes λ out of range. None if it does not apply.

    The λ threshold is not widened. A second rejection propagates as the usual StepError.
    """
    spec = _contact_spec(cfg)
    trial = getattr(exc, "trial", None)
    if spec is None or trial is None or getattr(ctx, "_remap_done", False):
        return None
    geo = trial.get("geo")
    if geo is None or not np.isfinite(getattr(geo, "Phi_b", np.nan)):
        return None
    phi0 = float(state.Phi_b)
    if abs(phi0) < 1.0e-12:
        return None
    r = float(geo.Phi_b) / phi0
    if not (r > spec["min_ratio"] or r < 1.0 / spec["min_ratio"]):
        return None
    u2, ff2 = remap_on_contact(state, geo, r)
    shell = stretched_shell_fraction(np.asarray(state.ffprime, dtype=np.float64), np.asarray(geo.rho), r)
    ctx.remap_info = {"r": float(r), "shell": float(shell), "t_ms": float(ctx.t_next)}
    ctx.zero_beta_cde = True
    ctx.suppress_x_prev = True
    ctx._remap_done = True
    ctx.contact_hold_until_ms = float(ctx.t_next) + float(spec["hold_ms"])
    ctx.contact_hold_gap = float(spec["hold_gap"])
    st2 = replace(
        state,
        u=np.asarray(u2, dtype=np.float64),
        ffprime=np.asarray(ff2, dtype=np.float64),
        s_ff=np.asarray(geo.s, dtype=np.float64),
        ff_fp=None,
        x_prev=None,
        psi_pl=np.array(trial["psi_pl"], dtype=np.float64, copy=True),
        Iy=np.array(trial["Iy"], dtype=np.float64, copy=True),
        lam=1.0,
    )
    return _anderson_solve(ctx, st2, cfg, False)


def advance(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms: float, extrapolate: bool = True,
            voltages=None):
    """Advance ``state`` by ``dt_ms``. Returns the new state and a record.

    ``solver.outer: legacy`` is one geometry pass with FF' lagged a step and a
    partial commit (``commit_mix``). ``solver.outer: anderson`` iterates the
    whole step map (mask, geometry, profiles, σ, current diffusion, Newton) to
    a fixed point in (ψ_pl, unknown conductor currents, FF') and commits it in
    full, so the implicit-Euler circuit equations hold at every step.
    """
    if run_mode(cfg) == "predictive":
        experiment = without_ip(experiment)
    ctx = _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms, voltages)
    mode = str(cfg.get("solver", "outer", default="legacy"))
    if mode == "legacy":
        try:
            ev = _evaluate(ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                           np.asarray(state.s_ff), np.asarray(state.ffprime), None, extrapolate)
        except _NotAccepted as exc:
            if extrapolate:
                return advance(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms,
                               extrapolate=False, voltages=voltages)
            raise StepError(str(exc), diag=getattr(exc, "diag", None)) from exc
        outer = {"n_outer": 1, "outer_conv": True, "outer_res": float("nan"), "picard": False,
                 "n_newton_tot": int(ev["out"].n_newton), "n_lam_reject": int(ctx.n_lam_reject),
                 "n_geom_reject": int(ctx.n_geom_reject)}
        mix = float(cfg.get("solver", "commit_mix", default=0.25))
    elif mode == "anderson":
        try:
            ev, outer = _anderson_solve(ctx, state, cfg, extrapolate)
        except StepError as exc:
            retried = _retry_contact_remap(ctx, state, cfg, extrapolate, exc)
            if retried is None:
                raise
            ev, outer = retried
        mix = 1.0
    else:
        raise ValueError(f"solver.outer must be legacy or anderson, got {mode!r}")
    return _finish(ctx, state, ev, outer, mix)


def _hold_fit(fit_st, prev, spec):
    """Keep the scalar at the value it had when the hold started."""
    x = float(spec.x_init) if prev is None else float(prev.x)
    return FitState(x=x, e_f=fit_st.e_f)


def _previous_fit(state, spec):
    """The checkpoint's fit, or None when it was a different scalar.

    A k_σ checkpoint stores x ≈ 1–4. Reading that as an ECCD fraction would
    inject several times Ip. A missing ``fit_scalar`` is loaded as
    ``sigma_corr``, so it does not match ``eccd``.
    """
    name = str(getattr(state, "fit_scalar", "") or "")
    if name != spec.scalar or not np.isfinite(getattr(state, "fit_x", float("nan"))):
        return None
    return FitState(float(state.fit_x), float(getattr(state, "fit_err", 0.0)))


def _ip_bc_setup(cfg, experiment, state, t_next, dt_ms):
    """Ramp-up window in which Ip is a boundary value and k_σ stays put.

    The missing loop voltage is reported as ``v_miss``. It is not applied to a coil.
    Predictive runs have no measured Ip, so the block is an error there.
    """
    block = cfg.get("ip_bc", default=None)
    if block in (None, False) or (isinstance(block, str) and block.lower() in ("off", "false", "none")):
        return None
    if not isinstance(block, dict):
        raise ValueError("ip_bc must be a mapping with end_ms")
    if run_mode(cfg) == "predictive":
        raise ValueError("ip_bc prescribes the measured plasma current; predictive mode does not read it")
    start = block.get("start_ms", None)
    if start is None:
        start = cfg.get("rampup", "phases", "rampup_ms", default=None)
    if start is None:
        raise ValueError("ip_bc.start_ms is required when rampup.phases.rampup_ms is absent")
    start, end = float(start), float(block["end_ms"])
    smooth = float(block.get("smooth_ms", 3.0) or 0.0)
    # Off unless a shot asks: the smoothing window may then not read past end_ms.
    clip = bool(block.get("clip_at_end", False))

    def _times(tc):
        tt = float(tc) + np.linspace(-0.5, 0.5, 7) * smooth
        return np.minimum(tt, end) if clip else tt

    tau = float(block.get("tau_ms", 0.0) or 0.0)
    hr = cfg.get("handover_relax", default=None) or {}
    t_h = float(getattr(state, "t_handover_ms", float("nan")))
    tau0 = float(hr.get("ip_tau0_ms", 0.0) or 0.0)
    span = float(hr.get("ip_tight_ms", 0.0) or 0.0)
    if tau0 > 0.0 and span > 0.0 and np.isfinite(t_h):
        tau = max(tau, tau0 * max(0.0, 1.0 - (float(t_next) - t_h) / span))
    in_window = start - 1e-9 <= float(t_next) <= end + 1e-9
    i_target = None
    i_target_prev = None
    tgt = None
    if in_window:
        i_target = abs(float(np.mean([experiment.scalar("Ip", float(t)) for t in _times(t_next)])))
        i_target_prev = abs(float(np.mean([experiment.scalar("Ip", float(t)) for t in _times(state.t_ms)])))
    envelope = str(block.get("envelope", "") or "")
    gap_tau = float(block.get("gap_tau_ms", 0.0) or 0.0)
    if in_window and envelope == "running_min":
        # Ramp-down target never rises: a short IP_EXP spike is not followed.
        def m_at(t):
            return abs(float(np.mean([experiment.scalar("Ip", float(x)) for x in _times(t)])))
        grid_next = np.arange(start, float(t_next) + 1e-9, 0.5)
        grid_prev = np.arange(start, float(state.t_ms) + 1e-9, 0.5)
        i_target = (min(min(m_at(t) for t in grid_next), m_at(t_next))
                    if grid_next.size else m_at(t_next))
        i_target_prev = (min(min(m_at(t) for t in grid_prev), m_at(state.t_ms))
                         if grid_prev.size else m_at(state.t_ms))
    if in_window and gap_tau > 0.0:
        # Ip is the previous target (hard boundary), so the remaining gap decays without extra state.
        gap = abs(float(state.ip)) - i_target_prev
        i_target = i_target + gap * float(np.exp(-float(dt_ms) / gap_tau))
        i_target_prev = abs(float(state.ip))
    tau_t = float(hr.get("target_tau_ms", 0.0) or 0.0)
    T0 = float(getattr(state, "ip_tgt", float("nan")))
    Td0 = float(getattr(state, "ip_tgt_dot", float("nan")))
    if in_window and tau_t > 0.0 and np.isfinite(T0) and np.isfinite(Td0):
        T1, Td1 = track_target(T0, Td0, i_target, dt_ms, tau_t)
        settled = (np.isfinite(t_h) and float(t_next) - t_h > 6.0 * tau_t
                   and abs(T1 - i_target) <= 2.0e-3 * abs(i_target))
        i_target_prev = T0
        if settled:
            tgt = (float("nan"), float("nan"))
        else:
            i_target, tgt = T1, (T1, Td1)
    return {
        "in_window": in_window, "i_target": i_target, "i_target_prev": i_target_prev,
        "w": float(dt_ms) / (tau + float(dt_ms)),
        "freeze_fit": bool(block.get("freeze_fit", True)) and in_window,
        "delta": float(getattr(state, "ip_bc_delta", 0.0) or 0.0),
        "start_ms": start, "end_ms": end,
        "tgt": tgt,
        "ni_from_target": bool(block.get("ni_from_target", False)) and in_window,
    }


def _cq_setup(cfg, experiment, state, t_next):
    """Quench time from the shot trace, then the live |IP_EXP − pickup| gap.

    After that time the coil currents are extrapolated, Thomson data stay at
    t_cq and k_σ is not fitted. The interval is a continuation, not a comparison
    with the experiment, and it is not a disruption predictor.
    """
    block = cfg.get("cq", default=None)
    if block in (False,) or (isinstance(block, str) and block.lower() in ("off", "false", "none")):
        block = None
    stored = float(getattr(state, "t_cq_ms", float("nan")))
    if not block and not np.isfinite(stored):
        return float("nan"), False, float(t_next)
    block = block or {}
    raw = getattr(experiment, "_exp", experiment)
    t_cq = stored
    if not np.isfinite(t_cq):
        # Ignore the breakdown: a 30 % dip while Ip is still being established is not the quench.
        floor = float(block.get("not_before_ms", 1000.0))
        tt = np.asarray(raw.t_ms, dtype=np.float64)
        yy = np.asarray(raw.Ip, dtype=np.float64)
        keep = tt >= floor
        found = None if not np.any(keep) else first_current_quench(
            tt[keep], yy[keep], drop=float(block.get("drop_frac", 0.30)),
            window_ms=float(block.get("window_ms", 2.0)))
        t_cq = float("nan") if found is None else float(found)
    pickup = float(getattr(experiment, "offset", 0.0))
    ip_exp = float(np.interp(float(t_next), np.asarray(raw.t_ms, dtype=np.float64),
                             np.asarray(raw.Ip, dtype=np.float64)))
    frac = float(block.get("ip_frac", 0.7))
    if abs(float(state.ip)) > 1.0e3 and abs(ip_exp - pickup) < frac * abs(float(state.ip)):
        t_cq = float(t_next) if not np.isfinite(t_cq) else min(float(t_cq), float(t_next))
    post = bool(np.isfinite(t_cq) and float(t_next) > float(t_cq))
    t_kin = min(float(t_next), float(t_cq)) if post else float(t_next)
    return float(t_cq) if np.isfinite(t_cq) else float("nan"), post, t_kin


def limiter_gap(psi, tables, Z_A, psi_A, psi_B, sign_ip, band_m: float = 0.05):
    """Inner-wall flux gap g_in = σ_Ip (ψ_in − ψ_B) / (ψ_A − ψ_B).

    ψ_in is the most plasma-side flux on the inboard limiter within ±``band_m`` of Z_A.
    Touching the inner wall gives 0; a gap that has opened is negative for σ_Ip > 0.
    """
    samples = np.asarray(tables.limiter_samples)
    R = samples[:, 0]
    Z = samples[:, 1]
    rmin = float(np.min(np.asarray(tables.limiter_R)))
    inner = (R - rmin) <= 1.0e-2
    band = inner & (np.abs(Z - float(Z_A)) <= float(band_m))
    if not np.any(band):
        band = inner
    if not np.any(band):
        return float("nan")
    flux = np.asarray(_sample_psi_jit(
        jnp.asarray(psi), tables.R, tables.Z,
        jnp.asarray(R[band]), jnp.asarray(Z[band])))
    sign = float(sign_ip)
    psi_in = float(flux[int(np.argmax(sign * flux))])
    den = float(psi_A) - float(psi_B)
    if abs(den) < 1.0e-12:
        return float("nan")
    return sign * (psi_in - float(psi_B)) / den


def contact_side(R, Z, tables) -> str:
    """Which wall the contact sits on: inner, outer, top or bottom."""
    r = np.asarray(tables.limiter_R)
    z = np.asarray(tables.limiter_Z)
    d = {
        "inner": float(R) - float(np.min(r)),
        "outer": float(np.max(r)) - float(R),
        "top": float(np.max(z)) - float(Z),
        "bottom": float(Z) - float(np.min(z)),
    }
    return min(d, key=d.get)


def _contact_spec(cfg):
    """``contact_remap`` block, or None when the shot does not ask for it."""
    block = cfg.get("contact_remap", default=None)
    if block in (None, False) or (isinstance(block, str) and str(block).lower() in ("off", "none", "false")):
        return None
    if not isinstance(block, dict):
        block = {}
    return {
        "min_ratio": float(block.get("min_ratio", 1.3)),
        "hold_ms": float(block.get("hold_ms", 10.0)),
        "hold_gap": float(block.get("hold_gap", -0.02)),
    }


def _flux_bins(rho):
    return np.diff(np.asarray(rho, dtype=np.float64) ** 2, prepend=0.0)


def profile_current(ff, rho, phi_b: float) -> float:
    """Proxy ∫ FF' dΦ. The physical current scales with this when geometry factors are held."""
    return float(np.sum(np.asarray(ff, dtype=np.float64) * _flux_bins(rho)) * float(phi_b))


def stretched_shell_fraction(ff, rho, r: float) -> float:
    """Share of FF' current that a normalized-radius copy places outside the old toroidal flux.

    The rejected step paints FF'(ρ) onto the new ρ. The new shell is ρ > 1/√r when r > 1.
    """
    if float(r) <= 1.0:
        return 0.0
    rho = np.asarray(rho, dtype=np.float64)
    ff = np.asarray(ff, dtype=np.float64)
    d = _flux_bins(rho)
    total = float(np.sum(ff * d))
    if abs(total) < 1.0e-30:
        return float("nan")
    shell = rho > 1.0 / np.sqrt(float(r))
    return float(np.sum(ff[shell] * d[shell]) / total)


def remap_profiles(u, ff, rho, r: float):
    """Move u and FF' by absolute toroidal flux. r = Φ_new / Φ_old.

    r = 1 copies both arrays. r > 1 keeps the old plasma inside ρ = 1/√r and sets
    the new shell's FF' to 0 (u there is filled by the caller from ψ). r < 1 puts
    the current that fell outside the new boundary onto the edge node, so the
    proxy current is unchanged.
    """
    u = np.asarray(u, dtype=np.float64)
    ff = np.asarray(ff, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    r = float(r)
    if abs(r - 1.0) <= 1.0e-15:
        return u.copy(), ff.copy()
    x = rho ** 2
    c = np.cumsum(ff * _flux_bins(rho))
    x_src = np.clip(r * x, 0.0, 1.0)
    c_abs = np.interp(x_src, x, c)
    d_new = _flux_bins(rho) * r
    ff_new = np.zeros_like(ff)
    np.divide(np.diff(c_abs, prepend=0.0), d_new, out=ff_new, where=np.abs(d_new) > 1.0e-30)
    # ρ = 0 has no toroidal-flux bin. Keep FF' on axis; a zero there makes the s-interpolation
    # drop the core current and pushes λ well above 1.
    if abs(float(d_new[0])) <= 1.0e-30:
        ff_new[0] = float(ff[0])
    shell = r * x > 1.0 + 1.0e-12
    ff_new[shell] = 0.0
    # The cap and the shell zero can drop a sliver of current; put it on the last inner node.
    target = float(c[-1])
    got = float(np.sum(ff_new * d_new))
    inner = np.flatnonzero(~shell)
    if inner.size and abs(target - got) > 0.0:
        w = d_new[int(inner[-1])]
        if abs(w) > 1.0e-30:
            ff_new[int(inner[-1])] += (target - got) / w
    src = rho * np.sqrt(max(r, 1.0e-30))
    u_new = np.interp(src, rho, u, left=float(u[0]), right=float(u[-1]))
    return u_new, ff_new


def remap_on_contact(state, trial_geo, r: float):
    """Remap the committed (u, FF') onto ``trial_geo``. Shell u follows the trial ψ.

    Returns ``(u, ff)`` on ``trial_geo.rho``. FF' of the newly enclosed shell is 0.
    """
    rho = np.asarray(trial_geo.rho, dtype=np.float64)
    u = np.asarray(state.u, dtype=np.float64)
    ff = np.asarray(state.ffprime, dtype=np.float64)
    if ff.shape != rho.shape:
        ff = np.interp(rho, np.linspace(0.0, 1.0, ff.size), ff)
    if u.shape != rho.shape:
        u = np.interp(rho, np.linspace(0.0, 1.0, u.size), u)
    u_new, ff_new = remap_profiles(u, ff, rho, r)
    if abs(float(r) - 1.0) > 1.0e-15 and float(r) > 1.0:
        s = np.asarray(trial_geo.s, dtype=np.float64)
        psi = float(trial_geo.psi_A) + (s ** 2) * (float(trial_geo.psi_B) - float(trial_geo.psi_A))
        shell = rho * np.sqrt(float(r)) > 1.0 + 1.0e-12
        u_new = np.array(u_new, copy=True)
        u_new[shell] = -float(state.sign_ip) * psi[shell]
    return u_new, ff_new


def visibility_spec(cfg, t_ms: float):
    """Finer limiter-ray recheck. Missing block, or a step before ``from_ms``, returns None.

    None keeps ``_contact_pin`` on the 16-point path. The block is read from the
    step config, which still carries a top-level ``equilibrium`` mapping.
    """
    block = cfg.get("equilibrium", "limiter_visibility", default=None)
    if block in (None, False) or (isinstance(block, str) and str(block).lower() in ("off", "none", "false")):
        return None
    if not isinstance(block, dict):
        raise ValueError("equilibrium.limiter_visibility must be a mapping")
    if float(t_ms) + 1e-9 < float(block.get("from_ms", 0.0)):
        return None
    return {
        "top_k": int(block.get("top_k", 16)),
        "n_fine": int(block.get("n_fine", 256)),
        "rounds": int(block.get("rounds", 4)),
    }


def _refine_contact(psi, tables, sign_ip, chosen, refine):
    """256-point recheck of the limiter set this step will actually use.

    ``keep_previous_contact`` can freeze a set the fresh 16-point ray would
    already reject. The recheck runs on that chosen set. A sample that fails
    the fine ray is dropped; if every sample fails, the original set is kept.
    The contact index changes only when it was one of the dropped samples.
    """
    mask, idx = chosen
    mask = np.asarray(mask, dtype=bool).copy()
    samples = np.asarray(tables.limiter_samples)
    loc0 = jax.device_get(_locate_pinned_jit(
        jnp.asarray(psi), tables, float(sign_ip), jnp.asarray(mask)))
    empty = {
        "t_ms": float("nan"), "n_rejected": 0,
        "R": float("nan"), "Z": float("nan"), "dpsi_B": 0.0,
    }
    if not bool(loc0[0]):
        return (mask, int(idx)), empty
    R_A, Z_A, psi_A, psi_B0 = (float(loc0[1]), float(loc0[2]), float(loc0[3]), float(loc0[4]))
    cleaned = np.asarray(jax.device_get(refine_visible(
        jnp.asarray(mask), jnp.asarray(psi), tables.R, tables.Z, jnp.asarray(samples),
        R_A, Z_A, psi_A, float(sign_ip),
        int(refine["top_k"]), int(refine["n_fine"]), int(refine["rounds"]),
    )), dtype=bool)
    if not np.any(cleaned):
        cleaned = mask
    if 0 <= int(idx) < cleaned.size and bool(cleaned[int(idx)]):
        new_idx = int(idx)
    else:
        flux = np.asarray(_sample_psi_jit(
            jnp.asarray(psi), tables.R, tables.Z, samples[:, 0], samples[:, 1]))
        scored = np.where(cleaned, float(sign_ip) * flux, -1.0e30)
        new_idx = int(np.argmax(scored))
    loc1 = jax.device_get(_locate_pinned_jit(
        jnp.asarray(psi), tables, float(sign_ip), jnp.asarray(cleaned)))
    psi_B1 = float(loc1[4]) if bool(loc1[0]) else psi_B0
    rejected = mask & ~cleaned
    n_rej = int(np.count_nonzero(rejected))
    if n_rej:
        flux = np.asarray(_sample_psi_jit(
            jnp.asarray(psi), tables.R, tables.Z, samples[:, 0], samples[:, 1]))
        scored = np.where(rejected, float(sign_ip) * flux, -1.0e30)
        k = int(np.argmax(scored))
        r_rej, z_rej = float(samples[k, 0]), float(samples[k, 1])
    else:
        r_rej = z_rej = float("nan")
    row = {
        "t_ms": float("nan"), "n_rejected": n_rej,
        "R": r_rej, "Z": z_rej, "dpsi_B": float(psi_B0 - psi_B1),
    }
    return (cleaned, new_idx), row


def _contact_pin(state, tables, refine=None, vis_out=None):
    """Limiter set for this step. A new contact is kept only if it clears the old one.

    ``refine is None`` (no ``limiter_visibility`` block, or before ``from_ms``)
    returns the same set as the 16-point path. A mapping runs the 256-point
    recheck on the set chosen above, including one held over from a contact remap.
    """
    ie = np.asarray(state.I_e)
    if ie.size < 14 or getattr(tables, "limiter_samples", None) is None:
        return None
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:13], ie[13:]))
    psi = np.asarray(state.psi_pl) + psi_ext
    loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, float(state.sign_ip)))
    has, _R_A, _Z_A, psi_A, psi_B, _diverted, _mask, _psiN, lim_ok = loc
    if not bool(has):
        return None
    lim_ok = np.asarray(lim_ok, dtype=bool)
    samples = np.asarray(tables.limiter_samples)
    flux = np.asarray(_sample_psi_jit(
        jnp.asarray(psi), tables.R, tables.Z, samples[:, 0], samples[:, 1]))
    signed = float(state.sign_ip) * flux
    scored = np.where(lim_ok, signed, -1.0e30)
    new_idx = int(np.argmax(scored))
    prev = int(getattr(state, "lim_idx", -1))
    prev_ok = getattr(state, "lim_ok", None)
    span = abs(float(psi_A) - float(psi_B))
    old_flux = float(signed[prev]) if 0 <= prev < signed.size else -1.0e30
    if prev_ok is not None and keep_previous_contact(prev, new_idx, old_flux, float(signed[new_idx]), span):
        chosen = (np.asarray(prev_ok, dtype=bool), int(prev))
    else:
        chosen = (lim_ok, new_idx)
    until = float(getattr(state, "contact_hold_until_ms", float("nan")))
    # A contact remap holds the new contact for a few ms unless the inner gap opens again.
    # NaN (the default, and every old checkpoint) leaves the choice above unchanged.
    if np.isfinite(until) and float(state.t_ms) < until - 1e-9 and prev >= 0 and prev_ok is not None:
        g = limiter_gap(psi, tables, float(_Z_A), float(psi_A), float(psi_B), float(state.sign_ip))
        if not (g < float(getattr(state, "contact_hold_gap", -0.02))):
            chosen = (np.asarray(prev_ok, dtype=bool), int(prev))
    if refine is None:
        return chosen
    refined, row = _refine_contact(psi, tables, float(state.sign_ip), chosen, refine)
    if vis_out is not None:
        vis_out.append(row)
    return refined


def _committed_mask(state, tables, lim_pin):
    """Plasma mask of the equilibrium already committed, for a rescue step that must not retile it."""
    ie = np.asarray(state.I_e)
    if ie.size < 14:
        return None
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:13], ie[13:]))
    psi = np.asarray(state.psi_pl) + psi_ext
    if lim_pin is None:
        loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, float(state.sign_ip)))
    else:
        loc = jax.device_get(_locate_pinned_jit(
            jnp.asarray(psi), tables, float(state.sign_ip), jnp.asarray(lim_pin[0])))
    if not bool(loc[0]):
        return None
    return np.asarray(loc[6])


def _rout_of_state(state, tables) -> float:
    """Outer major radius of the committed equilibrium, for the rescue continuity check."""
    try:
        ie = np.asarray(state.I_e)
        psi_ext = np.asarray(_external_flux_jit(tables, ie[:13], ie[13:]))
        psi = np.asarray(state.psi_pl) + psi_ext
        loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, float(state.sign_ip)))
        has, R_A, Z_A, psi_A, psi_B, diverted, _mask, _psiN, _lim = loc
        if not bool(has):
            return float("nan")
        ff = np.asarray(state.ffprime, dtype=np.float64)
        geo = geometry_from_equilibrium(
            jnp.asarray(psi), tables.R, tables.Z, float(R_A), float(Z_A),
            float(psi_A), float(psi_B), bool(diverted),
            make_profile(np.asarray(state.s_ff), np.zeros_like(ff), ff, 1.0, float(state.F_edge)),
            1.0,
        )
        return float(shape_of_lcfs(geo.lcfs_R, geo.lcfs_Z, float(R_A), float(Z_A))["R_out"])
    except (ValueError, RuntimeError, IndexError):
        return float("nan")


def coil_mutual(tables, Iy, ip, n: int = 11) -> np.ndarray:
    """M_pk [H] = 2π (G_k · I_y) / I_p on the interior nodes.

    ``G_circ`` is ψ in Wb/rad and ``I_y`` is the interior-node current, not a
    full-grid map. The loop voltage is 2π dψ/dt, so this is the mutual the
    circuit equation stores in ``M_ey``: Σ M_pk p_k = 0 leaves the plasma
    flux linkage unchanged to first order.
    """
    Iy = np.asarray(Iy, dtype=np.float64).ravel()
    iR = np.asarray(tables.int_iR)[:Iy.size]
    iZ = np.asarray(tables.int_iZ)[:Iy.size]
    G = np.asarray(tables.G_circ)[:n][:, iR, iZ]
    return TWOPI * (G @ Iy) / max(abs(float(ip)), 1.0)


def _plasma_psi(state, tables):
    ie = np.asarray(state.I_e)
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:13], ie[13:]))
    return np.asarray(state.psi_pl) + psi_ext


def _efit_rmin_now(cfg, experiment, t_ms: float) -> float:
    from cedes.compare import efit_for
    raw = getattr(experiment, "_exp", experiment)
    ef = efit_for(raw, cfg)
    t = np.asarray(ef.get("t_ms", []), dtype=np.float64)
    if t.size == 0:
        return float("nan")
    return float(np.interp(float(t_ms), t, np.asarray(ef["R_in"], dtype=np.float64)))


def _ip_rel_synth(experiment, state) -> float:
    """(synthetic Ip − IP_EXP) / IP_EXP. Synthetic is the plasma current plus the sensor pickup."""
    raw = getattr(experiment, "_exp", experiment)
    ip_exp = float(raw.scalar("Ip", float(state.t_ms)))
    offset = float(getattr(experiment, "offset", 0.0))
    return (float(state.ip) + offset - ip_exp) / max(abs(ip_exp), 1.0)


def _apply_gap(state, tables, experiment, cfg, I_known, dt_ms, t_next):
    """Add the inner-gap coil bias to ``I_known``. No ``gap_fit`` block returns ``I_known`` unchanged."""
    spec = gap_spec(cfg, t_next)
    bias0 = getattr(state, "gap_bias", None)
    hist0 = getattr(state, "gap_hist", None)
    carried = {
        "gap_b": float(getattr(state, "gap_b", 0.0)),
        "gap_e": float(getattr(state, "gap_e", 0.0)),
        "gap_in": float(getattr(state, "gap_in", float("nan"))),
        "gap_frozen": float(getattr(state, "gap_frozen", 0.0)),
        "gap_bias": None if bias0 is None else np.asarray(bias0, dtype=np.float64).copy(),
        "gap_hist": None if hist0 is None else np.asarray(hist0, dtype=np.float64).copy(),
        "gap_row": None,
    }
    if spec is None:
        return I_known, carried
    psi = _plasma_psi(state, tables)
    g = limiter_gap(psi, tables, float(state.Z_A), float(state.psi_A), float(state.psi_B), float(state.sign_ip))
    M = coil_mutual(tables, state.Iy, state.ip)
    pattern = gap_pattern(M, spec.dz_dI, spec.dg_dI, spec.coils)
    rel = _ip_rel_synth(experiment, state)
    avg, hist = gap_ip_average(carried["gap_hist"], float(state.t_ms), rel)
    frozen = gap_frozen(avg, carried["gap_frozen"] >= 0.5, spec.ip_freeze, spec.ip_release)
    rmin = _efit_rmin_now(cfg, experiment, float(t_next))
    lo, hi = spec.window_ms
    drive = (lo <= float(t_next) < hi) and np.isfinite(rmin) and float(rmin) <= spec.efit_rmin_max and np.isfinite(g)
    fresh = carried["gap_bias"] is None and not np.isfinite(carried["gap_in"])
    st = None if fresh else FitState(carried["gap_b"], carried["gap_e"])
    I_coil = np.asarray(I_known, dtype=np.float64).ravel()[:11]
    updated, b_cmd = gap_update(spec, st, -g if np.isfinite(g) else 0.0, dt_ms, pattern, I_coil, M, drive, frozen)
    bias = np.zeros(11, dtype=np.float64) if carried["gap_bias"] is None else np.asarray(carried["gap_bias"], dtype=np.float64)
    if bias.size != 11:
        bias = np.resize(bias, 11)
    vloop = 0.0
    if b_cmd is not None:
        bias, b_applied, vloop = clip_gap_bias(
            b_cmd, pattern, bias, I_coil, M, dt_ms,
            spec.rate_frac_per_ms, spec.max_frac, spec.vloop_max_V)
        updated = FitState(x=b_applied, e_f=updated.e_f)
    if np.any(bias):
        I_known = np.array(I_known, copy=True, dtype=np.float64)
        n = min(11, I_known.shape[0], bias.shape[0])
        I_known[:n] = I_known[:n] + bias[:n]
    carried.update(
        gap_b=float(updated.x), gap_e=float(updated.e_f), gap_in=float(g),
        gap_frozen=1.0 if frozen else 0.0, gap_bias=bias, gap_hist=hist,
        gap_row={
            "t_ms": float(t_next), "g_in": float(g), "b": float(updated.x),
            "dpsi_dt": float(vloop), "frozen": int(bool(frozen)), "drive": int(bool(drive)),
            **{f"dI_{k}": float(bias[k - 1]) for k in range(1, 12)},
        },
    )
    return I_known, carried


def _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms, voltages=None):
    from types import SimpleNamespace
    from cedes.config import require_alpha, require_beta
    from cedes.control.vs_pid import law, scale_gains, vs_voltage
    from cedes.transport.ts import sample_ts

    vs_raw = cfg.get("vs_pid", default={}) or {}
    zr = vs_raw.get("z_ref") if isinstance(vs_raw, dict) else None
    if (run_mode(cfg) == "predictive" and isinstance(zr, dict)
            and str(zr.get("source", "")) == "experiment"):
        raise ValueError("predictive mode does not read Z_EXP")
    sign = float(state.sign_ip)
    I_e = np.asarray(state.I_e, dtype=np.float64).copy()
    t_next = float(state.t_ms) + float(dt_ms)
    ipbc = _ip_bc_setup(cfg, experiment, state, t_next, dt_ms)
    t_cq, post_cq, t_kin = _cq_setup(cfg, experiment, state, t_next)
    vs_cfg = scale_gains(dict(cfg.get("vs_pid", default={}) or {}), state.ip)
    vs_cfg = _experiment_z_ref(vs_cfg, experiment, t_next, t_cq, post_cq)
    v_phys, pid = vs_voltage(state.pid, state.Z_A, t_next, dt_ms, vs_cfg)
    turns = experiment.turns
    V_e = np.zeros_like(I_e)
    V_e[11] = v_phys / max(float(turns[11]), 1.0)
    ts_pt = sample_ts(
        ts, t_kin,
        tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)),
        eps_T=float(cfg.get("transport", "ts", "te_rel_err", default=0.10)),
        eps_n=float(cfg.get("transport", "ts", "ne_rel_err", default=0.15)),
        mode=str(cfg.get("transport", "ts", "mode", default="kernel")),
    )
    knobs = _knobs(cfg, t_kin)
    coeff = coeff_from_cfg(cfg)
    knobs["zeff"] = zeff_of(coeff)
    predictive = run_mode(cfg) == "predictive"
    spec = None if predictive else fit_spec(cfg, t_next)
    fit_st = None
    i_ni = 0.0
    if predictive:
        cl = load_closure(cfg.path(cfg.get("closure", "params", default="configs/closure_14795.yaml")))
        x = cl.predict(experiment, t_next, ts_pt)
        fit_st = FitState(x=x, e_f=float("nan"))
        knobs["sigma_scale"] = float(cfg.get("closure", "sigma_base", default=1.0))
        if cl.scalar == "chi_shape":
            if knobs["te_shape"] != "ohmic":
                raise ValueError("closure scalar chi_shape needs transport.te_shape: ohmic")
            knobs["chi_c"] = x
        elif cl.scalar == "sigma_corr":
            knobs["sigma_scale"] *= x
        else:
            raise ValueError(f"closure scalar must be sigma_corr or chi_shape, got {cl.scalar!r}")
    elif spec is not None:
        ip_exp_now = float(experiment.scalar("Ip", float(state.t_ms)))
        err = relative_error(ip_exp_now, float(state.ip), sign)
        spec = _ecrh_gate(spec, experiment, t_next)
        prev = _previous_fit(state, spec)
        fit_st = fit_update(spec, prev, err, dt_ms)
        # The ramp-up window is short of flux, not of conductivity. After the
        # current collapses, k_σ is not asked to follow a current the model does not have.
        if (ipbc is not None and ipbc["freeze_fit"]) or post_cq:
            fit_st = _hold_fit(fit_st, prev, spec)
        knobs["sigma_scale"] = spec.sigma_base
        if spec.scalar == "chi_shape":
            knobs["chi_c"] = fit_st.x
        elif spec.scalar == "sigma_corr":
            knobs["sigma_scale"] = spec.sigma_base * fit_st.x
        else:
            i_ref = (float(ipbc["i_target"]) if ipbc is not None and ipbc.get("ni_from_target")
                     else abs(float(experiment.scalar("Ip", t_next))))
            i_ni = fit_st.x * i_ref
    alpha_te = require_alpha(knobs["alpha_te"], "alpha_te")
    require_alpha(knobs["alpha_ne"], "alpha_ne")
    beta_te = require_beta(knobs["beta_te"], "beta_te")
    ohmic = knobs["te_shape"] == "ohmic"
    f_start = state.te_shape
    if ohmic and f_start is None:
        f_start = _analytic_shape(alpha_te, beta_te)
    saw = _sawtooth_cfg(cfg)
    vs_mode = _vs_mode(vs_cfg, cfg, t_next)
    vs_newton = None
    if vs_mode in ("newton", "hold"):
        vs_newton = (11, max(float(turns[11]), 1.0), law(state.pid, t_next, dt_ms, vs_cfg))
    ec_heat = _ec_heating_cfg(cfg)
    p_ec_w = 0.0
    if ec_heat["enabled"] and knobs["te_shape"] == "ohmic":
        p_ec_w = 1.0e6 * ec_heat["absorption"] * float(np.interp(
            t_next, experiment.t_ms,
            ec_power(experiment, ec_heat["channels"], ec_heat["power_mw"],
                     ec_heat["threshold_kv"], ec_heat["ua_threshold_kv"])))
    ne_shape = state.ne_shape
    if ne_shape is not None:
        # Density relaxes back to the configured shape after a crash.
        target = _analytic_ne(knobs)
        ne_shape = relax(ne_shape, target, dt_ms, saw["ne_relax_ms"])
        if float(np.max(np.abs(ne_shape - target))) < 1e-4:
            ne_shape = None
    I_known = experiment.coils_at(t_next)
    if post_cq:
        # Measured coil currents after the quench contain the vessel's response to a
        # collapse this plasma does not have. Follow the pre-quench slope, and stop
        # extrapolating after max_extrap_ms.
        cq = cfg.get("cq", default=None) or {}
        span = float(cq.get("trend_ms", 5.0))
        cap = float(cq.get("max_extrap_ms", 10.0))
        dt_ext = min(max(t_next - float(t_cq), 0.0), cap)
        I_c = experiment.coils_at(float(t_cq))
        I_known = I_c + (dt_ext / span) * (I_c - experiment.coils_at(float(t_cq) - span))
    I_known, gap = _apply_gap(state, tables, experiment, cfg, I_known, dt_ms, t_next)
    n_known = 11
    if vs_measured(vs_cfg, t_next):
        # Before the controller starts the VS coil current is the measured one.
        n_known = 12
        I_known = np.append(I_known, float(np.interp(t_next, experiment.t_ms, experiment.vs_current)) * float(turns[11]))
        vs_mode, vs_newton = "off", None
    from cedes.control.drive import apply_coil_voltages
    known, unknown, I_known, V_e, volt_idx = apply_coil_voltages(
        I_known, V_e, turns, I_e.size, n_known, voltages)
    channels = ts_channels(cfg)
    # ρ of the chord is the equilibrium already committed in ``state``, not the one this step solves.
    rho_ch_prev = _rho_channels_prev(state, tables, channels) if knobs.get("ts_chord") is not None else None
    check_cont = bool(cfg.get("solver", "continuity_check", default=False))
    freeze_mask = bool(cfg.get("solver", "freeze_mask", default=False))
    vis = visibility_spec(cfg, t_next)
    vis_out = []
    lim_pin = _contact_pin(state, tables) if vis is None else _contact_pin(state, tables, vis, vis_out)
    vis_row = vis_out[0] if vis_out else None
    if vis_row is not None:
        vis_row["t_ms"] = float(t_next)
    return SimpleNamespace(
        tables=tables, solver=solver, cfg=cfg, dt_ms=float(dt_ms), sign=sign, t_next=t_next,
        t_kin=t_kin, t_cq=t_cq, post_cq=post_cq,
        v_phys=v_phys, pid=pid, I_known=I_known, V_e=V_e, volt_idx=volt_idx,
        vs_cfg=vs_cfg, vs_turns=max(float(turns[11]), 1.0), vs_mode=vs_mode, vs_newton=vs_newton,
        pid0=state.pid,
        R_e=_reduced_resistance(R_phys, turns),
        known=known, unknown=unknown,
        ts_pt=ts_pt, ts_channels=channels, rho_ch_prev=rho_ch_prev,
        knobs=knobs, coeff=coeff, spec=spec, fit_st=fit_st, i_ni=i_ni,
        ohmic=ohmic, f_start=f_start, saw=saw, ec_heat=ec_heat, p_ec_w=p_ec_w,
        ni_src=parse_sources(cfg.get("ni_source", default=None)),
        bootstrap=_bootstrap_cfg(cfg), bootstrap_scale=float(cfg.get("cde", "bootstrap_scale", default=1.0)),
        rho_mix=float(state.rho_mix) if saw["mode"] != "off" else 0.0,
        kin_state=KineticState(alpha_te, beta_te, state.te0, state.ne0, state.r0, state.t0_ms,
                               te_shape=f_start, ne_shape=ne_shape),
        ipbc=ipbc, n_lam_reject=0, n_geom_reject=0,
        w_ff=_window_ff_weight(cfg, state, t_next, _handover_weight(cfg, state, t_next)),
        z_ref=float(vs_cfg.get("z_ref_m", 0.0)),
        lim_pin=lim_pin,
        mask_pin=_committed_mask(state, tables, lim_pin) if freeze_mask else None,
        freeze_mask=freeze_mask,
        picard_only=bool(cfg.get("solver", "picard_only", default=False)),
        continuity=check_cont,
        rout_prev=_rout_of_state(state, tables) if check_cont else float("nan"),
        gap_b=gap["gap_b"], gap_e=gap["gap_e"], gap_in=gap["gap_in"],
        gap_frozen=gap["gap_frozen"], gap_bias=gap["gap_bias"], gap_hist=gap["gap_hist"],
        gap_row=gap["gap_row"],
        vis_row=vis_row,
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
    tables, cfg, sign, dt_ms, knobs = ctx.tables, ctx.cfg, ctx.sign, ctx.dt_ms, ctx.knobs
    psi_ext = np.asarray(_external_flux_jit(tables, I_e_iter[:13], I_e_iter[13:]))
    psi = np.asarray(psi_pl) + psi_ext
    pin = getattr(ctx, "lim_pin", None)
    if pin is None:
        loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, sign))
    else:
        loc = jax.device_get(_locate_pinned_jit(jnp.asarray(psi), tables, sign, jnp.asarray(pin[0])))
    has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, lim_ok = loc
    if not bool(has):
        raise _NotAccepted("no magnetic axis in the step map", geom=True)
    pinned_mask = getattr(ctx, "mask_pin", None)
    if pinned_mask is not None:
        # Rescue: the cell set stays the one of the committed equilibrium.
        mask = pinned_mask
    geo = geometry_from_equilibrium(
        jnp.asarray(psi), tables.R, tables.Z, float(R_A), float(Z_A),
        float(psi_A), float(psi_B), bool(diverted),
        make_profile(ff_s, np.zeros_like(ff_y), ff_y, 1.0, state.F_edge),
        1.0,
    )
    if not geo.monotonic:
        raise _NotAccepted(
            f"rho_tor is not monotonic ({_mono_diag(geo, ff_y, float(psi_A), float(psi_B))})",
            geom=True,
        )
    rho_ts, inside = _rho_ts(psi, tables, float(R_A), float(Z_A), float(psi_A), float(psi_B),
                             mask, geo, cfg)
    s_ch = _s_channels(psi, tables, float(psi_A), float(psi_B), ctx.ts_channels)
    # Frozen for every pass of this step. The surfaces being iterated do not move the knots.
    rho_ch = getattr(ctx, "rho_ch_prev", None)
    kin_knobs = knobs if rho_ch is None or knobs.get("ts_chord") is None else {**knobs, "rho_ch": rho_ch}
    kin_in = ctx.kin_state
    kin = kinetic_at(
        geo.rho, geo.s, ctx.t_kin, ctx.ts_pt, kin_knobs, geo, float(psi_A), float(psi_B), sign,
        kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
    )
    sigma = _sigma_of(kin, geo, knobs, ctx.coeff, cfg)
    # One profile for the ohmic-heating subtraction and the diffusion source.
    # ``sigma`` here is the conductivity of the incoming temperature shape.
    # ``te_shape: ohmic`` recomputes σ below; the fitted current keeps this
    # first σ so ``ni_enc`` and ``s_src`` stay one profile.
    fit_enc = fit_src = None
    if ctx.i_ni != 0.0:
        enc_shape = None
        if ctx.spec is not None and getattr(ctx.spec, "profile", "") == "current":
            q = np.asarray(half_fluxes(geo.K_half, np.asarray(state.u, dtype=np.float64), geo.h))
            enc_shape = np.concatenate([[0.0], 0.5 * (q[1:] + q[:-1]), [q[-1]]])
            enc_shape = enc_shape * (1.0 if float(q[-1]) >= 0.0 else -1.0)
        fit_enc, fit_src = fitted_ni(
            ctx.spec, geo.rho, geo.F, geo.V, geo.R_geo_s, ctx.i_ni, sigma=sigma,
            enc_shape=enc_shape, dt_ms=dt_ms)
    ni_enc = None if fit_enc is None else np.asarray(fit_enc, dtype=np.float64)
    for c in ctx.ni_src:
        e = ni_enclosed(geo.rho, c["I_A"], c["kind"], c["rho0"], c["width"])
        ni_enc = e if ni_enc is None else ni_enc + e
    if ctx.bootstrap is not None:
        # Only the inductive current heats; the shape uses the bootstrap of the incoming profiles.
        I_bs0 = _bootstrap_enclosed(ctx, geo, kin)
        ni_enc = I_bs0 if ni_enc is None else ni_enc + I_bs0
    p_aux = None
    if ctx.p_ec_w > 0.0:
        ec = ctx.ec_heat
        p_aux = enclosed_ni(geo.rho, ctx.p_ec_w, ec["rho_dep"], ec["width"])
    ohm = ohmic_shape(geo, kin["ne"], sigma, knobs["chi_c"], knobs["f_rad"], ni_enc,
                      ctx.rho_mix, ctx.saw["chi_mix"], p_aux)
    if ctx.ohmic:
        # σ above used the shape of the previous step; re-anchor on the new one.
        # The fitted current keeps that first σ: ni_enc and s_src must stay one profile.
        f_new = relax(ctx.f_start, normalised(ohm.theta), dt_ms, knobs["te_shape_tau_ms"])
        kin_in = replace(kin_in, te_shape=f_new)
        kin = kinetic_at(
            geo.rho, geo.s, ctx.t_kin, ctx.ts_pt, kin_knobs, geo, float(psi_A), float(psi_B), sign,
            kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
        )
        sigma = _sigma_of(kin, geo, knobs, ctx.coeff, cfg)
    C = 2.0 * sigma * geo.rho * geo.Phi_b / np.maximum(geo.F ** 2, 1e-8)
    beta_cde = ((geo.Phi_b - state.Phi_b) / max(dt_ms * 1e-3, 1e-6)) / (2.0 * max(state.Phi_b, 1e-12))
    # A contact remap already moved the mesh with the toroidal flux; do not count that motion again.
    if getattr(ctx, "zero_beta_cde", False):
        beta_cde = 0.0
    u_old = np.asarray(state.u, dtype=np.float64)
    s_src = np.zeros_like(u_old) if fit_src is None else np.asarray(fit_src, dtype=np.float64)
    for c in ctx.ni_src:
        s_src = s_src + ni_source(geo.rho, geo.F, c["I_A"], c["kind"], c["rho0"], c["width"])
    I_bs = None
    if ctx.bootstrap is not None:
        I_bs = _bootstrap_enclosed(ctx, geo, kin)
        s_src = s_src + np.asarray(control_volume_source(geo.rho, I_bs, geo.F))
    a0, a1, w0, w1, mass, a_conv = linear_response_jit(
        jnp.asarray(C), jnp.asarray(geo.K_half), float(geo.F[-1]),
        jnp.asarray(geo.rho), jnp.asarray(u_old), float(dt_ms * 1e-3),
        float(beta_cde), jnp.asarray(s_src),
    )
    a0, a1, w0, w1, mass, a_conv = map(np.asarray, (a0, a1, w0, w1, mass, a_conv))
    ff_gs = _on_geo(np.asarray(ff_s), np.asarray(ff_y), geo.s)
    prof = make_profile(geo.s, kin["pprime"], ff_gs, _ip_scale(state), state.F_edge)
    return dict(R_A=float(R_A), Z_A=float(Z_A), psi_A=float(psi_A), psi_B=float(psi_B),
                mask=np.asarray(mask), diverted=np.asarray(diverted), lim_ok=np.asarray(lim_ok),
                geo=geo, kin=kin, ohm=ohm,
                a0=float(a0), a1=float(a1), w0=w0, w1=w1, mass=mass, a_conv=a_conv,
                u_old=u_old, s_src=s_src, prof=prof, i_bs=0.0 if I_bs is None else float(I_bs[-1]),
                s_ch=s_ch, rho_ch=None if rho_ch is None else np.asarray(rho_ch, dtype=np.float64))


def _rejected_geometry(ctx, out, prof) -> dict:
    """Rmin, cross-section, configuration and Ip_1d of an equilibrium the step did not accept.

    ``diverted`` and ``Ip_1d`` come from the solve. The surface is rebuilt the same
    way as an accepted step; a failed rebuild leaves Rmin and the area as NaN.
    """
    diag = {
        "lam": float(out.lam),
        "R_in": float("nan"),
        "area": float("nan"),
        "diverted": bool(out.diverted),
        "Ip_1d": float(out.Ip_1d),
    }
    try:
        geo = geometry_from_equilibrium(
            jnp.asarray(out.psi), ctx.tables.R, ctx.tables.Z,
            float(out.R_A), float(out.Z_A), float(out.psi_A), float(out.psi_B),
            bool(out.diverted), prof, 1.0,
        )
        shape = shape_of_lcfs(geo.lcfs_R, geo.lcfs_Z, float(out.R_A), float(out.Z_A))
        diag["R_in"] = float(shape["R_in"])
        diag["area"] = float(poloidal_area(geo.V, geo.R_geo_s))
        diag["Phi_b"] = float(geo.Phi_b)
    except Exception:
        geo = None
    return diag, geo


def _format_lambda_reject(diag: dict) -> str:
    kind = "diverted" if diag["diverted"] else "limited"
    return (f"current multiplier λ={diag['lam']:.3f} left the trusted range "
            f"(Rmin={diag['R_in']:.4f} m, area={diag['area']:.4f} m², "
            f"{kind}, Ip_1d={diag['Ip_1d']:.6e} A)")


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
    ipbc = getattr(ctx, "ipbc", None)
    delta = 0.0 if ipbc is None else float(ipbc["delta"])
    i_target = None if ipbc is None or not ipbc["in_window"] else ipbc["i_target"]
    w_ip = 1.0 if ipbc is None else float(ipbc["w"])
    # a0' and a1' do not depend on the edge value. u_b1 does, and ψ_B comes back
    # from the Newton, so the diffusion boundary is applied after the solve.
    # Passing u_b = 0 is enough for a0': outside the window the u_b terms cancel
    # (a0' = a0 + a1 δ), and inside the window a0' and a1' do not use u_b at all.
    a0_use, a1_use, _ub_plan, _delta_plan = ip_boundary(
        pre["a0"], pre["a1"], 0.0, delta, i_target, w_ip)
    out = solve_coupled(
        tables, prof,
        psi_pl=psi_g, psi_pl_prev=psi_prev_g, lam=lam_g,
        I_e=np.asarray(state.I_e, dtype=np.float64), I_known_next=ctx.I_known, V_e=ctx.V_e, R_e=ctx.R_e,
        Iy=np.asarray(state.Iy), Iy_prev=iy_prev_g,
        idx_known=ctx.known, idx_unknown=ctx.unknown, dt=dt_ms * 1e-3,
        a0=a0_use, a1=a1_use, sign_ip=sign, n_circ=13,
        boundary={
            "R_A": R_A, "Z_A": Z_A, "psi_A": psi_A, "psi_B": psi_B,
            "mask": pre["mask"], "diverted": pre["diverted"], "lim_ok": pre["lim_ok"],
            "x_pts": np.zeros((4, 3), dtype=np.float64),
        },
        max_iter=int(newton_iter or cfg.get("solver", "newton_max_iter", default=8)),
        tol=float(cfg.get("solver", "tol", default=1e-8)),
        restart=int(cfg.get("solver", "gmres_restart", default=40)),
        R_ref=float(R_A), solver=ctx.solver, vs=ctx.vs_newton,
        vs_hold=(ctx.vs_mode == "hold"),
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
    if abs(out.lam - 1.0) > float(cfg.get("solver", "lam_tol", default=0.2)):
        # An intermediate (inexact) pass may sit far from λ = 1 because Anderson
        # extrapolated a bad FF'. That trial is rejected; the accepted pass is not.
        # The threshold itself is unchanged; the message records this trial's geometry.
        diag, geo_try = _rejected_geometry(ctx, out, pre["prof"])
        msg = _format_lambda_reject(diag)
        # The committing pass and the inexact passes both see this equilibrium.
        # The outer loop reports the inexact one, so the trial has to travel with it.
        trial = None
        if _contact_spec(cfg) is not None and geo_try is not None:
            trial = {
                "geo": geo_try,
                "psi_pl": np.asarray(out.psi_pl),
                "Iy": np.asarray(out.Iy),
            }
        if newton_iter is not None:
            raise _NotAccepted(msg, lam=True, diag=diag, trial=trial)
        raise StepError(msg, diag=diag, trial=trial)
    u_b = -sign * float(out.psi_B)
    _a0p, _a1p, ub1, delta_new = ip_boundary(pre["a0"], pre["a1"], u_b, delta, i_target, w_ip)
    u_new = np.asarray(_dirichlet_u_jit(w0, w1, ub1))
    ff_new = _ff_blend(ctx, state, geo, _ffprime_from(
        u_new, geo, mass, a_conv, s_src, u_old, kin["pprime"], dt_ms))
    I_new = np.asarray(out.I_e if out.I_e is not None else state.I_e).copy()
    # Known circuits are prescribed; the Newton already enforces that.
    if ctx.known.size:
        I_new[ctx.known] = ctx.I_known
    return {
        "out": out, "geo": geo, "kin": kin, "ohm": ohm, "mass": mass, "a_conv": a_conv,
        "s_src": s_src, "u_new": u_new, "ff_new": ff_new, "I_new": I_new,
        "psi_span": abs(float(psi_A) - float(psi_B)), "strict": bool(strict_ok),
        "i_bs": pre["i_bs"], "pre": pre,
        "delta": float(delta_new), "ip_bc": i_target is not None,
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
    from cedes.control.vs_pid import PidState, vs_voltage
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
    n_base = int(np.asarray(state.I_e).size) - 11
    n_volt = int(np.size(ctx.volt_idx))
    n_prefix = n_psi + n_base + N_S
    sc = (max(abs(float(state.psi_A) - float(state.psi_B)), 1e-6),
          # Conductor currents matter through their flux; 1 % of Ip is the natural unit.
          max(float(np.sqrt(np.mean(np.asarray(state.I_e)[11:] ** 2))), 1.0e-2 * abs(float(state.ip)), 1.0e2),
          max(float(np.sqrt(np.mean(np.asarray(state.ffprime) ** 2))), 1e-6),
          max(float(ctx.vs_cfg.get("vmax", 150.0)), 1.0))
    parts = [np.full(n_psi, sc[0]), np.full(n_base, sc[1]), np.full(N_S, sc[2])]
    if n_volt:
        # Voltage-driven coil currents sit after FF' so a current-driven checkpoint still matches the prefix.
        coil_sc = max(sc[1], float(np.sqrt(np.mean(np.asarray(state.I_e)[ctx.volt_idx] ** 2))), 1.0e4)
        parts.append(np.full(n_volt, coil_sc))
    parts.append([sc[3]])
    scale = np.concatenate(parts)

    def pack(psi_pl, I_unk, s, ff, v, I_volt=None):
        bits = [np.ravel(psi_pl), np.ravel(I_unk), _on_geo(s, ff, s_fix)]
        if n_volt:
            bits.append(np.ravel(I_volt))
        bits.append(np.array([v], dtype=np.float64))
        return np.concatenate(bits) / scale

    def unpack(x):
        y = x * scale
        psi_pl = y[:n_psi].reshape(np.shape(state.psi_pl))
        I_e = np.asarray(state.I_e, dtype=np.float64).copy()
        I_e[11:] = y[n_psi:n_psi + n_base]
        if n_volt == 0:
            I_e[:ctx.I_known.size] = ctx.I_known
        else:
            if ctx.known.size:
                I_e[ctx.known] = ctx.I_known
            I_e[ctx.volt_idx] = y[n_prefix:n_prefix + n_volt]
        return psi_pl, I_e, y[n_psi + n_base:n_prefix], float(y[-1])

    def blocks(f):
        # The coil voltage converges with Z_A (axis criterion); it is not a separate test.
        cur = f[n_psi:n_psi + n_base]
        if n_volt:
            cur = np.concatenate([cur, f[n_prefix:n_prefix + n_volt]])
        return (float(np.sqrt(np.mean(f[:n_psi] ** 2))),
                float(np.sqrt(np.mean(cur ** 2))),
                float(np.sqrt(np.mean(f[n_psi + n_base:n_prefix] ** 2))))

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
        elif ctx.vs_mode in ("newton", "hold"):
            # The Newton already holds the coil voltage on this iterate's Z_A.
            # hold: Z_A is the boundary value, so the next PID step must not
            # carry a derivative or a slew limit across the window edge.
            v_newton = float(ev["out"].v_vs)
            if ctx.vs_mode == "hold":
                pid_new = PidState(voltage=v_newton, fresh=True)
            else:
                _v, pid_new = vs_voltage(ctx.pid0, float(ev["out"].Z_A), ctx.t_next, ctx.dt_ms, ctx.vs_cfg)
            ctx.V_e[11] = v_newton / ctx.vs_turns
            ev["vs"] = (v_newton, pid_new)
        else:
            ev["vs"] = (ctx.v_phys, ctx.pid)
        i_volt = None if n_volt == 0 else ev["I_new"][ctx.volt_idx]
        gx = pack(ev["out"].psi_pl, ev["I_new"][11:], ev["geo"].s, ev["ff_new"], v_new, i_volt)
        ev["x"] = x
        return ev, gx

    def strict(ev):
        """The same pass with the Newton solved to ``tol`` (mask, geometry and profiles reused)."""
        guess = {"psi_pl": ev["out"].psi_pl, "Iy": ev["out"].Iy, "lam": ev["out"].lam}
        ev_s, _ = run_eval(ev["x"], guess, None, ev["pre"])
        count[0] += int(ev_s["out"].n_newton)
        return ev_s

    stalls = []  # (res, ev, picard, n_newton) of the best map evaluation in each pass
    pass_picard = [False]

    def _stash(ev, res):
        if ev is not None and np.isfinite(res):
            stalls.append((float(res), ev, bool(pass_picard[0]), int(count[0])))

    def attempt(accel, beta):
        x = x_start.copy()
        x_good = np.asarray(x_start, dtype=np.float64).copy()
        ev_prev = None
        res = np.inf
        best_ev, best_res = None, np.inf
        n_back = 0
        count[0] = 0
        k = 0
        while k < max_it:
            if ev_prev is None:
                guess = {"psi_pl": unpack(x)[0], "Iy": iy_start, "lam": float(state.lam)}
            else:
                guess = {"psi_pl": unpack(x)[0], "Iy": ev_prev["out"].Iy, "lam": ev_prev["out"].lam}
            try:
                ev, gx = run_eval(x, guess, n_inner)
            except _NotAccepted as exc:
                # λ out of range and a broken surface are properties of this trial.
                # Step halfway back to the last accepted trial and drop the Anderson history.
                # The accepted pass is still required to be monotonic.
                moved = float(np.max(np.abs(np.asarray(x) - x_good))) > 0.0
                if exc.lam:
                    ctx.n_lam_reject += 1
                if exc.geom:
                    ctx.n_geom_reject += 1
                if not (exc.lam or exc.geom) or not moved or n_back >= 3:
                    if not moved:
                        exc.at_start = True
                    _stash(best_ev, best_res)
                    raise
                n_back += 1
                x = 0.5 * (np.asarray(x, dtype=np.float64) + x_good)
                if accel is not None:
                    accel.reset()
                continue
            count[0] += int(ev["out"].n_newton)
            res = max(blocks(gx - x))
            if res < best_res:
                best_ev, best_res = ev, float(res)
            d_ip = d_ax = np.inf
            if ev_prev is not None:
                o, p = ev["out"], ev_prev["out"]
                d_ip = abs(o.Ip - p.Ip) / max(abs(o.Ip), 1.0)
                d_ax = float(np.hypot(o.R_A - p.R_A, o.Z_A - p.Z_A))
            ev_prev = ev
            x_good = np.asarray(x, dtype=np.float64).copy()
            if res < tol and (k == 0 or (d_ip < ip_tol and d_ax < axis_tol)):
                n = k + 1
                if not ev["strict"]:
                    ev = strict(ev)
                    n += 1
                return ev, n, True, res
            x = accel.step(x, gx) if accel is not None else x + beta * (gx - x)
            k += 1
        _stash(best_ev, best_res)
        return ev_prev, max_it, False, res

    # After full commits the trajectory is smooth, so a linear extrapolation in
    # time starts the iteration O(Δt²) from the fixed point.
    i_volt0 = None if n_volt == 0 else np.asarray(state.I_e)[ctx.volt_idx]
    x_now = pack(state.psi_pl, np.asarray(state.I_e)[11:], *_ff_start(state),
                 ctx.v_phys if ctx.vs_mode == "outer" else 0.0, i_volt0)
    iy_start = np.asarray(state.Iy)
    x_start = x_now.copy()
    extrapolated = False
    if extrapolate and state.x_prev is not None and np.size(state.x_prev) == n_prefix:
        x_prev = np.asarray(state.x_prev) / scale[:n_prefix]
        r = ctx.dt_ms / max(float(state.dt_prev), 1e-9)
        x_start[:n_prefix] = x_now[:n_prefix] + r * (x_now[:n_prefix] - x_prev)
        iy_start = np.asarray(state.Iy) + r * (np.asarray(state.Iy) - np.asarray(state.Iy_prev))
        extrapolated = True
    m = int(cfg.get("solver", "anderson_m", default=4))
    a_beta = float(cfg.get("solver", "anderson_beta", default=0.5))
    p_beta = float(cfg.get("solver", "picard_beta", default=0.3))
    count = [0]
    best = None
    last_reject = None
    # A geometric failure of the time-extrapolated start is retried once from the
    # committed state. Anderson and Picard share the flag.
    start_swapped = False
    passes = ((None, p_beta, True),) if getattr(ctx, "picard_only", False) else (
        (Anderson(m=m, beta=a_beta), a_beta, False), (None, p_beta, True))

    def _outer_info(n, res, picard, n_newton, conv):
        return {"n_outer": n, "outer_conv": conv, "outer_res": res, "picard": picard,
                "n_newton_tot": n_newton, "n_lam_reject": int(ctx.n_lam_reject),
                "n_geom_reject": int(ctx.n_geom_reject)}

    for accel, beta, picard in passes:
        ev = None
        pass_picard[0] = picard
        while True:
            try:
                ev, n, ok, res = attempt(accel, beta)
                break
            except _NotAccepted as exc:
                last_reject = exc
                if (getattr(exc, "at_start", False) and exc.geom and extrapolated
                        and not start_swapped):
                    start_swapped = True
                    x_start = x_now.copy()
                    iy_start = np.asarray(state.Iy)
                    continue
                ev = None
                break
        if ev is None:
            continue
        if ok:
            return ev, _outer_info(n, res, picard, count[0], True)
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
            # A non-monotonic strict pass is still a failed step.
            try:
                ev = strict(ev)
                n += 1
                nt += int(ev["out"].n_newton)
            except _NotAccepted as exc:
                if exc.geom:
                    raise StepError(str(exc), diag=getattr(exc, "diag", None)) from exc
        return ev, _outer_info(n, res, picard, nt, False)
    # The last iterate can walk back above the accept gate after an earlier one
    # was already inside it. That earlier map evaluation is a stalled step; the
    # gate is not widened. A pass that ended under the gate never reaches here.
    if stalls:
        res_s, ev, picard, nt = min(stalls, key=lambda item: item[0])
        if res_s <= accept:
            n = max_it
            if not ev["strict"]:
                try:
                    ev = strict(ev)
                    n += 1
                    nt += int(ev["out"].n_newton)
                except _NotAccepted as exc:
                    if exc.geom:
                        raise StepError(str(exc), diag=getattr(exc, "diag", None)) from exc
            return ev, _outer_info(n, res_s, picard, nt, False)
    detail = "" if last_reject is None else f": {last_reject}"
    raise StepError(
        "outer iteration did not converge"
        + ("" if best is None else f" (residual {best[3]:.3e})")
        + detail,
        diag=None if last_reject is None else getattr(last_reject, "diag", None),
        trial=None if last_reject is None else getattr(last_reject, "trial", None),
    )


def _profile_jumped(ctx, saw_hit: bool) -> bool:
    """True when the next step must not extrapolate: a Kadomtsev crash, or a contact remap."""
    return bool(getattr(ctx, "suppress_x_prev", False)) or (
        bool(saw_hit) and ctx.saw["mode"] == "kadomtsev")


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
    saw_until = float(getattr(state, "saw_until_ms", -1.0))
    # A crash locks the trigger for min_period_ms of physical time, including halved substeps.
    saw_locked = ctx.t_next < saw_until - 1e-9
    if ctx.saw["mode"] == "clamp" and not saw_locked:
        u_new, rho_mix, saw_hit = saw_clamp(geo.rho, u_new, geo.Phi_b,
                                            ctx.saw["q_thr"], ctx.saw["q_after"])
        if saw_hit:
            saw_until = ctx.t_next + ctx.saw["min_period_ms"]
    kin_state = kin["state"]
    te_shape_c, ne_shape_c = kin_state.te_shape, kin_state.ne_shape
    rho_q1 = 0.0
    s1 = 0.0
    if ctx.saw["mode"] == "kadomtsev" and not saw_locked:
        rho_h, q_h = saw_q_half(geo.rho, u_new, geo.Phi_b)
        s1 = shear_at_q1(rho_h, q_h)
        u_new, rmix, rho_q1, saw_hit = saw_kadomtsev(geo.rho, u_new, geo.Phi_b,
                                                     ctx.saw["q_thr"], ctx.saw["rho1_min"],
                                                     ctx.saw["s_crit"])
        if saw_hit:
            rho_mix = rmix
            saw_until = ctx.t_next + ctx.saw["min_period_ms"]
            # Mix the shapes; the Thomson point keeps fixing the amplitudes.
            if te_shape_c is not None:
                te_shape_c = flatten(te_shape_c, geo.V, geo.rho, rmix)
                te_shape_c = te_shape_c / te_shape_c[0]
            base = _analytic_ne(knobs) if ne_shape_c is None else ne_shape_c
            ne_shape_c = flatten(base, geo.V, geo.rho, rmix)
    ff_new = ev["ff_new"] if not saw_hit else _ff_blend(ctx, state, geo, _ffprime_from(
        u_new, geo, ev["mass"], ev["a_conv"], ev["s_src"], u_old, kin["pprime"], dt_ms))
    shape = shape_of_lcfs(geo.lcfs_R, geo.lcfs_Z, out.R_A, out.Z_A)
    factor = pressure_factor(knobs["ti_over_te"], knobs["zeff"], knobs["z_imp"])
    from cedes.constants import E_CHARGE
    p_prof = E_CHARGE * factor * kin["ne"] * kin["Te"]
    dV = np.diff(geo.V, prepend=0.0)
    p_avg = float(np.sum(p_prof * dV) / max(float(np.sum(dV)), 1e-12))
    w_th = 1.5 * float(np.sum(p_prof * dV))
    tau_e_ms = 1.0e3 * w_th / max(ohm.p_ohm + ctx.p_ec_w, 1.0)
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
    if mix != 1.0 and np.size(ctx.volt_idx):
        vidx = ctx.volt_idx
        I_c[vidx] = (1.0 - mix) * np.asarray(state.I_e)[vidx] + mix * I_new[vidx]
    ff_old = np.asarray(_on_geo(state.s_ff, state.ffprime, geo.s))
    ff_c = ff_old + mix * (ff_new - ff_old)
    fit_st = ctx.fit_st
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
        te_shape=te_shape_c, ne_shape=ne_shape_c,
        fit_x=float("nan") if fit_st is None else fit_st.x,
        fit_err=0.0 if (fit_st is None or not np.isfinite(fit_st.e_f)) else fit_st.e_f,
        rho_mix=float(rho_mix),
        # A reconnection, or a contact remap, makes u and FF' jump, so the next step must not extrapolate across it.
        x_prev=None if (mix != 1.0 or _profile_jumped(ctx, saw_hit)) else _pack_phys(state),
        dt_prev=float(dt_ms),
        ff_fp=None if (mix != 1.0 or _profile_jumped(ctx, saw_hit)) else _on_geo(geo.s, ev["ff_new"], _s_fix()),
        ip_bc_delta=float(ev.get("delta", getattr(state, "ip_bc_delta", 0.0))),
        lim_idx=int(ctx.lim_pin[1]) if getattr(ctx, "lim_pin", None) else int(getattr(state, "lim_idx", -1)),
        lim_ok=(np.asarray(ctx.lim_pin[0]) if getattr(ctx, "lim_pin", None) else getattr(state, "lim_ok", None)),
        saw_until_ms=float(saw_until),
        t_cq_ms=float(getattr(ctx, "t_cq", float("nan"))),
        fit_scalar="" if ctx.spec is None else str(ctx.spec.scalar),
        ff_ck=None if getattr(state, "ff_ck", None) is None else np.asarray(state.ff_ck),
        t_handover_ms=float(getattr(state, "t_handover_ms", float("nan"))),
        ip_tgt=(ctx.ipbc["tgt"][0] if ctx.ipbc is not None and ctx.ipbc.get("tgt") else float("nan")),
        ip_tgt_dot=(ctx.ipbc["tgt"][1] if ctx.ipbc is not None and ctx.ipbc.get("tgt") else float("nan")),
        gap_b=float(getattr(ctx, "gap_b", getattr(state, "gap_b", 0.0))),
        gap_e=float(getattr(ctx, "gap_e", getattr(state, "gap_e", 0.0))),
        gap_in=float(getattr(ctx, "gap_in", getattr(state, "gap_in", float("nan")))),
        gap_frozen=float(getattr(ctx, "gap_frozen", getattr(state, "gap_frozen", 0.0))),
        gap_bias=getattr(ctx, "gap_bias", getattr(state, "gap_bias", None)),
        gap_hist=getattr(ctx, "gap_hist", getattr(state, "gap_hist", None)),
        contact_hold_until_ms=float(getattr(ctx, "contact_hold_until_ms",
                                            getattr(state, "contact_hold_until_ms", float("nan")))),
        contact_hold_gap=float(getattr(ctx, "contact_hold_gap",
                                       getattr(state, "contact_hold_gap", float("nan")))),
    )
    delta_prev = float(getattr(state, "ip_bc_delta", 0.0))
    v_miss = TWOPI * (float(new.ip_bc_delta) - delta_prev) / dt_s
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
        tau_e_ms=float(tau_e_ms), p_oh_shape=float(ohm.p_ohm), p_ec=float(ctx.p_ec_w),
        fit=float("nan") if fit_st is None else fit_st.x,
        fit_err=float("nan") if fit_st is None else fit_st.e_f,
        fit_scalar="" if ctx.spec is None else str(ctx.spec.scalar),
        sigma_scale=float(knobs["sigma_scale"]), i_ni=float(ctx.i_ni) + sum(c["I_A"] for c in ctx.ni_src),
        i_bs=float(ev.get("i_bs", 0.0)), f_bs=float(ev.get("i_bs", 0.0)) / max(abs(float(out.Ip)), 1.0),
        n_outer=int(outer["n_outer"]), outer_conv=bool(outer["outer_conv"]),
        outer_res=float(outer["outer_res"]), picard=bool(outer["picard"]),
        n_newton_tot=int(outer["n_newton_tot"]), saw=bool(saw_hit),
        n_lam_reject=int(outer.get("n_lam_reject", 0)),
        n_geom_reject=int(outer.get("n_geom_reject", 0)),
        w_ff=float(getattr(ctx, "w_ff", 1.0)),
        z_ref=float(getattr(ctx, "z_ref", 0.0)),
        ip_target=(float("nan") if ctx.ipbc is None or ctx.ipbc.get("i_target") is None
                   else float(ctx.ipbc["i_target"])),
        vs_hold=bool(getattr(ctx, "vs_mode", "") == "hold"),
        v_miss=float(v_miss), ip_bc=bool(ev.get("ip_bc", False)),
        post_cq=bool(getattr(ctx, "post_cq", False)),
        rho_mix=float(rho_mix if (saw_hit or ctx.saw["mode"] == "clamp") else 0.0), rho_q1=float(rho_q1), s1=float(s1),
        s_pol=float(poloidal_area(geo.V, geo.R_geo_s)),
    )
    # Not a StepRecord field: the evolution table stays column-for-column the same.
    rec.diverted = bool(out.diverted)
    if getattr(ctx, "gap_row", None) is not None:
        rec.gap_row = ctx.gap_row
    if getattr(ctx, "vis_row", None) is not None:
        rec.vis_row = ctx.vis_row
    info = getattr(ctx, "remap_info", None)
    if info is not None:
        rec.remap_r = float(info["r"])
        rec.remap_shell = float(info["shell"])
    rec.profile = {"rho": np.asarray(geo.rho, dtype=np.float64),
                   "S": float(rec.s_pol) * area_fraction(geo.V, geo.R_geo_s),
                   "I_enc": np.asarray(geo.I_enc, dtype=np.float64),
                   "s": np.asarray(geo.s, dtype=np.float64),
                   "Te": np.asarray(kin["Te"], dtype=np.float64),
                   "ne": np.asarray(kin["ne"], dtype=np.float64)}
    s_ch = ev["pre"].get("s_ch")
    if s_ch is not None:
        rec.profile["s_ch"] = s_ch
    if ev["pre"].get("rho_ch") is not None:
        rec.profile["rho_ch"] = np.asarray(ev["pre"]["rho_ch"], dtype=np.float64)
    lo, hi = (1.0e3 * float(x) for x in ctx.cfg.get("solver", "ip_range_kA", default=[50.0, 800.0]))
    if not (lo <= abs(out.Ip) <= hi):
        raise StepError(f"plasma current {out.Ip:.3e} A is outside {lo/1e3:.0f}–{hi/1e3:.0f} kA")
    if getattr(ctx, "continuity", False) and not bool(outer.get("outer_conv", True)):
        rout0 = float(getattr(ctx, "rout_prev", float("nan")))
        rout1 = float(shape["R_out"])
        if not np.isfinite(rout0):
            rout0 = rout1
        ip0 = _continuity_ip0(state.ip, ctx.sign, getattr(ctx, "ipbc", None))
        if not rescue_continuous(ip0, out.Ip, rout0, rout1, dt_ms):
            raise StepError(
                f"rescue step jumped Ip {float(state.ip):.4e}→{float(out.Ip):.4e} A "
                f"or R_out {rout0:.4f}→{rout1:.4f} m"
            )
    return new, rec


def _window_ff_weight(cfg, state, t_next, w: float) -> float:
    """Optionally hold the 2D FF' for ``ff_hold_ms`` after handover.

    The smoothstep of ``ff_ms`` sits at the end of that window, so the weight
    is back to the unrestricted value at ``t_handover + ff_hold_ms``. Shots
    that do not set ``ff_hold_ms`` keep the 5 ms blend. λ still carries the
    current; this only chooses the shape.
    """
    hr = cfg.get("handover_relax", default=None) or {}
    ff_ms = float(hr.get("ff_ms", 0.0) or 0.0)
    hold_ms = float(hr.get("ff_hold_ms", 0.0) or 0.0)
    t_h = float(getattr(state, "t_handover_ms", float("nan")))
    if (hold_ms <= 0.0 or ff_ms <= 0.0 or getattr(state, "ff_ck", None) is None
            or not np.isfinite(t_h)):
        return float(w)
    rel = float(t_next) - t_h
    if rel >= hold_ms:
        return float(w)
    x = float(np.clip((rel - (hold_ms - ff_ms)) / ff_ms, 0.0, 1.0))
    return float(3.0 * x * x - 2.0 * x * x * x)


def _handover_weight(cfg, state, t_next) -> float:
    """Smoothstep from the C0 FF' to the current-diffusion FF' after handover.

    0 at ``t_handover``, 1 at ``t_handover + ff_ms``. Missing checkpoint data,
    a non-finite handover time, or ``ff_ms <= 0`` leaves the weight at 1.
    """
    hr = cfg.get("handover_relax", default=None) or {}
    ff_ms = float(hr.get("ff_ms", 0.0) or 0.0)
    t_h = float(getattr(state, "t_handover_ms", float("nan")))
    if ff_ms <= 0.0 or getattr(state, "ff_ck", None) is None or not np.isfinite(t_h):
        return 1.0
    x = float(np.clip((float(t_next) - t_h) / ff_ms, 0.0, 1.0))
    return float(3.0 * x * x - 2.0 * x * x * x)


def _clip_negative_ff_edge(state, t_next, s, ff):
    """For 20 ms after handover, drop FF' < 0 where s > 0.8.

    The Grad–Shafranov multiplier λ puts the removed current back on the next
    pass, so the profile itself is not rescaled.
    """
    y = np.asarray(ff, dtype=np.float64)
    t_h = float(getattr(state, "t_handover_ms", float("nan")))
    if not np.isfinite(t_h) or float(t_next) >= float(t_h) + 20.0:
        return y
    s = np.asarray(s, dtype=np.float64)
    if s.shape != y.shape:
        return y
    out = y.copy()
    out[(s > 0.8) & (out < 0.0)] = 0.0
    return out


def _ff_blend(ctx, state, geo, ff_cde):
    """2D FF': (1 − w) C0 shape + w current-diffusion shape. w = 1 returns ``ff_cde``."""
    w = float(getattr(ctx, "w_ff", 1.0))
    if w >= 1.0:
        ff = np.asarray(ff_cde, dtype=np.float64)
    else:
        ck = _on_geo(_s_fix(), np.asarray(state.ff_ck), geo.s)
        ff = (1.0 - w) * ck + w * np.asarray(ff_cde, dtype=np.float64)
    return _clip_negative_ff_edge(state, getattr(ctx, "t_next", np.inf), geo.s, ff)


def _experiment_z_ref(vs_cfg, experiment, t_next, t_cq, post_cq):
    """Follow the mean of past Z_EXP, clipped. Before ``from_ms`` the dict is unchanged.

    After the current quench the window ends at t_cq, so the reference stays
    at the value it had there.
    """
    zr = vs_cfg.get("z_ref", None) if isinstance(vs_cfg, dict) else None
    if not (isinstance(zr, dict) and str(zr.get("source", "")) == "experiment"
            and float(t_next) >= float(zr.get("from_ms", 0.0))):
        return vs_cfg
    half = 0.5 * float(zr.get("smooth_ms", 10.0))
    centred = bool(zr.get("centred", False))
    if post_cq and np.isfinite(t_cq):
        # After the quench the reference stays at the value of the last full window before t_cq.
        tt = (float(t_cq) + np.linspace(-2.0 * half, 0.0, 31) if centred
              else float(t_cq) + np.linspace(-half, 0.0, 11))
    elif centred:
        tt = float(t_next) + np.linspace(-half, half, 31)
    else:
        tt = float(t_next) + np.linspace(-half, 0.0, 11)
    z = float(np.mean(np.interp(
        tt, np.asarray(experiment.t_ms, dtype=np.float64), np.asarray(experiment.Z, dtype=np.float64))))
    lim = float(zr.get("clip_m", 0.08))
    z = float(np.clip(z, -lim, lim))
    ramp = float(zr.get("ramp_ms", 0.0) or 0.0)
    if ramp > 0.0:
        # Leave the previous constant reference smoothly instead of stepping onto Z_EXP.
        s = float(np.clip((float(t_next) - float(zr.get("from_ms", 0.0))) / ramp, 0.0, 1.0))
        w = s * s * (3.0 - 2.0 * s)
        z = w * z + (1.0 - w) * float(vs_cfg.get("z_ref_m", 0.0))
    return {**vs_cfg, "z_ref_m": z}


def _f2_grid(ff_y, s_ff, F_edge, psi_A, psi_B) -> np.ndarray:
    """F² on 256 ψ_N nodes, the same integral as ``surfaces.build_surface_geometry``."""
    from cedes.equilibrium.profiles import evaluate, make_profile
    spec = make_profile(
        np.asarray(s_ff, dtype=np.float64), np.zeros(np.shape(ff_y), dtype=np.float64),
        np.asarray(ff_y, dtype=np.float64), 1.0, float(F_edge),
    )
    grid = np.linspace(0.0, 1.0, 256)
    _pp, ff = evaluate(spec, np.sqrt(grid))
    ff = np.asarray(ff, dtype=np.float64)
    dpsiN = float(grid[1] - grid[0])
    trap = 0.5 * (ff[1:] + ff[:-1])
    integ = np.cumsum(trap[::-1])[::-1] * dpsiN
    integ = np.concatenate([integ, np.zeros(1)])
    return float(F_edge) ** 2 + 2.0 * integ * (float(psi_A) - float(psi_B))


def _mono_diag(geo, ff_y, psi_A, psi_B) -> str:
    """One line: first surface with Δρ ≤ 1e-8, and whether F² or FF' explains it."""
    rho = np.asarray(getattr(geo, "surf_rho", getattr(geo, "rho", [])), dtype=np.float64)
    s = np.asarray(getattr(geo, "surf_s", getattr(geo, "s", [])), dtype=np.float64)
    q = np.asarray(getattr(geo, "surf_q", getattr(geo, "q", [])), dtype=np.float64)
    F = np.asarray(getattr(geo, "surf_F", getattr(geo, "F", [])), dtype=np.float64)
    L = getattr(geo, "surf_L", getattr(geo, "L", np.nan))

    def pick(arr, i):
        a = np.atleast_1d(np.asarray(arr, dtype=np.float64)).ravel()
        if a.size == 0:
            return float("nan")
        return float(a[int(np.clip(i, 0, a.size - 1))])

    d = np.diff(rho) if rho.size >= 2 else np.zeros(0)
    bad = np.flatnonzero(d <= 1e-8)
    k = int(bad[0] + 1) if bad.size else 0
    L_k = float(L) if np.ndim(L) == 0 else pick(L, k)
    ff = np.asarray(ff_y, dtype=np.float64).ravel()
    s_ff = s if s.size == ff.size else np.linspace(0.0, 1.0, max(int(ff.size), 2))
    i_min = int(np.argmin(ff)) if ff.size else 0
    F_edge = getattr(geo, "F_edge", None)
    if F_edge is None:
        F_edge = pick(F, -1) if F.size else 0.0
    f2 = _f2_grid(ff, s_ff, float(F_edge), float(psi_A), float(psi_B))
    return (
        f"k={k} s={pick(s, k):.4g} q={pick(q, k):.4g} L={L_k:.4g} F={pick(F, k):.4g} "
        f"minF2={float(np.min(f2)):.6g} "
        f"FFp=[{float(np.min(ff)):.4g},{float(np.max(ff)):.4g}] "
        f"s_FFp={float(s_ff[i_min]):.4g} |dpsi|={abs(float(psi_A) - float(psi_B)):.6g}"
    )


def _ecrh_gate(spec, experiment, t_ms: float):
    """ECCD's upper bound is 0 while every listed gyrotron is off.

    The rate limit is kept, so x falls over later steps instead of dropping
    to 0 in one step. The gate does not apply to k_σ.
    """
    if spec.scalar == "eccd" and spec.ecrh_channels and not _ecrh_on(experiment, t_ms, spec.ecrh_channels):
        return replace(spec, hi=0.0)
    return spec


def _ecrh_on(experiment, t_ms: float, channels, threshold_kv: float = 10.0, ua_threshold_kv: float = 5.0) -> bool:
    """Any of ``channels`` on at ``t_ms`` (|UK| and |UA| above threshold, nearest shot-file sample)."""
    t = np.asarray(experiment.t_ms, dtype=np.float64)
    i = int(np.clip(np.searchsorted(t, float(t_ms)), 0, t.size - 1))
    ch = list(channels)
    uk = np.abs(np.asarray(experiment.ecrh_uk)[i, ch]) > threshold_kv
    ua = np.abs(np.asarray(experiment.ecrh_ua)[i, ch]) > ua_threshold_kv
    return bool(np.any(uk & ua))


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


def _vs_mode(vs_cfg, cfg, t_ms=None) -> str:
    """How the VS voltage enters the step: explicit, outer fixed point, or coupled Newton.

    Real VS controllers act within a fraction of a millisecond, and without
    the 25 % commit mix the vertical growth time is only a few ms, so the
    explicit form (voltage from the previous step's Z_A) lags. ``implicit:
    true`` puts the voltage into the outer fixed point, evaluated on each
    iterate's Z_A. ``implicit: newton`` evaluates the law inside the coupled
    Newton instead, so circuit and controller are solved together in every
    pass; the law must then be continuous (no dead band), otherwise a step
    sitting at the band edge has no root. ``implicit: hold`` makes Z_A a
    boundary value inside ``hold_ms`` and reports the voltage the circuit
    needs. Both need ``solver.outer: anderson``.
    """
    mode = vs_cfg.get("implicit", False)
    if str(cfg.get("solver", "outer", default="legacy")) != "anderson" or mode in (False, None, "false"):
        return "off"
    if mode in (True, "true", "outer"):
        return "outer"
    if mode == "hold":
        lo, hi = (float(x) for x in vs_cfg.get("hold_ms", [-np.inf, np.inf]))
        t = float(t_ms) if t_ms is not None else 0.5 * (lo + hi)
        return "hold" if lo <= t <= hi else "newton"
    if mode == "newton":
        return "newton"
    raise ValueError(f"vs_pid.implicit must be false, true (outer), newton or hold, got {mode!r}")


def vs_measured(vs_cfg, t_ms: float) -> bool:
    """``vs_pid.measured_before_start``: the VS coil follows its measured current until ``start_ms``."""
    return bool(vs_cfg.get("measured_before_start", False)) and float(t_ms) < float(vs_cfg.get("start_ms", 558.0))


def _bootstrap_cfg(cfg):
    """``cde.bootstrap``: false | sauter | redl (true means sauter). Returns the model or None."""
    v = cfg.get("cde", "bootstrap", default=False)
    if v in (None, False) or (isinstance(v, str) and v.lower() in ("false", "off", "none")):
        return None
    v = "sauter" if v is True else str(v).lower()
    if v not in BS_MODELS:
        raise ValueError(f"cde.bootstrap must be false, sauter or redl, got {v!r}")
    return v


def _bootstrap_enclosed(ctx, geo, kin) -> np.ndarray:
    knobs = ctx.knobs
    z, zeff = float(knobs["z_imp"]), float(knobs["zeff"])
    n_main = (z - zeff) / (z - 1.0)
    factor = pressure_factor(knobs["ti_over_te"], zeff, z)
    jb = bootstrap_jb_jit(
        jnp.asarray(geo.rho), jnp.asarray(geo.q), float(geo.Phi_b), jnp.asarray(geo.F),
        jnp.asarray(geo.R_geo_s), jnp.asarray(geo.eps), jnp.asarray(geo.ft),
        jnp.asarray(kin["ne"]), jnp.asarray(kin["Te"]), float(knobs["ti_over_te"]), zeff, n_main, factor,
        model=ctx.bootstrap,
    )
    I = enclosed_current(jnp.asarray(geo.rho), jnp.asarray(geo.V), jb, jnp.asarray(geo.F),
                         jnp.asarray(geo.inv_r2), jnp.asarray(geo.B2))
    return ctx.bootstrap_scale * np.asarray(I)


def _ec_heating_cfg(cfg) -> dict:
    """EC heating in the Te-shape power balance: Gaussian in ρ at ``rho_dep``.

    Only on/off and rated power are known, so the absorbed power is
    ``absorption`` × rated power and the deposition is one calibrated radius.
    """
    from cedes.closure import EC_CHANNELS, EC_POWER_MW
    b = cfg.get("ec_heating", default=None) or {}
    return {
        "enabled": bool(b.get("enabled", False)),
        "rho_dep": float(b.get("rho_dep", 0.1)),
        "width": float(b.get("width", 0.1)),
        "absorption": float(b.get("absorption", 1.0)),
        "channels": tuple(int(c) for c in b.get("channels", EC_CHANNELS)),
        "power_mw": tuple(float(p) for p in b.get("power_mw", EC_POWER_MW)),
        "threshold_kv": float(b.get("threshold_kv", 10.0)),
        "ua_threshold_kv": float(b.get("ua_threshold_kv", 5.0)),
    }


def run_mode(cfg) -> str:
    """``interpretive`` fits a scalar to the measured Ip; ``predictive`` never reads it."""
    mode = str(cfg.get("mode", default="interpretive"))
    if mode not in ("interpretive", "predictive"):
        raise ValueError(f"mode must be interpretive or predictive, got {mode!r}")
    return mode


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
        "chi_mix": float(block.get("chi_mix", 1.0)) if mode == "clamp" else 1.0,
        "rho1_min": float(block.get("rho1_min", 0.03)),
        "ne_relax_ms": float(block.get("ne_relax_ms", 10.0)),
        "s_crit": float(block.get("s_crit", 0.0)),
        # After a crash, do not test another one until this much physical time has passed.
        "min_period_ms": float(block.get("min_period_ms", 3.0)),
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


def _analytic_ne(knobs):
    from cedes.equilibrium.profiles import N_S
    rho = np.linspace(0.0, 1.0, N_S)
    frac = float(knobs["ne_edge_frac"])
    return frac + (1.0 - frac) * np.maximum(1.0 - rho ** knobs["alpha_ne"], 0.0) ** knobs["beta_ne"]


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
    ts_table = ts_profile_table(cfg)
    chord = ts_chord(cfg)
    if chord is not None:
        te_shape = "ts_interp"
    elif ts_table is not None:
        te_shape = "ts_fit"
    else:
        te_shape = str(cfg.get("transport", "te_shape", default="analytic"))
    return {
        "ts_table": ts_table,
        "ts_chord": chord,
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
        "te_shape": te_shape,
        "chi_c": g("chi_shape_c", 3.0),
        "f_rad": g("f_rad", 0.3),
        "te_shape_tau_ms": float(cfg.get("transport", "te_shape_tau_ms", default=10.0)),
    }


_TS_TABLES: dict = {}
_TS_CHORDS: dict = {}

PROFILE_MODES = ("point", "ts_fit", "ts_interp")


def _profile_mode(cfg) -> str:
    mode = str(cfg.get("transport", "profiles", default="point"))
    if mode not in PROFILE_MODES:
        raise ValueError(f"transport.profiles must be one of {PROFILE_MODES}, got {mode!r}")
    return mode


def ts_profile_table(cfg):
    """``transport.profiles``: point (one Thomson point fixes the amplitudes of the configured shapes, the
    default), ts_fit (Te, ne from ``transport.ts_profile.table``) or ts_interp (linear in ρ, see ts_chord)."""
    if _profile_mode(cfg) != "ts_fit":
        return None
    path = str(cfg.path(cfg.get("transport", "ts_profile", "table")))
    if path not in _TS_TABLES:
        from cedes.transport.ts_profile import load_table
        _TS_TABLES[path] = load_table(path)
    return _TS_TABLES[path]


def ts_chord(cfg):
    """``transport.profiles: ts_interp``. Raw chord; ρ = 1 is the edge value.

    After switch 1 each step maps the chord on the previous step's surfaces.
    ``rho_<shot>.npz`` is the fallback when that surface does not exist.
    """
    if _profile_mode(cfg) != "ts_interp":
        return None
    block = cfg.get("transport", "ts_profile", default={}) or {}
    raw = str(cfg.path(block["raw"]))
    rho = str(cfg.path(block["rho"]))
    edge_te = float(block.get("edge_te_eV", 0.0))
    edge_ne = float(block.get("edge_ne", 0.0))
    hollow = str(block.get("hollow", "flatten"))
    if hollow not in ("flatten", "keep"):
        raise ValueError(f"transport.ts_profile.hollow must be flatten or keep, got {hollow!r}")
    key = (raw, rho, edge_te, edge_ne, hollow)
    if key not in _TS_CHORDS:
        from cedes.transport.ts_interp import load_chord
        _TS_CHORDS[key] = load_chord(raw, rho, edge_te, edge_ne, hollow == "flatten")
    return _TS_CHORDS[key]


def ts_channels(cfg):
    """``transport.ts.channels`` {R_m, Z_m}: the Thomson chord positions (scalars broadcast), or None."""
    ch = cfg.get("transport", "ts", "channels", default=None)
    if not ch:
        return None
    R, Z = np.broadcast_arrays(np.atleast_1d(np.asarray(ch["R_m"], dtype=np.float64)),
                               np.atleast_1d(np.asarray(ch["Z_m"], dtype=np.float64)))
    return np.array(R), np.array(Z)


def _rho_channels_prev(state, tables, channels):
    """ρ_tor of the Thomson chord on the free-boundary equilibrium committed last step.

    Rebuilt once from ``state`` and then held for the whole step. None when that
    equilibrium has no closed surface; the chord then uses ``rho_<shot>.npz``.
    """
    if channels is None:
        return None
    ie = np.asarray(state.I_e)
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:13], ie[13:]))
    psi = np.asarray(state.psi_pl) + psi_ext
    got = chord_on_flux(psi, tables, float(state.sign_ip), np.asarray(state.s_ff), np.asarray(state.ffprime),
                        float(state.F_edge), channels)
    return None if got is None else got["rho_ch"]


def chord_on_flux(psi, tables, sign_ip, s_ff, ffprime, F_edge, channels):
    """Axis, LCFS, geometry and the chord's √ψ_N and ρ_tor on a total flux ``psi``.

    None when there is no closed surface or ρ_tor is not monotonic.
    """
    if channels is None:
        return None
    loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, float(sign_ip)))
    has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, _lim_ok = loc
    if not bool(has):
        return None
    ff = np.asarray(ffprime, dtype=np.float64)
    geo = geometry_from_equilibrium(
        jnp.asarray(psi), tables.R, tables.Z, float(R_A), float(Z_A),
        float(psi_A), float(psi_B), bool(diverted),
        make_profile(np.asarray(s_ff, dtype=np.float64), np.zeros_like(ff), ff, 1.0, float(F_edge)),
        1.0,
    )
    if not geo.monotonic:
        return None
    s_ch = _s_channels(psi, tables, float(psi_A), float(psi_B), channels)
    from cedes.transport.ts_interp import rho_from_s
    return {"rho_ch": rho_from_s(s_ch, np.asarray(geo.s), np.asarray(geo.rho)), "s_ch": s_ch, "geo": geo,
            "R_A": float(R_A), "Z_A": float(Z_A), "psi_A": float(psi_A), "psi_B": float(psi_B),
            "mask": np.asarray(mask), "diverted": bool(diverted)}


def _s_channels(psi, tables, psi_A, psi_B, channels):
    """√ψ_N at each Thomson channel, not clipped (> 1 outside the LCFS)."""
    if channels is None:
        return None
    R, Z = channels
    psi_ch = np.array([float(_sample_psi_jit(jnp.asarray(psi), tables.R, tables.Z, float(r), float(z)))
                       for r, z in zip(R, Z)])
    den = psi_B - psi_A
    psiN = (psi_ch - psi_A) / (den if abs(den) > 1e-12 else 1e-12)
    return np.sqrt(np.maximum(psiN, 0.0))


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
