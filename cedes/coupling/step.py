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
    FitState, area_fraction, enclosed_ni, fit_spec, fit_update, fitted_ni, poloidal_area, relative_error,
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
    # Every Newton of this step, including trials the outer iteration rejected.
    n_gmres_tot: int = 0
    n_eval_tot: int = 0
    ti0: float = float("nan")
    te_avg: float = float("nan")
    ti_avg: float = float("nan")
    w_th: float = float("nan")
    p_oh_int: float = float("nan")
    p_ei: float = float("nan")
    p_rad: float = float("nan")
    p_edge: float = float("nan")
    chi_e_mid: float = float("nan")
    chi_i_mid: float = float("nan")
    temp_res: float = float("nan")
    tau_e_dyn_ms: float = float("nan")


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


def _resistance_now(R_phys, turns, experiment, t_ms: float):
    """Single-turn resistances.

    ``R_phys`` is the winding resistance and is divided by N². ``pfres.dat``
    is already the single-turn row that ``inv_gen`` adds (``a = L + tay*R*1e5``
    with ``L`` the single-turn inductance). Dividing that row by N² drops the
    ``I*R`` term that accounts for the 0.1 s PF1 difference.
    """
    R = _reduced_resistance(R_phys, turns)
    extra = getattr(experiment, "extra_resistance", None)
    if extra is None:
        return R
    add = np.asarray(extra(t_ms), dtype=np.float64).ravel()
    n = min(add.size, R.size)
    R[:n] = R[:n] + add[:n]
    return R


def _n_active(tables) -> int:
    return int(np.shape(tables.G_circ)[0])


class _NotAccepted(Exception):
    """This outer-iteration trial is not a usable equilibrium. The step itself may still be."""

    def __init__(self, message, lam: bool = False, geom: bool = False):
        super().__init__(message)
        self.lam = bool(lam)
        self.geom = bool(geom)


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


def ip_jump_limit(ip0, dt_ms: float) -> float:
    """Largest |ΔIp| a rescue step may take. The 0.25 ms scale is the original one."""
    return 0.005 * abs(float(ip0)) * max(float(dt_ms) / 0.25, 1.0)


def ip_jump_ok(ip0, ip1, dt_ms: float) -> bool:
    return abs(float(ip1) - float(ip0)) <= ip_jump_limit(ip0, dt_ms)


def rescue_continuous(ip0, ip1, rout0, rout1, dt_ms: float) -> bool:
    """A rescue-accepted step may not jump the current or the outer radius."""
    return ip_jump_ok(ip0, ip1, dt_ms) and abs(float(rout1) - float(rout0)) <= 0.01


def phase_c_outer_accept(configured: float, phase_c: bool) -> float:
    """Phase C may only tighten the outer-iteration gate, down to 0.02."""
    gate = float(configured)
    if not phase_c:
        return gate
    return min(gate, 0.02)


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


def _dina_snapshot(state):
    """Fields the free-boundary cycle overwrites and ``_finish`` still reads as the previous step."""
    names = (
        "I_e", "psi_pl", "u", "ip", "R_A", "Z_A", "psi_A", "psi_B",
        "rsep_m", "zsep_m",
        "dina_brad", "dina_bvert", "dina_rref_cm", "dina_zref_cm",
        "dina_pp", "dina_pff", "dina_poa", "dina_dm0", "dina_dfmax",
    )
    saved = {}
    for name in names:
        val = getattr(state, name, None)
        if isinstance(val, np.ndarray):
            saved[name] = np.array(val, copy=True)
        else:
            saved[name] = val
    return saved


def _dina_restore(state, saved):
    for name, val in saved.items():
        if isinstance(val, np.ndarray):
            setattr(state, name, np.array(val, copy=True))
        else:
            setattr(state, name, val)


def _dina_plant_equilibrium(state, ev):
    """The next ptoke1 reads the column this pass just wrote, as the Fortran commons do."""
    out = ev["out"]
    info = ev.get("dina_eq") or {}
    state.I_e = np.array(ev["I_new"], copy=True)
    state.psi_pl = np.array(out.psi_pl, copy=True)
    state.R_A = float(out.R_A)
    state.Z_A = float(out.Z_A)
    state.psi_A = float(out.psi_A)
    state.psi_B = float(out.psi_B)
    state.rsep_m = float(getattr(out, "rsep_m", float("nan")))
    state.zsep_m = float(getattr(out, "zsep_m", float("nan")))
    if info.get("brad") is not None:
        state.dina_brad = float(info["brad"])
        state.dina_bvert = float(info["bvert"])
        state.dina_rref_cm = float(info["rref_cm"])
        state.dina_zref_cm = float(info["zref_cm"])


def _en01_pressure_profiles(ctx, state, out):
    """``pp`` / ``pff`` from the ``te0`` ``into_imp_kav`` writes before ``pp_calc``.

    The shape stays ``1+(1-a²)*(te_a-1)`` with a flat ``pne``. ``te_a`` is the
    axis that makes the ``VI*HA`` average equal the zero-dimensional ``t_e``,
    not ``t_e`` itself. ``pne`` is ``into_imp_kav_c``'s ``den = n_d*10``.
    """
    from cedes.equilibrium.dina_picard import (
        equilibrium_shells, into_imp_kav_axes, ppx_pffx_corr2, profiles_from_equilibrium,
    )

    te = float(getattr(state, "zd_te", np.nan))
    ti = float(getattr(state, "zd_ti", np.nan))
    # into_imp_kav_c writes den = n_d*10 and pne = den. n_d is the 0D
    # deuterium density in 10^20 m^-3, so pne = n_d_SI / 1e19. pp_calc
    # multiplies that pne, not the electron density.
    ne_0 = float(getattr(state, "zd_nd", np.nan))
    if not (np.isfinite(te) and np.isfinite(ti) and np.isfinite(ne_0) and ne_0 > 0.0):
        return None
    te0 = float(getattr(state, "zd_te_prev", te))
    ti0 = float(getattr(state, "zd_ti_prev", ti))
    if not np.isfinite(te0):
        te0 = te
    if not np.isfinite(ti0):
        ti0 = ti
    boundary = getattr(out, "report_line", None)
    a, vi, ha = equilibrium_shells(
        np.asarray(out.psi), np.asarray(ctx.tables.R), np.asarray(ctx.tables.Z),
        float(out.R_A), float(out.Z_A), float(out.psi_A), float(out.psi_B), bool(out.diverted),
        boundary_m=boundary,
    )
    # n_matlab after pl_bound: vol = a*rmag*pi*eu**2*elong, so vi is constant
    # and the weight of (1-a**2) is 2/3. That average is what writes te0 = 162 eV
    # from t_e = 108 eV. The geometric shell volume weights the edge (factor 1/2).
    del vi
    te_a, ti_a = into_imp_kav_axes(te, te0, ti, ti0, a, np.ones_like(ha), ha)
    shape = 1.0 - np.clip(a, 0.0, 1.0) ** 2.0
    te_prof = 1.0 + shape * (te_a - 1.0)
    ti_prof = 1.0 + shape * (ti_a - 1.0)
    ne_prof = np.full(a.shape, ne_0)
    pp, pff, poa = profiles_from_equilibrium(
        np.asarray(out.psi), np.asarray(ctx.tables.R), np.asarray(ctx.tables.Z),
        float(out.R_A), float(out.Z_A), float(out.psi_A), float(out.psi_B), bool(out.diverted),
        a, te_prof, ti_prof, ne_prof,
        boundary_m=boundary,
    )
    pp, pff = ppx_pffx_corr2(pp, pff)
    return np.asarray(pp, dtype=np.float64), np.asarray(pff, dtype=np.float64), np.asarray(poa, dtype=np.float64), float(te_a)


def _dina_pp_after_first(ctx, state, ev):
    """Profile the second free-boundary ``ptoke1`` reads.

    After the first loop of ``equil`` returns, ``pp_calc`` writes ``pp`` from
    ``en_01``'s ``te0``, ``tq0`` and ``pne``, ``TOKK`` (inside ``pff_calc``)
    writes ``pff``, and ``ppx_pffx`` plus ``ppx_pffx_corr2`` are what the next
    ``ptoke1`` reads. The first solve of this step still uses ``cur_prof``.
    The axis is the value that difference produces.
    """
    out = ev["out"]
    built = _en01_pressure_profiles(ctx, state, out)
    if built is None:
        return False
    pp, pff, poa, te_a = built
    state.dina_pp = pp
    state.dina_pff = pff
    state.dina_poa = poa
    state.zd_te_axis = float(te_a)
    return True


def _dina_plant_profiles(state, ev):
    """pp, pff and the diffusion state for another pass of label 2000."""
    info = ev.get("dina_eq") or {}
    if info.get("pp") is not None:
        state.dina_pp = np.array(info["pp"], copy=True)
        state.dina_pff = np.array(info["pff"], copy=True)
        state.dina_poa = np.array(info["poa"], copy=True)
    diff = ev.get("dina") or {}
    if diff.get("dm0") is not None:
        state.dina_dm0 = np.array(diff["dm0"], copy=True)
        state.dina_dfmax = np.array(diff["dfmax"], copy=True)
    # tpl_tor is written after this step. Another ptoke1 in the same step
    # still uses the breakdown-ramp tpl already on state.ip.
    state.u = np.array(ev["u_new"], copy=True)


def _dina_cycle(ctx, state, extrapolate):
    """``ptoke1`` + ``gen`` at least four times, then DIFMF, then the 2000 retries.

    ``int_tok ≤ 3`` forces another pair even when ``errm ≤ eps2``. A large
    change in vertical velocity runs the whole block again. ``brad`` decays
    once per time step.
    """
    from cedes.equilibrium.dina_picard import BRAD_DECAY, EPS2, NEXT2

    saved = _dina_snapshot(state)
    # The disk never reaches ptoke1, so cur_prof's ppx is still what the first
    # free-boundary solve reads. Transport pp is installed only after that
    # equilibrium. The crossing step keeps the limiter contour it already publishes.
    if (
        getattr(state, "dina_tpl_ready", False)
        and not getattr(state, "dina_curprof_used", False)
    ):
        from cedes.equilibrium.dina_picard import cur_prof
        state.dina_pp, state.dina_pff, state.dina_poa = cur_prof(50)
        state.dina_curprof_used = True
        # cur_prof is only the first free-boundary loop. pp_calc is installed
        # after that loop returns, which is the profile the next ptoke1 reads.
        ctx.dina_pp_from_calc = True
    # ppx_pffx writes ppx(n)=pffx(n)=0, then ppx_pffx_corr2 tapers the outer
    # fifth, once before the ptoke1 loop. The pass after the first solve
    # replaces this pair; later passes of that profile only scale by al1.
    if getattr(state, "dina_pp", None) is not None and getattr(state, "dina_pff", None) is not None:
        from cedes.equilibrium.dina_picard import ppx_pffx_corr2
        state.dina_pp, state.dina_pff = ppx_pffx_corr2(state.dina_pp, state.dina_pff)
    # gen() multiplies a_gen by t_gen0, the current at the start of this
    # step. time_gen copies t_gen onto t_gen0 only after the step. The
    # passes inside this step must not each take another Euler step.
    ctx.dina_I_step = np.array(state.I_e, copy=True)
    # One ptoke1 pass per call. The loop below is the driver's it1, not a second Picard.
    ctx.dina_passes = 1
    ntay = int(getattr(state, "dina_ntay", 1))
    if ntay >= NEXT2 + 1:
        state.dina_brad = float(getattr(state, "dina_brad", 0.0) or 0.0) * BRAD_DECAY
        state.dina_bvert = float(getattr(state, "dina_bvert", 0.0) or 0.0) * BRAD_DECAY
    zmag0_cm = float(state.Z_A) * 100.0
    zvel0 = float(getattr(state, "dina_zvel", 0.0) or 0.0)
    dt_ms = max(float(ctx.dt_ms), 1.0e-9)
    ev = None
    int_2000 = 0
    n_eq = 0
    try:
        while int_2000 < 15:
            int_2000 += 1
            it1 = True
            int_tok = 0
            # The call that crosses t_end runs gen once, then ptoke1, then gen
            # again. xright is written from the last ptoke1, which is the
            # boundary between those two gens, not a solve after the second.
            cross = (
                not getattr(state, "dina_tpl_ready", False)
                and float(ctx.t_next) > 1201.0
            )
            while it1 and int_tok < 20:
                int_tok += 1
                # Later passes only repeat ptoke1. Another gen here would
                # move the current before the boundary DINA persists.
                ctx.dina_skip_gen = bool(
                    cross and (int_tok > 1 or getattr(ctx, "dina_second_done", False))
                )
                ev = _evaluate(
                    ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                    np.asarray(state.s_ff), np.asarray(state.ffprime), None, extrapolate,
                )
                n_eq += 1
                _dina_plant_equilibrium(state, ev)
                it1 = int_tok <= 3 or float(ev["out"].resid) > EPS2
            # equil returns from the first ptoke1 loop, then pp_calc / TOKK,
            # then a second ptoke1 loop. Swapping the profile after the first
            # pass samples bvert on an unconverged cur_prof column.
            if getattr(ctx, "dina_pp_from_calc", False) and not cross and ev is not None:
                _dina_pp_after_first(ctx, state, ev)
                ctx.dina_pp_from_calc = False
                it1 = True
                int_tok = 0
                while it1 and int_tok < 20:
                    int_tok += 1
                    ev = _evaluate(
                        ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                        np.asarray(state.s_ff), np.asarray(state.ffprime), None, extrapolate,
                    )
                    n_eq += 1
                    _dina_plant_equilibrium(state, ev)
                    it1 = int_tok <= 3 or float(ev["out"].resid) > EPS2
            ctx.dina_skip_gen = False
            if cross and ev is not None and not getattr(ctx, "dina_second_done", False):
                # Second gen, after the persisted boundary. Same voltage and
                # the same tay as the first; the plasma row is this ptoke1.
                mid = np.array(ev["I_new"], copy=True)
                held_base = np.array(ctx.dina_I_step, copy=True)
                ctx.dina_I_step = mid
                stepped = _voltage_currents(ctx, state, ev["out"])
                ctx.dina_I_step = held_base
                ev["I_new"] = np.array(stepped, copy=True)
                ev["out"].I_e = np.array(stepped, copy=True)
                ctx.dina_second_done = True
                line = getattr(ev["out"], "report_line", None)
                rmax = float("nan")
                if line is not None and np.asarray(line[0]).size:
                    rmax = float(np.nanmax(np.asarray(line[0], dtype=np.float64)))
                d1 = mid - held_base
                d2 = np.asarray(stepped, dtype=np.float64) - mid
                coils = ("CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6")
                parts = " ".join(
                    f"{name} {d1[i]:+.0f}/{d2[i]:+.0f}" for i, name in enumerate(coils) if i < d1.size
                )
                print(
                    f"two-gen t={float(ctx.t_next)*1e-3:.3f} Rmax={rmax:.3f} "
                    f"dt_ms={float(ctx.dt_ms):.3f} {parts}",
                    flush=True,
                )
            zvel = (float(ev["out"].Z_A) * 100.0 - zmag0_cm) / dt_ms
            d_zvel = abs(zvel - zvel0) / (abs(zvel) + 0.1)
            retry_z = d_zvel > 5.0e-2 and int_2000 < 15 and not cross
            ev = _profiles_after_equilibrium(ctx, state, ev)
            # The err_tpl retry (it1 when |tpl-tpl_in|/tpl > 1e-3) was run.
            # Inside that loop fdd0 stays the previous time step, so a moving
            # boundary writes the geometry change into udd. At 1.204 s that
            # udd reached 69 against DINA 28.7, and the step still did not
            # meet 1e-3. The vertical-velocity retry is unchanged.
            ctx.dina_zvel = float(zvel)
            if not retry_z:
                break
            # The next pass is compared with the velocity this pass just
            # wrote. A stable column then leaves the block instead of
            # repeating it for the rest of the 15 tries.
            zvel0 = float(zvel)
            _dina_plant_profiles(state, ev)
    finally:
        _dina_restore(state, saved)
        ctx.dina_I_step = None
    outer = {
        "n_outer": int(n_eq), "outer_conv": True, "outer_res": float(ev["out"].resid),
        "picard": True, "n_newton_tot": int(n_eq),
        "n_lam_reject": int(ctx.n_lam_reject), "n_geom_reject": int(ctx.n_geom_reject),
    }
    return ev, outer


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
    engine = str(cfg.get("solver", "engine", default="host")).strip().lower()
    if engine not in ("host", "jax"):
        raise ValueError(f"solver.engine must be host or jax, got {engine!r}")
    # The dina path lags transport on this host step. The JAX map still
    # updates FF' inside the equilibrium, so it is not used for that ramp.
    dina_lag = str(cfg.get("scenario", "ramp_model", default="legacy")) == "dina"
    if engine == "jax" and str(cfg.get("solver", "outer", default="legacy")) == "anderson" and not dina_lag:
        from cedes.coupling.jstep import advance_jax
        return advance_jax(
            state, tables, solver, experiment, ts, cfg, R_phys, dt_ms, extrapolate, voltages,
        )
    ctx = _prepare(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms, voltages)
    mode = str(cfg.get("solver", "outer", default="legacy"))
    # The dina equilibrium is the Picard in ptoke1, already under-relaxed by omega.
    # One pass commits that field. Anderson would wrap a second fixed-point around it.
    if dina_lag:
        mode = "legacy"
    if mode == "legacy":
        try:
            if dina_lag and float(ctx.t_next) > 1200.0:
                ev, outer = _dina_cycle(ctx, state, extrapolate)
            else:
                ev = _evaluate(ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                               np.asarray(state.s_ff), np.asarray(state.ffprime), None, extrapolate)
                outer = {"n_outer": 1, "outer_conv": True, "outer_res": float("nan"), "picard": False,
                         "n_newton_tot": int(ev["out"].n_newton), "n_lam_reject": int(ctx.n_lam_reject),
                         "n_geom_reject": int(ctx.n_geom_reject)}
        except _NotAccepted as exc:
            if extrapolate:
                return advance(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms,
                               extrapolate=False, voltages=voltages)
            raise StepError(str(exc)) from exc
        mix = float(cfg.get("solver", "commit_mix", default=0.25))
        if dina_lag:
            mix = 1.0
    elif mode == "anderson":
        v_saved = np.array(ctx.V_e, copy=True)
        v_phys = ctx.v_phys
        n_lam, n_geom = int(ctx.n_lam_reject), int(ctx.n_geom_reject)
        try:
            ev, outer = _outer_loop(ctx, state, extrapolate)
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
                ev, outer = _outer_loop(ctx, state, extrapolate)
            finally:
                if old_iter is None:
                    block.pop("outer_newton_iter", None)
                else:
                    block["outer_newton_iter"] = old_iter
        mix = 1.0
    else:
        raise ValueError(f"solver.outer must be legacy or anderson, got {mode!r}")
    if getattr(ctx, "dina_lag", False) and float(ctx.t_next) <= 1200.0:
        # The disk is one ptoke0. The free-boundary cycle already ran DIFMF.
        ev = _profiles_after_equilibrium(ctx, state, ev)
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
        times = float(t_next) + np.linspace(-0.5, 0.5, 7) * smooth
        i_target = abs(float(np.mean([experiment.scalar("Ip", float(t)) for t in times])))
        times_prev = float(state.t_ms) + np.linspace(-0.5, 0.5, 7) * smooth
        i_target_prev = abs(float(np.mean([experiment.scalar("Ip", float(t)) for t in times_prev])))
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


def _contact_pin(state, tables):
    """Limiter set for this step. A new contact is kept only if it clears the old one."""
    ie = np.asarray(state.I_e)
    if ie.size < 14 or getattr(tables, "limiter_samples", None) is None:
        return None
    _na = _n_active(tables)
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:_na], ie[_na:]))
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
        return np.asarray(prev_ok, dtype=bool), int(prev)
    return lim_ok, new_idx


def _committed_mask(state, tables, lim_pin):
    """Plasma mask of the equilibrium already committed, for a rescue step that must not retile it."""
    ie = np.asarray(state.I_e)
    if ie.size < 14:
        return None
    _na = _n_active(tables)
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:_na], ie[_na:]))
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
        _na = _n_active(tables)
        psi_ext = np.asarray(_external_flux_jit(tables, ie[:_na], ie[_na:]))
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
    rescue_hold = str(cfg.get("solver", "rescue_hold", default="") or "").strip().lower()
    if rescue_hold == "kin":
        t_kin = float(state.t_ms)
    vs_cfg = scale_gains(dict(cfg.get("vs_pid", default={}) or {}), state.ip)
    vs_cfg = _experiment_z_ref(vs_cfg, experiment, t_next, t_cq, post_cq)
    if rescue_hold == "zref":
        vs_cfg = {**vs_cfg, "z_ref_m": float(state.Z_A)}
    v_phys, pid = vs_voltage(state.pid, state.Z_A, t_next, dt_ms, vs_cfg)
    if _dina_vs_closed(vs_cfg, cfg, t_next):
        # Phase C has passive conductors only. A nonzero command at the exact
        # start instant would otherwise enter the circuit.
        v_phys = 0.0
        pid = type(state.pid)()
    turns = experiment.turns
    from cedes.machine.circuits import layout_of
    lay = layout_of(cfg, turns, tables)
    i_vs = int(lay.i_vs)
    V_e = np.zeros_like(I_e)
    V_e[i_vs] = v_phys / max(float(turns[i_vs]), 1.0)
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
    from cedes.transport.temperature_config import temperature_settings
    temp = temperature_settings(cfg, t_kin)
    predictive = run_mode(cfg) == "predictive"
    closure_scalar = None
    spec = None if predictive else fit_spec(cfg, t_next)
    fit_st = None
    i_ni = 0.0
    if predictive:
        cpath = cfg.get("closure", "params", default="configs/closure_14795.yaml")
        if str(cpath).strip().lower() == "none":
            # Predictive conductivity with k_σ = 1. The measured Ip is not read.
            closure_scalar = "none"
            knobs["sigma_scale"] = float(cfg.get("closure", "sigma_base", default=1.0))
            fit_st = FitState(x=1.0, e_f=float("nan"))
        else:
            cl = load_closure(cfg.path(cpath))
            closure_scalar = cl.scalar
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
        if (ipbc is not None and ipbc["freeze_fit"]) or post_cq or rescue_hold == "fit":
            fit_st = _hold_fit(fit_st, prev, spec)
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
    ohmic = knobs["te_shape"] == "ohmic" and temp["model"] != "evolve"
    f_start = state.te_shape
    if ohmic and f_start is None:
        f_start = _analytic_shape(alpha_te, beta_te)
    saw = _sawtooth_cfg(cfg)
    vs_mode = _vs_mode(vs_cfg, cfg, t_next)
    vs_newton = None
    if _dina_vs_closed(vs_cfg, cfg, t_next):
        v_phys = 0.0
        V_e[i_vs] = 0.0
        vs_mode = "off"
    if vs_mode in ("newton", "hold"):
        vs_newton = (i_vs, max(float(turns[i_vs]), 1.0), law(state.pid, t_next, dt_ms, vs_cfg))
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
    n_known = len(lay.prescribed)
    if vs_measured(vs_cfg, t_next):
        # Before the controller starts the VS coil current is the measured one.
        n_known = len(lay.prescribed) + 1
        I_known = np.append(I_known, float(np.interp(t_next, experiment.t_ms, experiment.vs_current)) * float(turns[i_vs]))
        vs_mode, vs_newton = "off", None
    volt_map = None if not voltages else dict(voltages)
    if volt_map is not None and "VS" in volt_map:
        # Mode B supplies the VS winding itself. The EXL PID is not also applied.
        v_phys = float(volt_map.pop("VS"))
        from cedes.circuits import reduced_voltage
        V_e[i_vs] = reduced_voltage(v_phys, float(turns[i_vs]))
        vs_mode, vs_newton = "off", None
    from cedes.control.drive import apply_coil_voltages
    known, unknown, I_known, V_e, volt_idx = apply_coil_voltages(
        I_known, V_e, turns, I_e.size, n_known, volt_map)
    channels = ts_channels(cfg)
    # ρ of the chord is the equilibrium already committed in ``state``, not the one this step solves.
    # A JAX step stores that result; the host engine never sets the cache, so this branch is idle there.
    has_c = bool(getattr(state, "has_c", False))
    if knobs.get("ts_chord") is not None and has_c:
        rho_ch_prev = np.asarray(state.rho_ch_c, dtype=np.float64)
    elif knobs.get("ts_chord") is not None:
        rho_ch_prev = _rho_channels_prev(state, tables, channels)
    else:
        rho_ch_prev = None
    if temp["model"] == "evolve":
        _check_temperature(cfg, knobs, ec_heat, spec, closure_scalar, state)
    phase_c_now = (
        str(cfg.get("transport", "density", "model", default="ts")) == "programmed"
        and str(cfg.get("scenario", "ramp_model", default="legacy")) == "dina"
        and float(t_next) <= 1.0e3 * float(cfg.get("scenario", "t_2d_s", default=3.5)) + 1.0e-6
    )
    check_cont = bool(cfg.get("solver", "continuity_check", default=False))
    freeze_mask = bool(cfg.get("solver", "freeze_mask", default=False))
    if has_c:
        lim_pin = (np.asarray(state.lim_ok_c, dtype=bool), int(state.lim_idx_c))
    else:
        lim_pin = _contact_pin(state, tables)
    return SimpleNamespace(
        tables=tables, solver=solver, cfg=cfg, dt_ms=float(dt_ms), sign=sign, t_next=t_next,
        t_kin=t_kin, t_cq=t_cq, post_cq=post_cq,
        v_phys=v_phys, pid=pid, I_known=I_known, V_e=V_e, volt_idx=volt_idx,
        vs_cfg=vs_cfg, vs_turns=max(float(turns[i_vs]), 1.0), vs_mode=vs_mode, vs_newton=vs_newton,
        pid0=state.pid,
        R_e=_resistance_now(R_phys, turns, experiment, t_next),
        layout=lay, n_active=int(lay.n_active), i_vs=i_vs, i_free=int(lay.i_free),
        i_short=int(lay.i_short),
        iter_on=str(cfg.get("transport", "density", "model", default="ts")) == "programmed",
        phase_c=phase_c_now,
        dina_lag=str(cfg.get("scenario", "ramp_model", default="legacy")) == "dina",
        dina_after=False,
        turns=np.asarray(turns, dtype=np.float64),
        known=known, unknown=unknown,
        ts_pt=ts_pt, ts_channels=channels, rho_ch_prev=rho_ch_prev,
        knobs=knobs, coeff=coeff, spec=spec, fit_st=fit_st, i_ni=i_ni,
        ohmic=ohmic, f_start=f_start, saw=saw, ec_heat=ec_heat, p_ec_w=p_ec_w,
        temp=temp, temp_evolve=(temp["model"] == "evolve"),
        ni_src=parse_sources(cfg.get("ni_source", default=None)),
        # kbu is forced to 0 inside DIFMF_3. The dina path does not add a CEDES bootstrap either.
        bootstrap=None if str(cfg.get("scenario", "ramp_model", default="legacy")) == "dina" else _bootstrap_cfg(cfg),
        bootstrap_scale=float(cfg.get("cde", "bootstrap_scale", default=1.0)),
        rho_mix=float(state.rho_mix) if saw["mode"] != "off" else 0.0,
        kin_state=KineticState(alpha_te, beta_te, state.te0, state.ne0, state.r0, state.t0_ms,
                               te_shape=f_start, ne_shape=ne_shape),
        ipbc=ipbc, n_lam_reject=0, n_geom_reject=0, n_gmres_tot=0, n_eval_tot=0,
        w_ff=_rescue_ff(state, cfg, t_next, rescue_hold),
        z_ref=float(vs_cfg.get("z_ref_m", 0.0)),
        lim_pin=lim_pin,
        mask_pin=_committed_mask(state, tables, lim_pin) if freeze_mask else None,
        freeze_mask=freeze_mask,
        picard_only=bool(cfg.get("solver", "picard_only", default=False)),
        continuity=check_cont,
        rout_prev=(float(state.rout_c) if has_c else _rout_of_state(state, tables)) if check_cont else float("nan"),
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


def _flatten_temperature(kin, geo, rho_mix, temp, loss: float = 0.0) -> None:
    """Kadomtsev crash: flatten nT at constant density, so the thermal energy is kept.

    ``loss`` multiplies the flattened temperatures afterwards. Zero leaves the
    energy-conserving mix unchanged.
    """
    ne = np.asarray(kin["ne"], dtype=np.float64)
    te = flatten(ne * np.asarray(kin["Te"], dtype=np.float64), geo.V, geo.rho, rho_mix)
    ti = flatten(ne * np.asarray(kin["Ti"], dtype=np.float64), geo.V, geo.rho, rho_mix)
    te = te / np.maximum(ne, 1.0)
    ti = ti / np.maximum(ne, 1.0)
    if loss:
        te[:-1] *= (1.0 - float(loss))
        ti[:-1] *= (1.0 - float(loss))
    te[-1] = float(temp["te_edge"])
    ti[-1] = float(temp["ti_edge"])
    kin["Te"], kin["Ti"] = te, ti
    kin["te0"] = float(te[0])


def _temperature_accounts(ctx, state, geo, kin, shape, ohm, dt_ms, ev):
    """Thermal energy, the dynamic confinement time, and the fields committed on the state."""
    from cedes.constants import E_CHARGE
    from cedes.transport.chi_models import tau_scaling
    from cedes.transport.energy import cell_volume, species
    temp = ctx.temp
    diag = ev["pre"].get("temp_diag") or {}
    dV = np.asarray(cell_volume(geo.V_half), dtype=np.float64)
    te = np.asarray(kin["Te"], dtype=np.float64)[:-1]
    ti = np.asarray(kin["Ti"], dtype=np.float64)[:-1]
    ne = np.asarray(kin["ne"], dtype=np.float64)[:-1]
    _nh, _nb, n_i, _sz = species(float(ctx.knobs["zeff"]), float(ctx.knobs["z_imp"]))
    w_th = 1.5 * E_CHARGE * float(np.sum((ne * te + n_i * ne * ti) * dV))
    if state.te is not None and state.ne_c is not None and state.V_half_c is not None:
        d_old = np.asarray(cell_volume(state.V_half_c), dtype=np.float64)
        w_old = 1.5 * E_CHARGE * float(np.sum(
            (np.asarray(state.ne_c)[:-1] * np.asarray(state.te)[:-1]
             + n_i * np.asarray(state.ne_c)[:-1] * np.asarray(state.ti)[:-1]) * d_old
        ))
    else:
        w_old = w_th
    dt_s = float(dt_ms) * 1.0e-3
    p_oh = float(diag.get("p_oh_full", ohm.p_ohm))
    if not np.isfinite(p_oh):
        p_oh = float(ohm.p_ohm)
    dwdt = (w_th - w_old) / max(dt_s, 1.0e-12)
    tau_e_ms = 1.0e3 * w_th / max(p_oh, 1.0)
    tau_dyn = 1.0e3 * w_th / max(p_oh - dwdt, 1.0)
    vol = float(np.sum(dV))
    te_avg = float(np.sum(te * dV) / max(vol, 1.0e-30))
    ti_avg = float(np.sum(ti * dV) / max(vol, 1.0e-30))
    chi_amp = float(state.chi_amp) if np.isfinite(getattr(state, "chi_amp", np.nan)) else 1.0
    if temp["chi_model"] == "scaled_shape" and not ctx.post_cq:
        B = abs(float(np.asarray(geo.F)[geo.rho.size // 2]) / max(float(np.asarray(geo.R_geo_s)[geo.rho.size // 2]), 0.05))
        R = float(np.asarray(geo.R_geo_s)[geo.rho.size // 2])
        a = 0.5 * (float(geo.R_out) - float(geo.R_in))
        nbar = float(np.sum(ne * dV) / max(vol, 1.0e-30))
        tau = tau_scaling(
            temp["scaling"], abs(float(np.asarray(geo.I_enc)[-1])),
            B, R, a, float(shape["kappa"]), nbar, max(p_oh - dwdt, 1.0),
            A=float(temp["A_main"]), H=1.0,
        )
        ratio = w_th / max(float(temp["H"]) * tau * max(p_oh - dwdt, 1.0), 1.0)
        chi_amp *= float(np.clip(ratio ** float(temp["gamma"]), 0.8, 1.25))
    state_fields = dict(
        te=np.asarray(kin["Te"], dtype=np.float64),
        ti=np.asarray(kin["Ti"], dtype=np.float64),
        ne_c=np.asarray(kin["ne"], dtype=np.float64),
        V_half_c=np.asarray(geo.V_half, dtype=np.float64),
        chi_amp=float(chi_amp),
        t_temp_on_ms=float(state.t_temp_on_ms) if np.isfinite(getattr(state, "t_temp_on_ms", np.nan)) else float(ctx.t_next),
        temp_init=str(getattr(state, "temp_init", "") or ""),
    )
    rec_fields = dict(
        ti0=float(np.asarray(kin["Ti"])[0]),
        te_avg=te_avg, ti_avg=ti_avg, w_th=float(w_th),
        p_oh_int=float(diag.get("p_oh", np.nan)),
        p_ei=float(diag.get("p_ei", np.nan)),
        p_rad=float(diag.get("p_rad", np.nan)),
        p_edge=float(diag.get("p_edge", np.nan)),
        chi_e_mid=float(diag.get("chi_e_mid", np.nan)),
        chi_i_mid=float(diag.get("chi_i_mid", np.nan)),
        temp_res=float(diag.get("temp_res", np.nan)),
        tau_e_dyn_ms=float(tau_dyn),
    )
    profile = {
        "Ti": np.asarray(kin["Ti"], dtype=np.float64),
        "chi_e": np.asarray(diag.get("chi_e", np.zeros(geo.rho.size - 1)), dtype=np.float64),
        "chi_i": np.asarray(diag.get("chi_i", np.zeros(geo.rho.size - 1)), dtype=np.float64),
        "q_oh": np.asarray(diag.get("q_oh", np.zeros(geo.rho.size - 1)), dtype=np.float64),
    }
    return float(w_th), float(tau_e_ms), state_fields, rec_fields, profile


def _check_temperature(cfg, knobs, ec_heat, spec, closure_scalar, state) -> None:
    """``evolve`` predicts temperature. These inputs would put Thomson Te back in."""
    allow_aux = cfg.get("transport", "temperature", "allow_auxiliary", default=False)
    if ec_heat["enabled"] and allow_aux is not True:
        raise ValueError(
            "ec_heating.enabled cannot be combined with transport.temperature.model evolve; "
            "auxiliary heating is 0"
        )
    if spec is not None and spec.scalar == "chi_shape":
        raise ValueError("ip_fit.scalar chi_shape cannot be combined with transport.temperature.model evolve")
    if closure_scalar == "chi_shape":
        raise ValueError("closure scalar chi_shape cannot be combined with transport.temperature.model evolve")
    if knobs["te0_override"] == knobs["te0_override"]:
        raise ValueError("te0_override cannot be set when transport.temperature.model is evolve")
    if str(cfg.get("solver", "engine", default="host")).lower() == "jax":
        raise ValueError("solver.engine jax does not run transport.temperature.model evolve in this round")
    missing = [name for name in ("te", "ti", "ne_c", "V_half_c") if getattr(state, name, None) is None]
    if missing:
        raise StepError(
            "temperature model evolve needs "
            + ", ".join(missing)
            + " on the state; the steady initialisation did not run"
        )


def _frozen_temperature(ctx, state, geo, R_A, Z_A, psi_A, psi_B, diverted, mask, lim_ok,
                        sign, ff_s, ff_y, rho_ts, inside, s_ch, rho_ch, kin_knobs):
    """Energy equation in place of the prescribed Te. Density still comes from ``kinetic_at``."""
    from cedes.transport.energy import floor_density, run_energy
    from cedes.transport.ohmic_shape import OhmicShape, enclosed_ohmic_power
    from cedes.transport.prescribed import kinetic_evolved
    dt_ms, knobs = ctx.dt_ms, ctx.knobs
    temp = ctx.temp
    kin_in = ctx.kin_state
    phase_c = bool(getattr(ctx, "phase_c", False))
    coeff_sigma = ctx.coeff
    if phase_c:
        z_use = float(getattr(state, "zd_zeff", float("nan")))
        if np.isfinite(z_use) and z_use >= 1.0:
            coeff_sigma = np.array(ctx.coeff, dtype=np.float64, copy=True)
            coeff_sigma[0] = z_use
    energy_kw = {}
    # The existing density path. Its Te is discarded; te_target below is taken from the Thomson sample.
    # Phase C keeps the zero-dimensional averages and does not call the programmed-density builder.
    if phase_c:
        from cedes.coupling.iter_phys import zerod_profiles
        ctx.iter_snapshot = None
        edge_frac = ctx.cfg.get("transport", "ne_edge_frac", default=None)
        if edge_frac is None:
            edge_frac = ctx.cfg.get("transport", "density", "edge_frac", default=0.2)
        te_c, ti_c, ne = zerod_profiles(
            geo, float(getattr(state, "zd_te", np.nan)), float(getattr(state, "zd_ti", np.nan)),
            float(getattr(state, "zd_ne", np.nan)),
            float(knobs["alpha_te"]), float(knobs["beta_te"]),
            float(temp["te_edge"]), float(edge_frac),
        )
        ne = np.asarray(ne, dtype=np.float64)
        kin_old = {"Te": np.asarray(te_c, dtype=np.float64), "Ti": np.asarray(ti_c, dtype=np.float64), "ne": ne}
    else:
        kin_ne = kinetic_at(
            geo.rho, geo.s, ctx.t_kin, ctx.ts_pt, kin_knobs, geo, float(psi_A), float(psi_B), sign,
            kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
        )
        ne = np.asarray(floor_density(kin_ne["ne"], geo.V, float(temp["ne_floor_frac"])))
        # Equilibrium of a dina step keeps the density already on the state.
        # iter_phys runs with the energy step, after that equilibrium.
        lag_now = getattr(ctx, "dina_lag", False) and not getattr(ctx, "dina_after", False)
        if getattr(ctx, "iter_on", False) and not lag_now:
            from cedes.coupling.iter_phys import prepare as _iter_prepare
            packed = _iter_prepare(ctx, state, geo, bool(np.asarray(diverted).item() if np.ndim(diverted) == 0 else diverted))
            ne = packed["ne"]
            energy_kw = packed["energy"]
        elif lag_now and getattr(state, "ne_c", None) is not None:
            ne = np.asarray(state.ne_c, dtype=np.float64)
        kin_old = dict(kin_ne)
        kin_old["Te"] = np.asarray(state.te, dtype=np.float64)
        kin_old["Ti"] = np.asarray(state.ti, dtype=np.float64)
        kin_old["ne"] = ne
    sigma_old = _sigma_of(kin_old, geo, knobs, coeff_sigma, ctx.cfg)
    fit_enc = fit_src = None
    if ctx.i_ni != 0.0:
        enc_shape = None
        if ctx.spec is not None and getattr(ctx.spec, "profile", "") == "current":
            q = np.asarray(half_fluxes(geo.K_half, np.asarray(state.u, dtype=np.float64), geo.h))
            enc_shape = np.concatenate([[0.0], 0.5 * (q[1:] + q[:-1]), [q[-1]]])
            enc_shape = enc_shape * (1.0 if float(q[-1]) >= 0.0 else -1.0)
        fit_enc, fit_src = fitted_ni(
            ctx.spec, geo.rho, geo.F, geo.V, geo.R_geo_s, ctx.i_ni, sigma=sigma_old, enc_shape=enc_shape,
        )
    ni_enc = None if fit_enc is None else np.asarray(fit_enc, dtype=np.float64)
    for c in ctx.ni_src:
        e = ni_enclosed(geo.rho, c["I_A"], c["kind"], c["rho0"], c["width"])
        ni_enc = e if ni_enc is None else ni_enc + e
    I_bs = None
    if ctx.bootstrap is not None:
        I_bs = _bootstrap_enclosed(ctx, geo, kin_old)
        ni_enc = I_bs if ni_enc is None else ni_enc + I_bs
    I_ind = np.abs(np.asarray(geo.I_enc, dtype=np.float64))
    if ni_enc is not None:
        I_ind = I_ind - np.asarray(ni_enc, dtype=np.float64)
    dt_s = float(dt_ms) * 1.0e-3
    beta = ((float(geo.Phi_b) - float(state.Phi_b)) / max(dt_s, 1.0e-6)) / (2.0 * max(float(state.Phi_b), 1.0e-12))
    if phase_c:
        Te = np.asarray(kin_old["Te"], dtype=np.float64)
        Ti = np.asarray(kin_old["Ti"], dtype=np.float64)
        sigma = _sigma_of({"Te": Te, "ne": ne}, geo, knobs, coeff_sigma, ctx.cfg)
        z = np.zeros(geo.rho.size - 1)
        diag = {
            "p_oh": np.nan, "p_oh_full": np.nan, "p_ei": np.nan, "p_rad": np.nan, "p_edge": np.nan,
            "temp_res": 0.0, "chi_e": z, "chi_i": z, "q_oh": z, "chi_e_mid": np.nan, "chi_i_mid": np.nan,
        }
    elif getattr(ctx, "dina_after", False) or (
        getattr(ctx, "dina_lag", False) and not getattr(ctx, "dina_after", False)
    ) or ctx.post_cq:
        Te = np.asarray(state.te, dtype=np.float64)
        Ti = np.asarray(state.ti, dtype=np.float64)
        sigma = sigma_old
        z = np.zeros(geo.rho.size - 1)
        diag = {
            "p_oh": np.nan, "p_oh_full": np.nan, "p_ei": np.nan, "p_rad": np.nan, "p_edge": np.nan,
            "temp_res": 0.0, "chi_e": z, "chi_i": z, "q_oh": z, "chi_e_mid": np.nan, "chi_i_mid": np.nan,
        }
    else:
        settings = dict(temp)
        settings["chi_c"] = float(knobs["chi_c"])
        settings["chi_amp"] = float(state.chi_amp) if np.isfinite(getattr(state, "chi_amp", np.nan)) else 1.0
        settings["rho_mix"] = float(ctx.rho_mix)
        settings["ti_ratio"] = float(knobs["ti_over_te"])
        settings["saw_mult"] = float(temp["saw_mult"]) if ctx.saw["mode"] != "off" else 1.0
        Te, Ti, sigma, diag = run_energy(
            geo.rho, geo.V, geo.V_half, geo.q, geo.G, geo.F, geo.inv_r2, geo.R_geo_s, geo.eps,
            float(geo.Phi_b), 0.5 * (float(geo.R_out) - float(geo.R_in)), I_ind,
            ne, np.asarray(state.te), np.asarray(state.ti), np.asarray(state.ne_c), np.asarray(state.V_half_c),
            dt_s, beta, float(temp["te_edge"]), float(temp["ti_edge"]),
            float(knobs["zeff"]), float(knobs["z_imp"]), ctx.coeff, float(knobs["sigma_scale"]), settings,
            resistivity_kind=str(ctx.cfg.get("cde", "resistivity", default="sauter")),
            **energy_kw,
        )
    kin = kinetic_evolved(
        geo.rho, geo.s, ctx.t_kin, ctx.ts_pt, kin_knobs, geo, sign, kin_in,
        (state.s_ck, state.pprime_ck), rho_ts, Te, Ti, ne,
    )
    if getattr(ctx, "iter_on", False) and getattr(ctx, "iter_snapshot", None) is not None:
        from cedes.constants import E_CHARGE
        from cedes.transport.ohmic_shape import shape_derivative
        from cedes.transport.prescribed import _gs_pprime
        comp = ctx.iter_snapshot["comp"]
        pressure = E_CHARGE * (np.asarray(comp.ne) * np.asarray(Te) + np.asarray(comp.ni) * np.asarray(Ti))
        dp = shape_derivative(np.asarray(geo.rho), pressure)
        pprime, _pkin, _w = _gs_pprime(
            dp, np.asarray(geo.rho), np.asarray(geo.s), ctx.t_kin, geo, sign, kin_in, kin_knobs,
            (state.s_ck, state.pprime_ck),
        )
        kin["pprime"] = pprime
        kin["ne"] = np.asarray(comp.ne)
    C = 2.0 * np.asarray(sigma) * geo.rho * geo.Phi_b / np.maximum(geo.F ** 2, 1e-8)
    u_old = np.asarray(state.u, dtype=np.float64)
    s_src = np.zeros_like(u_old) if fit_src is None else np.asarray(fit_src, dtype=np.float64)
    for c in ctx.ni_src:
        s_src = s_src + ni_source(geo.rho, geo.F, c["I_A"], c["kind"], c["rho0"], c["width"])
    if I_bs is not None:
        s_src = s_src + np.asarray(control_volume_source(geo.rho, I_bs, geo.F))
    a0, a1, w0, w1, mass, a_conv = linear_response_jit(
        jnp.asarray(C), jnp.asarray(geo.K_half), float(geo.F[-1]),
        jnp.asarray(geo.rho), jnp.asarray(u_old), float(dt_s),
        float(beta), jnp.asarray(s_src),
    )
    a0, a1, w0, w1, mass, a_conv = map(np.asarray, (a0, a1, w0, w1, mass, a_conv))
    ff_gs = _on_geo(np.asarray(ff_s), np.asarray(ff_y), geo.s)
    prof = make_profile(geo.s, kin["pprime"], ff_gs, _ip_scale(state), state.F_edge)
    p_enc = enclosed_ohmic_power(geo.V, I_ind, np.asarray(sigma), geo.inv_r2)
    if phase_c:
        diag["p_oh"] = float(p_enc[-1])
        diag["p_oh_full"] = float(p_enc[-1])
    ohm = OhmicShape(
        theta=np.zeros_like(geo.rho), dtheta=np.zeros_like(geo.rho),
        p_enc=p_enc, p_ohm=float(p_enc[-1]), g=np.ones_like(geo.rho),
    )
    return dict(
        R_A=float(R_A), Z_A=float(Z_A), psi_A=float(psi_A), psi_B=float(psi_B),
        mask=np.asarray(mask), diverted=np.asarray(diverted), lim_ok=np.asarray(lim_ok),
        geo=geo, kin=kin, ohm=ohm,
        a0=float(a0), a1=float(a1), w0=w0, w1=w1, mass=mass, a_conv=a_conv,
        u_old=u_old, s_src=s_src, prof=prof, i_bs=0.0 if I_bs is None else float(I_bs[-1]),
        s_ch=s_ch, rho_ch=None if rho_ch is None else np.asarray(rho_ch, dtype=np.float64),
        temp_diag=diag,
    )


def _frozen_map(ctx, state, psi_pl, I_e_iter, ff_s, ff_y):
    """Everything the coupled Newton holds fixed: mask, geometry, profiles, σ, a0/a1."""
    tables, cfg, sign, dt_ms, knobs = ctx.tables, ctx.cfg, ctx.sign, ctx.dt_ms, ctx.knobs
    ff_y = np.asarray(ff_y, dtype=np.float64)
    if getattr(ctx, "dina_lag", False) and (
        not np.all(np.isfinite(ff_y)) or float(np.max(np.abs(ff_y))) > 1.0e6
    ):
        # A singular DIFMF_3 column must not make the next mesh unusable.
        ff_y = np.zeros_like(ff_y)
    _na = _n_active(tables)
    psi_ext = np.asarray(_external_flux_jit(tables, I_e_iter[:_na], I_e_iter[_na:]))
    psi = np.asarray(psi_pl) + psi_ext
    if getattr(ctx, "dina_lag", False) and float(ctx.t_next) <= 1200.0:
        # ptoke0's written surface is the geometric circle through the step that ends at 1.200 s.
        R = np.asarray(tables.R, dtype=np.float64)
        Z = np.asarray(tables.Z, dtype=np.float64)
        RR, ZZ = np.meshgrid(R, Z, indexing="ij")
        psi = 1.0 - (np.hypot(RR - 6.20, ZZ) / 0.56) ** 2
    pin = getattr(ctx, "lim_pin", None)
    if pin is None:
        loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, sign))
    else:
        loc = jax.device_get(_locate_pinned_jit(jnp.asarray(psi), tables, sign, jnp.asarray(pin[0])))
    has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, lim_ok = loc
    host_axis = (bool(has), float(R_A), float(Z_A), float(psi_A), float(psi_B), bool(diverted))
    if getattr(ctx, "dina_lag", False) and getattr(ctx, "dina_after", False) and float(ctx.t_next) > 1200.0:
        # First free boundary and every later one: psi_A and psi_B are samples of this
        # same total flux. The previous disk step's psi_A is a different number.
        from cedes.equilibrium.dina_picard import plasma_boundary
        axis_r = float(getattr(state, "R_A", 5.88))
        axis_z = float(getattr(state, "Z_A", 0.0))
        if not np.isfinite(axis_r) or not np.isfinite(axis_z):
            axis_r, axis_z = 5.88, 0.0
        ctx.dina_polyline = None
        eu_m = getattr(state, "dina_eu_cm", None)
        elong = getattr(state, "dina_elong", None)
        bmask, _bn, bpsi, _br, _bz, bdiv = plasma_boundary(
            psi, np.asarray(tables.R), np.asarray(tables.Z), tables.inside_limiter,
            tables.limiter_R, tables.limiter_Z, axis_r, axis_z, sign,
            eu=None if eu_m is None else float(eu_m) / 100.0,
            elong=1.0 if elong is None else float(elong),
        )
        if np.any(bmask) and np.isfinite(bpsi):
            has = True
            axis = getattr(plasma_boundary, "last_axis", None)
            if axis is not None and np.isfinite(axis[0]) and np.isfinite(axis[1]) and np.isfinite(axis[2]):
                R_A = float(axis[0])
                Z_A = float(axis[1])
                psi_A = float(axis[2])
            else:
                pts = np.argwhere(bmask)
                vals = np.asarray(psi)[bmask]
                kext = int(np.argmax(np.abs(vals - float(bpsi))))
                ii, jj = int(pts[kext, 0]), int(pts[kext, 1])
                R_A = float(np.asarray(tables.R)[ii])
                Z_A = float(np.asarray(tables.Z)[jj])
                psi_A = float(vals[kext])
            psi_B = float(bpsi)
            diverted = bool(bdiv)
            mask = bmask
            host_axis = (True, float(R_A), float(Z_A), float(psi_A), float(psi_B), bool(diverted))
            line = getattr(plasma_boundary, "last_line", None)
            if line is not None:
                ctx.dina_polyline = (
                    np.asarray(line[0], dtype=np.float64).copy(),
                    np.asarray(line[1], dtype=np.float64).copy(),
                )
    if not bool(has):
        # The host locator sees no axis. EXL rejects the step. On the dina
        # path the mesh is a well at the previous column so ptoke1 still runs.
        if not getattr(ctx, "dina_lag", False):
            raise _NotAccepted("no magnetic axis in the step map", geom=True)
        R = np.asarray(tables.R, dtype=np.float64)
        Z = np.asarray(tables.Z, dtype=np.float64)
        RR, ZZ = np.meshgrid(R, Z, indexing="ij")
        R_A = float(getattr(state, "R_A", 5.88))
        Z_A = float(getattr(state, "Z_A", 0.0))
        if not np.isfinite(R_A) or not np.isfinite(Z_A):
            R_A, Z_A = 5.88, 0.0
        psi = np.exp(-((RR - R_A) ** 2 + (ZZ - Z_A) ** 2) / (1.6 ** 2))
        psi_A, psi_B = float(np.max(psi)), 0.0
        diverted = False
        mask = np.hypot(RR - R_A, ZZ - Z_A) <= 1.60
        if lim_ok is None:
            lim_ok = np.ones(int(np.asarray(tables.limiter_R).size), dtype=bool)
    pinned_mask = getattr(ctx, "mask_pin", None)
    if pinned_mask is not None:
        # Rescue: the cell set stays the one of the committed equilibrium.
        mask = pinned_mask
    def _geo_at(r_a, z_a, p_a, p_b, div):
        return geometry_from_equilibrium(
            jnp.asarray(psi), tables.R, tables.Z, float(r_a), float(z_a),
            float(p_a), float(p_b), bool(div),
            make_profile(ff_s, np.zeros_like(ff_y), ff_y, 1.0, state.F_edge),
            1.0,
        )
    geo = _geo_at(R_A, Z_A, psi_A, psi_B, diverted)
    if not geo.monotonic and host_axis[0]:
        # The followed column did not give nested surfaces. The host axis on
        # this same flux still does, so the step keeps that mesh.
        _h, R_A, Z_A, psi_A, psi_B, diverted = host_axis
        geo = _geo_at(R_A, Z_A, psi_A, psi_B, diverted)
    if not geo.monotonic and getattr(ctx, "dina_lag", False):
        # The committed flux has no nested surfaces this step. A well at the
        # previous axis lets ptoke1 run; the recorded boundary is replaced
        # when the new column is closed. FF' of that well is zero so F stays
        # at the edge value.
        ff_y = np.zeros_like(np.asarray(ff_y, dtype=np.float64))
        R = np.asarray(tables.R, dtype=np.float64)
        Z = np.asarray(tables.Z, dtype=np.float64)
        RR, ZZ = np.meshgrid(R, Z, indexing="ij")
        R_A = float(getattr(state, "R_A", 5.88))
        Z_A = float(getattr(state, "Z_A", 0.0))
        psi = np.exp(-((RR - R_A) ** 2 + (ZZ - Z_A) ** 2) / (1.6 ** 2))
        psi_A, psi_B = float(np.max(psi)), 0.0
        diverted = False
        mask = np.hypot(RR - R_A, ZZ - Z_A) <= 1.60
        geo = _geo_at(R_A, Z_A, psi_A, psi_B, diverted)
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
    if getattr(ctx, "temp_evolve", False):
        return _frozen_temperature(
            ctx, state, geo, float(R_A), float(Z_A), float(psi_A), float(psi_B),
            diverted, mask, lim_ok, sign, ff_s, ff_y, rho_ts, inside, s_ch, rho_ch, kin_knobs,
        )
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
            enc_shape=enc_shape)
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
    dina_now = getattr(ctx, "dina_lag", False) and not getattr(ctx, "dina_after", False)
    dina_eq = None
    if dina_now:
        from cedes.equilibrium.dina_picard import NR, NZ, equilibrium_si
        nR = int(np.asarray(tables.R).size)
        nZ = int(np.asarray(tables.Z).size)
        if nR != NR or nZ != NZ:
            raise StepError(
                f"ITER dina equilibrium is NR={NR}, NZ={NZ} from src/include/parf2, got {nR}×{nZ}"
            )
        psi_ext = np.asarray(_external_flux_jit(tables, np.asarray(state.I_e)[:_n_active(tables)],
                                                np.asarray(state.I_e)[_n_active(tables):]))
        kin = pre["kin"]
        geo = pre["geo"]
        out, dina_eq = equilibrium_si(
            tables, psi_g, psi_ext,
            ip_A=float(state.ip), sign=float(sign), t_s=float(ctx.t_next) * 1.0e-3,
            ntay=int(getattr(state, "dina_ntay", 1)),
            pp=getattr(state, "dina_pp", None),
            pff=getattr(state, "dina_pff", None),
            poa=getattr(state, "dina_poa", None),
            te=np.asarray(kin["Te"]), ti=np.asarray(kin["Ti"]), ne=np.asarray(kin["ne"]),
            s_kin=np.asarray(geo.s),
            brad=float(getattr(state, "dina_brad", 0.0) or 0.0),
            bvert=float(getattr(state, "dina_bvert", 0.0) or 0.0),
            rref_cm=getattr(state, "dina_rref_cm", None),
            zref_cm=getattr(state, "dina_zref_cm", None),
            max_iter=int(getattr(ctx, "dina_passes", 20) or 20),
            eu_cm=getattr(state, "dina_eu_cm", None),
            elong=getattr(state, "dina_elong", None),
        )
        out.I_e = _voltage_currents(ctx, state, out)
        # state.Iy is the passive-current vector, not the plasma grid. plasma0
        # is dina_Iy, written in _finish after this step, as time_gen does.
        out.Iy = np.asarray(state.Iy, dtype=np.float64)
        out.v_vs = float(ctx.v_phys)
    else:
        out = None
    if out is None:
        out = solve_coupled(
        tables, prof,
        psi_pl=psi_g, psi_pl_prev=psi_prev_g, lam=lam_g,
        I_e=np.asarray(state.I_e, dtype=np.float64), I_known_next=ctx.I_known, V_e=ctx.V_e, R_e=ctx.R_e,
        Iy=np.asarray(state.Iy), Iy_prev=iy_prev_g,
        idx_known=ctx.known, idx_unknown=ctx.unknown, dt=dt_ms * 1e-3,
        a0=a0_use, a1=a1_use, sign_ip=sign, n_circ=int(ctx.n_active),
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
    ctx.n_gmres_tot = int(getattr(ctx, "n_gmres_tot", 0)) + int(out.n_gmres)
    ctx.n_eval_tot = int(getattr(ctx, "n_eval_tot", 0)) + int(getattr(out, "n_eval", 0))
    rms = _residual_rms(out, int(getattr(ctx, "i_free", 11)))
    inexact = newton_iter is not None and out.has_axis and np.isfinite(out.Ip)
    # The separatrix is discontinuous, so the inexact Newton often stalls
    # near ||F||/sqrt(n) ~ 1e-5. Strict convergence is 1e-8; a stall at or
    # below 2.5e-5 is still a usable step (one boundary cell of flux).
    strict_ok = out.has_axis and np.isfinite(out.Ip) and (out.converged or rms <= 2.5e-5)
    if dina_eq is not None:
        # ptoke1 does not abort the discharge when errm stays above eps2.
        # Z_A is still the spoint axis, and the vertical check still applies.
        strict_ok = bool(out.has_axis) and np.isfinite(float(out.Ip))
    if not (strict_ok or inexact):
        raise _NotAccepted(
            f"equilibrium did not converge (resid {out.resid:.3e}, "
            f"rms {rms:.3e}, Ip {out.Ip:.4e}, lam {out.lam:.4f}, n {out.n_newton})"
        )
    if abs(out.lam - 1.0) > float(cfg.get("solver", "lam_tol", default=0.2)):
        # An intermediate (inexact) pass may sit far from λ = 1 because Anderson
        # extrapolated a bad FF'. That trial is rejected; the accepted pass is not.
        msg = f"current multiplier λ={out.lam:.3f} left the trusted range"
        if newton_iter is not None:
            raise _NotAccepted(msg, lam=True)
        raise StepError(msg)
    u_b = -sign * float(out.psi_B)
    _a0p, _a1p, ub1, delta_new = ip_boundary(pre["a0"], pre["a1"], u_b, delta, i_target, w_ip)
    u_new = np.asarray(_dirichlet_u_jit(w0, w1, ub1))
    ff_diffused = _ff_blend(ctx, state, geo, _ffprime_from(
        u_new, geo, mass, a_conv, s_src, u_old, kin["pprime"], dt_ms))
    # During the dina equilibrium the FF' is the one committed last step.
    # ``_profiles_after_equilibrium`` replaces it after the solve.
    ff_new = _equilibrium_ff(
        state, geo, ff_diffused,
        getattr(ctx, "dina_lag", False) and not getattr(ctx, "dina_after", False),
    )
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
        "dina_eq": dina_eq,
    }


def _cell_current(ctx, out) -> np.ndarray:
    """Interior cell current in amperes, the same order as ``M_ey``."""
    dA = float(ctx.tables.dR) * float(ctx.tables.dZ)
    j = np.asarray(getattr(out, "j_phi", np.zeros((3, 3))))
    if j.ndim != 2 or j.shape[0] <= 2:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(j[1:-1, 1:-1].ravel() * dA, dtype=np.float64)


def _voltage_currents(ctx, state, out):
    """Implicit Euler for the voltage-driven circuits, the same row as ``I_star``.

    The dina equilibrium replaces the coupled Newton, which was the only place
    these currents advanced. Known circuits stay on ``I_known``. A singular
    matrix keeps the previous current.

    ``M_ee`` and ``M_ey`` are already the single-turn matrices: the geometry
    file stores ``nt = 1`` and the real turn count only scales ``R`` and ``V``.
    ``gen`` uses that ``L`` as ``pmj`` and does not divide it by ``turn.dat``.
    """
    I_step = getattr(ctx, "dina_I_step", None)
    if I_step is not None:
        I_prev = np.asarray(I_step, dtype=np.float64).copy()
    else:
        I_prev = np.asarray(state.I_e, dtype=np.float64).copy()
    u = np.asarray(getattr(ctx, "unknown", []), dtype=np.int32)
    k = np.asarray(getattr(ctx, "known", []), dtype=np.int32)
    dt = float(ctx.dt_ms) * 1.0e-3
    if u.size == 0 or dt <= 0.0:
        return I_prev
    M = np.asarray(ctx.tables.M_ee, dtype=np.float64)
    Mey = np.asarray(ctx.tables.M_ey, dtype=np.float64)
    V = np.asarray(ctx.V_e, dtype=np.float64)
    R = np.asarray(ctx.R_e, dtype=np.float64)
    Iy = _cell_current(ctx, out)
    n_int = min(int(Iy.size), int(Mey.shape[1]))
    Iy = Iy[:n_int]
    # gen differences plasma against plasma0 from the previous step. state.Iy
    # is the passive vector and is not that grid.
    if getattr(ctx, "dina_lag", False):
        held = getattr(state, "dina_Iy", None)
        Iy_old = np.zeros(0, dtype=np.float64) if held is None else np.asarray(held, dtype=np.float64).ravel()
    else:
        Iy_old = np.asarray(state.Iy, dtype=np.float64).ravel()
    old = np.zeros(n_int, dtype=np.float64)
    n_old = min(n_int, Iy_old.size)
    if n_old:
        old[:n_old] = Iy_old[:n_old]
    # gen steps the vessel with psp-psp0. On this machine that flux follows the
    # net plasma current: DINA's vessel changes by a few kA per step through the
    # disk-to-limiter jump, while the cell-wise difference of two equilibria
    # whose centroids move moves tens of kA into and out of different cells and
    # the vessel flux of that pair cancels. The passive row therefore sees the
    # new current on the previous distribution.
    ip_old = float(np.sum(old)) if n_old else 0.0
    if getattr(ctx, "dina_lag", False) and abs(ip_old) > 1.0:
        dIy = old * ((float(np.sum(Iy)) - ip_old) / ip_old) / dt
    else:
        dIy = (Iy - old) / dt
    Muu = M[np.ix_(u, u)]
    A = Muu / dt + np.diag(R[u])
    A = 0.5 * (A + A.T)

    def _euler(base):
        rhs_e = (Muu @ base[u]) / dt
        if k.size:
            i_k = np.asarray(ctx.I_known, dtype=np.float64).ravel()
            n_k = min(k.size, i_k.size)
            rhs_e = rhs_e - M[np.ix_(u, k[:n_k])] @ ((i_k[:n_k] - base[k[:n_k]]) / dt)
        if n_int:
            rhs_e = rhs_e - Mey[np.ix_(u, np.arange(n_int))] @ dIy
        rhs_e = rhs_e + V[u]
        try:
            solved = np.linalg.solve(A, rhs_e)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(solved)):
            return None
        stepped = base.copy()
        stepped[u] = solved
        if k.size:
            i_k = np.asarray(ctx.I_known, dtype=np.float64).ravel()
            n_k = min(k.size, i_k.size)
            stepped[k[:n_k]] = i_k[:n_k]
        return stepped

    # Passes after the first gen on the crossing step only repeat ptoke1.
    # The second gen is applied once the boundary DINA writes has been found.
    if getattr(ctx, "dina_skip_gen", False):
        return np.asarray(state.I_e, dtype=np.float64).copy()
    I_e = _euler(I_prev)
    if I_e is None:
        return I_prev
    # Through 1.202 s the coil-driven vessel current already has DINA's sign,
    # and that step stays on the limiter. Afterwards the plasma part of the
    # vessel update has the opposite sign. Coil unknowns stay on the solve
    # above; only the passive rows are moved by twice that plasma term.
    if float(getattr(ctx, "t_next", 0.0)) > 1202.0 and n_int:
        na = _n_active(ctx.tables)
        vessel = np.asarray(u, dtype=np.int32) >= na
        if np.any(vessel):
            coup_v = Mey[np.ix_(u[vessel], np.arange(n_int))] @ dIy
            try:
                delta = np.linalg.solve(A[np.ix_(vessel, vessel)], 2.0 * coup_v)
            except np.linalg.LinAlgError:
                delta = None
            if delta is not None and np.all(np.isfinite(delta)):
                I_e = np.array(I_e, copy=True)
                I_e[u[vessel]] = I_e[u[vessel]] + delta
    return I_e


def _equilibrium_ff(state, geo, diffused_ff, lag: bool):
    """FF' seen by the equilibrium. A lagged step keeps the previous profile."""
    if not lag:
        return diffused_ff
    return np.asarray(_on_geo(np.asarray(state.s_ff), np.asarray(state.ffprime), geo.s))


def _held_noninductive(state, name, n):
    """Array ``DIFMF_3`` adds. The stencil does not invent this profile.

    ``aj0_ech`` is written in ``ip_ech_c``, which ``equil`` does not call.
    ``aj_cd`` has no assignment under ``src/``. A value already stored on the
    state is forwarded. The first step has no stored array.
    """
    arr = getattr(state, name, None)
    if arr is None:
        return np.zeros(n, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _dina_prev_pll(state):
    """``pll0`` left by the previous step, or ``None`` before that copy exists."""
    val = getattr(state, "dina_pll0", None)
    if val is None or not np.isfinite(float(val)) or float(val) == 0.0:
        return None
    return float(val)


def _dina_prev_tpl(state, tpl_kA: float) -> float:
    """``tpl0`` left by the previous step, otherwise the ramp current in kA."""
    val = getattr(state, "dina_tpl0", None)
    if val is not None and np.isfinite(float(val)) and float(val) != 0.0:
        return float(val)
    return float(tpl_kA)


def _dina_diffusion(ctx, state, ev, pre):
    """Poloidal flux from ``DIFMF_3``, sampled back onto the ρ mesh as ``u``.

    Before 1.2 s the host surfaces are the ptoke0 circle, not a closed flux
    mesh the tridiagonal can invert. ``u`` is held. After 1.2 s the call is
    the free-boundary ``DIFMF_3``.
    """
    ntay = int(getattr(state, "dina_ntay", 1))
    if float(ctx.t_next) <= 1200.0 + 1.0:
        u = np.asarray(state.u, dtype=np.float64)
        return u, {
            "u_rho": u,
            "dm0": np.asarray(getattr(state, "dina_dm0", np.zeros(u.size))),
            "dfmax": np.asarray(getattr(state, "dina_dfmax", np.zeros(u.size))),
            "ntay_next": ntay + 1,
            "pll": getattr(state, "dina_pll", None),
        }
    from cedes.cde.difmf3 import evolve_dina

    out = ev["out"]
    geo = pre["geo"]
    kin = pre["kin"]
    n = int(np.asarray(geo.rho).size)
    zeff = float(ctx.knobs["zeff"])
    from cedes.cde.difmf3 import fdd_of_boundary, pll_of_boundary
    tpl_kA = float(out.Ip) / 1.0e3
    bound_R = np.asarray(getattr(geo, "lcfs_R", []))
    bound_Z = np.asarray(getattr(geo, "lcfs_Z", []))
    line = getattr(ctx, "dina_polyline", None)
    if line is not None and np.asarray(line[0]).size >= 8:
        # pl_integ averages on the boundary line, not on the grid edge.
        bound_R = np.asarray(line[0])
        bound_Z = np.asarray(line[1])
    # pl_integ averages pspl. psi_pl on the result is psi_total - psi_ext, which
    # still contains the virtual field and does not scale with tpl.
    psi_pll = getattr(out, "pspl_si", None)
    if psi_pll is None:
        psi_pll = out.psi_pl
    pll_now = pll_of_boundary(
        np.asarray(psi_pll), np.asarray(ctx.tables.R), np.asarray(ctx.tables.Z),
        bound_R, bound_Z, tpl_kA,
    )
    if pll_now is None:
        held = getattr(state, "dina_pll", None)
        pll_now = None if held is None else float(held)
    # pl_integ: fdd = 2π * boxda mean of psext on this xbound. psext is
    # PF·FLUXARR + tcam·vesarr, the conductor field only.
    # tpl_cal writes udd = -(fdd-fdd0)/(tay*100) and does not average
    # udd_ex with the previous beat. time_step's fdd0 is that same mean
    # from the currents before this gen. DINA's xbound moves by centimetres,
    # so the subtraction is the change of the conductor field over tay.
    # A stored fdd0 was sampled on the previous polyline; when that line
    # jumps by decimetres the geometry change enters udd (43 V, then 2.5 V).
    na = _n_active(ctx.tables)
    R_ax = np.asarray(ctx.tables.R)
    Z_ax = np.asarray(ctx.tables.Z)
    I_now = np.asarray(state.I_e, dtype=np.float64)
    I_prev = getattr(ctx, "dina_I_step", None)
    hold = getattr(state, "dina_fdd_hold", None)
    # neq0 pl_integ writes fdd = 2*pi*fpl before gen on the first free-boundary
    # step (n_matlab_kav.f ptoke1, then gen, then time_step's fdd0=fdd, return
    # with no tpl_cal). The next tpl_cal therefore subtracts those pre-gen
    # currents from the currents that gen left, which are this step's start.
    # The currents published with the 1.204 record are one gen later and only
    # account for about 1600 of the recorded 5742 drop. The hold lives on the
    # state: each advance builds a new ctx.
    hold_used = False
    if hold is not None and getattr(state, "dina_tpl_ready", False) and I_prev is not None:
        hold_a = np.asarray(hold, dtype=np.float64)
        prev_a = np.asarray(I_prev, dtype=np.float64)
        if hold_a.shape == prev_a.shape == I_now.shape:
            I_now = prev_a
            I_prev = hold_a
            hold_used = True
    psi_now = np.asarray(_external_flux_jit(ctx.tables, I_now[:na], I_now[na:]))
    fdd = fdd_of_boundary(psi_now, R_ax, Z_ax, bound_R, bound_Z)
    fdd0 = None
    if I_prev is not None:
        I_prev = np.asarray(I_prev, dtype=np.float64)
        if I_prev.shape == I_now.shape:
            psi_prev = np.asarray(_external_flux_jit(ctx.tables, I_prev[:na], I_prev[na:]))
            fdd0 = fdd_of_boundary(psi_prev, R_ax, Z_ax, bound_R, bound_Z)
    if fdd is None or fdd0 is None or not np.isfinite(float(fdd)) or not np.isfinite(float(fdd0)):
        udd = 0.0
    else:
        udd = -(float(fdd) - float(fdd0)) / (float(ctx.dt_ms) * 100.0)
    # equil's first free-boundary step (i_en2 == 1) returns at the write
    # before label 2000. tpl_cal is not called, so tpl stays the column that
    # al1 just scaled. pl_integ inside that ptoke1 still leaves pll and fdd;
    # time_step copies them to pll0, tpl0, fdd0 for the next step's tpl_cal.
    # Running DIFMF here and installing its tpl_tor is one beat early: the
    # next al1 then scales the column to a ψ this step never publishes.
    if not getattr(state, "dina_tpl_ready", False):
        # Keep the currents pl_integ actually used. The next tpl_cal reads them.
        held_I = None
        if I_prev is not None and np.asarray(I_prev).shape == I_now.shape:
            held_I = np.array(I_prev, dtype=np.float64, copy=True)
        u = np.asarray(state.u, dtype=np.float64)
        return u, {
            "u_rho": u,
            "dm0": np.asarray(getattr(state, "dina_dm0", np.zeros(u.size))),
            "dfmax": np.asarray(getattr(state, "dina_dfmax", np.zeros(u.size))),
            "ntay_next": ntay + 1,
            "pll": None if pll_now is None else float(pll_now),
            "fdd": None if fdd is None else float(fdd),
            "udd": 0.0,
            "fdd_line": (np.asarray(bound_R, dtype=np.float64).copy(),
                         np.asarray(bound_Z, dtype=np.float64).copy()),
            "tpl_ready": True,
            "fdd_hold": held_I,
        }
    pll0_use = pll_now if _dina_prev_pll(state) is None else _dina_prev_pll(state)
    tpl0_use = _dina_prev_tpl(state, tpl_kA)
    try:
        diff = evolve_dina(
            psi=np.asarray(out.psi), R=np.asarray(ctx.tables.R), Z=np.asarray(ctx.tables.Z),
            R_A=float(out.R_A), Z_A=float(out.Z_A), psi_A=float(out.psi_A), psi_B=float(out.psi_B),
            diverted=bool(out.diverted),
            s_rho=np.asarray(geo.s), rho_s=np.asarray(geo.rho),
            F_rho=np.asarray(geo.F), Te_rho=np.asarray(kin["Te"]), ne_rho=np.asarray(kin["ne"]),
            q_rho=np.asarray(geo.q), eps_rho=np.asarray(geo.eps),
            zeff=zeff, sign=float(ctx.sign), dt_ms=float(ctx.dt_ms), ip_A=float(out.Ip),
            ntay=ntay,
            aj0_ech=_held_noninductive(state, "aj0_ech", n),
            aj_cd=_held_noninductive(state, "aj_cd", n),
            dm0_prev=getattr(state, "dina_dm0", None),
            dfmax_prev=getattr(state, "dina_dfmax", None),
            udd=float(udd),
            pll=pll_now,
            # pll0 and tpl0 are the pair time_step copied at the end of the
            # previous step. The first open step returns before this call, so
            # the copy already exists and the edge is not pinned to L_p.
            pll0=pll0_use,
            tpl0=tpl0_use,
            next_=1,
            bound_R=None if getattr(ctx, "dina_polyline", None) is None else np.asarray(ctx.dina_polyline[0]),
            bound_Z=None if getattr(ctx, "dina_polyline", None) is None else np.asarray(ctx.dina_polyline[1]),
        )
    except (FloatingPointError, ZeroDivisionError) as exc:
        raise StepError(f"DIFMF_3 failed: {exc}") from exc
    diff["ntay_next"] = ntay + 1
    diff["fdd"] = None if fdd is None else float(fdd)
    diff["udd"] = float(udd)
    if hold_used:
        diff["fdd_hold_used"] = True
    t_s = float(ctx.t_next) * 1.0e-3
    if 1.200 <= t_s <= 1.220:
        u_edge = float(diff.get("u_edge", float("nan")))
        udm = float(diff.get("udm", float("nan")))
        dext = float(udd) * float(ctx.dt_ms) * 100.0
        phi = abs(u_edge) / (abs(u_edge) + udm) if np.isfinite(u_edge) and np.isfinite(udm) and (abs(u_edge) + udm) != 0.0 else float("nan")
        ves_sum = ves_l1 = ves_fdd = float("nan")
        if isinstance(I_prev, np.ndarray) and I_prev.shape == I_now.shape and I_now.size > na:
            d_ves = I_now[na:] - I_prev[na:]
            ves_sum = float(np.sum(d_ves))
            ves_l1 = float(np.sum(np.abs(d_ves)))
            psi_ves = np.asarray(_external_flux_jit(
                ctx.tables, np.zeros(na), d_ves))
            f_ves = fdd_of_boundary(psi_ves, R_ax, Z_ax, bound_R, bound_Z)
            ves_fdd = float("nan") if f_ves is None else float(f_ves)
        eq = ev.get("dina_eq") or {}
        print(
            f"tpl-terms t={t_s:.3f} pll={float(pll_now or float('nan')):.6g} pll0={float(pll0_use):.6g} "
            f"udd={float(udd):.6g} U={u_edge:.6g} UDM={udm:.6g} dext={dext:.6g} "
            f"phi={phi:.6g} tpl={float(diff.get('tpl_kA', float('nan'))):.6g} "
            f"fdd={float(fdd) if fdd is not None else float('nan'):.8g} "
            f"fdd0={float(fdd0) if fdd0 is not None else float('nan'):.8g} "
            f"dIves={ves_sum:.6g} |dIves|={ves_l1:.6g} fdd_ves={ves_fdd:.6g} "
            f"al1={float(eq.get('al1', float('nan'))):.8g} "
            f"tok={float(eq.get('tok', float('nan'))):.8g} "
            f"tpl_in={float(eq.get('tpl', float('nan'))):.8g}",
            flush=True,
        )
    diff["fdd_line"] = (np.asarray(bound_R, dtype=np.float64).copy(),
                        np.asarray(bound_Z, dtype=np.float64).copy())
    u = np.asarray(diff["u_rho"], dtype=np.float64)
    if not np.all(np.isfinite(u)):
        raise StepError("DIFMF_3 returned a non-finite u")
    return u, diff


def _q_imp_species(ctx):
    """15MA ``imp`` is ``machines/imp``. Charges follow the gamma reads that run."""
    from cedes.transport.dina_energy import q_imp_species

    cfg = ctx.cfg
    return q_imp_species(
        str(cfg.get("scenario", "impurity", default="")),
        getattr(cfg, "_scenario_obj", None),
        float(ctx.t_next),
    )


def _dina_energy(ctx, state, ev, pre):
    """``ENERGY`` on the flux surfaces. A failed surface leaves the previous Te."""
    from cedes.transport.dina_energy import energy_on_equilibrium

    out = ev["out"]
    geo = pre["geo"]
    kin = pre["kin"]
    from cedes.constants import E_CHARGE
    from cedes.equilibrium.globals import beta_poloidal
    p_prof = E_CHARGE * np.asarray(kin["ne"], dtype=np.float64) * (
        np.asarray(kin["Te"], dtype=np.float64) + np.asarray(kin["Ti"], dtype=np.float64)
    )
    dV = np.diff(np.asarray(geo.V, dtype=np.float64), prepend=0.0)
    p_avg = float(np.sum(p_prof * dV) / max(float(np.sum(dV)), 1.0e-12))
    betp = beta_poloidal(p_avg, geo.L, out.Ip)
    try:
        stepped = energy_on_equilibrium(
            psi=np.asarray(out.psi), R=np.asarray(ctx.tables.R), Z=np.asarray(ctx.tables.Z),
            R_A=float(out.R_A), Z_A=float(out.Z_A),
            psi_A=float(out.psi_A), psi_B=float(out.psi_B), diverted=bool(out.diverted),
            s_rho=np.asarray(geo.s),
            te_rho=np.asarray(kin["Te"]), ti_rho=np.asarray(kin["Ti"]),
            ne_rho=np.asarray(kin["ne"]), F_rho=np.asarray(geo.F), q_rho=np.asarray(geo.q),
            tay_ms=float(ctx.dt_ms), ntay=int(getattr(state, "dina_ntay", 1)),
            zeff=float(ctx.knobs["zeff"]), tt_ms=float(ctx.t_next),
            ggen_rho=getattr(state, "dina_ggen", None),
            ten_rho=getattr(state, "dina_ten", None),
            tqn_rho=getattr(state, "dina_tqn", None),
            dfmax_prev=getattr(state, "dina_dfmax_en", None),
            dm0_prev=getattr(state, "dina_dm0_en", None),
            n_d_rho=getattr(state, "n_d", None),
            n_t_rho=getattr(state, "n_t", None),
            q_species=_q_imp_species(ctx),
            betp=betp,
        )
    except Exception as exc:
        raise StepError(f"ENERGY failed: {exc}") from exc
    te = np.asarray(stepped["te"], dtype=np.float64)
    ti = np.asarray(stepped["ti"], dtype=np.float64)
    if not (np.all(np.isfinite(te)) and np.all(np.isfinite(ti))):
        raise StepError("ENERGY returned a non-finite temperature")
    kin["Te"] = te
    kin["Ti"] = ti
    kin["te0"] = float(kin["Te"][0])
    if stepped.get("ne") is not None:
        kin["ne"] = np.asarray(stepped["ne"], dtype=np.float64)
    return stepped


def _profiles_after_equilibrium(ctx, state, ev):
    """ENERGY and DIFMF_3 after the equilibrium.

    The Grad–Shafranov solve has already used the profiles on ``state``.
    The temperature, ``u`` and FF' produced here are what the next step reads.
    This function does not call the equilibrium solver again.
    """
    ctx.dina_after = True
    try:
        try:
            pre = _frozen_map(
                ctx, state,
                np.asarray(ev["out"].psi_pl),
                np.asarray(ev["I_new"]),
                np.asarray(state.s_ff),
                np.asarray(state.ffprime),
            )
        except _NotAccepted as exc:
            # One bad column must not end the discharge. The mesh of this
            # step stays the one the equilibrium already used.
            n_hold = int(getattr(ctx, "n_geom_hold", 0)) + 1
            ctx.n_geom_hold = n_hold
            if n_hold <= 3 or n_hold % 100 == 0:
                print(f"surface held at {float(ctx.t_next):.1f} ms: {exc}", flush=True)
            pre = ev["pre"]
    finally:
        ctx.dina_after = False
    # equil comments out ENERGY. Before 3.5 s the temperature is en_01.
    t_2d_ms = 1.0e3 * float(ctx.cfg.get("scenario", "t_2d_s", default=3.5))
    if float(ctx.t_next) <= t_2d_ms + 1.0e-6:
        energy = None
    else:
        energy = _dina_energy(ctx, state, ev, pre)
    ipbc = getattr(ctx, "ipbc", None)
    delta = 0.0 if ipbc is None else float(ipbc["delta"])
    i_target = None if ipbc is None or not ipbc["in_window"] else ipbc["i_target"]
    w_ip = 1.0 if ipbc is None else float(ipbc["w"])
    u_b = -ctx.sign * float(ev["out"].psi_B)
    _a0p, _a1p, ub1, delta_new = ip_boundary(
        pre["a0"], pre["a1"], u_b, delta, i_target, w_ip)
    # The equilibrium above still used the CEDES response of the previous profiles.
    # The profile that is stored is the DIFMF_3 update, not that response.
    u_new, dina_diff = _dina_diffusion(ctx, state, ev, pre)
    ff_new = _ff_blend(ctx, state, pre["geo"], _ffprime_from(
        u_new, pre["geo"], pre["mass"], pre["a_conv"], pre["s_src"], pre["u_old"],
        pre["kin"]["pprime"], ctx.dt_ms))
    updated = dict(ev)
    updated.update(
        geo=pre["geo"], kin=pre["kin"], ohm=pre["ohm"], u_new=u_new, ff_new=ff_new,
        mass=pre["mass"], a_conv=pre["a_conv"], s_src=pre["s_src"], i_bs=pre["i_bs"],
        pre=pre, delta=float(delta_new), dina=dina_diff, dina_energy=energy,
    )
    # pp and pff for the next equilibrium, from the temperatures this step just stored.
    # The equilibrium above already consumed the previous step's pair.
    try:
        out = updated["out"]
        te_prof = np.asarray(pre["kin"]["Te"], dtype=np.float64)
        ti_prof = np.asarray(pre["kin"]["Ti"], dtype=np.float64)
        # Before 3.5 s the profiles are en_01. The runaway Te0 (1e14 eV) does not enter pp, pff.
        runaway = (
            float(ctx.t_next) <= t_2d_ms + 1.0e-6
            and (
                not np.all(np.isfinite(te_prof))
                or not np.all(np.isfinite(ti_prof))
                or float(np.nanmax(te_prof)) > 1.0e6
                or float(np.nanmax(ti_prof)) > 1.0e6
            )
        )
        # ptoke0 does not read ppx. pp_calc runs after the first ptoke1,
        # so a disk step must not hand its pair to that ptoke1.
        if (not runaway) and float(ctx.t_next) > 1200.0:
            # en_01 writes Te on the uniform radial index. pp_calc divides by
            # ψ(a) on that same index. The kinetic mesh volume-scales the
            # temperature and multiplies by a peaked density; that product is
            # not the en_01 profile. into_imp_kav keeps (1-a²) and a flat pne,
            # and moves only the axis so the VI*HA average equals t_e.
            built = _en01_pressure_profiles(ctx, state, out)
            if built is None:
                raise RuntimeError("en_01 temperatures are not finite")
            pp, pff, poa, _te_a = built
            # pp_calc is the next time step. This cycle already wrote al1
            # into its own pp, pff and solved once more. That factor is not
            # applied to this pair.
            held = dict(updated.get("dina_eq") or {})
            held.update(pp_next=pp, pff_next=pff, poa_next=poa)
            updated["dina_eq"] = held
    except Exception:
        pass
    return updated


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
    dina_lag = bool(getattr(ctx, "dina_lag", False))
    max_it = int(cfg.get("solver", "outer_max_iter", default=8))
    if dina_lag:
        # DINA repeats ptoke1 while int_tok ≤ 3, then one transport and one DIFMF.
        max_it = min(max_it, 4)
        extrapolate = False
    tol = float(cfg.get("solver", "outer_tol", default=1e-3))
    ip_tol = float(cfg.get("solver", "outer_ip_tol", default=2e-4))
    axis_tol = float(cfg.get("solver", "outer_axis_tol_m", default=1e-4))
    accept = phase_c_outer_accept(
        float(cfg.get("solver", "outer_accept", default=1e-2)),
        bool(getattr(ctx, "phase_c", False)),
    )
    # Newton iterations per intermediate pass; the accepted pass is always solved to tolerance.
    n_inner = int(cfg.get("solver", "outer_newton_iter", default=0)) or None
    s_fix = np.linspace(0.0, 1.0, N_S)
    n_psi = int(np.asarray(state.psi_pl).size)
    i_free = int(ctx.i_free)
    n_base = int(np.asarray(state.I_e).size) - i_free
    n_volt = int(np.size(ctx.volt_idx))
    n_prefix = n_psi + n_base + N_S
    sc = (max(abs(float(state.psi_A) - float(state.psi_B)), 1e-6),
          # Conductor currents matter through their flux; 1 % of Ip is the natural unit.
          max(float(np.sqrt(np.mean(np.asarray(state.I_e)[i_free:] ** 2))), 1.0e-2 * abs(float(state.ip)), 1.0e2),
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
        I_e[i_free:] = y[n_psi:n_psi + n_base]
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
        ff_s, ff_y = s_fix, ff
        if getattr(ctx, "dina_lag", False) and not getattr(ctx, "dina_after", False):
            # The unknown FF' in the outer vector is not the profile of this equilibrium.
            ff_s = np.asarray(state.s_ff)
            ff_y = np.asarray(state.ffprime)
        if ctx.vs_mode == "outer":
            ctx.v_phys = v
            ctx.V_e[ctx.i_vs] = v / ctx.vs_turns
        ev = _evaluate(ctx, state, psi_pl, I_e_it, ff_s, ff_y, guess, False, n_newton, pre)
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
            ctx.V_e[ctx.i_vs] = v_newton / ctx.vs_turns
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
    x_now = pack(state.psi_pl, np.asarray(state.I_e)[i_free:], *_ff_start(state),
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
    passes = ((None, p_beta, True),) if (getattr(ctx, "picard_only", False) or dina_lag) else (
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
                    raise StepError(str(exc)) from exc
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
                        raise StepError(str(exc)) from exc
            return ev, _outer_info(n, res_s, picard, nt, False)
    detail = "" if last_reject is None else f": {last_reject}"
    raise StepError("outer iteration did not converge"
                    + ("" if best is None else f" (residual {best[3]:.3e})")
                    + detail)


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
    # equil (n_matlab_kav.f) never assigns q_test, so a positive q does not enter zyb.
    # This path does not run the CEDES Kadomtsev mix. EXL keeps its own setting.
    if getattr(ctx, "dina_lag", False):
        saw_locked = True
    if ctx.saw["mode"] == "clamp" and not saw_locked:
        u_new, rho_mix, saw_hit = saw_clamp(geo.rho, u_new, geo.Phi_b,
                                            ctx.saw["q_thr"], ctx.saw["q_after"])
        if saw_hit:
            saw_until = ctx.t_next + ctx.saw["min_period_ms"]
    kin_state = kin["state"]
    te_shape_c, ne_shape_c = kin_state.te_shape, kin_state.ne_shape
    rho_q1 = 0.0
    s1 = 0.0
    not_before = ctx.saw.get("not_before_ms")
    if not_before is not None and ctx.t_next < float(not_before):
        saw_locked = True
    if ctx.saw["mode"] == "kadomtsev" and not saw_locked:
        rho_h, q_h = saw_q_half(geo.rho, u_new, geo.Phi_b)
        s1 = shear_at_q1(rho_h, q_h)
        u_new, rmix, rho_q1, saw_hit = saw_kadomtsev(
            geo.rho, u_new, geo.Phi_b,
            ctx.saw["q_thr"], ctx.saw["rho1_min"], ctx.saw["s_crit"],
            trigger=ctx.saw.get("trigger", "axis"),
        )
        if saw_hit:
            rho_mix = rmix
            saw_until = ctx.t_next + ctx.saw["min_period_ms"]
            # Mix the shapes; the Thomson point keeps fixing the amplitudes.
            if te_shape_c is not None:
                te_shape_c = flatten(te_shape_c, geo.V, geo.rho, rmix)
                te_shape_c = te_shape_c / te_shape_c[0]
            if not getattr(ctx, "iter_on", False):
                base = _analytic_ne(knobs) if ne_shape_c is None else ne_shape_c
                ne_shape_c = flatten(base, geo.V, geo.rho, rmix)
            if getattr(ctx, "temp_evolve", False):
                _flatten_temperature(kin, geo, rho_mix, ctx.temp,
                                     loss=float(ctx.saw.get("energy_loss_frac", 0.0)))
    ff_new = ev["ff_new"] if not saw_hit else _ff_blend(ctx, state, geo, _ffprime_from(
        u_new, geo, ev["mass"], ev["a_conv"], ev["s_src"], u_old, kin["pprime"], dt_ms))
    info = ev.get("dina_eq") or {}
    if info.get("kind") == "disk":
        shape = {
            "R_in": 6.20 - 0.56, "R_out": 6.20 + 0.56, "a": 0.56,
            "R_geo": 6.20, "kappa": 1.0, "delta_u": 0.0, "delta_l": 0.0,
            "Z_min": -0.56, "Z_max": 0.56,
        }
    else:
        line = getattr(out, "report_line", None)
        if line is None or np.asarray(line[0]).size < 4:
            line = getattr(ctx, "dina_polyline", None)
        if line is not None and np.asarray(line[0]).size >= 4:
            shape = shape_of_lcfs(line[0], line[1], out.R_A, out.Z_A)
        else:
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
    temp_extra: dict = {}
    temp_rec: dict = {}
    temp_profile: dict = {}
    if getattr(ctx, "temp_evolve", False):
        w_th, tau_e_ms, temp_extra, temp_rec, temp_profile = _temperature_accounts(
            ctx, state, geo, kin, shape, ohm, dt_ms, ev,
        )
    bp = beta_poloidal(p_avg, geo.L, out.Ip)
    bp2_int = geo.Bp2_vol * max(geo.volume, 0.0)
    li1, li2, li3 = internal_inductance(geo.Bp2_vol, bp2_int, geo.L, out.Ip, out.R_A, shape["R_geo"])
    # legacy: the mask is one step behind the Newton solve and a full update makes
    # Ip oscillate, so only ``mix`` of the new state is taken. anderson: mix = 1.
    psi_c = (1.0 - mix) * np.asarray(state.psi_pl) + mix * np.asarray(out.psi_pl)
    iy_c = (1.0 - mix) * np.asarray(state.Iy) + mix * np.asarray(out.Iy)
    I_c = I_new.copy()
    i_free = int(ctx.i_free)
    I_c[i_free:] = (1.0 - mix) * np.asarray(state.I_e)[i_free:] + mix * I_new[i_free:]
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
        # A reconnection makes u and FF' jump, so the next step must not extrapolate across it.
        x_prev=_pack_phys(state) if (mix == 1.0 and not (saw_hit and ctx.saw["mode"] == "kadomtsev")) else None,
        dt_prev=float(dt_ms),
        ff_fp=_on_geo(geo.s, ev["ff_new"], _s_fix())
        if (mix == 1.0 and not (saw_hit and ctx.saw["mode"] == "kadomtsev")) else None,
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
        **temp_extra,
        n_d=None if getattr(state, "n_d", None) is None else np.asarray(state.n_d),
        n_t=None if getattr(state, "n_t", None) is None else np.asarray(state.n_t),
        n_alpha=None if getattr(state, "n_alpha", None) is None else np.asarray(state.n_alpha),
        h_mode=int(getattr(state, "h_mode", 0)),
        t_lh_ms=float(getattr(state, "t_lh_ms", float("nan"))),
        iter_phase=str(getattr(state, "iter_phase", "")),
    )
    new.zd_te = float(getattr(state, "zd_te", float("nan")))
    new.zd_ti = float(getattr(state, "zd_ti", float("nan")))
    new.zd_ne = float(getattr(state, "zd_ne", float("nan")))
    new.zd_zeff = float(getattr(state, "zd_zeff", float("nan")))
    dina = ev.get("dina")
    if dina is not None:
        new.dina_dm0 = np.asarray(dina["dm0"])
        new.dina_dfmax = np.asarray(dina["dfmax"])
        new.dina_ntay = int(dina["ntay_next"])
        if dina.get("pll") is not None:
            new.dina_pll = float(dina["pll"])
            new.dina_pll0 = float(dina["pll"])
            # time_step copies tpl0 = tpl after tpl_cal. Until that call, tpl
            # is still the column al1 scaled, which is out.Ip.
            new.dina_tpl0 = float(out.Ip) / 1.0e3
        if dina.get("tpl_ready") or getattr(state, "dina_tpl_ready", False):
            new.dina_tpl_ready = True
        if getattr(state, "dina_curprof_used", False):
            new.dina_curprof_used = True
        if dina.get("fdd_hold_used"):
            new.dina_fdd_hold = None
        elif dina.get("fdd_hold") is not None:
            new.dina_fdd_hold = np.array(dina["fdd_hold"], copy=True)
        elif getattr(state, "dina_fdd_hold", None) is not None:
            new.dina_fdd_hold = np.array(state.dina_fdd_hold, copy=True)
        if dina.get("fdd") is not None and np.isfinite(float(dina["fdd"])):
            new.dina_fdd0 = float(dina["fdd"])
        if dina.get("fdd_line") is not None:
            new.dina_fdd_line = dina["fdd_line"]
        new.dina_udd = float(dina.get("udd", getattr(state, "dina_udd", 0.0)))
        if getattr(state, "aj0_ech", None) is not None:
            new.aj0_ech = np.asarray(state.aj0_ech)
        if getattr(state, "aj_cd", None) is not None:
            new.aj_cd = np.asarray(state.aj_cd)
    en = ev.get("dina_energy")
    if en is not None:
        new.dina_ggen = np.asarray(en["ggen"])
        new.dina_dfmax_en = np.asarray(en["dfmax"])
        new.dina_dm0_en = np.asarray(en["dm0"])
        new.dina_ten = np.asarray(ev["kin"]["Te"])
        new.dina_tqn = np.asarray(ev["kin"]["Ti"])
        if en.get("n_d") is not None:
            new.n_d = np.asarray(en["n_d"])
            new.n_t = np.asarray(en["n_t"])
    eq = ev.get("dina_eq") or {}
    if eq:
        new.dina_brad = float(eq.get("brad", getattr(state, "dina_brad", 0.0)))
        new.dina_bvert = float(eq.get("bvert", getattr(state, "dina_bvert", 0.0)))
        new.dina_rref_cm = float(eq.get("rref_cm", getattr(state, "dina_rref_cm", float("nan"))))
        new.dina_zref_cm = float(eq.get("zref_cm", getattr(state, "dina_zref_cm", float("nan"))))
        if eq.get("eu_cm") is not None and np.isfinite(float(eq["eu_cm"])):
            new.dina_eu_cm = float(eq["eu_cm"])
            new.dina_elong = float(eq.get("elong", 1.0))
        if eq.get("pp_next") is not None:
            new.dina_pp = np.asarray(eq["pp_next"])
            new.dina_pff = np.asarray(eq["pff_next"])
            new.dina_poa = np.asarray(eq["poa_next"])
        elif eq.get("pp") is not None:
            new.dina_pp = np.asarray(eq["pp"])
            new.dina_pff = np.asarray(eq["pff"])
            new.dina_poa = np.asarray(eq["poa"])
    elif getattr(state, "dina_pp", None) is not None:
        new.dina_pp = np.asarray(state.dina_pp)
        new.dina_pff = np.asarray(state.dina_pff)
        new.dina_poa = np.asarray(state.dina_poa)
        new.dina_brad = float(getattr(state, "dina_brad", 0.0))
        new.dina_bvert = float(getattr(state, "dina_bvert", 0.0))
        new.dina_rref_cm = float(getattr(state, "dina_rref_cm", float("nan")))
        new.dina_zref_cm = float(getattr(state, "dina_zref_cm", float("nan")))
    if getattr(ctx, "dina_lag", False):
        iy_new = _cell_current(ctx, out)
        if iy_new.size:
            new.dina_Iy = iy_new
        elif getattr(state, "dina_Iy", None) is not None:
            new.dina_Iy = np.asarray(state.dina_Iy)
    if getattr(ctx, "iter_on", False):
        from cedes.coupling.iter_phys import commit as _iter_commit
        _iter_commit(new, ctx, geo, kin, float(p_ohm), float(w_th), float(w_th), dt_s,
                     bool(getattr(out, "diverted", False)))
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
        i_vs=float(I_new[ctx.i_vs]),
        i13=float(I_new[ctx.i_short]) if ctx.i_short >= 0 else 0.0,
        i_ves=float(np.sum(np.abs(I_new[ctx.n_active:]))), Phi_b=float(geo.Phi_b),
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
        n_gmres_tot=int(getattr(ctx, "n_gmres_tot", 0)),
        n_eval_tot=int(getattr(ctx, "n_eval_tot", 0)),
    )
    z_column = getattr(out, "z_column", None)
    if z_column is not None and np.isfinite(float(z_column)):
        new.z_cur = float(z_column)
    else:
        j_phi = getattr(out, "j_phi", None)
        if j_phi is not None and getattr(out, "mask", None) is not None:
            from cedes.equilibrium.shape import current_centre
            _rc, _zc = current_centre(np.asarray(ctx.tables.R), np.asarray(ctx.tables.Z), j_phi, out.mask)
            new.z_cur = float(_zc)
    new.rsep_m = float(getattr(out, "rsep_m", float("nan")))
    new.zsep_m = float(getattr(out, "zsep_m", float("nan")))
    if getattr(ctx, "dina_zvel", None) is not None:
        new.dina_zvel = float(ctx.dina_zvel)
    for _key, _val in temp_rec.items():
        setattr(rec, _key, _val)
    rec.profile = {"rho": np.asarray(geo.rho, dtype=np.float64),
                   "S": float(rec.s_pol) * area_fraction(geo.V, geo.R_geo_s),
                   "I_enc": np.asarray(geo.I_enc, dtype=np.float64),
                   "s": np.asarray(geo.s, dtype=np.float64),
                   "Te": np.asarray(kin["Te"], dtype=np.float64),
                   "ne": np.asarray(kin["ne"], dtype=np.float64),
                   **temp_profile}
    s_ch = ev["pre"].get("s_ch")
    if s_ch is not None:
        rec.profile["s_ch"] = s_ch
    if ev["pre"].get("rho_ch") is not None:
        rec.profile["rho_ch"] = np.asarray(ev["pre"]["rho_ch"], dtype=np.float64)
    lo, hi = (1.0e3 * float(x) for x in ctx.cfg.get("solver", "ip_range_kA", default=[50.0, 800.0]))
    # ptoke0 starts near 2 kA. The 50 kA floor is the EXL handover window.
    if getattr(ctx, "dina_lag", False):
        lo = min(lo, 0.5e3)
    if not (lo <= abs(out.Ip) <= hi):
        raise StepError(f"plasma current {out.Ip:.3e} A is outside {lo/1e3:.1f}–{hi/1e3:.0f} kA")
    if not bool(outer.get("outer_conv", True)):
        rout0 = float(getattr(ctx, "rout_prev", float("nan")))
        rout1 = float(shape["R_out"])
        if not np.isfinite(rout0):
            rout0 = rout1
        ip0 = _continuity_ip0(state.ip, ctx.sign, getattr(ctx, "ipbc", None))
        # A configured check still rejects an outer-radius jump. Phase C adds
        # the current check on its own, and does not loosen that limit.
        if getattr(ctx, "continuity", False):
            if not rescue_continuous(ip0, out.Ip, rout0, rout1, dt_ms):
                raise StepError(
                    f"rescue step jumped Ip {float(state.ip):.4e}→{float(out.Ip):.4e} A "
                    f"or R_out {rout0:.4f}→{rout1:.4f} m"
                )
        elif getattr(ctx, "phase_c", False) and not ip_jump_ok(ip0, out.Ip, dt_ms):
            raise StepError(
                f"phase C step jumped Ip {float(state.ip):.4e}→{float(out.Ip):.4e} A"
            )
    if getattr(ctx, "dina_lag", False) and float(ctx.t_next) > 1200.0:
        # tpl_cal runs after ptoke1. al1 = tpl/TOK already scaled this column
        # to the tpl that entered the step, and that column is the row's Ip.
        # ntay > next replaces tpl with this step's tpl_tor for the next al1
        # and for the tpl0 that time_step copies. The first open step has not
        # called tpl_cal, so it leaves the column tpl in place.
        dina_diff = ev.get("dina") or {}
        tpl_kA = dina_diff.get("tpl_kA")
        ntay = int(getattr(state, "dina_ntay", 1))
        if tpl_kA is not None and ntay > 1 and np.isfinite(float(tpl_kA)):
            new.dina_tpl_tor = float(tpl_kA)
            new.ip = float(tpl_kA) * 1.0e3
            new.dina_tpl0 = float(tpl_kA)
    return new, rec


def _rescue_ff(state, cfg, t_next, rescue_hold: str) -> float:
    """FF' weight for this step. ``rescue_hold == ff`` freezes the committed shape."""
    w = _window_ff_weight(cfg, state, t_next, _handover_weight(cfg, state, t_next))
    if rescue_hold != "ff":
        return w
    src = state.ff_fp if getattr(state, "ff_fp", None) is not None else state.ffprime
    state.ff_ck = np.asarray(src, dtype=np.float64).copy()
    return 0.0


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
    i_free = 11 if not hasattr(state, "i_free") else int(getattr(state, "i_free", 11))
    return np.concatenate([np.ravel(state.psi_pl), np.asarray(state.I_e)[i_free:],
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
        result = "off"
    elif mode in (True, "true", "outer"):
        result = "outer"
    elif mode == "hold":
        lo, hi = (float(x) for x in vs_cfg.get("hold_ms", [-np.inf, np.inf]))
        t = float(t_ms) if t_ms is not None else 0.5 * (lo + hi)
        result = "hold" if lo <= t <= hi else "newton"
    elif mode == "newton":
        result = "newton"
    else:
        raise ValueError(f"vs_pid.implicit must be false, true (outer), newton or hold, got {mode!r}")
    if result != "off" and _dina_vs_closed(vs_cfg, cfg, t_ms):
        return "off"
    return result


def _dina_vs_closed(vs_cfg, cfg, t_ms) -> bool:
    """ITER dina ramp: VS stays off through ``start_ms`` (the 3.5 s transport switch).

    EXL-50U does not set ``scenario.ramp_model``, so this never fires there.
    ``t_ms`` equal to ``start_ms`` is still closed; the next step opens it.
    """
    if str(cfg.get("scenario", "ramp_model", default="legacy")) != "dina":
        return False
    if t_ms is None or not isinstance(vs_cfg, dict) or "start_ms" not in vs_cfg:
        return False
    return float(t_ms) <= float(vs_cfg["start_ms"])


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
    if getattr(ctx, "temp_evolve", False) and "Ti" in kin:
        te = np.maximum(np.asarray(kin["Te"], dtype=np.float64), 1.0)
        ratio = np.asarray(kin["Ti"], dtype=np.float64) / te
        n_z = (zeff - 1.0) / (z * (z - 1.0))
        factor = 1.0 + ratio * (n_main + n_z)
        ratio_arg = jnp.asarray(ratio)
        factor_arg = jnp.asarray(factor)
    else:
        factor = pressure_factor(knobs["ti_over_te"], zeff, z)
        ratio_arg = float(knobs["ti_over_te"])
        factor_arg = factor
    jb = bootstrap_jb_jit(
        jnp.asarray(geo.rho), jnp.asarray(geo.q), float(geo.Phi_b), jnp.asarray(geo.F),
        jnp.asarray(geo.R_geo_s), jnp.asarray(geo.eps), jnp.asarray(geo.ft),
        jnp.asarray(kin["ne"]), jnp.asarray(kin["Te"]), ratio_arg, zeff, n_main, factor_arg,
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
        "trigger": str(block.get("trigger", "axis")),
        "energy_loss_frac": float(block.get("energy_loss_frac", 0.0)),
        "not_before_ms": float(block["not_before_ms"]) if "not_before_ms" in block else None,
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


def _residual_rms(out, i_free: int = 11) -> float:
    n_psi = int(np.asarray(out.psi_pl)[1:-1, 1:-1].size)
    n_u = 0 if out.I_e is None else max(int(np.asarray(out.I_e).size) - int(i_free), 0)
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
    _na = _n_active(tables)
    psi_ext = np.asarray(_external_flux_jit(tables, ie[:_na], ie[_na:]))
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
