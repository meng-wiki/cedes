"""One implicit step: kinetic profiles, current diffusion, free-boundary equilibrium."""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from cedes.constants import TWOPI
from cedes.cde.solver import (
    dirichlet_u, edge_flux, ffprime_nodes_jit, half_fluxes, linear_response_jit,
)
from cedes.equilibrium.boundary import lcfs_and_mask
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


_sigma = jax.jit(sauter_sigma, static_argnames=("kind",))


def _locate(psi, tables, sign_ip):
    has, R_A, Z_A, psi_A, xpts, valid = find_critical(
        psi, tables.R, tables.Z, tables.inside_limiter, sign_ip,
        x_search_region=tables.x_search_region,
    )
    psi_B, diverted, mask, psiN = lcfs_and_mask(
        psi, tables.R, tables.Z, tables.inside_limiter, tables.limiter_samples,
        has, R_A, Z_A, psi_A, xpts, valid, sign_ip,
    )
    return has, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN


_locate_jit = jax.jit(_locate)


def _reduced_resistance(R_phys, turns):
    from cedes.circuits import reduced_resistance
    return reduced_resistance(R_phys, turns)


def advance(state, tables, solver, experiment, ts, cfg, R_phys, dt_ms: float, extrapolate: bool = True):
    """Advance ``state`` by ``dt_ms``. Returns the new state and a record."""
    from cedes.control.vs_pid import vs_voltage
    from cedes.transport.ts import sample_ts

    sign = float(state.sign_ip)
    I_e = np.asarray(state.I_e, dtype=np.float64).copy()
    t_next = float(state.t_ms) + float(dt_ms)
    v_phys, pid = vs_voltage(state.pid, state.Z_A, t_next, dt_ms, cfg.get("vs_pid", default={}) or {})
    turns = experiment.turns
    I_known = experiment.coils_at(t_next)
    V_e = np.zeros_like(I_e)
    V_e[11] = v_phys / max(float(turns[11]), 1.0)
    R_e = _reduced_resistance(R_phys, turns)
    known = np.arange(0, 11, dtype=np.int32)
    unknown = np.arange(11, I_e.size, dtype=np.int32)
    psi_ext = np.asarray(external_flux(tables, I_e[:13], I_e[13:]))
    psi = np.asarray(state.psi_pl) + psi_ext
    loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, sign))
    has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN = loc
    if not bool(has):
        raise StepError("no magnetic axis at the start of the step")
    ff_s, ff_y = np.asarray(state.s_ff), np.asarray(state.ffprime)
    n_geo_max = int(cfg.get("solver", "geo_max_iter", default=3))
    ip_tol = float(cfg.get("solver", "geo_ip_tol", default=1e-4))
    axis_tol = float(cfg.get("solver", "geo_axis_tol_m", default=1e-4))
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
    ip_exp_now = float("nan")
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
    from cedes.config import require_alpha, require_beta
    alpha_te = require_alpha(knobs["alpha_te"], "alpha_te")
    require_alpha(knobs["alpha_ne"], "alpha_ne")
    beta_te = require_beta(knobs["beta_te"], "beta_te")
    ohmic = knobs["te_shape"] == "ohmic"
    f_start = state.te_shape
    if ohmic and f_start is None:
        f_start = _analytic_shape(alpha_te, beta_te)
    kin_state = KineticState(alpha_te, beta_te, state.te0, state.ne0, state.r0, state.t0_ms,
                             te_shape=f_start)
    last = None
    geo = None
    n_done = 0
    psi_guess = np.asarray(state.psi_pl)
    psi_prev_g = np.asarray(state.psi_pl_prev if extrapolate else state.psi_pl)
    iy_guess = np.asarray(state.Iy)
    iy_prev_g = np.asarray(state.Iy_prev if extrapolate else state.Iy)
    I_guess = I_e
    lam_guess = float(state.lam)
    for m in range(n_geo_max):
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
        kin_in = kin_state
        kin = kinetic_at(
            geo.rho, geo.s, t_next, ts_pt, knobs, geo, float(psi_A), float(psi_B), sign,
            kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
        )
        sigma = _sigma_of(kin, geo, knobs, coeff, cfg)
        ni_enc = None
        if i_ni != 0.0:
            ni_enc = enclosed_ni(geo.rho, i_ni, spec.rho0, spec.width)
        ohm = ohmic_shape(geo, kin["ne"], sigma, knobs["chi_c"], knobs["f_rad"], ni_enc)
        if ohmic:
            # σ above used the shape of the previous step; re-anchor on the new one.
            f_new = relax(f_start, normalised(ohm.theta), dt_ms, knobs["te_shape_tau_ms"])
            kin_in = replace(kin_in, te_shape=f_new)
            kin = kinetic_at(
                geo.rho, geo.s, t_next, ts_pt, knobs, geo, float(psi_A), float(psi_B), sign,
                kin_in, (state.s_ck, state.pprime_ck), inside, rho_ts,
            )
            sigma = _sigma_of(kin, geo, knobs, coeff, cfg)
        kin_state = kin["state"]
        C = 2.0 * sigma * geo.rho * geo.Phi_b / np.maximum(geo.F ** 2, 1e-8)
        beta_cde = ((geo.Phi_b - state.Phi_b) / max(dt_ms * 1e-3, 1e-6)) / (2.0 * max(state.Phi_b, 1e-12))
        u_old = np.asarray(state.u, dtype=np.float64)
        s_src = np.zeros_like(u_old)
        if i_ni != 0.0:
            s_src = gaussian_source(geo.rho, geo.F, i_ni, spec.rho0, spec.width)
        a0, a1, w0, w1, mass, a_conv = linear_response_jit(
            jnp.asarray(C), jnp.asarray(geo.K_half), float(geo.F[-1]),
            jnp.asarray(geo.rho), jnp.asarray(u_old), float(dt_ms * 1e-3),
            float(beta_cde), jnp.asarray(s_src),
        )
        a0, a1, w0, w1, mass, a_conv = map(np.asarray, (a0, a1, w0, w1, mass, a_conv))
        if m == 0:
            ff = ff_y
            s_ff = ff_s
        else:
            ub_now = -sign * float(psi_B)
            u_now = np.asarray(dirichlet_u(jnp.asarray(w0), jnp.asarray(w1), ub_now))
            q_half = np.asarray(half_fluxes(jnp.asarray(geo.K_half), jnp.asarray(u_now), geo.h))
            q_edge = float(edge_flux(
                jnp.asarray(mass), jnp.asarray(geo.K_half), jnp.asarray(u_now),
                jnp.asarray(u_old), jnp.asarray(a_conv), jnp.asarray(s_src),
                float(dt_ms * 1e-3), geo.h,
            ))
            ff_new = np.asarray(ffprime_nodes_jit(
                jnp.asarray(geo.F), jnp.asarray(q_half), q_edge, jnp.asarray(geo.V),
                jnp.asarray(geo.inv_r2), jnp.asarray(resample_p(kin["pprime"], geo.s, geo.s)),
                jnp.asarray(geo.s),
            ))
            # Full replacement of FF' moves the free boundary by centimetres and
            # the next iteration jumps the other way. The fixed point is unchanged
            # by this relaxation; only the path to it is damped.
            ff_old = np.asarray(_on_geo(ff_s, ff_y, geo.s))
            ff = ff_old + 0.5 * (ff_new - ff_old)
            s_ff = geo.s
        # FF' is lagged by one time step. Updating it inside the geometry loop
        # makes λ and the magnetic axis oscillate by centimetres.
        ff_for_gs = _on_geo(np.asarray(state.s_ff), np.asarray(state.ffprime), geo.s)
        prof = make_profile(geo.s, kin["pprime"], ff_for_gs, _ip_scale(state), state.F_edge)
        out = solve_coupled(
            tables, prof,
            psi_pl=psi_guess, psi_pl_prev=psi_prev_g, lam=lam_guess,
            I_e=I_guess, I_known_next=I_known, V_e=V_e, R_e=R_e,
            Iy=iy_guess, Iy_prev=iy_prev_g,
            idx_known=known, idx_unknown=unknown, dt=dt_ms * 1e-3,
            a0=float(a0), a1=float(a1), sign_ip=sign, n_circ=13,
            boundary={
                "R_A": float(R_A), "Z_A": float(Z_A),
                "psi_A": float(psi_A), "psi_B": float(psi_B),
                "mask": np.asarray(mask),
                "diverted": np.asarray(diverted),
                "x_pts": np.zeros((4, 3), dtype=np.float64),
            },
            max_iter=int(cfg.get("solver", "newton_max_iter", default=8)),
            tol=float(cfg.get("solver", "tol", default=1e-8)),
            restart=int(cfg.get("solver", "gmres_restart", default=40)),
            R_ref=float(R_A), solver=solver,
        )
        rms = _residual_rms(out)
        # The separatrix is discontinuous, so the inexact Newton often stalls
        # near ||F||/sqrt(n) ~ 1e-5. Strict convergence is 1e-8; a stall at or
        # below 2.5e-5 is still a usable step (one boundary cell of flux).
        acceptable = out.has_axis and np.isfinite(out.Ip) and (out.converged or rms <= 2.5e-5)
        if not acceptable:
            if last is None:
                if extrapolate:
                    return advance(
                        state, tables, solver, experiment, ts, cfg, R_phys, dt_ms,
                        extrapolate=False,
                    )
                raise StepError(
                    f"equilibrium did not converge (resid {out.resid:.3e}, "
                    f"rms {rms:.3e}, Ip {out.Ip:.4e}, lam {out.lam:.4f}, n {out.n_newton})"
                )
            break
        if abs(out.lam - 1.0) > 0.2:
            raise StepError(f"current multiplier λ={out.lam:.3f} left the trusted range")
        psi = out.psi
        loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, sign))
        has, R_A2, Z_A2, psi_A, psi_B, diverted, mask, _psiN = loc
        shift = float(np.hypot(float(R_A2) - float(R_A), float(Z_A2) - float(Z_A)))
        R_A, Z_A = float(R_A2), float(Z_A2)
        ip_err = abs(out.Ip - out.Ip_1d) / max(abs(out.Ip), 1.0)
        last = (out, geo, kin, a0, a1, w0, w1, mass, a_conv, C, beta_cde, sigma, ff, shift, ip_err, ohm, s_src)
        n_done = m + 1
        if ip_err < ip_tol and shift < axis_tol:
            break
        ff_s, ff_y = geo.s, ff
        # The next geometry iteration starts at this root. Extrapolating again
        # from the beginning of the time step walks off the fixed point.
        psi_guess = np.asarray(out.psi_pl)
        psi_prev_g = psi_guess
        iy_guess = np.asarray(out.Iy)
        iy_prev_g = iy_guess
        I_guess = np.asarray(out.I_e if out.I_e is not None else I_guess)
        lam_guess = float(out.lam)
    if last is None:
        raise StepError("geometry loop produced no result")
    out, geo, kin, a0, a1, w0, w1, mass, a_conv, C, beta_cde, sigma, ff, shift, ip_err, ohm, s_src = last
    # Commit the diffusion solution on the last geometry.
    ub = -sign * float(out.psi_B)
    u_new = np.asarray(dirichlet_u(jnp.asarray(w0), jnp.asarray(w1), ub))
    q_half = np.asarray(half_fluxes(jnp.asarray(geo.K_half), jnp.asarray(u_new), geo.h))
    q_edge = float(edge_flux(
        jnp.asarray(mass), jnp.asarray(geo.K_half), jnp.asarray(u_new),
        jnp.asarray(state.u), jnp.asarray(a_conv), jnp.asarray(s_src),
        float(dt_ms * 1e-3), geo.h,
    ))
    ff_new = np.asarray(ffprime_nodes_jit(
        jnp.asarray(geo.F), jnp.asarray(q_half), q_edge, jnp.asarray(geo.V),
        jnp.asarray(geo.inv_r2), jnp.asarray(kin["pprime"]), jnp.asarray(geo.s),
    ))
    I_new = np.asarray(out.I_e if out.I_e is not None else I_e)
    # Known circuits are prescribed; the Newton already enforces that.
    I_new = I_new.copy()
    I_new[:11] = I_known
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
    dt_s = dt_ms * 1e-3
    vloop = TWOPI * (u_new[-1] - float(state.u[-1])) / dt_s
    dI = np.diff(geo.I_enc, prepend=0.0)
    p_ohm = float(np.sum(TWOPI * (u_new - np.asarray(state.u)) / dt_s * dI))
    # The mask is one step behind the Newton solve. Taking the full update
    # makes Ip oscillate and grow. Blending leaves the same fixed point and
    # damps that lag.
    mix = float(cfg.get("solver", "commit_mix", default=0.25))
    psi_c = (1.0 - mix) * np.asarray(state.psi_pl) + mix * np.asarray(out.psi_pl)
    iy_c = (1.0 - mix) * np.asarray(state.Iy) + mix * np.asarray(out.Iy)
    I_c = I_new.copy()
    I_c[11:] = (1.0 - mix) * np.asarray(state.I_e)[11:] + mix * I_new[11:]
    ff_old = np.asarray(_on_geo(state.s_ff, state.ffprime, geo.s))
    ff_c = ff_old + mix * (ff_new - ff_old)
    new = type(state)(
        t_ms=t_next, psi_pl=psi_c, psi_pl_prev=np.asarray(state.psi_pl),
        I_e=I_c, Iy=iy_c, Iy_prev=np.asarray(state.Iy), lam=float(out.lam),
        u=u_new, Phi_b=float(geo.Phi_b), s_ff=np.asarray(geo.s), ffprime=ff_c,
        s_ck=state.s_ck, pprime_ck=state.pprime_ck, pid=pid,
        alpha_te=kin_state.alpha_te, beta_te=kin_state.beta_te,
        te0=float(kin["te0"]), ne0=float(kin["ne0"]), r0=state.r0, t0_ms=state.t0_ms,
        R_A=float(out.R_A), Z_A=float(out.Z_A), psi_A=float(out.psi_A), psi_B=float(out.psi_B),
        sign_ip=sign, F_edge=state.F_edge, ip=float(out.Ip),
        yaml_text=state.yaml_text, table_hash=state.table_hash,
        te_shape=kin_state.te_shape,
        fit_x=float("nan") if fit_st is None else fit_st.x,
        fit_err=0.0 if fit_st is None else fit_st.e_f,
    )
    rec = StepRecord(
        t_ms=t_next, Ip=float(out.Ip), Ip_1d=float(out.Ip_1d), lam=float(out.lam),
        R_A=float(out.R_A), Z_A=float(out.Z_A), R_in=shape["R_in"], R_out=shape["R_out"],
        a=shape["a"], kappa=shape["kappa"], delta_u=shape["delta_u"], delta_l=shape["delta_l"],
        volume=float(geo.volume), beta_p=bp, li1=li1, li2=li2, li3=li3,
        q0=float(geo.q0), q95=float(geo.q95), te0=float(kin["te0"]), ne0=float(kin["ne0"]),
        rho_ts=float(kin["rho_ts"]), te_ts=float(kin["Te_ts"]), ne_ts=float(kin["ne_ts"]),
        te_target=float(kin["te_target"]), ne_target=float(kin["ne_target"]),
        vloop=float(vloop), p_ohm=p_ohm, v_vs=float(v_phys),
        i_vs=float(I_new[11]), i13=float(I_new[12]),
        i_ves=float(np.sum(np.abs(I_new[13:]))), Phi_b=float(geo.Phi_b),
        n_newton=int(out.n_newton), n_gmres=int(out.n_gmres), n_geo=n_done,
        converged=bool(out.converged),
        chi_c=float(knobs["chi_c"]), chi0=float(chi0), te_peak=float(te_peak),
        tau_e_ms=float(tau_e_ms), p_oh_shape=float(ohm.p_ohm),
        fit=float("nan") if fit_st is None else fit_st.x,
        fit_err=float("nan") if fit_st is None else fit_st.e_f,
        sigma_scale=float(knobs["sigma_scale"]), i_ni=float(i_ni),
    )
    if not (5.0e4 <= abs(new.lam * 0 + out.Ip) <= 8.0e5):
        raise StepError(f"plasma current {out.Ip:.3e} A is outside 50–800 kA")
    return new, rec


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
    tr = ("transport",)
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
    psi_ts = float(sample_psi(jnp.asarray(psi), tables.R, tables.Z, Rts, Zts))
    den = psi_B - psi_A
    psiN = float(np.clip((psi_ts - psi_A) / (den if abs(den) > 1e-12 else 1e-12), 0.0, 1.0))
    s_ts = psiN ** 0.5
    rho = float(np.interp(s_ts, geo.s, geo.rho))
    i = int(np.clip(np.round((Rts - float(tables.R[0])) / float(tables.dR)), 0, tables.R.size - 1))
    j = int(np.clip(np.round((Zts - float(tables.Z[0])) / float(tables.dZ)), 0, tables.Z.size - 1))
    inside = bool(np.asarray(mask)[i, j]) and psiN < 0.999
    return rho, inside
