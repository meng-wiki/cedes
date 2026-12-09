"""Manual phase times and the first free-boundary equilibrium from a uniform current disk.

Manual phases (``rampup.phases.mode: manual``) take the phase boundaries from the
configuration instead of the switch-1 and switch-2 criteria:

* ``0 … breakdown_ms``: circuits only, no plasma current.
* ``breakdown_ms … rampup_ms``: phase B. The plasma is a fixed-shape current
  (``startup.phase_b.shape``). With ``phase_b.ip.mode: linear`` its current
  ramps from ``start_A`` to I_T; ``measured`` still uses IP_EXP − pickup.
* ``rampup_ms``: C0 below, then ``coupling.step.advance`` with ``rampup.step``.
* ``flattop_ms … rampdown_ms``: ``rampup.flattop`` merged in over ``flattop_blend_ms``.
* ``rampdown_ms … end_ms``: the same free-boundary step, now in the ramp-down.
  Coil currents stay the measured ones (CS in particular). Plasma current is
  not prescribed; it follows the circuit and the current diffusion. ``k_σ``
  keeps fitting the synthetic Ip when ``ip_fit`` is on. The state at
  ``rampdown_ms`` is written out so a later process can continue from there.

C0 from a disk. Uniform toroidal current density on a circle of radius ``a_d``
about (R_c, Z_c), zero outside, carries I_p(rampup_ms). Its free-space flux plus
the conductor flux at that time is the starting ψ. Where that ψ has closed
surfaces, the 15 Thomson channels get √ψ_N and ρ_tor, and the chord Te, ne
(``ts_interp``: linear in ρ, 0 at ρ = 1) give the shape of p'(s) and the axis
pressure p(0). The static free-boundary solve then starts from the disk flux with
p' = c_p × that shape and FF' ∝ (1 − s⁴)^γ; λ matches I_p, c_p matches p(0)
and γ moves the current centroid onto RP. ``rampup.c0.passives: flux_conserving``
(default ``fixed``) lets the vessel and circuit 13 respond as ideal conductors
across that relaxation, which is what a 520 ms handover needs. The plasma
current target is then IP_EXP minus the pickup of those new passive currents,
repeated a few times. In linear breakdown mode the target stays I_T and that
repeat is skipped. ``n_refine`` more passes map the chord
on the solved surfaces and solve again from the last solution. The first time
step then maps the chord on the accepted C0 surfaces, as every later step does on
the previous step's surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.config import Config
from cedes.constants import E_CHARGE
from cedes.startup import initial_eq as ie
from cedes.startup.seed_current import plasma_flux, seed_current
from cedes.startup.switching import rp_valid_for


@dataclass
class ManualPhases:
    breakdown_ms: float = 500.0
    rampup_ms: float = 540.0
    flattop_ms: float = 800.0
    rampdown_ms: float = 1200.0
    end_ms: float = 1200.0
    flattop_blend_ms: float = 20.0

    @classmethod
    def from_cfg(cls, cfg: Config) -> "ManualPhases | None":
        block = cfg.get("rampup", "phases", default=None) or {}
        if str(block.get("mode", "auto")) != "manual":
            return None
        kw = {k: float(v) for k, v in block.items() if k in cls.__dataclass_fields__}
        ph = cls(**kw)
        # Omitted rampdown_ms means the run still ends at end_ms, with no separate ramp-down.
        if "rampdown_ms" not in block:
            ph.rampdown_ms = ph.end_ms
        if not (0.0 <= ph.breakdown_ms < ph.rampup_ms < ph.flattop_ms <= ph.rampdown_ms <= ph.end_ms):
            raise ValueError(
                "rampup.phases must satisfy breakdown < rampup < flattop ≤ rampdown ≤ end, "
                f"got {ph}")
        ip = ((cfg.get("startup", "phase_b", default=None) or {}).get("ip") or {})
        if str(ip.get("mode", "measured")) == "linear":
            dt = float(cfg.get("rampup", "ab_dt_ms", default=0.5))
            span = ph.rampup_ms - ph.breakdown_ms
            if span < 2.0 * dt - 1e-12:
                raise ValueError(
                    "linear breakdown needs rampup_ms − breakdown_ms ≥ 2·ab_dt_ms "
                    f"({span:g} ms < {2.0 * dt:g} ms)")
        return ph


@dataclass
class DiskParams:
    radius_m: float = 0.25
    # None: the phase-B centre at rampup_ms (measured RP/Z once valid, else (0.6, 0)).
    centre_m: tuple | None = None
    n_refine: int = 1
    # Static-solve limits. The chord p' sits near the edge, where the limiter contact can move between
    # Newton iterates; the residual then stalls at ~1e-4 of the flux scale instead of reaching C0's 2.5e-5.
    max_newton: int = 60
    accept_rms: float = 1.0e-4

    @classmethod
    def from_cfg(cls, block: dict | None) -> "DiskParams":
        b = dict(block or {})
        c = b.get("centre_m")
        return cls(float(b.get("radius_m", 0.25)), None if c is None else (float(c[0]), float(c[1])),
                   int(b.get("n_refine", 1)), int(b.get("max_newton", 60)), float(b.get("accept_rms", 1.0e-4)))


def chord_pressure(scfg: Config, t_ms: float, chord_geo: dict, sign_ip: float):
    """p'(s) on ``ie.S_NODES`` (GS sign) and p(0) − p(1) [Pa] from the chord mapped on ``chord_geo``."""
    from cedes.coupling.step import _knobs
    from cedes.transport.prescribed import KineticState, _kinetic_ts_interp, pressure_factor
    knobs = {**_knobs(scfg, t_ms), "rho_ch": chord_geo["rho_ch"]}
    geo = chord_geo["geo"]
    st = KineticState(2.0, 1.0, 0.0, 0.0, 1.0, -1.0e9)
    ts_pt = {"Te_eV": float("nan"), "ne": float("nan")}
    kin = _kinetic_ts_interp(geo.rho, ie.S_NODES, t_ms, ts_pt, knobs, geo, sign_ip, st,
                             (ie.S_NODES, np.zeros_like(ie.S_NODES)), 0.0)
    f = pressure_factor(knobs["ti_over_te"], knobs["zeff"], knobs["z_imp"])
    p = E_CHARGE * f * np.asarray(kin["ne"]) * np.asarray(kin["Te"])
    return np.asarray(kin["pprime"], dtype=np.float64), float(p[0] - p[-1]), kin


def _shape_of(pprime: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(pprime)))
    if pk <= 0.0 or not np.isfinite(pk):
        return 1.0 - ie.S_NODES ** 2
    return np.abs(pprime) / pk


def ramp_pressure(tj, solver, I_e, res, p0: float, F_edge: float, par, sign: float, max_ratio: float = 1.3,
                  min_ratio: float = 1.02, n_eval: int = 40, solve=None):
    """c_p towards axis pressure ``p0`` in steps of at most ``max_ratio``; a failed step is retried at its square root.

    ``meta["pressure_error"]`` is the relative error left (the last good solution is kept).
    """
    cur, step, n = res, float(max_ratio), 0
    while n < n_eval:
        p_now = ie.axis_pressure(cur)
        if p_now <= 0.0 or abs(p0 / p_now - 1.0) < 0.01:
            break
        want = p0 / p_now
        r = float(np.clip(want, 1.0 / step, step))
        ev = ie.evaluate if solve is None else solve
        nxt = ev(tj, solver, I_e, cur.Ip, cur.gamma, cur.c_p * r, F_edge, cur.eq.psi_pl, cur.eq.lam,
                 par, sign, p_shape=cur.p_shape)
        n += 1
        if nxt.ok:
            cur = nxt
            continue
        step = float(np.sqrt(step))
        if step < min_ratio:
            cur.meta["pressure_failed"] = True
            break
    cur.meta["pressure_error"] = float(ie.axis_pressure(cur) / float(p0) - 1.0) if p0 else 0.0
    return cur


def passive_mode(cfg: Config) -> str:
    """``rampup.c0.passives``: ``fixed`` (default) or ``flux_conserving``."""
    mode = str((cfg.get("rampup", "c0", default=None) or {}).get("passives", "fixed"))
    if mode not in ("fixed", "flux_conserving"):
        raise ValueError(f"rampup.c0.passives must be fixed or flux_conserving, got {mode!r}")
    return mode


def make_flux_evaluate(R_e, Iy_disk):
    """Static-solve stand-in: passives and circuit 13 conserve flux from the disk (dt = 1 µs).

    Coils 1–11 and the measured VS current stay known. The mask is frozen inside
    each Newton and updated by a Picard loop (ψ and the conductor currents mixed
    by 1/2, at most 40 passes). ``a0 = |Ip|``, ``a1 = 0`` so the 2D current is the target.
    """
    def flux_evaluate(tables, solver, I_e, Ip, gamma, c_p, F_edge, psi_pl, lam, par,
                      sign_ip=1.0, R_ref=0.7, p_shape=None):
        import jax
        import jax.numpy as jnp
        from cedes.coupling.step import _external_flux_jit, _locate_jit
        from cedes.equilibrium.static import solve_coupled
        spec = ie.profile(float(Ip), float(gamma), float(c_p), float(F_edge), par.alpha, p_shape)
        n = int(np.asarray(I_e).size)
        known = np.arange(12, dtype=np.int32)
        unknown = np.arange(12, n, dtype=np.int32)
        disk_I = np.asarray(I_e, dtype=np.float64)
        I_loc = disk_I.copy()
        psi = np.asarray(psi_pl, dtype=np.float64).copy()
        lam_g = float(lam)
        Iy = np.asarray(Iy_disk, dtype=np.float64).ravel()
        mask_prev = None
        last = None
        passes = 0
        fixed = False
        for _k in range(40):
            n_act = int(np.shape(tables.G_circ)[0])
            psi_ext = np.asarray(_external_flux_jit(
                tables, jnp.asarray(I_loc[:n_act]), jnp.asarray(I_loc[n_act:])))
            loc = jax.device_get(_locate_jit(jnp.asarray(psi + psi_ext), tables, float(sign_ip)))
            has, R_A, Z_A, psi_A, psi_B, diverted, mask, _psiN, lim_ok = loc
            passes += 1
            if not bool(has):
                break
            mask_f = np.asarray(mask, dtype=np.float64)
            out = solve_coupled(
                tables, spec, psi_pl=psi, psi_pl_prev=None, lam=lam_g,
                I_e=disk_I, I_known_next=disk_I[known], V_e=np.zeros(n), R_e=np.asarray(R_e),
                Iy=Iy, Iy_prev=None, idx_known=known, idx_unknown=unknown, dt=1.0e-6,
                a0=abs(float(Ip)), a1=0.0, sign_ip=float(sign_ip),
                n_circ=int(np.shape(tables.G_circ)[0]),
                boundary={
                    "R_A": float(R_A), "Z_A": float(Z_A), "psi_A": float(psi_A), "psi_B": float(psi_B),
                    "mask": mask_f, "diverted": np.asarray(diverted), "lim_ok": np.asarray(lim_ok),
                    "x_pts": np.zeros((4, 3), dtype=np.float64),
                },
                max_iter=int(par.max_newton), tol=float(par.tol), restart=40,
                R_ref=float(R_A), solver=solver,
            )
            last = out
            nchg = -1 if mask_prev is None else int(np.sum(np.abs(mask_f - mask_prev) > 0.5))
            rms = ie._rms(out, tables)
            newton_ok = bool(
                out.has_axis and np.isfinite(out.Ip) and (out.converged or rms <= float(par.accept_rms))
                and par.lam_bounds[0] <= abs(float(out.lam)) <= par.lam_bounds[1])
            if nchg == 0 and newton_ok:
                fixed = True
                break
            if not (out.has_axis and np.isfinite(out.Ip) and out.I_e is not None):
                break
            psi = 0.5 * psi + 0.5 * np.asarray(out.psi_pl)
            I_loc = 0.5 * I_loc + 0.5 * np.asarray(out.I_e)
            lam_g = float(out.lam)
            mask_prev = mask_f
        meta = {"passives": "flux_conserving", "picard": passes, "mask_fixed": fixed}
        shape = None if p_shape is None else np.asarray(p_shape, dtype=np.float64)
        if last is None:
            return ie.C0Result(None, spec, float(gamma), float(c_p), float(Ip), False, np.inf, 0.0,
                               np.nan, np.nan, 0.0, 0, meta=meta, p_shape=shape)
        rms = ie._rms(last, tables)
        area, r_in, r_out = ie._extent(tables, last)
        clear = ie.axis_clearance(tables, last.R_A, last.Z_A) if last.has_axis else 0.0
        ok = bool(fixed and last.has_axis and np.isfinite(last.Ip))
        return ie.C0Result(last, spec, float(gamma), float(c_p), float(Ip), ok, rms, area, r_in, r_out,
                           clear, int(last.n_newton), ie.current_centroid(tables, last.Iy), meta=meta,
                           p_shape=shape)
    return flux_evaluate


def c0_from_disk(ctx: dict, cfg: Config, scfg: Config, t_ms: float, c0: ie.C0Params, disk: DiskParams):
    """C0 at ``t_ms`` from the uniform disk. Returns (C0Result, info for the report and figures)."""
    from cedes.coupling.step import chord_on_flux, ts_channels
    from cedes.equilibrium.residual import external_flux
    pb, exp = ctx["phase_b"], ctx["experiment"]
    tj, solver = ctx["tj"], ctx["solver"]
    i = pb.at(t_ms)
    I_e = np.asarray(pb.I_e[i])
    Ip = float(pb.Ip[i])
    sign = float(pb.meta.get("sign_ip", 1.0))
    t_off = float(getattr(exp, "t_offset_ms", 500.0))
    F_edge = exp.F_edge(t_off, t_off + 40.0, n_tf=int(cfg.get("machine", "n_tf_turns", default=24)))
    R_c, Z_c = disk.centre_m if disk.centre_m is not None else (float(pb.R0[i]), float(pb.Z0[i]))
    par = ie.C0Params(**{**c0.__dict__, "shape": "disk", "disk_radius": float(disk.radius_m),
                         "max_newton": max(int(c0.max_newton), int(disk.max_newton)),
                         "accept_rms": max(float(c0.accept_rms), float(disk.accept_rms))})
    channels = ts_channels(scfg)
    if channels is None:
        raise ValueError("the disk start needs transport.ts.channels for the Thomson chord")
    n_act = int(np.shape(tj.G_circ)[0])
    psi_ext = np.asarray(external_flux(tj, I_e[:n_act], I_e[n_act:]))
    Iy_disk = seed_current(tj, par.seed(R_c, Z_c), Ip)
    psi_disk_pl = plasma_flux(tj, solver, Iy_disk)
    s_flat = ie.S_NODES
    on_disk = chord_on_flux(psi_disk_pl + psi_ext, tj, sign, s_flat, np.zeros_like(s_flat), F_edge, channels)
    if on_disk is None:
        raise RuntimeError(f"disk start: the disk flux at {t_ms:.1f} ms has no closed surface "
                           f"(R_c={R_c:.3f}, Z_c={Z_c:.3f}, a={disk.radius_m:.3f} m, Ip={Ip/1e3:.1f} kA)")
    pp, p0, kin = chord_pressure(scfg, t_ms, on_disk, sign)
    passes = [{"source": "disk", "rho_ch": on_disk["rho_ch"], "s_ch": on_disk["s_ch"], "p0_Pa": p0,
               "Te0_eV": float(kin["Te"][0]), "ne0": float(kin["ne"][0]),
               "R_A": on_disk["R_A"], "Z_A": on_disk["Z_A"]}]
    rp_ok = rp_valid_for(exp, t_ms)
    rp = float(np.interp(t_ms, exp.t_ms, exp.Rp))
    mode = passive_mode(cfg)
    solve = None
    if mode == "flux_conserving":
        from cedes.coupling.step import _reduced_resistance
        solve = make_flux_evaluate(_reduced_resistance(ctx["R_phys"], exp.turns), Iy_disk)
    res, seen, direct, refine_failed = None, [], False, None
    # Flux-conserving passives change the pickup, so the measured-mode target is updated and resolved.
    # Linear mode keeps I_T: retargeting would replace it with one raw IP_EXP sample.
    linear = str(pb.meta.get("ip_mode", "")) == "linear"
    n_target = 1 if linear or mode != "flux_conserving" else 3
    target_iter = 0
    for target_iter in range(n_target):
        if target_iter > 0:
            Iy_disk = seed_current(tj, par.seed(R_c, Z_c), Ip)
            psi_disk_pl = plasma_flux(tj, solver, Iy_disk)
            from cedes.coupling.step import _reduced_resistance
            solve = make_flux_evaluate(_reduced_resistance(ctx["R_phys"], exp.turns), Iy_disk)
            on_disk = chord_on_flux(psi_disk_pl + psi_ext, tj, sign, s_flat, np.zeros_like(s_flat), F_edge, channels)
            if on_disk is None:
                break
            pp, p0, kin = chord_pressure(scfg, t_ms, on_disk, sign)
            res = None
        for k in range(1 + max(int(disk.n_refine), 0)):
            shape = _shape_of(pp)
            if res is None:
                if solve is None:
                    cur, seen = ie.continuation(tj, solver, I_e, Ip, c0.gamma, ie.initial_cp(Ip), F_edge, par,
                                                R0=R_c, Z0=Z_c, sign_ip=sign, p_shape=shape, direct=True)
                    direct = bool(cur is not None and cur.meta.get("direct", False))
                else:
                    cur = solve(tj, solver, I_e, Ip, c0.gamma, ie.initial_cp(Ip), F_edge, psi_disk_pl, 1.0, par,
                                sign, p_shape=shape)
                    seen, direct = [float(Ip)], True
                if cur is None or not cur.ok or abs(float(cur.eq.Ip) - Ip) > 1e-3 * max(abs(Ip), 1.0):
                    raise RuntimeError(f"disk start: no static equilibrium at {t_ms:.1f} ms (currents {seen})")
            else:
                # A refined shape is approached in up to three blends from the accepted one.
                cur = None
                ev = ie.evaluate if solve is None else solve
                for w in (1.0, 0.5, 0.25):
                    trial = ev(tj, solver, I_e, Ip, res.gamma, res.c_p, F_edge, res.eq.psi_pl, res.eq.lam,
                               par, sign, p_shape=w * shape + (1.0 - w) * np.asarray(res.p_shape))
                    if trial.ok:
                        cur = trial
                        break
                if cur is None:
                    refine_failed = k
                    break
            if rp_ok:
                cur = ie.fit_position(tj, solver, I_e, cur, rp, F_edge, par, sign, solve=solve)
            # Pressure last: it is measured, while RP this early may sit outside what γ can reach.
            cur = ramp_pressure(tj, solver, I_e, cur, p0, F_edge, par, sign, solve=solve)
            on_eq = chord_on_flux(cur.eq.psi, tj, sign, np.asarray(cur.spec.s_nodes),
                                  np.asarray(cur.spec.ffprime) * cur.eq.lam, F_edge, channels)
            if on_eq is None:
                if res is None:
                    raise RuntimeError(f"disk start: the C0 surfaces at {t_ms:.1f} ms are not usable")
                refine_failed = k
                break
            res = cur
            passes.append({"source": f"c0_pass{k}", "rho_ch": on_eq["rho_ch"], "s_ch": on_eq["s_ch"],
                           "p0_target_Pa": p0, "p0_eq_Pa": ie.axis_pressure(res),
                           "pressure_error": res.meta.get("pressure_error"),
                           "gamma": res.gamma, "lam": float(res.eq.lam), "R_in": res.R_in, "R_out": res.R_out,
                           "area": res.area, "R_cur": res.R_cur, "R_A": on_eq["R_A"], "Z_A": on_eq["Z_A"],
                           "Ip_target_A": float(Ip), "target_iter": target_iter})
            pp, p0, kin = chord_pressure(scfg, t_ms, on_eq, sign)
            passes[-1].update({"p0_next_Pa": p0, "Te0_eV": float(kin["Te"][0]), "ne0": float(kin["ne"][0])})
        if linear:
            if res is not None and getattr(res.eq, "I_e", None) is not None:
                pick = float(ctx["sensor"].pickup(np.asarray(res.eq.I_e)[int(np.shape(ctx["tables"].G_circ)[0]):]))
                I_T = float(pb.meta.get("I_target_A", Ip))
                I_bar = float(pb.meta.get("I_bar_exp_A", float("nan")))
                res.meta["pickup_A"] = pick
                res.meta["pickup_c0_A"] = pick
                res.meta["Ip_target_A"] = float(I_T)
                res.meta["synthetic_gap_A"] = I_bar - I_T - pick
            break
        if mode != "flux_conserving" or res is None or getattr(res.eq, "I_e", None) is None:
            break
        ip_exp = float(np.interp(t_ms, exp.t_ms, exp.Ip))
        pick = float(ctx["sensor"].pickup(np.asarray(res.eq.I_e)[int(np.shape(ctx["tables"].G_circ)[0]):]))
        Ip_new = ip_exp - pick
        res.meta["pickup_A"] = pick
        res.meta["Ip_target_A"] = float(Ip)
        if abs(Ip_new - Ip) <= 1e-3 * max(abs(Ip), 1.0):
            break
        Ip = float(Ip_new)
    res.meta.update({"trigger": "manual", "disk": True, "direct": direct, "ladder": seen, "rp_ok": bool(rp_ok),
                     "RP_m": rp, "refine_failed_pass": refine_failed, "passives": mode,
                     "target_iter": target_iter})
    info = {
        "t_ms": float(t_ms), "Ip_A": Ip, "R_c": float(R_c), "Z_c": float(Z_c), "radius_m": float(disk.radius_m),
        "j_disk_A_m2": Ip / (np.pi * float(disk.radius_m) ** 2),
        "ladder": seen, "direct": direct, "refine_failed_pass": refine_failed,
        "psi_disk": psi_disk_pl + psi_ext, "disk_axis": (on_disk["R_A"], on_disk["Z_A"]),
        "disk_psi_AB": (on_disk["psi_A"], on_disk["psi_B"]), "disk_mask": on_disk["mask"],
        "Iy_disk": np.asarray(Iy_disk), "channels": channels, "passes": passes,
        "psi_c0": np.asarray(res.eq.psi), "c0_psi_AB": (float(res.eq.psi_A), float(res.eq.psi_B)),
        "c0_axis": (float(res.eq.R_A), float(res.eq.Z_A)), "c0_mask": np.asarray(res.eq.mask),
    }
    return res, info
