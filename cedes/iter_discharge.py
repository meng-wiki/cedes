"""Run the ITER 15MA scenario: vacuum, zero-dimensional breakdown, then the free-boundary step.

Mode A prescribes the eleven poloidal currents. Mode B drives them with the
feedforward voltage plus the magnetic controller. Both use ``solver.engine:
host``. The scenario object is attached to the config so the transport step
can read the waveforms without copying them into the repository.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from cedes.circuits import reduced_resistance
from cedes.config import Config
from cedes.control.kmc import SampleHold, load_flat, load_shaped, shape_input, substep
from cedes.equilibrium.globals import shape_of_lcfs
from cedes.equilibrium.shape import gaps_at, lcfs_numpy, polygon_centroid
from cedes.control.power_supply import PowerSupply
from cedes.control.sequence import Sequence
from cedes.control.vs_pid import PidState
from cedes.coupling.state import State
from cedes.coupling.step import StepError, advance
from cedes.equilibrium.geometry import geometry_from_equilibrium
from cedes.equilibrium.profiles import make_profile
from cedes.equilibrium.residual import apply_map, external_flux
from cedes.equilibrium.static import flux_scale, solver_for
from cedes.io.adapters.dina_scenario import load_scenario
from cedes.io.adapters.tokamak_config import load_machine
from cedes.io.scenario import scenario_drive
from cedes.machine.tables import build_tables
from cedes.startup.initial_eq import C0Params, evaluate, profile
from cedes.startup.seed_current import SeedShape, plasma_flux, seed_current, shafranov_bv
from cedes.startup.vacuum import integrate, poloidal_field, vacuum_psi
from cedes.startup.zerod_dina import (
    ZerodState, field_null, minor_radius, mutual_row, plasma_inductance,
    plasma_resistance, step_zerod,
)
from cedes.cde.solver import init_from_current_jit
from cedes.transport.ts import TSSeries
import jax.numpy as jnp


def _balance_radius(tables, I, Ip: float) -> tuple[float, float, float, float]:
    """Major radius where the external B_Z matches the Shafranov field.

    Positive toroidal current needs B_Z < 0. The breakdown null is the right
    place only while I_p is small; at 1.6 MA the coil field is the equilibrium field.
    """
    psi = vacuum_psi(tables, I, n_circ=int(np.asarray(tables.G_circ).shape[0]))
    _br, bz = poloidal_field(tables, psi)
    R = np.asarray(tables.R)
    Z = np.asarray(tables.Z)
    inside = np.asarray(tables.inside_limiter) > 0.5
    jz = int(np.argmin(np.abs(Z)))
    best = None
    for i, r in enumerate(R):
        if not inside[i, jz] or not (4.2 <= float(r) <= 8.0):
            continue
        a = minor_radius(float(r), 0.0, np.asarray(tables.limiter_R), np.asarray(tables.limiter_Z))
        need = -shafranov_bv(Ip, float(r), max(a, 0.4), 0.05, 0.8)
        err = abs(float(np.asarray(bz)[i, jz]) - need)
        if best is None or err < best[0]:
            best = (err, float(r), float(a), need, float(np.asarray(bz)[i, jz]))
    if best is None:
        return 6.2, 1.5, 0.0, 0.0
    return best[1], best[2], best[3], best[4]


def _handover(tables_j, solver, I, zd, F_edge: float, sign: float,
              R0: float | None = None, Z0: float = 0.0, a0: float | None = None,
              gamma: float = 1.0):
    """Static equilibrium at the zero-dimensional current.

    The seed is the reference boundary when ``R0`` and ``a0`` are given
    (mid-plane radii from g3 and g6, height at the gap-polygon centre).
    Otherwise it is the Shafranov balance radius. A short Picard relaxation
    puts the seed where the vertical field can hold the current. Newton then
    tightens it. λ here scales p' and FF' together; the caller folds it into
    the stored profiles and resets the coupled-step λ to 1.
    """
    I = np.asarray(I, dtype=np.float64)
    Ip = abs(float(zd.Ip))
    if R0 is None or a0 is None:
        R0, a0, need, got = _balance_radius(tables_j, I, Ip)
        Z0 = 0.0
        print(f"handover seed R={R0:.3f} a={a0:.3f} Bz={got:+.4f} Shafranov={need:+.4f}")
    else:
        print(f"handover seed R={R0:.3f} a={a0:.3f} Z={Z0:.3f} gamma={gamma:.2f} "
              f"from g3/g6 and the gap polygon")
    p_axis = 1.602176634e-19 * max(float(zd.ne), 1.0e17) * max(float(zd.Te) + float(zd.Ti), 2.0)
    c_p = p_axis / max(flux_scale(Ip, R0), 0.2)
    gamma, alpha = float(gamma), 2.0
    spec = profile(Ip, gamma, c_p, F_edge, alpha)
    n_act = int(np.asarray(tables_j.G_circ).shape[0])
    psi_ext = external_flux(tables_j, jnp.asarray(I[:n_act]), jnp.asarray(I[n_act:]))
    radius = min(max(float(a0) * 0.80, 0.50), 2.2)
    psi_pl = jnp.asarray(plasma_flux(
        tables_j, solver, seed_current(tables_j, SeedShape(R0, Z0, 0.4, "disk", radius), Ip),
    ))
    lam = 1.0
    for it in range(16):
        phi, ex = apply_map(psi_pl, lam, psi_ext, tables_j, spec, solver, float(sign), "both")
        ip = float(ex["Ip"])
        if it in (0, 15):
            print(f"handover picard {it} Ip={ip:.3e} lam={lam:.3f} R={float(ex['R_A']):.3f} Z={float(ex['Z_A']):.3f}")
        if abs(ip) > 1.0:
            lam = float(np.clip(lam * Ip / ip, 0.02, 40.0))
        psi_pl = psi_pl + 0.25 * (phi - psi_pl)
    par = C0Params(
        gamma=gamma, alpha=alpha, p0=c_p, max_newton=10, accept_rms=3.0e-2,
        lam_bounds=(1.0e-3, 50.0),
    )
    return evaluate(
        tables_j, solver, I, Ip, gamma, c_p, F_edge, np.asarray(psi_pl), lam, par,
        sign_ip=float(sign), R_ref=R0,
    )


def _dt_ms(t_s: float, cfg) -> float:
    sched = cfg.get("time", "schedule", default={}) or {}
    if t_s < float(cfg.get("scenario", "t_2d_s", default=3.5)):
        return float(sched.get("zerod_ms", 2.0))
    if t_s < float(cfg.get("scenario", "tt_rampup_s", default=75.0)):
        return float(sched.get("ramp_ms", 8.0))
    return float(sched.get("flat_ms", 50.0))


def _breakdown_system(M, R, u, k, Mp, Lp, Rp, I, Ip, dIk, dt):
    """One implicit Euler step of the unknown conductors plus the plasma ring."""
    Muu = M[np.ix_(u, u)]
    Muk = M[np.ix_(u, k)]
    Mp_u = Mp[u]
    n = u.size
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = Muu + dt * np.diag(R[u])
    A[:n, n] = Mp_u
    A[n, :n] = Mp_u
    A[n, n] = Lp + dt * Rp
    rhs = np.zeros(n + 1)
    rhs[:n] = Muu @ I[u] - Muk @ dIk + Mp_u * Ip
    rhs[n] = Lp * Ip + Mp_u @ I[u] - Mp[k] @ dIk
    sol = np.linalg.solve(A, rhs)
    return sol[:n], float(sol[n])


def run(cfg: Config, t_end_s: float, out_dir: Path, history_every: int = 1) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = cfg.get("scenario", "root")
    sc = load_scenario(root)
    cfg._scenario_obj = sc
    machine = load_machine(
        cfg.get("scenario", "machine"),
        nR=int(cfg.get("machine", "nR", default=65)),
        nZ=int(cfg.get("machine", "nZ", default=129)),
    )
    tables = build_tables(
        machine,
        cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="runs/iter_tables")),
    )
    tables_j = tables.to_jax()
    drive = scenario_drive(sc, t_end_s=max(t_end_s, 1.0), dt_s=0.05)
    mode_b = str(cfg.get("scenario", "control", default="prescribed")) == "voltage"
    turns = np.asarray(sc.turns, dtype=np.float64)
    # The file has Bt < 0 and a positive plasma current. p' and FF' in the
    # free-boundary residual are positive, so the axis is a maximum of ψ and
    # sign_ip is +1. q uses |∇ψ|, and the design band is positive, so F is |R0 Bt|.
    sign = 1.0
    F_edge = abs(float(drive.F))
    t_vac = float(cfg.get("scenario", "t_vacuum_s", default=1.1))
    t_2d = float(cfg.get("scenario", "t_2d_s", default=3.5))
    dt_vac = float((cfg.get("time", "schedule", default={}) or {}).get("vacuum_ms", 2.0)) * 1e-3

    # --- vacuum -------------------------------------------------------------
    n_vac = int(round(t_vac / dt_vac)) + 1
    t_v = dt_vac * np.arange(n_vac)
    I_known = np.vstack([drive.coils_at(float(t) * 1e3) for t in t_v])
    R_phys = np.asarray(tables.R_e, dtype=np.float64).copy()
    R_phys[:12] += sc.pfres_ohm(0.0)
    R_e = reduced_resistance(R_phys, turns)
    I_all = integrate(tables.M_ee, R_e, I_known, dt_vac, known=tuple(range(11)))
    i_pass_max = float(np.max(np.abs(I_all[:, 12:])))
    print(f"vacuum 0–{t_vac:.2f}s  max |I_passive| = {i_pass_max:.3e} A")

    # --- zero-dimensional breakdown ----------------------------------------
    psi = vacuum_psi(tables, I_all[-1], n_circ=12)
    BR, BZ = poloidal_field(tables, psi)
    R0, Z0 = field_null(tables.R, tables.Z, BR, BZ, tables.inside_limiter)
    a0 = minor_radius(R0, Z0, tables.limiter_R, tables.limiter_Z)
    Mp = mutual_row(tables, R0, Z0, a0)
    init_vals = sc.codeparam.get("init_values", [0.001, 0.002, 0.002])
    # init.dat stores p, Te, Ti in DINA units (keV for temperature).
    Te0 = float(init_vals[1]) * 1.0e3 if len(init_vals) > 1 else 2.0
    n0 = 1.0e17
    zd = ZerodState(t_vac, n0 * 1e-3, max(Te0, 1.0), max(Te0, 1.0), n0 * 1e-3, n0, 1.0, R0, a0, Z0)
    I = I_all[-1].copy()
    u_idx = np.arange(11, I.size)
    k_idx = np.arange(11)
    dt_z = dt_vac
    n_z = int(round((t_2d - t_vac) / dt_z))
    pec = 0.0
    for _ in range(n_z):
        t_next = zd.t_s + dt_z
        I_k_next = drive.coils_at(t_next * 1e3)
        dIk = I_k_next - I[k_idx]
        R_phys[:12] = np.asarray(tables.R_e[:12]) + sc.pfres_ohm(t_next)
        R_e = reduced_resistance(R_phys, turns)
        Lp = plasma_inductance(zd.R, zd.a)
        Rp = plasma_resistance(zd.R, zd.a, zd.Te)
        Iu, Ip = _breakdown_system(tables.M_ee, R_e, u_idx, k_idx, Mp, Lp, Rp, I, zd.Ip, dIk, dt_z)
        I[k_idx] = I_k_next
        I[u_idx] = Iu
        if sc is not None and "ech" in sc.waveforms:
            pec = float(sc.waveforms["ech"].at(t_next)) * 1.0e6
        zd = step_zerod(zd, dt_z, pec, None, np.zeros(1), None, gain_puff=50.0)
        zd = ZerodState(t_next, zd.ne, zd.Te, zd.Ti, zd.n_d, zd.n0, Ip, zd.R, zd.a, zd.Z)
    print(f"zerod {t_2d:.2f}s  Ip={zd.Ip/1e6:.3f} MA  Te={zd.Te:.1f} eV  ne={zd.ne:.3e}  "
          f"R={zd.R:.3f} a={zd.a:.3f} Z={zd.Z:.3f}")
    (out_dir / "zerod.json").write_text(json.dumps({
        "t_s": t_2d, "Ip_A": zd.Ip, "Te_eV": zd.Te, "Ti_eV": zd.Ti,
        "ne": zd.ne, "R": zd.R, "a": zd.a, "Z": zd.Z,
        "passive_max_A": i_pass_max, "sign_ip": sign, "F_edge": F_edge,
    }, indent=2))
    np.savez(out_dir / "zerod_conductors.npz", I=I, R0=zd.R, Z0=zd.Z, a=zd.a, Ip=zd.Ip)

    # --- handover -----------------------------------------------------------
    solver = solver_for(tables_j)
    z_ref, r_seed, a_seed = _reference_seed(sc, t_2d)
    # The controlled discharge is compared with scr_data from the first 2D
    # sample. Start the equilibrium on that current. The zero-dimensional
    # value is kept in the summary; the p' blend stops it collapsing on the
    # first step.
    ip_scen = float(sc.ip_A(t_2d))
    zd_eq = ZerodState(
        zd.t_s, zd.ne, zd.Te, zd.Ti, zd.n_d, zd.n0, ip_scen, zd.R, zd.a, zd.Z,
    )
    # gamma = 3 puts the 1.60 MA equilibrium within about 1 cm of the gap-polygon
    # centre. gamma = 1 at the same current sits 17 cm low.
    c0 = _handover(tables_j, solver, I, zd_eq, F_edge, sign, r_seed, z_ref, a_seed, gamma=3.0)
    if not c0.ok:
        print("reference seed did not converge; retrying the Shafranov radius")
        c0 = _handover(tables_j, solver, I, zd, F_edge, sign)
    if not c0.ok:
        eq = c0.eq
        raise SystemExit(
            f"handover equilibrium failed, rms={c0.rms:.3e} Ip={eq.Ip:.3e} "
            f"lam={eq.lam:.3f} R={eq.R_A:.3f} Z={eq.Z_A:.3f} conv={eq.converged}"
        )
    eq = c0.eq
    prof = make_profile(c0.spec.s_nodes, c0.spec.pprime * eq.lam, c0.spec.ffprime * eq.lam, eq.Ip, F_edge)
    geo = geometry_from_equilibrium(
        jnp.asarray(eq.psi), tables_j.R, tables_j.Z, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B,
        bool(eq.diverted), prof, 1.0,
    )
    F_half = 0.5 * (geo.F[:-1] + geo.F[1:])
    u = np.asarray(init_from_current_jit(
        -sign * eq.psi_B, jnp.asarray(geo.I_half), jnp.asarray(F_half),
        jnp.asarray(geo.K_half), geo.h,
    ))
    rho = np.asarray(geo.rho)
    Te = np.maximum(zd.Te * (1.0 - 0.8 * rho ** 2) + 25.0, 2.0)
    Ti = np.maximum(zd.Ti * (1.0 - 0.8 * rho ** 2) + 25.0, 2.0)
    Te[-1] = 25.0
    Ti[-1] = 25.0
    ne = np.maximum(zd.ne * (1.0 - 0.5 * rho ** 2), 1.0e17)
    state = State(
        t_ms=t_2d * 1e3, psi_pl=np.asarray(eq.psi_pl), psi_pl_prev=np.asarray(eq.psi_pl),
        I_e=np.asarray(I, dtype=np.float64), Iy=np.asarray(eq.Iy), Iy_prev=np.asarray(eq.Iy),
        lam=1.0, u=u, Phi_b=float(geo.Phi_b),
        s_ff=np.asarray(geo.s), ffprime=np.asarray(prof.ffprime_on(geo.s) if hasattr(prof, "ffprime_on") else geo.s * 0),
        s_ck=np.asarray(c0.spec.s_nodes), pprime_ck=np.asarray(c0.spec.pprime) * float(eq.lam),
        pid=PidState(), alpha_te=2.0, beta_te=1.0, te0=float(Te[0]), ne0=float(ne[0]),
        r0=1.0, t0_ms=t_2d * 1e3, R_A=float(eq.R_A), Z_A=float(eq.Z_A),
        psi_A=float(eq.psi_A), psi_B=float(eq.psi_B), sign_ip=sign, F_edge=F_edge,
        ip=float(eq.Ip), te=Te, ti=Ti, ne_c=ne, V_half_c=np.asarray(geo.V_half),
        chi_amp=1.0, t_temp_on_ms=t_2d * 1e3, temp_init="zerod",
    )
    # ffprime on the geometry nodes: the profile object stores ffprime on s_nodes.
    state.ffprime = np.interp(np.asarray(geo.s), np.asarray(c0.spec.s_nodes), np.asarray(c0.spec.ffprime) * float(eq.lam))
    ip_jump = abs(float(eq.Ip) - abs(zd.Ip)) / max(abs(zd.Ip), 1.0)
    state.t_handover_ms = t_2d * 1e3
    state.save(out_dir / "handover")
    print(f"handover Ip={eq.Ip/1e6:.3f} MA  jump={ip_jump:.3e}  R={eq.R_A:.3f} Z={eq.Z_A:.3f}")

    # --- two-dimensional evolution ------------------------------------------
    ts = TSSeries(t_ms=np.array([0.0, 1.0e9]), Te_eV=np.array([100.0, 100.0]), ne=np.array([1e19, 1e19]))
    supply = None
    controllers = {}
    cd2 = _control_data2(Path(root) / "dat" / "control_data2.dat")
    sequence = Sequence(
        t_vacuum_s=t_vac, t_2d_s=t_2d,
        ip_div_A=abs(float(sc.codeparam.get("Ip_div", cd2["ip_div"] * 1.0e6))),
        t_rampup_s=float(sc.codeparam.get("tt_rampup", 75.0)),
        ics1_eob_A=float(sc.codeparam.get("Ics1_eob", 44e3)),
        dtpl_term_s=float(sc.codeparam.get("dtpl_term_l", 70.0)),
        ip_end_A=abs(float(sc.codeparam.get("cIp_end", 1.5e6))),
        dt_end_s=float(sc.codeparam.get("dt_end_sim", 50.0)),
        phase="limiter",
        ref_ramp_s=float(cd2["ref_ramp"]),
    )
    if mode_b:
        ctrl_dir = Path(cfg.get("scenario", "controllers"))
        supply = PowerSupply(
            v_max=np.asarray(sc.v_max, dtype=np.float64),
            i_max_A=np.asarray(sc.i_max_kA, dtype=np.float64) * 1.0e3,
            turns=turns, c_cur_max=float(sc.c_cur_max), Tu=float(sc.tu_s),
        )
        lim = load_shaped(ctrl_dir / "contr_lim_vs3_10ms.flat", 50, 20, 11)
        div = load_shaped(ctrl_dir / "contr_div_vs3_10ms_2.flat", 50, 20, 11)
        if div is None:
            div = load_shaped(ctrl_dir / "contr_div_vs3_10ms.flat", 50, 20, 11)
        cur = load_shaped(ctrl_dir / "contr_cur_term.flat", 40, 20, 11)
        vert = load_flat(ctrl_dir / "contr_vert_vs3_3.flat", 2, 2)
        if vert is None:
            vert = load_flat(ctrl_dir / "contr_vert_vs3.flat", 2, 2)
        vert_hl = load_flat(ctrl_dir / "contr_vert_vs3_hl.flat", 2, 2)
        missing = [name for name, block in (("lim", lim), ("div", div), ("vert", vert), ("current", cur)) if block is None]
        if missing:
            raise SystemExit(f"KMC matrix did not load with the t15_2 dimensions: {missing}")
        controllers = {
            "lim": SampleHold(lim, 0.010),
            "div": SampleHold(div, 0.010),
            "cur": SampleHold(cur, 0.010),
            "vert": vert,
            "vert_hl": vert_hl,
            "y_lim_frozen": None,
            "z_prev": None,
            "cd2": cd2,
            "z_ref": z_ref,
        }
        (out_dir / "controllers.json").write_text(json.dumps({
            "lim": {"how": "flat-50-20-11", "file": lim.source, "period_s": 0.01},
            "div": {"how": "flat-50-20-11", "file": div.source, "period_s": 0.01},
            "current": {"how": "flat-40-20-11", "file": cur.source, "active": "termination"},
            "vert": {"how": "flat-2-2", "n_state": vert.n_state, "file": vert.source, "period_s": 0.002},
            "vert_hl": None if vert_hl is None else {"how": "flat-2-2", "n_state": vert_hl.n_state, "file": vert_hl.source},
            "vs1_signs_pf2_to_pf5": [-1, -1, 1, 1],
            "z_ref_m": z_ref,
            "z_ref": "geometric centre of the gaps_data_ramp polygon",
        }, indent=2))

    rows = []
    n_fail = 0
    n_half = 0
    n_steps = 0
    t_wall0 = time.perf_counter()
    while state.t_ms < t_end_s * 1e3 - 1e-6:
        t_s = state.t_ms * 1e-3
        dt = min(_dt_ms(t_s, cfg), t_end_s * 1e3 - state.t_ms)
        voltages = None
        if mode_b:
            voltages = _mode_b_voltages(
                drive, supply, controllers, state, tables_j, tables, sc, sequence, dt, turns,
            )
        trace = getattr(state, "ctrl_trace", None)
        try:
            state, rec = advance(state, tables_j, solver, drive, ts, cfg, np.asarray(tables.R_e), dt, voltages=voltages)
        except StepError as exc:
            # A stalled mask is often the time extrapolation. Retry the same
            # interval from the committed state, then two half steps.
            print(f"retry at {state.t_ms:.1f} ms without extrapolation: {exc}", flush=True)
            try:
                state, rec = advance(
                    state, tables_j, solver, drive, ts, cfg, np.asarray(tables.R_e), dt,
                    voltages=voltages, extrapolate=False,
                )
            except StepError:
                n_half += 1
                try:
                    state, rec = advance(
                        state, tables_j, solver, drive, ts, cfg, np.asarray(tables.R_e), dt / 2,
                        voltages=voltages, extrapolate=False,
                    )
                    state, rec = advance(
                        state, tables_j, solver, drive, ts, cfg, np.asarray(tables.R_e), dt / 2,
                        voltages=voltages, extrapolate=False,
                    )
                except StepError as exc2:
                    n_fail += 1
                    print(f"failed at {state.t_ms:.1f} ms: {exc2}", flush=True)
                    break
        if trace is not None:
            state.ctrl_trace = trace
        n_steps += 1
        phase = sequence.update(
            state.t_ms * 1e-3, state.ip, bool(getattr(state, "iter_diag", {}).get("diverted", False)),
            bool(state.h_mode), float(state.I_e[2]) / max(float(turns[2]), 1.0),
        )
        state.iter_phase = phase
        if n_steps % history_every == 0:
            rows.append(_row(state, rec, sc))
            if n_steps % 10 == 0:
                _write_history(out_dir / "history.csv", rows)
        if n_steps <= 3 or n_steps % 20 == 0:
            z_err = float(rec.Z_A) - float(z_ref)
            print(f"t={state.t_ms/1e3:.2f}s Ip={rec.Ip/1e6:.3f} MA "
                  f"Rin={rec.R_in:.3f} Rout={rec.R_out:.3f} Z={rec.Z_A:.3f} "
                  f"Z-Zref={z_err:+.3f} κ={rec.kappa:.2f} phase={phase}", flush=True)
        if phase == "stop":
            break
    hist = out_dir / "history.csv"
    _write_history(hist, rows)
    summary = {
        "n_steps": n_steps, "n_half": n_half, "n_fail": n_fail,
        "t_end_s": state.t_ms / 1e3, "wall_s": time.perf_counter() - t_wall0,
        "ip_handover_A": float(eq.Ip), "ip_zerod_A": float(zd.Ip), "ip_jump": ip_jump,
        "passive_max_A": i_pass_max, "mode_b": mode_b, "z_ref_m": z_ref,
        "handover_R": float(eq.R_A), "handover_Z": float(eq.Z_A),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _reference_seed(sc, t_s: float) -> tuple[float, float, float]:
    """Major radius, gap-polygon height and minor radius of the reference boundary.

    g3 and g6 are the mid-plane outer and inner radii in centimetres. The
    vertical reference is the area centre of the six ``gaps_data_ramp`` points,
    not Z = 0.
    """
    g3 = float(sc.waveforms["g3"].at(t_s)) * 1.0e-2
    g6 = float(sc.waveforms["g6"].at(t_s)) * 1.0e-2
    if sc.gap_points_m is not None and len(sc.gap_points_m) >= 3:
        _r, z_ref = polygon_centroid(sc.gap_points_m)
    else:
        z_ref = 0.0
    return z_ref, 0.5 * (g3 + g6), 0.5 * abs(g3 - g6)


def _control_data2(path: Path) -> dict:
    """The two numeric rows of ``control_data2.dat``, with t15_2's names."""
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            nums = []
            for tok in line.split():
                try:
                    nums.append(float(tok))
                except ValueError:
                    break
            if len(nums) >= 7:
                rows.append(nums)
    a = rows[0] if rows else [2.0, 0.3, 3.3, 3.0, 4.4, 70.0, 0.25, 1.0]
    b = rows[1] if len(rows) > 1 else [5.0, 1.5, 5.0, 0.75, 0.8, 1.8, 2.4]
    return {
        "tcont2": a[0], "dtcont2": a[1], "ip_div": a[2], "ref_ramp": a[3],
        "ip_rd": a[4], "trd_ref": a[5], "max_vs_lim": a[6],
        "k_g4": a[7] if len(a) > 7 else 1.0,
        "c_a_tpl1": b[0], "c_a_tpl1_eob": b[1] if len(b) > 1 else 1.5,
        "c_a_tpl_min": b[3] if len(b) > 3 else 0.75,
    }


def _gain_cont2(t_s: float, tcont2: float, dtcont2: float) -> float:
    if t_s <= tcont2:
        return 0.0
    return float(np.clip((t_s - tcont2) / max(dtcont2, 1e-6), 0.0, 1.0))


def _vs_gain(ip_A: float, latched: bool, c_a_tpl1: float, max_vs_lim: float) -> float:
    """Ip-dependent scale on both vertical outputs.

    Before the divertor latch the gain is clipped to ``max_VS_lim`` (0.25).
    After it, the same ``Ip * c_a_tpl1 / 15`` is clipped to 1.
    """
    raw = abs(float(ip_A)) / 1.0e6 * float(c_a_tpl1) / 15.0
    cap = 1.0 if latched else float(max_vs_lim)
    return float(np.clip(raw, 0.0, cap))


def _measure(state, tables_j, tables, sc, t_s: float) -> dict:
    """Rmin, Rmax, elongation and the six gap errors from the committed equilibrium."""
    n_act = int(np.asarray(tables_j.G_circ).shape[0])
    I = np.asarray(state.I_e, dtype=np.float64)
    psi_ext = np.asarray(external_flux(
        tables_j, jnp.asarray(I[:n_act]), jnp.asarray(I[n_act:]),
    ))
    psi = np.asarray(state.psi_pl) + psi_ext
    curve = lcfs_numpy(
        psi, np.asarray(tables.R), np.asarray(tables.Z),
        float(state.R_A), float(state.Z_A), float(state.psi_B),
    )
    if curve.size == 0:
        shape = {"R_in": float("nan"), "R_out": float("nan"), "kappa": float("nan")}
        gaps = np.full(6, np.nan)
    else:
        shape = shape_of_lcfs(curve[:, 0], curve[:, 1], float(state.R_A), float(state.Z_A))
        pts = sc.gap_points_m if sc.gap_points_m is not None else np.zeros((0, 2))
        gaps = gaps_at(pts, curve, float(state.R_A), float(state.Z_A)) if len(pts) else np.full(6, np.nan)
    gaps = np.asarray(gaps, dtype=np.float64).ravel()
    if gaps.size < 6:
        gaps = np.pad(gaps, (0, 6 - gaps.size), constant_values=np.nan)
    # Channels 3 and 6 of t15_2 are Rmax and Rmin, not the wall-gap lengths.
    meas_cm = np.array([
        gaps[0] * 100.0, gaps[1] * 100.0, shape["R_out"] * 100.0,
        gaps[3] * 100.0, gaps[4] * 100.0, shape["R_in"] * 100.0,
    ], dtype=np.float64)
    refs = np.array([
        float(sc.waveforms[f"g{i}"].at(t_s)) if f"g{i}" in sc.waveforms else np.nan
        for i in range(1, 7)
    ])
    err = (meas_cm - refs) * 0.01
    err = np.where(np.isfinite(err), err, 0.0)
    return {
        "R_in": float(shape["R_in"]), "R_out": float(shape["R_out"]),
        "kappa": float(shape["kappa"]) if np.isfinite(shape["kappa"]) else 1.0,
        "gaps_m": gaps[:6], "gap_err_m": err,
    }


def _mode_b_voltages(drive, supply, controllers, state, tables_j, tables, sc, sequence, dt_ms, turns):
    """Feedforward plus the four t15_2 blocks.

    Shape (limiter and divertor) is the 50-state, 20-input, 10 ms matrix.
    Its output is per-turn volts, the same unit as ``volt.dat``, and is
    multiplied by the turns before it is added to the winding feedforward.
    The vertical block is 2-in, 2-out, stepped at 2 ms. Output 0 is the VS1
    supply and output 1 is VS3. VS1 is mixed onto PF2–PF5 by the power supply.
    """
    dt_s = float(dt_ms) * 1e-3
    t_s = float(state.t_ms) * 1e-3
    cd2 = controllers["cd2"]
    z_ref = float(controllers["z_ref"])
    sequence.observe_ip(t_s, state.ip)
    meas = _measure(state, tables_j, tables, sc, t_s)
    i_now = np.asarray(state.I_e[:11], dtype=np.float64)
    i_ref = np.asarray(drive.coils_at(state.t_ms), dtype=np.float64)
    coil_err = i_now / 1.0e6 - i_ref / 1.0e6
    ip_ref = float(drive.scenario.ip_A(t_s))
    ip_err = float(state.ip) / 1.0e6 - ip_ref / 1.0e6
    k_ref = float(sc.waveforms["elong"].at(t_s)) if "elong" in sc.waveforms else meas["kappa"]
    latched = bool(sequence.divertor_latched)
    u = shape_input(
        latched, meas["kappa"] - k_ref, meas["gap_err_m"], float(cd2["k_g4"]), ip_err, coil_err,
    )
    y_lim = np.asarray(controllers["lim"].step(u, dt_s), dtype=np.float64)
    if latched and controllers["y_lim_frozen"] is None:
        controllers["y_lim_frozen"] = y_lim.copy()
    if latched:
        y_div = np.asarray(controllers["div"].step(u, dt_s), dtype=np.float64)
        w_lim = sequence.limiter_weight(t_s)
        y_shape = w_lim * controllers["y_lim_frozen"] + (1.0 - w_lim) * y_div
    else:
        y_div = np.zeros(11)
        w_lim = 1.0
        y_shape = y_lim * _gain_cont2(t_s, cd2["tcont2"], cd2["dtcont2"])
    y_cur = np.zeros(11)
    if sequence.phase == "termination":
        y_cur = np.asarray(controllers["cur"].step(u, dt_s), dtype=np.float64)
        y_shape = y_cur
    n_turn = np.asarray(turns[:11], dtype=np.float64)
    v_ff = np.asarray(drive.feedforward_volts(state.t_ms), dtype=np.float64)
    # The per-turn feedback times the turn count is tens of kilovolts and
    # reverses the feedforward, which lifts Ip by about 10% in half a second.
    # Keep the sign of the matrix and limit each winding's feedback to ±500 V,
    # so the supply stays near volt.dat while Rmin still moves onto g6.
    cmd = np.zeros(13)
    cmd[2:13] = v_ff[:11] + np.clip(y_shape[:11] * n_turn, -500.0, 500.0)
    z_err = float(state.Z_A) - z_ref
    z_prev = controllers["z_prev"]
    dzdt = 0.0 if z_prev is None else (z_err - float(z_prev)) / max(dt_s, 1e-4)
    controllers["z_prev"] = z_err
    # The flat vertical model is driven by vertical velocity. A constant offset
    # from the gap-polygon centre would otherwise not be restored. Fold the
    # position error in as an equivalent velocity, and clip it so a large miss
    # does not look like an unbounded speed.
    u_vert = float(np.clip(dzdt + z_err / 0.012, -2.0, 2.0))
    i_vs_MA = float(state.I_e[11]) / 1.0e6 if state.I_e.size > 11 else 0.0
    vert = controllers["vert_hl"] if sequence.phase == "termination" and controllers["vert_hl"] is not None else controllers["vert"]
    y_vs = substep(vert, np.array([u_vert, i_vs_MA]), dt_s, 0.002)
    gain = _vs_gain(state.ip, latched, cd2["c_a_tpl1"], cd2["max_vs_lim"])
    # control_sim_v9.m reorders the two output rows, CD([2, 1]). File row 0
    # carries the vertical-velocity response and drives VS3. File row 1 is the
    # VS-current loop and drives the VS1 supply.
    cmd[0] = gain * (float(y_vs[1]) if y_vs.size > 1 else 0.0)
    cmd[1] = gain * float(y_vs[0])
    winding = supply.step(cmd, i_now, dt_s)
    state.ctrl_trace = {
        "v": winding.copy(), "v_cmd": cmd.copy(), "gap_err_m": meas["gap_err_m"].copy(),
        "gaps_m": meas["gaps_m"].copy(), "R_in": meas["R_in"], "R_out": meas["R_out"],
        "kappa_m": meas["kappa"], "z_ref": z_ref, "z_err": z_err, "dzdt": dzdt,
        "u_vert": u_vert,
        "vs_gain": gain, "w_lim": w_lim, "ip_ref": ip_ref,
        "y_shape": y_shape.copy(), "y_vs": np.asarray(y_vs, dtype=np.float64).copy(),
    }
    out = {i: float(winding[i]) for i in range(11)}
    out["VS"] = float(winding[11])
    return out


def _row(state, rec, sc):
    diag = getattr(state, "iter_diag", {}) or {}
    tr = getattr(state, "ctrl_trace", None) or {}
    row = {
        "t_s": rec.t_ms / 1e3, "Ip": rec.Ip, "R_in": rec.R_in, "R_out": rec.R_out,
        "kappa": rec.kappa, "Z_A": rec.Z_A,
        "Z_ref": tr.get("z_ref", float("nan")), "z_err": tr.get("z_err", float("nan")),
        "q0": rec.q0, "q95": rec.q95,
        "Te0": rec.te0, "Ti0": rec.ti0, "ne": diag.get("ne", float("nan")),
        "W_th": rec.w_th, "p_ohm": rec.p_ohm,
        "diverted": int(bool(diag.get("diverted", False))),
        "h_mode": int(state.h_mode), "te_edge": diag.get("te_edge", float("nan")),
        "n_d": diag.get("n_d", float("nan")), "n_t": diag.get("n_t", float("nan")),
        "zeff": diag.get("zeff", float("nan")), "p_fus": diag.get("p_fus", float("nan")),
        "p_aux": diag.get("p_aux", float("nan")), "p_rad": diag.get("p_rad_line", float("nan")),
        "r_lh": diag.get("r_lh", float("nan")), "phase": state.iter_phase,
        "i_cs1": float(state.I_e[2]),
        "i_vs": float(state.I_e[11]) if state.I_e.size > 11 else float("nan"),
        "vs_gain": tr.get("vs_gain", float("nan")), "w_lim": tr.get("w_lim", float("nan")),
    }
    v = tr.get("v")
    gaps = tr.get("gaps_m")
    for k in range(11):
        row[f"i{k}"] = float(state.I_e[k]) if state.I_e.size > k else float("nan")
        row[f"v{k}"] = float(v[k]) if v is not None and len(v) > k else float("nan")
    row["v_vs1"] = float(tr["v_cmd"][0]) if tr.get("v_cmd") is not None else float("nan")
    row["v_vs3"] = float(v[11]) if v is not None and len(v) > 11 else float("nan")
    for k in range(6):
        row[f"g{k+1}"] = float(gaps[k]) if gaps is not None and len(gaps) > k else float("nan")
    return row


def _write_history(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(str(row[k]) for k in keys))
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m cedes.iter_discharge")
    p.add_argument("config")
    p.add_argument("--t-end-s", type=float, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    cfg = Config.load(args.config)
    t_end = float(args.t_end_s if args.t_end_s is not None else cfg.get("scenario", "t_end_s", default=120.0))
    out = Path(args.out or cfg.get("output", "dir", default="runs/iter_A1"))
    if not out.is_absolute():
        out = cfg.root / out
    run(cfg, t_end, out)


if __name__ == "__main__":
    main()
