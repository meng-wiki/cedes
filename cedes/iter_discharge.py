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
from cedes.control.kmc import CoilCurrentPI, open_controller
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


def _handover(tables_j, solver, I, zd, F_edge: float, sign: float):
    """Static equilibrium at the zero-dimensional current.

    A short Picard relaxation puts the seed where the vertical field can hold
    the current. Newton then tightens it. λ here scales p' and FF' together;
    the caller folds it into the stored profiles and resets the coupled-step λ to 1.
    """
    I = np.asarray(I, dtype=np.float64)
    Ip = abs(float(zd.Ip))
    R0, a0, need, got = _balance_radius(tables_j, I, Ip)
    print(f"handover seed R={R0:.3f} a={a0:.3f} Bz={got:+.4f} Shafranov={need:+.4f}")
    p_axis = 1.602176634e-19 * max(float(zd.ne), 1.0e17) * max(float(zd.Te) + float(zd.Ti), 2.0)
    c_p = p_axis / max(flux_scale(Ip, R0), 0.2)
    gamma, alpha = 1.0, 2.0
    spec = profile(Ip, gamma, c_p, F_edge, alpha)
    n_act = int(np.asarray(tables_j.G_circ).shape[0])
    psi_ext = external_flux(tables_j, jnp.asarray(I[:n_act]), jnp.asarray(I[n_act:]))
    radius = max(min(a0, 1.6) * 0.55, 0.45)
    psi_pl = jnp.asarray(plasma_flux(
        tables_j, solver, seed_current(tables_j, SeedShape(R0, 0.0, 0.4, "disk", radius), Ip),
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
    coils_pi = None
    sequence = Sequence(
        t_vacuum_s=t_vac, t_2d_s=t_2d,
        ip_div_A=abs(float(sc.codeparam.get("Ip_div", 3.3e6))),
        t_rampup_s=float(sc.codeparam.get("tt_rampup", 75.0)),
        ics1_eob_A=float(sc.codeparam.get("Ics1_eob", 44e3)),
        dtpl_term_s=float(sc.codeparam.get("dtpl_term_l", 70.0)),
        ip_end_A=abs(float(sc.codeparam.get("cIp_end", 1.5e6))),
        dt_end_s=float(sc.codeparam.get("dt_end_sim", 50.0)),
        phase="limiter",
    )
    controllers = {}
    if mode_b:
        ctrl_dir = Path(cfg.get("scenario", "controllers"))
        supply = PowerSupply(
            v_max=np.asarray(sc.v_max, dtype=np.float64),
            i_max_A=np.asarray(sc.i_max_kA, dtype=np.float64) * 1.0e3,
            turns=turns, c_cur_max=float(sc.c_cur_max), Tu=float(sc.tu_s),
        )
        for name, fname, n_in, n_out, stem in (
            ("current", "cont_curr.flat", 11, 11, None),
            ("lim", "contr_lim_vs3_10ms.flat", 6, 11, "div_lim_2"),
            ("div", "contr_div_vs3_10ms.flat", 8, 11, "div_vs3_vs1_10ms"),
            ("vert", "contr_vert_vs3.flat", 2, 1, None),
        ):
            block, how = open_controller(ctrl_dir, fname, n_in, n_out, stem)
            controllers[name] = {"block": block, "how": how, "file": fname}
        if controllers["current"]["block"] is None:
            coils_pi = CoilCurrentPI(n=11, kp=2.0e-4, ki=2.0e-3)
            controllers["current"]["how"] = "cedes-pi"
        if controllers["vert"]["block"] is None:
            # The step's implicit PID holds Z. It is not the missing KMC block.
            controllers["vert"]["how"] = "cedes-pid"
        (out_dir / "controllers.json").write_text(json.dumps(
            {k: {"how": v["how"], "file": v["file"]} for k, v in controllers.items()}, indent=2,
        ))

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
            voltages = _mode_b_voltages(drive, supply, coils_pi, controllers, state, sc, sequence, dt)
        try:
            state, rec = advance(state, tables_j, solver, drive, ts, cfg, np.asarray(tables.R_e), dt, voltages=voltages)
        except StepError as exc:
            # A stalled mask is often the time extrapolation. Retry the same
            # interval from the committed state, then two half steps.
            print(f"retry at {state.t_ms:.1f} ms without extrapolation: {exc}")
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
                    print(f"failed at {state.t_ms:.1f} ms: {exc2}")
                    break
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
            print(f"t={state.t_ms/1e3:.2f}s Ip={rec.Ip/1e6:.3f} MA R={rec.R_A:.2f} Z={rec.Z_A:.3f} "
                  f"κ={rec.kappa:.2f} phase={phase}")
        if phase == "stop":
            break
    hist = out_dir / "history.csv"
    _write_history(hist, rows)
    summary = {
        "n_steps": n_steps, "n_half": n_half, "n_fail": n_fail,
        "t_end_s": state.t_ms / 1e3, "wall_s": time.perf_counter() - t_wall0,
        "ip_handover_A": float(eq.Ip), "ip_zerod_A": float(zd.Ip), "ip_jump": ip_jump,
        "passive_max_A": i_pass_max, "mode_b": mode_b,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _mode_b_voltages(drive, supply, coils_pi, controllers, state, sc, sequence, dt_ms):
    t_s = state.t_ms * 1e-3
    i_now = np.asarray(state.I_e[:11], dtype=np.float64)
    i_ref = drive.coils_at((state.t_ms + dt_ms) )
    block = controllers["current"]["block"]
    if block is not None:
        v_coils = block.step(i_ref - i_now)
    else:
        v_coils = coils_pi.step(i_ref, i_now, dt_ms * 1e-3)
    v_ff = drive.feedforward_volts(state.t_ms + dt_ms)
    cmd = np.zeros(13)
    cmd[2:13] = v_ff[:11] + np.asarray(v_coils, dtype=np.float64)[:11]
    # VS3 from the vertical block when it fits. Otherwise omit VS so the
    # configured PID inside the step is the vertical controller.
    vert = controllers["vert"]["block"]
    use_vert = vert is not None and vert.D.shape[1] >= 1
    if use_vert:
        u = np.zeros(vert.D.shape[1])
        u[0] = float(state.Z_A)
        if u.size > 1:
            u[1] = 0.0
        y = vert.step(u)
        cmd[1] = float(y.reshape(-1)[0])
    winding = supply.step(cmd, i_now, dt_ms * 1e-3)
    out = {i: float(winding[i]) for i in range(11)}
    if use_vert:
        out["VS"] = float(winding[11])
    return out


def _row(state, rec, sc):
    diag = getattr(state, "iter_diag", {}) or {}
    return {
        "t_s": rec.t_ms / 1e3, "Ip": rec.Ip, "R_in": rec.R_in, "R_out": rec.R_out,
        "kappa": rec.kappa, "Z_A": rec.Z_A, "q0": rec.q0, "q95": rec.q95,
        "Te0": rec.te0, "Ti0": rec.ti0, "W_th": rec.w_th, "p_ohm": rec.p_ohm,
        "diverted": int(bool(diag.get("diverted", False))),
        "h_mode": int(state.h_mode), "te_edge": diag.get("te_edge", float("nan")),
        "n_d": diag.get("n_d", float("nan")), "n_t": diag.get("n_t", float("nan")),
        "zeff": diag.get("zeff", float("nan")), "p_fus": diag.get("p_fus", float("nan")),
        "p_aux": diag.get("p_aux", float("nan")), "p_rad": diag.get("p_rad_line", float("nan")),
        "r_lh": diag.get("r_lh", float("nan")), "phase": state.iter_phase,
        "i_cs1": float(state.I_e[2]),
    }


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
