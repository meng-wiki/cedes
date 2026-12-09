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
from cedes.startup.initial_eq import C0Params, continuation, evaluate, profile
from cedes.startup.seed_current import SeedShape, plasma_flux, seed_current, shafranov_bv
from cedes.startup.vacuum import integrate, poloidal_field, vacuum_psi
from cedes.startup.zerod_dina import (
    ZerodState, en01_eu_m, en01_geometry, en01_minor_radius, field_null, minor_radius, mutual_row,
    plasma_inductance, plasma_resistance, step_zerod, step_zerod_dina,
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
              gamma: float = 1.0, alpha: float = 2.0, label: str = ""):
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
        where = label or "g3/g6 and the gap polygon"
        print(f"handover seed R={R0:.3f} a={a0:.3f} Z={Z0:.3f} gamma={gamma:.2f} from {where}")
    p_axis = 1.602176634e-19 * max(float(zd.ne), 1.0e17) * max(float(zd.Te) + float(zd.Ti), 2.0)
    c_p = p_axis / max(flux_scale(Ip, R0), 0.2)
    gamma, alpha = float(gamma), float(alpha)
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
    """Step length in ms.

    ``ramp_model: dina`` keeps DINA's ``tay`` for the whole shot. On 15MA_40ka
    that value is 2 ms. ``equil2`` can grow ``tay`` by 1.2 up to ``tay_simul``,
    but only while ``next+1 < ntay < next+30``. ``next`` stays 1 and ``equil2``
    starts at 3500 ms, so the growth does not run and the flat top stays at 2 ms.
    """
    sched = cfg.get("time", "schedule", default={}) or {}
    t_2d = float(cfg.get("scenario", "t_2d_s", default=3.5))
    ramp = str(cfg.get("scenario", "ramp_model", default="legacy"))
    if ramp == "dina":
        t_eq = float(cfg.get("scenario", "t_eq_s", default=1.2))
        if t_s < t_eq:
            return float(sched.get("zerod_ms", 2.0))
        return float(sched.get("phase_c_ms", sched.get("zerod_ms", 2.0)))
    if t_s < t_2d:
        return float(sched.get("zerod_ms", 2.0))
    if t_s < float(cfg.get("scenario", "tt_rampup_s", default=75.0)):
        return float(sched.get("ramp_ms", 8.0))
    return float(sched.get("flat_ms", 50.0))


def _dina_transport(zd, dt, pec, sc, imp_dir, *, ip, kappa, p_oh, q_edge, bt):
    """One ITER zero-dimensional step: n_d.dat, Bohm/ITER-98L, Be and W."""
    t_s = float(zd.t_s) + float(dt)
    n_tgt = float(sc.waveforms["n_d"].at(t_s)) * 1.0e19
    t_ms = t_s * 1.0e3
    ip_abs = abs(float(ip))
    be_name = "gamma_z" if ip_abs < 1.5e6 else "gamma_z1"
    f_be = float(sc.gamma[be_name].at(t_ms)) if be_name in sc.gamma else 0.0
    f_w = float(sc.gamma["gamma_z2"].at(t_ms)) if "gamma_z2" in sc.gamma else 0.0
    return step_zerod_dina(
        zd, dt, pec, n_d_target=n_tgt, bt_T=bt, kappa=kappa,
        ip_override=float(ip), p_oh_W=p_oh, q_edge=q_edge,
        f_be=f_be, f_w=f_w, imp_dir=str(imp_dir or ""),
    )


def _stamp_zd(state, zd) -> None:
    prev_te = float(getattr(state, "zd_te", float("nan")))
    prev_ti = float(getattr(state, "zd_ti", float("nan")))
    state.zd_te_prev = prev_te if np.isfinite(prev_te) else float(zd.Te)
    state.zd_ti_prev = prev_ti if np.isfinite(prev_ti) else float(zd.Ti)
    state.zd_te = float(zd.Te)
    state.zd_ti = float(zd.Ti)
    state.zd_ne = float(zd.ne)
    state.zd_zeff = float(getattr(zd, "zeff", float("nan")))
    state.zd_tau_s = float(getattr(zd, "tau_e", float("nan")))
    state.zd_q = float(getattr(zd, "q_edge", float("nan")))
    state.zd_branch = str(getattr(zd, "tau_branch", ""))
    state.zd_nd = float(zd.n_d)
    state.zd_fbe = float(getattr(zd, "f_be", float("nan")))
    state.zd_fw = float(getattr(zd, "f_w", float("nan")))
    state.zd_pline = float(getattr(zd, "p_line", float("nan")))
    state.zd_qlos = float(getattr(zd, "qlos_imp", float("nan")))
    state.zd_nprog = float(getattr(zd, "n_prog", float("nan")))


def _breakdown_known_ip(M, R, u, k, Mp, I, Ip, Ip_next, dIk, dt):
    """Implicit Euler for the passive conductors at a prescribed plasma current.

    The plasma row of ``_breakdown_system`` is removed. ``Ip_next - Ip`` still
    drives the unknowns through the mutual row.
    """
    Muu = M[np.ix_(u, u)]
    Muk = M[np.ix_(u, k)]
    Mp_u = np.asarray(Mp, dtype=np.float64)[u]
    A = Muu + float(dt) * np.diag(np.asarray(R, dtype=np.float64)[u])
    dIp = float(Ip_next) - float(Ip)
    rhs = Muu @ np.asarray(I, dtype=np.float64)[u] - Muk @ np.asarray(dIk, dtype=np.float64) - Mp_u * dIp
    return np.linalg.solve(A, rhs)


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


def _limiter_input(t_s: float, tcont2: float, u):
    """Zero the limiter measurement until ``tcont2``. The block state then stays at rest."""
    u = np.asarray(u, dtype=np.float64)
    if float(t_s) <= float(tcont2):
        return np.zeros_like(u)
    return u


def _vs_release(t_s: float, t_2d: float, z_err: float, z_prev, dt_s: float):
    """Vertical gate. Closed at and before ``t_2d``: commands stay 0 and ``z_prev`` stays unset.

    The first open step reports ``dzdt = 0`` so a stored offset is not a velocity.
    Returns ``(open, dzdt, z_prev_next)``.
    """
    if float(t_s) <= float(t_2d):
        return False, 0.0, None
    if z_prev is None:
        dzdt = 0.0
    else:
        dzdt = (float(z_err) - float(z_prev)) / max(float(dt_s), 1.0e-4)
    return True, float(dzdt), float(z_err)


def _shape_feedback(y_turn, n_turn, mode: str, v_up, tu: float, dt_s: float, prev):
    """Winding-volt shape feedback, and the memory used by the DINA rate limit.

    ``clip500`` is the previous ±500 V winding clip. ``dina`` multiplies the
    per-turn command by the turns, rate-limits at ``2 Vcspf_up / Tu``, clips to
    ``Vcspf_up``, and divides back to a per-turn value. The returned array is
    that per-turn value times the turns again, so it adds to the winding feedforward.
    """
    n_turn = np.asarray(n_turn, dtype=np.float64)
    winding = np.asarray(y_turn, dtype=np.float64) * n_turn
    if str(mode) != "dina":
        return np.clip(winding, -500.0, 500.0), prev
    v_up = np.asarray(v_up, dtype=np.float64)
    prev_v = np.zeros_like(winding) if prev is None else np.asarray(prev, dtype=np.float64)
    rate = 2.0 * v_up / max(float(tu), 1.0e-6)
    step = np.clip(winding - prev_v, -rate * float(dt_s), rate * float(dt_s))
    limited = np.clip(prev_v + step, -v_up, v_up)
    per_turn = limited / np.maximum(n_turn, 1.0)
    back = per_turn * n_turn
    return back, back


def _contact_side(tables, lcfs_R, lcfs_Z, R_A: float) -> str:
    """``inner`` or ``outer`` from the boundary point nearest the limiter."""
    R = np.asarray(lcfs_R, dtype=np.float64).ravel()
    Z = np.asarray(lcfs_Z, dtype=np.float64).ravel()
    wall_R = np.asarray(tables.limiter_R, dtype=np.float64).ravel()
    wall_Z = np.asarray(tables.limiter_Z, dtype=np.float64).ravel()
    if R.size == 0 or wall_R.size == 0:
        return "unknown"
    step = max(R.size // 80, 1)
    best = None
    for r, z in zip(R[::step], Z[::step]):
        d = np.hypot(wall_R - r, wall_Z - z)
        j = int(np.argmin(d))
        if best is None or d[j] < best[0]:
            best = (float(d[j]), float(r))
    return "inner" if best[1] <= float(R_A) else "outer"


def _pressure_cp(zd, R0: float, Ip: float) -> float:
    p_axis = 1.602176634e-19 * max(float(zd.ne), 1.0e17) * max(float(zd.Te) + float(zd.Ti), 2.0)
    return p_axis / max(flux_scale(abs(float(Ip)), float(R0)), 0.2)


def _currcontr_from_t15(controllers_dir) -> object:
    """``Curr. contr.`` from the ``t15_2`` sources beside this controller directory.

    Eleven states, dense A, B and C, no D. The generated output is ``C x``
    only; ``B u`` is applied in the state update, after the output.
    """
    import importlib.util

    from cedes.dina.kmc import CurrentControl

    root = Path(controllers_dir).resolve()
    dina = root.parents[2] if len(root.parents) > 2 else root
    if not (dina / "src/controllers/kmc/t15_2.c").is_file():
        dina = Path("/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow")
    src = Path(__file__).resolve().parents[1] / "tools" / "dina_kmc_extract.py"
    spec = importlib.util.spec_from_file_location("dina_kmc_extract", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mats = mod.extract(dina)
    return CurrentControl(mats["Curr_A"], mats["Curr_B"], mats["Curr_C"])


def _currcontr_winding(curr, i_Aturns, i_ref, turns) -> np.ndarray:
    """Winding volts from ``Curr. contr.`` for this step's own coil currents.

    ``t15_2`` ``'<S22>/Add3'`` is measured MA minus the ``scr_data`` reference.
    ``'<S57>/Divide1'`` divides by ``ntur`` and ``'<S57>/1e6'`` converts that
    to the wire-current error in amperes. The block output is later divided
    by ``ntur`` again (``'<S77>/Divide2'``) and the circuit multiplies by
    ``ntur``, so the state-space output is the winding voltage. Feedforward
    is not inside this block: ``'<S15>/Sum3'`` adds ``volt.dat`` afterwards.
    """
    n = np.maximum(np.asarray(turns, dtype=np.float64).ravel()[:11], 1.0)
    i_now = np.asarray(i_Aturns, dtype=np.float64).ravel()[: n.size]
    ref = np.asarray(i_ref, dtype=np.float64).ravel()[: n.size]
    err = (i_now - ref) / n
    y = np.asarray(curr.step(err), dtype=np.float64).ravel()
    if y.size < n.size:
        y = np.pad(y, (0, n.size - y.size))
    return y[: n.size]


def _dina_voltage_vacuum(tables, sc, drive, turns, t_v, dt, supply=None, curr=None):
    """0 to 1.1 s. The circuit integrates ``Sum3``, not ``volt.dat`` alone.

    Before ``tcont2`` the eleven commands are ``Currcontr`` winding volts plus
    the ``volt.dat`` winding feedforward. The t = 0 row of ``scr_data`` is
    the initial current and the current reference. Later rows are not written
    into the coil state. The same implicit Euler as the free-boundary circuit
    is used, with no plasma mutual.
    """
    n_e = int(np.asarray(tables.M_ee).shape[0])
    n_coil = min(11, n_e)
    I = np.zeros(n_e, dtype=np.float64)
    I[:n_coil] = np.asarray(drive.coils_at(float(t_v[0]) * 1.0e3), dtype=np.float64)[:n_coil]
    M = np.asarray(tables.M_ee, dtype=np.float64)
    R_base = np.asarray(tables.R_e, dtype=np.float64).copy()
    from cedes.circuits import reduced_voltage
    from cedes.control.power_supply import PowerSupply

    # gen's own i_en returns on the first call. Later steps use this supply,
    # the same object the free-boundary controller keeps.
    if supply is None:
        supply = PowerSupply(
            v_max=np.asarray(sc.v_max, dtype=np.float64),
            i_max_A=np.asarray(sc.i_max_kA, dtype=np.float64) * 1.0e3,
            turns=np.asarray(turns, dtype=np.float64),
            c_cur_max=float(sc.c_cur_max),
            Tu=float(sc.tu_s),
        )
    # The supply memory starts at 0. The first recorded CS1 voltage is one
    # slew step of 2*Vcspf_up/Tu per controller call, not the volt.dat value.
    supply.v = np.zeros(13, dtype=np.float64)
    rows = [I.copy()]
    for k_step, t_next in enumerate(np.asarray(t_v, dtype=np.float64)[1:]):
        # pfres.dat is the single-turn resistance. gen adds it after the
        # inductance is already in ampere-turn form, so it is not divided by N².
        R_e = reduced_resistance(R_base, turns)
        n_res = min(12, R_e.size)
        hold = getattr(sc, "pfres_hold_ohm", None)
        if hold is not None:
            row = np.asarray(hold(float(t_next)), dtype=np.float64).ravel()
        else:
            row = np.asarray(sc.pfres_ohm(float(t_next)), dtype=np.float64).ravel()
        R_e[:n_res] = R_e[:n_res] + row[:n_res]
        winding = np.asarray(drive.feedforward_volts(float(t_next) * 1.0e3), dtype=np.float64)
        cmd = np.zeros(13, dtype=np.float64)
        cmd[2:2 + n_coil] = winding[:n_coil]
        if curr is not None:
            # Reference at the start of this step, where ``I`` still sits.
            t_state = float(t_next) - float(dt)
            i_ref = np.asarray(drive.coils_at(t_state * 1.0e3), dtype=np.float64)
            cmd[2:2 + n_coil] = cmd[2:2 + n_coil] + _currcontr_winding(
                curr, I[:n_coil], i_ref, turns,
            )[:n_coil]
        lagged = supply.step(cmd, I[:n_coil], float(dt))
        if k_step == 0:
            # First gen() stores the currents and returns. The supply memory
            # has already moved; the circuit current does not.
            rows.append(np.asarray(I, dtype=np.float64).copy())
            continue
        winding = np.asarray(lagged[:n_coil], dtype=np.float64)
        V = np.zeros(n_e, dtype=np.float64)
        n_turn = np.asarray(turns, dtype=np.float64)
        for i in range(n_coil):
            V[i] = reduced_voltage(float(winding[i]), float(n_turn[i]))
        # M_ee is the single-turn matrix. The winding voltage is divided by N.
        # Winding resistance was divided by N²; pfres.dat is already single-turn.
        A = M / float(dt) + np.diag(R_e)
        A = 0.5 * (A + A.T)
        rhs = (M @ I) / float(dt) + V
        I = np.linalg.solve(A, rhs)
        rows.append(np.asarray(I, dtype=np.float64).copy())
    return np.vstack(rows)


def _ptoke0_start(tables_j, I, zd, F_edge, sign, t_ms, ip_A, t_2d_ms, te_edge, edge_frac):
    """State at the end of vacuum from ``ptoke0``, not the static handover.

    ``equilibrium_si`` with ``t < 1.2`` s is the disk. The next ``advance``
    keeps that disk until the step time reaches 1.2 s.
    """
    from cedes.coupling.iter_phys import zerod_profiles
    from cedes.equilibrium.dina_picard import T_EQ_S, equilibrium_si

    n_circ = 12
    psi_ext = np.asarray(external_flux(
        tables_j, jnp.asarray(I[:n_circ]), jnp.asarray(I[n_circ:]),
    ))
    t_s = float(t_ms) * 1.0e-3
    if t_s >= T_EQ_S:
        raise SystemExit(f"ptoke0 start is only before {T_EQ_S} s, got {t_s}")
    eq, info = equilibrium_si(
        tables_j, np.zeros_like(psi_ext), psi_ext,
        ip_A=float(ip_A), sign=float(sign), t_s=t_s, ntay=1,
    )
    if info["kind"] != "disk":
        raise SystemExit(f"before 1.2 s the equilibrium is ptoke0, got {info['kind']}")
    s = np.linspace(0.0, 1.0, 32)
    spec = type("Spec", (), {})()
    spec.s_nodes = s
    # Fresh DINA start stores ppx = pffx = 1e-10, not a zero profile.
    spec.pprime = np.full(32, 1.0e-10)
    spec.ffprime = np.full(32, 1.0e-10)
    c0 = type("Hold", (), {})()
    c0.spec = spec
    if np.asarray(eq.Iy).size == 0:
        eq.Iy = np.zeros(max(int(np.asarray(I).size) - n_circ, 1))
    disk_pl = np.array(eq.psi_pl, copy=True)
    prof = make_profile(s, spec.pprime, spec.ffprime, max(abs(float(eq.Ip)), abs(float(ip_A)), 1.0), F_edge)
    # The stored flux stays the disk. The ρ mesh is the geometric circle, not an iso-psi.
    R = np.asarray(tables_j.R, dtype=np.float64)
    Z = np.asarray(tables_j.Z, dtype=np.float64)
    circle = 1.0 - (np.hypot(R[:, None] - 6.20, Z[None, :]) / 0.56) ** 2
    geo0 = geometry_from_equilibrium(
        jnp.asarray(circle), tables_j.R, tables_j.Z, 6.20, 0.0, 1.0, 0.0, False, prof, 1.0,
    )
    # _build_state traces eq.psi. Keep that trace on the circle; psi_pl stays the disk.
    eq.psi = circle
    eq.psi_A = 1.0
    eq.psi_B = 0.0
    eq.R_A = 6.20
    eq.Z_A = 0.0
    eq.diverted = False
    eq.psi_pl = disk_pl
    Te, Ti, ne = zerod_profiles(
        geo0, zd.Te, zd.Ti, zd.ne, 2.0, 1.0, float(te_edge), float(edge_frac),
    )
    state, geo = _build_state(
        eq, c0, I, zd, Te, Ti, ne, t_ms, t_ms, t_ms, float(t_2d_ms),
        F_edge, sign, tables_j,
    )
    state.ip = float(ip_A)
    return state, geo, info


def _solve_bc_trans(tables_j, solver, I, zd, F_edge, sign, sc, t_eq: float):
    """One static equilibrium at 1.2 s. Fallbacks are counted; a clean path solves once."""
    n_static = 0
    c0 = _handover(
        tables_j, solver, I, zd, F_edge, sign,
        R0=float(zd.R), Z0=float(zd.Z), a0=float(zd.a), gamma=1.0, alpha=2.0, label="bc-trans",
    )
    n_static += 1
    how = "disk"
    if not c0.ok:
        radius = min(max(float(zd.a) * 0.80, 0.50), 2.2)
        par = C0Params(
            shape="disk", disk_radius=radius, sigma=0.4,
            Ip_start=40.0e3, ratio=1.12, alpha=2.0, gamma=1.0,
            max_newton=10, accept_rms=3.0e-2, lam_bounds=(1.0e-3, 50.0),
        )
        c_p = _pressure_cp(zd, zd.R, zd.Ip)
        print("bc-trans disk did not converge; climbing Ip from 40 kA on the same disk")
        c0, seen = continuation(
            tables_j, solver, I, abs(float(zd.Ip)), 1.0, c_p, F_edge, par,
            R0=float(zd.R), Z0=float(zd.Z), sign_ip=float(sign),
        )
        n_static += len(seen)
        how = "ip-ladder"
    if not c0.ok:
        z_ref, r_seed, a_seed = _reference_seed(sc, t_eq)
        print("bc-trans Ip ladder did not converge; retrying the 1.2 s reference boundary")
        c0 = _handover(
            tables_j, solver, I, zd, F_edge, sign,
            R0=r_seed, Z0=z_ref, a0=a_seed, gamma=1.0, alpha=2.0, label="bc-trans-reference",
        )
        n_static += 1
        how = "reference"
    return c0, n_static, how


def _build_state(eq, c0, I, zd, Te, Ti, ne, t_ms, t0_ms, t_handover_ms, t_temp_on_ms,
                 F_edge, sign, tables_j):
    """Coupled state from a static equilibrium. Profiles are already on ``geo.rho``."""
    prof = make_profile(
        c0.spec.s_nodes, c0.spec.pprime * eq.lam, c0.spec.ffprime * eq.lam, eq.Ip, F_edge,
    )
    geo = geometry_from_equilibrium(
        jnp.asarray(eq.psi), tables_j.R, tables_j.Z, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B,
        bool(eq.diverted), prof, 1.0,
    )
    F_half = 0.5 * (geo.F[:-1] + geo.F[1:])
    u = np.asarray(init_from_current_jit(
        -sign * eq.psi_B, jnp.asarray(geo.I_half), jnp.asarray(F_half),
        jnp.asarray(geo.K_half), geo.h,
    ))
    state = State(
        t_ms=float(t_ms), psi_pl=np.asarray(eq.psi_pl), psi_pl_prev=np.asarray(eq.psi_pl),
        I_e=np.asarray(I, dtype=np.float64), Iy=np.asarray(eq.Iy), Iy_prev=np.asarray(eq.Iy),
        lam=1.0, u=u, Phi_b=float(geo.Phi_b),
        s_ff=np.asarray(geo.s), ffprime=np.asarray(geo.s * 0),
        s_ck=np.asarray(c0.spec.s_nodes), pprime_ck=np.asarray(c0.spec.pprime) * float(eq.lam),
        pid=PidState(), alpha_te=2.0, beta_te=1.0, te0=float(Te[0]), ne0=float(ne[0]),
        r0=1.0, t0_ms=float(t0_ms), R_A=float(eq.R_A), Z_A=float(eq.Z_A),
        psi_A=float(eq.psi_A), psi_B=float(eq.psi_B), sign_ip=sign, F_edge=F_edge,
        ip=float(eq.Ip), te=np.asarray(Te), ti=np.asarray(Ti), ne_c=np.asarray(ne),
        V_half_c=np.asarray(geo.V_half),
        chi_amp=1.0, t_temp_on_ms=float(t_temp_on_ms), temp_init="zerod",
        zd_te=float(zd.Te), zd_ti=float(zd.Ti), zd_ne=float(zd.ne),
    )
    state.ffprime = np.interp(
        np.asarray(geo.s), np.asarray(c0.spec.s_nodes), np.asarray(c0.spec.ffprime) * float(eq.lam),
    )
    state.t_handover_ms = float(t_handover_ms)
    _stamp_zd(state, zd)
    return state, geo


_DINA_EVOLUTION = Path(
    "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow/python/runs/"
    "d15ma_flattop660_vsg025_zhold_vs1_ipint/output/evolution_summary.csv"
)
_DINA_IP_SERIES: tuple[np.ndarray, np.ndarray] | None = None


def _dina_evolution_ip_A(t_s: float) -> float:
    """Ip from the DINA evolution at this time, in amperes."""
    global _DINA_IP_SERIES
    if _DINA_IP_SERIES is None:
        raw = np.genfromtxt(_DINA_EVOLUTION, delimiter=",", names=True)
        _DINA_IP_SERIES = (
            np.asarray(raw["time_ms"], dtype=np.float64) * 1.0e-3,
            np.asarray(raw["ip_A"], dtype=np.float64),
        )
    t, ip = _DINA_IP_SERIES
    return float(np.interp(float(t_s), t, ip))


def run(cfg: Config, t_end_s: float, out_dir: Path, history_every: int = 1,
        from_dina: str | None = None, resume: str | None = None) -> dict:
    if from_dina or resume:
        return run_flattop(
            cfg, t_end_s, out_dir, history_every, from_dina=from_dina, resume=resume,
        )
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
    turns = np.asarray(sc.turns, dtype=np.float64)
    # The file has Bt < 0 and a positive plasma current. p' and FF' in the
    # free-boundary residual are positive, so the axis is a maximum of ψ and
    # sign_ip is +1. q uses |∇ψ|, and the design band is positive, so F is |R0 Bt|.
    sign = 1.0
    F_edge = abs(float(drive.F))
    bt_abs = abs(float(sc.wf.get("bt0", -5.3)))
    imp_dir = str(cfg.get("scenario", "impurity", default=""))
    t_vac = float(cfg.get("scenario", "t_vacuum_s", default=1.1))
    t_2d = float(cfg.get("scenario", "t_2d_s", default=3.5))
    ramp_model = str(cfg.get("scenario", "ramp_model", default="legacy"))
    if ramp_model not in ("legacy", "dina"):
        raise SystemExit(f"scenario.ramp_model must be legacy or dina, got {ramp_model!r}")
    dina = ramp_model == "dina"
    # dina drives the coils with the controller voltage. Prescribed scr_data
    # currents stay the legacy path.
    mode_b = dina or str(cfg.get("scenario", "control", default="prescribed")) == "voltage"
    t_eq = float(cfg.get("scenario", "t_eq_s", default=1.2))
    dt_vac = float((cfg.get("time", "schedule", default={}) or {}).get("vacuum_ms", 2.0)) * 1e-3

    # --- vacuum -------------------------------------------------------------
    n_vac = int(round(t_vac / dt_vac)) + 1
    t_v = dt_vac * np.arange(n_vac)
    I_known = np.vstack([drive.coils_at(float(t) * 1e3) for t in t_v])
    R_phys = np.asarray(tables.R_e, dtype=np.float64).copy()
    R_phys[:12] += sc.pfres_ohm(0.0)
    R_e = reduced_resistance(R_phys, turns)
    supply = None
    curr = None
    if dina:
        # One supply and one Currcontr from t = 0. The free-boundary loop keeps both.
        supply = PowerSupply(
            v_max=np.asarray(sc.v_max, dtype=np.float64),
            i_max_A=np.asarray(sc.i_max_kA, dtype=np.float64) * 1.0e3,
            turns=turns, c_cur_max=float(sc.c_cur_max), Tu=float(sc.tu_s),
        )
        curr = _currcontr_from_t15(cfg.get("scenario", "controllers"))
        # scr currents are the t = 0 initial value and the current reference,
        # not a prescribed trajectory.
        I_all = _dina_voltage_vacuum(tables, sc, drive, turns, t_v, dt_vac, supply, curr)
    else:
        I_all = integrate(tables.M_ee, R_e, I_known, dt_vac, known=tuple(range(11)))
    i_pass_max = float(np.max(np.abs(I_all[:, 12:])))
    coils_ma = np.asarray(I_all[-1, :11], dtype=np.float64) / 1.0e6
    print(
        f"vacuum 0–{t_vac:.2f}s  max |I_passive| = {i_pass_max:.3e} A  "
        f"PF1={coils_ma[5]:.3f} MA-turns"
    )

    # --- zero-dimensional breakdown ----------------------------------------
    psi = vacuum_psi(tables, I_all[-1], n_circ=12)
    BR, BZ = poloidal_field(tables, psi)
    R0, Z0 = field_null(tables.R, tables.Z, BR, BZ, tables.inside_limiter)
    a0 = minor_radius(R0, Z0, tables.limiter_R, tables.limiter_Z)
    # en_01's a is the placeholder eu (1.12 m on this grid) until the
    # contour half-width exceeds it. The wall clearance is not that radius.
    eu_m = en01_eu_m([machine.grid.Rmin, machine.grid.Rmax], [machine.grid.Zmin, machine.grid.Zmax])
    if dina:
        a0 = eu_m
    Mp = mutual_row(tables, R0, Z0, a0)
    init_vals = sc.codeparam.get("init_values", [0.001, 0.002, 0.002])
    # init.dat stores p, Te, Ti in DINA units (keV for temperature).
    Te0 = float(init_vals[1]) * 1.0e3 if len(init_vals) > 1 else 2.0
    if dina:
        # en_01's first call, before k_dm0 can turn the puff on: n0 = 4.8*p,
        # n_e = gam*n0, n_d = n_e. p and gam are the init.dat values. The
        # 1e20 unit is the one en_01 stores. n_d.dat is the programme used
        # only when k_dm0 = 1.
        p_fill = float(init_vals[0]) if len(init_vals) > 0 else 1.0e-3
        gam = float(init_vals[3]) if len(init_vals) > 3 else 5.0e-2
        n_neut = 4.8 * p_fill * 1.0e20
        n_e0 = gam * n_neut
        n_d0 = n_e0
    else:
        n0 = 1.0e17
        n_e0, n_d0, n_neut = n0 * 1e-3, n0 * 1e-3, n0
    zd = ZerodState(
        t_vac, n_e0, max(Te0, 1.0), max(Te0, 1.0), n_d0, n_neut,
        0.0 if dina else 1.0, R0, a0, Z0,
    )
    I = I_all[-1].copy()
    u_idx = np.arange(11, I.size)
    k_idx = np.arange(11)
    dt_z = dt_vac
    # dina starts the two-dimensional disk at the end of vacuum. The old
    # zero-dimensional-only window up to 1.2 s is not this path.
    t_end_zd = t_vac if dina else t_2d
    n_z = int(round((t_end_zd - t_vac) / dt_z))
    ip_cfg = cfg.get("scenario", "ip_eq_A", default=None)
    ip_eq = float(sc.ip_A(t_eq) if ip_cfg is None else ip_cfg)
    pec = 0.0
    for _ in range(n_z):
        t_next = zd.t_s + dt_z
        I_k_next = drive.coils_at(t_next * 1e3)
        dIk = I_k_next - I[k_idx]
        R_e = reduced_resistance(tables.R_e, turns)
        hold = getattr(sc, "pfres_hold_ohm", None)
        row = hold(t_next) if hold is not None else sc.pfres_ohm(t_next)
        row = np.asarray(row, dtype=np.float64).ravel()
        n_res = min(12, R_e.size, row.size)
        R_e[:n_res] = R_e[:n_res] + row[:n_res]
        if dina:
            frac = (t_next - t_vac) / max(t_eq - t_vac, 1.0e-9)
            Ip_next = float(ip_eq) * float(frac)
            Iu = _breakdown_known_ip(
                tables.M_ee, R_e, u_idx, k_idx, Mp, I, zd.Ip, Ip_next, dIk, dt_z,
            )
            Ip = Ip_next
            I[k_idx] = I_k_next
            I[u_idx] = Iu
            if sc is not None and "ech" in sc.waveforms:
                pec = float(sc.waveforms["ech"].at(t_next)) * 1.0e6
            zd = _dina_transport(
                zd, dt_z, pec, sc, imp_dir, ip=Ip_next, kappa=1.0, p_oh=None,
                q_edge=None, bt=bt_abs,
            )
        else:
            Lp = plasma_inductance(zd.R, zd.a)
            Rp = plasma_resistance(zd.R, zd.a, zd.Te)
            Iu, Ip = _breakdown_system(tables.M_ee, R_e, u_idx, k_idx, Mp, Lp, Rp, I, zd.Ip, dIk, dt_z)
            I[k_idx] = I_k_next
            I[u_idx] = Iu
            if sc is not None and "ech" in sc.waveforms:
                pec = float(sc.waveforms["ech"].at(t_next)) * 1.0e6
            zd = step_zerod(zd, dt_z, pec, None, np.zeros(1), None, gain_puff=50.0)
        zd = ZerodState(
            t_next, zd.ne, zd.Te, zd.Ti, zd.n_d, zd.n0, Ip, zd.R, zd.a, zd.Z,
            tau_e=float(getattr(zd, "tau_e", float("nan"))),
            zeff=float(getattr(zd, "zeff", float("nan"))),
            q_edge=float(getattr(zd, "q_edge", float("nan"))),
            tau_branch=str(getattr(zd, "tau_branch", "")),
            p_line=float(getattr(zd, "p_line", float("nan"))),
            f_be=float(getattr(zd, "f_be", float("nan"))),
            f_w=float(getattr(zd, "f_w", float("nan"))),
            n_prog=float(getattr(zd, "n_prog", zd.n_d)),
            qlos_imp=float(getattr(zd, "qlos_imp", 0.0)),
            v_p0=float(getattr(zd, "v_p0", float("nan"))),
            v_v00=float(getattr(zd, "v_v00", float("nan"))),
            en01_filt=getattr(zd, "en01_filt", None),
            en01_R=float(getattr(zd, "en01_R", float("nan"))),
            en01_wide=bool(getattr(zd, "en01_wide", False)),
            en01_half=float(getattr(zd, "en01_half", float("nan"))),
        )
    print(f"zerod {t_end_zd:.2f}s  Ip={zd.Ip/1e6:.3f} MA  Te={zd.Te:.1f} eV  ne={zd.ne:.3e}  "
          f"R={zd.R:.3f} a={zd.a:.3f} Z={zd.Z:.3f}  "
          f"tau={getattr(zd, 'tau_e', float('nan')):.4f}s zeff={getattr(zd, 'zeff', float('nan')):.2f} "
          f"{getattr(zd, 'tau_branch', '')}")
    (out_dir / "zerod.json").write_text(json.dumps({
        "t_s": t_end_zd, "Ip_A": zd.Ip, "Te_eV": zd.Te, "Ti_eV": zd.Ti,
        "ne": zd.ne, "n_d": zd.n_d, "R": zd.R, "a": zd.a, "Z": zd.Z,
        "passive_max_A": i_pass_max, "sign_ip": sign, "F_edge": F_edge,
        "init_Te_keV": float(init_vals[1]) if len(init_vals) > 1 else None,
        "init_Te_eV": Te0,
        "tau_e_s": float(getattr(zd, "tau_e", float("nan"))),
        "zeff": float(getattr(zd, "zeff", float("nan"))),
        "q_edge": float(getattr(zd, "q_edge", float("nan"))),
        "tau_branch": str(getattr(zd, "tau_branch", "")),
        "f_be": float(getattr(zd, "f_be", float("nan"))),
        "f_w": float(getattr(zd, "f_w", float("nan"))),
        "p_line_Wm3": float(getattr(zd, "p_line", float("nan"))),
    }, indent=2))
    np.savez(out_dir / "zerod_conductors.npz", I=I, R0=zd.R, Z0=zd.Z, a=zd.a, Ip=zd.Ip)

    # --- handover or the single 1.2 s equilibrium ---------------------------
    solver = solver_for(tables_j)
    n_static_solves = 1
    bc_meta = None
    if dina:
        z_ref = _reference_seed(sc, t_eq)[0]
        te_edge = float(cfg.get("transport", "te_edge_eV", default=25.0))
        edge_frac = cfg.get("transport", "ne_edge_frac", default=None)
        if edge_frac is None:
            edge_frac = cfg.get("transport", "density", "edge_frac", default=0.2)
        # n_matlab_kav.f holds tpl at 1 kA and then adds 2 kA each 2 ms.
        # At the end of vacuum, t = 1.1 s, that value is 1 kA.
        from cedes.dina.a_dina import _upstream_tpl_A
        ip_disk = _upstream_tpl_A(t_vac)
        if ip_disk is None:
            ip_disk = 1000.0
        state, geo, info = _ptoke0_start(
            tables_j, I, zd, F_edge, sign, t_vac * 1e3, ip_disk, t_2d * 1e3,
            te_edge, float(edge_frac),
        )
        n_static_solves = 1
        how = "ptoke0"
        shape0 = shape_of_lcfs(np.asarray(geo.lcfs_R), np.asarray(geo.lcfs_Z), float(state.R_A), float(state.Z_A))
        bc_meta = {
            "R_A": float(state.R_A), "Z_A": float(state.Z_A),
            "R_in": float(shape0["R_in"]), "R_out": float(shape0["R_out"]),
            "kappa": float(shape0["kappa"]) if np.isfinite(shape0["kappa"]) else float("nan"),
            "contact": _contact_side(tables, geo.lcfs_R, geo.lcfs_Z, float(state.R_A)),
            "how": how, "n_static_solves": int(n_static_solves),
            "kind": info["kind"],
        }
        ip_jump = None
        state.save(out_dir / "bc_trans")
        print(f"ptoke0 Ip={state.ip/1e6:.3f} MA  R={state.R_A:.3f} Z={state.Z_A:.3f} "
              f"Rin={bc_meta['R_in']:.3f} Rout={bc_meta['R_out']:.3f} "
              f"κ={bc_meta['kappa']:.2f} contact={bc_meta['contact']}")
    else:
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
        gamma_h = float(cfg.get("scenario", "handover_gamma", default=3.0))
        c0 = _handover(tables_j, solver, I, zd_eq, F_edge, sign, r_seed, z_ref, a_seed, gamma=gamma_h)
        if not c0.ok:
            print("reference seed did not converge; retrying the Shafranov radius")
            c0 = _handover(tables_j, solver, I, zd, F_edge, sign)
            n_static_solves += 1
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

    # Phase C overwrites zd.Ip with the free-boundary current. Keep the breakdown value.
    ip_breakdown_A = float(zd.Ip)

    # --- two-dimensional evolution ------------------------------------------
    ts = TSSeries(t_ms=np.array([0.0, 1.0e9]), Te_eV=np.array([100.0, 100.0]), ne=np.array([1e19, 1e19]))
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
        t_eq_s=(t_eq if dina else t_2d),
    )
    if mode_b:
        ctrl_dir = Path(cfg.get("scenario", "controllers"))
        if supply is None:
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
            "ramp_model": ramp_model,
            "shape_limit": str(cfg.get(
                "control", "shape_limit", default=("dina" if dina else "clip500"),
            )),
            "t_2d": t_2d,
            "v_up": np.asarray(sc.v_max[2:13], dtype=np.float64),
            "tu": float(sc.tu_s),
            "v_shape": None,
            "sat_count": np.zeros(11),
            "sat_steps": 0,
            "u_shape": 0.0,
            "u_coil": 0.0,
            "u_all": 0.0,
            "n_u": 0,
            "supply_init": bool(dina and supply is not None),
            "curr": curr,
        }
        (out_dir / "controllers.json").write_text(json.dumps({
            "lim": {"how": "flat-50-20-11", "file": lim.source, "period_s": 0.01},
            "div": {"how": "flat-50-20-11", "file": div.source, "period_s": 0.01},
            "current": {
                "how": "t15_2 Currcontr 11-11-11, no D",
                "active": "t<=tcont2; Sum3 adds volt.dat; termination still uses contr_cur_term",
                "term_file": cur.source,
            },
            "vert": {"how": "flat-2-2", "n_state": vert.n_state, "file": vert.source, "period_s": 0.002},
            "vert_hl": None if vert_hl is None else {"how": "flat-2-2", "n_state": vert_hl.n_state, "file": vert_hl.source},
            "vs1_signs_pf2_to_pf5": [-1, -1, 1, 1],
            "z_ref_m": z_ref,
            "z_ref": "geometric centre of the gaps_data_ramp polygon",
        }, indent=2))

    rows = []
    n_fail = 0
    n_half = 0
    n_fail_phase_c = 0
    n_half_phase_c = 0
    n_steps = 0
    vertical_stop = False
    t2d_info = None
    continuity = None
    max_dip_phase_c = 0.0
    ip_prev_phase_c = None
    last_phase_c = None
    saved_t2d = False
    ip_rel_stop = False
    ip_stop_A = None
    ip_ref_stop_A = None
    t_wall0 = time.perf_counter()
    while state.t_ms < t_end_s * 1e3 - 1e-6:
        t_s = state.t_ms * 1e-3
        dt = min(_dt_ms(t_s, cfg), t_end_s * 1e3 - state.t_ms)
        phase_c_step = dina and t_s < t_2d - 1.0e-9
        if dina and t_s <= t_eq + 1.0e-12:
            # The row written at the end of this step is DINA's Ip at that
            # same time. Looking the table up at t_s+dt puts 3 kA on the
            # 1.102 s row, where evolution still has 1 kA. The step that
            # starts at 1.200 s still takes the table's 101 kA and writes
            # it at 1.202 s. After that, tpl_cal owns tpl.
            from cedes.dina.a_dina import _upstream_tpl_A
            nxt = _upstream_tpl_A(t_s)
            if nxt is not None:
                state.ip = float(nxt)
        t_before = state.t_ms
        ne_used = float(getattr(state, "zd_ne", float("nan")))
        voltages = None
        if mode_b:
            voltages = _mode_b_voltages(
                drive, supply, controllers, state, tables_j, tables, sc, sequence, dt, turns,
            )
        trace = getattr(state, "ctrl_trace", None)
        try:
            state, rec = advance(
                state, tables_j, solver, drive, ts, cfg, np.asarray(tables.R_e), dt,
                voltages=voltages, extrapolate=not dina,
            )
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
                if phase_c_step:
                    n_half_phase_c += 1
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
                    if phase_c_step:
                        n_fail_phase_c += 1
                    print(f"failed at {state.t_ms:.1f} ms: {exc2}", flush=True)
                    break
        if trace is not None:
            state.ctrl_trace = trace
        if dina and phase_c_step:
            dt_phys = max((state.t_ms - t_before) * 1.0e-3, 0.0)
            pec_now = 0.0
            if "ech" in sc.waveforms:
                pec_now = float(sc.waveforms["ech"].at(state.t_ms * 1.0e-3)) * 1.0e6
            kappa_zd = float(rec.kappa) if np.isfinite(rec.kappa) and rec.kappa > 0.2 else 1.0
            a_half = 0.5 * abs(float(rec.R_out) - float(rec.R_in))
            R_geom = 0.5 * (float(rec.R_in) + float(rec.R_out))
            t_now = float(state.t_ms) * 1.0e-3
            R_en, a_en, filt, held_R, wide, half_lag = en01_geometry(
                a_half, eu_m, R_geom, t_now, max(dt_phys, 1.0e-9),
                filt=getattr(zd, "en01_filt", None),
                held_R=float(getattr(zd, "en01_R", float("nan"))),
                wide=bool(getattr(zd, "en01_wide", False)),
                half_lag=float(getattr(zd, "en01_half", float("nan"))),
            )
            zd = ZerodState(
                t_before * 1.0e-3, zd.ne, zd.Te, zd.Ti, zd.n_d, zd.n0, float(state.ip),
                R_en, a_en, float(rec.Z_A),
                tau_e=float(getattr(zd, "tau_e", float("nan"))),
                v_p0=float(getattr(zd, "v_p0", float("nan"))),
                v_v00=float(getattr(zd, "v_v00", float("nan"))),
                en01_filt=filt, en01_R=held_R, en01_wide=wide, en01_half=half_lag,
            )
            q_edge = float(rec.q95) if np.isfinite(rec.q95) and rec.q95 > 0.0 else None
            zd = _dina_transport(
                zd, dt_phys, pec_now, sc, imp_dir, ip=float(state.ip), kappa=kappa_zd,
                p_oh=float(rec.p_ohm), q_edge=q_edge, bt=bt_abs,
            )
            _stamp_zd(state, zd)
        n_steps += 1
        phase = sequence.update(
            state.t_ms * 1e-3, state.ip, bool(getattr(state, "iter_diag", {}).get("diverted", False)),
            bool(state.h_mode), float(state.I_e[2]) / max(float(turns[2]), 1.0),
        )
        state.iter_phase = phase
        state.phase_c_flag = int(dina and rec.t_ms <= t_2d * 1e3 + 1.0e-6)
        state.vs_open_flag = 0 if (dina and rec.t_ms <= t_2d * 1e3 + 1.0e-6) else 1
        state.lim_gain_flag = float((trace or {}).get("lim_gain", float("nan")))
        if phase_c_step:
            if ip_prev_phase_c is not None:
                max_dip_phase_c = max(
                    max_dip_phase_c,
                    abs(float(rec.Ip) - ip_prev_phase_c) / max(abs(ip_prev_phase_c), 1.0),
                )
            ip_prev_phase_c = float(rec.Ip)
            last_phase_c = rec
            if (not saved_t2d) and state.t_ms >= t_2d * 1e3 - 1.0e-3:
                saved_t2d = True
                state.save(out_dir / "t2d")
                t2d_info = {
                    "Ip": float(rec.Ip), "R_in": float(rec.R_in), "R_out": float(rec.R_out),
                    "kappa": float(rec.kappa), "Z_A": float(rec.Z_A),
                    "li3": float(rec.li3), "beta_p": float(rec.beta_p),
                    "ne_0d": ne_used, "ne_prog": None,
                    "zd_te": float(state.zd_te), "zd_ne": float(state.zd_ne),
                }
        elif last_phase_c is not None and continuity is None:
            continuity = {
                "dIp": abs(float(rec.Ip) - float(last_phase_c.Ip)) / max(abs(float(last_phase_c.Ip)), 1.0),
                "dZ_m": abs(float(rec.Z_A) - float(last_phase_c.Z_A)),
                "dRin_m": abs(float(rec.R_in) - float(last_phase_c.R_in)),
                "dRout_m": abs(float(rec.R_out) - float(last_phase_c.R_out)),
                "dli3": abs(float(rec.li3) - float(last_phase_c.li3)),
                "t_before_s": float(last_phase_c.t_ms) * 1e-3,
                "t_after_s": float(rec.t_ms) * 1e-3,
            }
            if t2d_info is not None:
                t2d_info["ne_prog"] = float(getattr(state, "iter_diag", {}).get("ne", float("nan")))
        if n_steps % history_every == 0:
            rows.append(_row(state, rec, sc))
            if n_steps % 10 == 0:
                _write_history(out_dir / "history.csv", rows)
        if n_steps <= 3 or n_steps % 20 == 0:
            z_err = float(rec.Z_A) - float(z_ref)
            print(f"t={state.t_ms/1e3:.2f}s Ip={rec.Ip/1e6:.3f} MA "
                  f"Rin={rec.R_in:.3f} Rout={rec.R_out:.3f} Z={rec.Z_A:.3f} "
                  f"Z-Zref={z_err:+.3f} κ={rec.kappa:.2f} Te={rec.te0:.0f} "
                  f"zdTe={float(getattr(state, 'zd_te', float('nan'))):.0f} "
                  f"tau={float(getattr(state, 'zd_tau_s', float('nan'))):.3f} "
                  f"Zeff={float(getattr(state, 'zd_zeff', float('nan'))):.2f} "
                  f"{getattr(state, 'zd_branch', '')} "
                  f"li3={rec.li3:.3f} out={rec.outer_res:.3e} phase={phase}", flush=True)
        if dina and phase_c_step and abs(float(rec.Z_A) - float(z_ref)) > 0.30:
            vertical_stop = True
            print(f"vertical drift at {state.t_ms/1e3:.3f}s: Z_A={rec.Z_A:.3f} "
                  f"reference={z_ref:.3f}", flush=True)
            break
        if phase == "stop":
            break
        if dina and state.t_ms >= t_vac * 1.0e3 - 1.0:
            ip_ref_now = _dina_evolution_ip_A(state.t_ms * 1.0e-3)
            rel_ip = abs(float(rec.Ip) - ip_ref_now) / max(abs(ip_ref_now), 1.0)
            if rel_ip > 0.5:
                ip_rel_stop = True
                ip_stop_A = float(rec.Ip)
                ip_ref_stop_A = ip_ref_now
                print(
                    f"Ip relative error {rel_ip:.3f} at {state.t_ms/1e3:.3f}s: "
                    f"Ip={rec.Ip:.6g} A  DINA={ip_ref_now:.6g} A",
                    flush=True,
                )
                break
    hist = out_dir / "history.csv"
    _write_history(hist, rows)
    summary = {
        "n_steps": n_steps, "n_half": n_half, "n_fail": n_fail,
        "t_end_s": state.t_ms / 1e3, "wall_s": time.perf_counter() - t_wall0,
        "ip_handover_A": float(state.ip if dina else eq.Ip),
        "ip_zerod_A": float(ip_breakdown_A),
        "passive_max_A": i_pass_max, "mode_b": mode_b, "z_ref_m": z_ref,
        "handover_R": float(state.R_A if dina else eq.R_A),
        "handover_Z": float(state.Z_A if dina else eq.Z_A),
        "ramp_model": ramp_model, "n_static_solves": int(n_static_solves),
        "lam_tol": float(cfg.get("solver", "lam_tol", default=0.5)),
    }
    if dina:
        summary["bc_trans"] = bc_meta
        summary["n_fail_phase_c"] = n_fail_phase_c
        summary["n_half_phase_c"] = n_half_phase_c
        summary["t2d"] = t2d_info
        summary["continuity_3p5"] = continuity
        summary["vertical_stop"] = vertical_stop
        summary["ip_rel_stop"] = ip_rel_stop
        summary["ip_stop_A"] = ip_stop_A
        summary["ip_ref_stop_A"] = ip_ref_stop_A
        summary["phase_c_outer_accept"] = 0.02
        summary["max_dIp_rel_phase_c"] = max_dip_phase_c
        summary["init_Te_eV"] = Te0
        summary["init_Te_keV"] = float(init_vals[1]) if len(init_vals) > 1 else None
    else:
        summary["ip_jump"] = ip_jump
    if mode_b and controllers.get("sat_steps"):
        n_sat = max(int(controllers["sat_steps"]), 1)
        u_all = float(controllers["u_all"])
        summary["shape_sat_fraction"] = [float(x) for x in np.asarray(controllers["sat_count"]) / n_sat]
        summary["u_shape_fraction"] = float(controllers["u_shape"]) / u_all if u_all else None
        summary["u_coil_fraction"] = float(controllers["u_coil"]) / u_all if u_all else None
        summary["shape_limit"] = controllers.get("shape_limit", "clip500")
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
        "c_a_tpl2": b[2] if len(b) > 2 else b[0],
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
    rsep = float(getattr(state, "rsep_m", float("nan")))
    zsep = float(getattr(state, "zsep_m", float("nan")))
    wall_m = float("nan")
    if rsep == rsep and zsep == zsep:
        _r, _z, wall_m = _closest_boundary(
            np.array([rsep]), np.array([zsep]), tables.limiter_R, tables.limiter_Z,
        )
    elif curve.size == 0:
        rsep, zsep = float("nan"), float("nan")
    if curve.size == 0:
        shape = {"R_in": float("nan"), "R_out": float("nan"), "kappa": float("nan")}
        gaps = np.full(6, np.nan)
    else:
        shape = shape_of_lcfs(curve[:, 0], curve[:, 1], float(state.R_A), float(state.Z_A))
        pts = sc.gap_points_m if sc.gap_points_m is not None else np.zeros((0, 2))
        gaps = gaps_at(pts, curve, float(state.R_A), float(state.Z_A)) if len(pts) else np.full(6, np.nan)
        if not (rsep == rsep and zsep == zsep):
            rsep, zsep, wall_m = _closest_boundary(
                curve[:, 0], curve[:, 1], tables.limiter_R, tables.limiter_Z,
            )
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
        "rsep": rsep, "zsep": zsep, "wall_m": wall_m,
    }


def _closest_boundary(lcfs_R, lcfs_Z, wall_R, wall_Z):
    """Boundary sample nearest the limiter polyline, and that distance in metres."""
    R = np.asarray(lcfs_R, dtype=np.float64).ravel()
    Z = np.asarray(lcfs_Z, dtype=np.float64).ravel()
    wall_R = np.asarray(wall_R, dtype=np.float64).ravel()
    wall_Z = np.asarray(wall_Z, dtype=np.float64).ravel()
    if R.size == 0 or wall_R.size < 2:
        return float("nan"), float("nan"), float("nan")
    step = max(R.size // 80, 1)
    best = None
    x1 = wall_R[:-1]
    y1 = wall_Z[:-1]
    dx = wall_R[1:] - x1
    dy = wall_Z[1:] - y1
    length2 = np.maximum(dx * dx + dy * dy, 1.0e-18)
    for r, z in zip(R[::step], Z[::step]):
        t = np.clip(((r - x1) * dx + (z - y1) * dy) / length2, 0.0, 1.0)
        dist = float(np.min(np.hypot(x1 + t * dx - r, y1 + t * dy - z)))
        if best is None or dist < best[0]:
            best = (dist, float(r), float(z))
    return best[1], best[2], best[0]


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
    meas = _measure(state, tables_j, tables, sc, t_s)
    z_cur = float(getattr(state, "z_cur", float("nan")))
    if z_cur != z_cur:
        z_cur = float(state.Z_A)
    i_now = np.asarray(state.I_e[:11], dtype=np.float64)
    i_ref = np.asarray(drive.coils_at(state.t_ms), dtype=np.float64)
    coil_err = i_now / 1.0e6 - i_ref / 1.0e6
    dina_gate = controllers.get("ramp_model") == "dina"
    if dina_gate:
        # Divertor matrices turn on only after |Ip| passes Ip_div. An X-point
        # does not latch them, and the coil voltage stays this controller's.
        ip_div = float(cd2["ip_div"]) * 1.0e6
        if (not sequence.divertor_latched) and abs(float(state.ip)) > ip_div:
            sequence.divertor_latched = True
            sequence.t_div_s = t_s
    else:
        sequence.observe_ip(t_s, state.ip)
    # S18 is the burn-down factor. That schedule is not this path, so u_e stays 1
    # and the Ip reference before 40 s is the live scr_data column 2.
    u_e = 1.0
    ip_ref = float(drive.scenario.ip_A(t_s))
    if dina_gate:
        from cedes.control.dina_kmc_v8 import V8State, ip_reference_MA
        v8 = controllers.setdefault("v8", V8State())
        scr_MA = ip_ref / 1.0e6
        if v8.ip_latched_MA == 0.0:
            v8.ip_latched_MA = scr_MA
        ip_ref = ip_reference_MA(t_s, scr_MA, v8.ip_latched_MA, u_e) * 1.0e6
    ip_err = float(state.ip) / 1.0e6 - ip_ref / 1.0e6
    k_ref = float(sc.waveforms["elong"].at(t_s)) if "elong" in sc.waveforms else meas["kappa"]
    latched = bool(sequence.divertor_latched)
    k_err = meas["kappa"] - k_ref
    if dina_gate and not latched:
        from cedes.control.dina_kmc_v8 import limiter_kappa
        k_err = limiter_kappa(k_err)
    u = shape_input(
        latched, k_err, meas["gap_err_m"], float(cd2["k_g4"]), ip_err, coil_err,
    )
    if dina_gate and not controllers.get("supply_init"):
        # A flattop start has no vacuum supply yet. The from-zero dina path
        # already filled this object and sets supply_init.
        supply.v = np.zeros(13, dtype=np.float64)
        supply.v[2:13] = np.asarray(drive.feedforward_volts(state.t_ms), dtype=np.float64)[:11]
        controllers["supply_init"] = True
    u_lim = _limiter_input(t_s, cd2["tcont2"], u) if dina_gate else u
    y_lim = np.asarray(controllers["lim"].step(u_lim, dt_s), dtype=np.float64)
    if latched and controllers["y_lim_frozen"] is None:
        controllers["y_lim_frozen"] = y_lim.copy()
    if latched:
        y_div = np.asarray(controllers["div"].step(u, dt_s), dtype=np.float64)
        if dina_gate:
            from cedes.control.dina_kmc_v8 import c_eob_e2, divertor_voltage, eob_saturation
            c_scale = c_eob_e2(t_s, u_e, eob_saturation(state.ip, cd2["c_a_tpl2"]))
            y_div = divertor_voltage(y_div, u_e, c_scale)
            controllers["c_eob_e2"] = c_scale
            controllers["u_e"] = u_e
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
    fb, controllers["v_shape"] = _shape_feedback(
        y_shape[:11], n_turn, str(controllers.get("shape_limit", "clip500")),
        controllers.get("v_up"), float(controllers.get("tu", 0.04)), dt_s, controllers.get("v_shape"),
    )
    if "sat_count" in controllers:
        desired = np.asarray(y_shape[:11], dtype=np.float64) * n_turn
        controllers["sat_count"] = np.asarray(controllers["sat_count"], dtype=np.float64) + (
            np.abs(desired - fb) > 1.0e-3
        )
        controllers["sat_steps"] = int(controllers.get("sat_steps", 0)) + 1
        controllers["u_shape"] = float(controllers.get("u_shape", 0.0)) + float(np.linalg.norm(u[:7]))
        controllers["u_coil"] = float(controllers.get("u_coil", 0.0)) + float(np.linalg.norm(u[8:19]))
        controllers["u_all"] = float(controllers.get("u_all", 0.0)) + float(np.linalg.norm(u))
    cmd = np.zeros(13)
    # Switch '<S77>/1': at and before tcont2 the eleven voltages are
    # Currcontr/ntur. Sum3 adds volt.dat; the feedforward is not inside
    # Currcontr. The state update runs on every call, including after the
    # switch has moved to the limiter output. The limiter gain stays 0
    # before tcont2, so fb is 0 on that side of the switch.
    y_curr = np.zeros(11, dtype=np.float64)
    curr = controllers.get("curr")
    if curr is not None:
        y_curr = _currcontr_winding(curr, i_now, i_ref, n_turn)
    if curr is not None and dina_gate and t_s <= float(cd2["tcont2"]):
        cmd[2:13] = v_ff[:11] + y_curr
    else:
        cmd[2:13] = v_ff[:11] + fb
    z_err = float(state.Z_A) - z_ref
    z_track = z_cur if dina_gate else z_err
    if dina_gate:
        opened, dzdt, z_next = _vs_release(
            t_s, float(controllers.get("t_2d", 3.5)), z_track, controllers["z_prev"], dt_s,
        )
    else:
        opened = True
        z_prev = controllers["z_prev"]
        dzdt = 0.0 if z_prev is None else (z_err - float(z_prev)) / max(dt_s, 1e-4)
        z_next = z_err
    controllers["z_prev"] = z_next
    if opened:
        i_vs_MA = float(state.I_e[11]) / 1.0e6 if state.I_e.size > 11 else 0.0
        vert = controllers["vert_hl"] if sequence.phase == "termination" and controllers["vert_hl"] is not None else controllers["vert"]
        if dina_gate:
            # t15_2 drives the block with z_cur's difference and the VS3 current.
            u_vert = float(dzdt)
        else:
            u_vert = float(np.clip(dzdt + z_err / 0.012, -2.0, 2.0))
        y_vs = substep(vert, np.array([u_vert, i_vs_MA]), dt_s, 0.002)
        y_vs1 = float(y_vs[1]) if y_vs.size > 1 else 0.0
        y_vs3 = float(y_vs[0])
        if dina_gate:
            from cedes.control.dina_kmc_v8 import DIV_VS_GAIN, V8State
            v8 = controllers.setdefault("v8", V8State())
            raw = abs(float(state.ip)) / 1.0e6 * float(cd2["c_a_tpl1"]) / 15.0
            if latched:
                gain = float(np.clip(raw, 0.0, 1.0))
                cmd[0] = gain * y_vs1
                cmd[1] = DIV_VS_GAIN * y_vs3 + v8.vs3_extra(z_cur, True)
            else:
                gain = float(np.clip(raw, 0.0, float(cd2["max_vs_lim"])))
                cmd[0] = gain * y_vs1
                cmd[1] = gain * y_vs3
        else:
            gain = _vs_gain(state.ip, latched, cd2["c_a_tpl1"], cd2["max_vs_lim"])
            cmd[0] = gain * y_vs1
            cmd[1] = gain * y_vs3
    else:
        u_vert = 0.0
        y_vs = np.zeros(2)
        gain = 0.0
        cmd[0] = 0.0
        cmd[1] = 0.0
    if dina_gate:
        from cedes.control.dina_kmc_v8 import V8State, c_eob_e2
        v8 = controllers.setdefault("v8", V8State())
        # Freeze on the previous rail-limited CS1 voltage, not this step's command.
        v_cs1 = float(supply.v[4]) if supply.v is not None and np.size(supply.v) > 4 else 0.0
        v_max = 4200.0
        if controllers.get("v_up") is not None and len(controllers["v_up"]) > 2:
            v_max = float(controllers["v_up"][2])
        _ipint, extra = v8.ip_integral(t_s, ip_err, latched, v_cs1, v_max)
        cmd[2:13] = cmd[2:13] + extra
        if "c_eob_e2" not in controllers:
            from cedes.control.dina_kmc_v8 import eob_saturation
            controllers["c_eob_e2"] = c_eob_e2(
                t_s, u_e, eob_saturation(state.ip, cd2["c_a_tpl2"]),
            )
            controllers["u_e"] = u_e
    winding = supply.step(cmd, i_now, dt_s)
    state.ctrl_trace = {
        "v": winding.copy(), "v_cmd": cmd.copy(), "gap_err_m": meas["gap_err_m"].copy(),
        "gaps_m": meas["gaps_m"].copy(), "R_in": meas["R_in"], "R_out": meas["R_out"],
        "kappa_m": meas["kappa"], "z_ref": z_ref, "z_err": z_err, "dzdt": dzdt,
        "u_vert": u_vert,
        "vs_gain": gain, "w_lim": w_lim, "ip_ref": ip_ref,
        "lim_gain": _gain_cont2(t_s, cd2["tcont2"], cd2["dtcont2"]),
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
        "z_cur": float(getattr(state, "z_cur", float("nan"))),
        "li3": rec.li3, "beta_p": rec.beta_p, "i_ves": rec.i_ves,
        "lam": rec.lam, "n_newton": rec.n_newton,
        "zd_te": float(getattr(state, "zd_te", float("nan"))),
        "zd_ti": float(getattr(state, "zd_ti", float("nan"))),
        "zd_ne": float(getattr(state, "zd_ne", float("nan"))),
        "zd_nd": float(getattr(state, "zd_nd", float("nan"))),
        "zd_nprog": float(getattr(state, "zd_nprog", float("nan"))),
        "zd_tau_s": float(getattr(state, "zd_tau_s", float("nan"))),
        "zd_zeff": float(getattr(state, "zd_zeff", float("nan"))),
        "zd_q": float(getattr(state, "zd_q", float("nan"))),
        "zd_branch": getattr(state, "zd_branch", ""),
        "zd_fbe": float(getattr(state, "zd_fbe", float("nan"))),
        "zd_fw": float(getattr(state, "zd_fw", float("nan"))),
        "zd_pline": float(getattr(state, "zd_pline", float("nan"))),
        "zd_qlos": float(getattr(state, "zd_qlos", float("nan"))),
        "phase_c": int(getattr(state, "phase_c_flag", 0)),
        "outer_res": rec.outer_res,
        "outer_conv": int(bool(rec.outer_conv)),
        "vs_open": int(getattr(state, "vs_open_flag", 0)),
        "lim_gain": float(getattr(state, "lim_gain_flag", float("nan"))),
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


def run_flattop(cfg: Config, t_end_s: float, out_dir: Path, history_every: int = 1,
                from_dina: str | None = None, resume: str | None = None) -> dict:
    """Mode B from a DINA handover, or from a CEDES snapshot. No ramp-up."""
    from cedes.control.kmc import SampleHold, load_flat, load_shaped, shape_input
    from cedes.control.power_supply import PowerSupply
    from cedes.coupling.step import first_current_quench
    from cedes.startup.flattop_start import (
        apply_bumpless, build_flattop_state, load_runtime, save_runtime, sequence_from_handoff,
    )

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
    turns = np.asarray(sc.turns, dtype=np.float64)
    sign = 1.0
    F_edge = abs(float(drive.F))
    solver = solver_for(tables_j)
    cd2 = _control_data2(Path(root) / "dat" / "control_data2.dat")
    z_ref = _reference_seed(sc, 75.0)[0]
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
        "y_lim_frozen": np.zeros(11),
        "z_prev": None,
        "cd2": cd2,
        "z_ref": z_ref,
        "ramp_model": "dina",
        "shape_limit": str(cfg.get("control", "shape_limit", default="dina")),
        "t_2d": 3.5,
        "v_up": np.asarray(sc.v_max[2:13], dtype=np.float64),
        "tu": float(sc.tu_s),
        "v_shape": None,
        "sat_count": np.zeros(11),
        "sat_steps": 0,
        "u_shape": 0.0,
        "u_coil": 0.0,
        "u_all": 0.0,
        "n_u": 0,
        "supply_init": False,
    }
    handoff_report = None
    if resume:
        state, sequence = load_runtime(Path(resume), supply, controllers)
        z_ref = float(controllers["z_ref"])
        eq_ip = float(state.ip)
        n_static = 0
    else:
        units_path = cfg.path(cfg.get(
            "machine", "units", default="data/iter/calibration/units.json",
        ))
        started = build_flattop_state(
            cfg, tables, tables_j, solver, F_edge, z_ref, Path(from_dina), units_path,
        )
        state = started.state
        handoff_report = started.report
        (out_dir / "handoff_report.json").write_text(json.dumps(handoff_report, indent=2))
        sequence = sequence_from_handoff(sc, cd2, started.handoff.t_div_s, state.t_ms * 1.0e-3)
        # Shape input on the handover equilibrium, for the bumpless divertor state.
        meas = _measure(state, tables_j, tables, sc, state.t_ms * 1.0e-3)
        i_now = np.asarray(state.I_e[:11], dtype=np.float64)
        i_ref = np.asarray(drive.coils_at(state.t_ms), dtype=np.float64)
        coil_err = i_now / 1.0e6 - i_ref / 1.0e6
        ip_ref = float(drive.scenario.ip_A(state.t_ms * 1.0e-3))
        ip_err = float(state.ip) / 1.0e6 - ip_ref / 1.0e6
        k_ref = float(sc.waveforms["elong"].at(state.t_ms * 1.0e-3)) if "elong" in sc.waveforms else meas["kappa"]
        u0 = shape_input(True, meas["kappa"] - k_ref, meas["gap_err_m"], float(cd2["k_g4"]), ip_err, coil_err)
        bumpless = apply_bumpless(controllers, supply, state, started.handoff, u0, turns)
        handoff_report["bumpless"] = bumpless
        (out_dir / "handoff_report.json").write_text(json.dumps(handoff_report, indent=2, default=float))
        eq_ip = float(started.eq.Ip)
        n_static = 1
        # Coil currents versus scr_data, reported, not a gate.
        scr = drive.coils_at(state.t_ms)
        coil_rel = []
        for k in range(min(11, scr.size)):
            den = max(abs(float(scr[k])), 1.0)
            coil_rel.append(abs(float(state.I_e[k]) - float(scr[k])) / den)
        handoff_report["coil_rel_vs_scr"] = coil_rel
        handoff_report["coil_rel_over_5pct"] = [k for k, r in enumerate(coil_rel) if r > 0.05]
        (out_dir / "handoff_report.json").write_text(json.dumps(handoff_report, indent=2, default=float))
    rows = []
    n_fail = 0
    n_half = 0
    n_steps = 0
    vertical_stop = False
    t_wall0 = time.perf_counter()
    stop_on = str(cfg.get("scenario", "stop_on", default="") or "")
    snap_every = float(cfg.get("time", "snapshot_every_ms", default=0) or 0)
    wall_budget = float(cfg.get("time", "wall_budget_s", default=1080.0))
    wall_hit = False
    last_snap = float(state.t_ms)
    t_h = float(state.t_ms) * 1.0e-3
    save_runtime(out_dir / "snapshot_start", state, supply, controllers, sequence)
    while state.t_ms < t_end_s * 1e3 - 1e-6:
        t_s = state.t_ms * 1e-3
        dt = min(_dt_ms(t_s, cfg), t_end_s * 1e3 - state.t_ms)
        voltages = _mode_b_voltages(
            drive, supply, controllers, state, tables_j, tables, sc, sequence, dt, turns,
        )
        trace = getattr(state, "ctrl_trace", None)
        try:
            state, rec = advance(state, tables_j, solver, drive, ts_dummy(), cfg, np.asarray(tables.R_e), dt, voltages=voltages)
        except StepError as exc:
            print(f"retry at {state.t_ms:.1f} ms without extrapolation: {exc}", flush=True)
            try:
                state, rec = advance(
                    state, tables_j, solver, drive, ts_dummy(), cfg, np.asarray(tables.R_e), dt,
                    voltages=voltages, extrapolate=False,
                )
            except StepError:
                n_half += 1
                try:
                    state, rec = advance(
                        state, tables_j, solver, drive, ts_dummy(), cfg, np.asarray(tables.R_e), dt / 2,
                        voltages=voltages, extrapolate=False,
                    )
                    state, rec = advance(
                        state, tables_j, solver, drive, ts_dummy(), cfg, np.asarray(tables.R_e), dt / 2,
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
            print(f"t={state.t_ms/1e3:.3f}s Ip={rec.Ip/1e6:.3f} MA "
                  f"Rin={rec.R_in:.3f} Rout={rec.R_out:.3f} Z={rec.Z_A:.3f} "
                  f"κ={rec.kappa:.3f} Te={rec.te0:.0f} li3={rec.li3:.3f} "
                  f"phase={phase}", flush=True)
        if abs(float(rec.Z_A) - 0.124) > 0.30:
            vertical_stop = True
            print(f"vertical drift at {state.t_ms/1e3:.3f}s: Z_A={rec.Z_A:.3f}", flush=True)
            break
        if time.perf_counter() - t_wall0 > wall_budget:
            wall_hit = True
            print(f"wall-clock budget {wall_budget:.0f}s at t={state.t_ms/1e3:.3f}s", flush=True)
            break
        if snap_every > 0 and state.t_ms - last_snap >= snap_every - 1.0e-6:
            slot = out_dir / f"snapshot_{state.t_ms/1e3:.3f}s"
            save_runtime(slot, state, supply, controllers, sequence)
            last_snap = float(state.t_ms)
            print(f"snapshot {slot.name}", flush=True)
        if stop_on == "termination" and phase == "termination":
            print(f"termination at {state.t_ms/1e3:.3f}s", flush=True)
            break
        if phase == "stop":
            break
    _write_history(out_dir / "history.csv", rows)
    save_runtime(out_dir / "snapshot_end", state, supply, controllers, sequence)
    t_end_reached = float(state.t_ms) / 1.0e3
    ip = np.array([r["Ip"] for r in rows], dtype=np.float64) if rows else np.zeros(0)
    tt = np.array([r["t_s"] for r in rows], dtype=np.float64) if rows else np.zeros(0)
    if tt.size:
        dt_w = np.diff(tt, prepend=t_h)
        dt_w = np.clip(dt_w, 0.0, None)
        err = np.abs(ip - 15.0e6) / 15.0e6
        den = float(np.sum(dt_w))
        mean_err = float(np.sum(dt_w * err) / den) if den > 0 else float("nan")
        early = (tt >= t_h) & (tt <= t_h + 15.0)
        # 75–90 s when the run covers it; otherwise the first 15 s.
        window = (tt >= 75.0) & (tt <= 90.0)
        use = window if np.any(window) else early
        mean_early = float(np.sum(dt_w[use] * err[use]) / max(float(np.sum(dt_w[use])), 1.0e-12))
        max_err = float(np.max(err))
        min_ip = float(np.min(ip))
        max_z = float(np.max(np.abs(np.array([r["Z_A"] for r in rows]) - 0.124)))
        diverted_all = all(int(r["diverted"]) == 1 for r in rows)
        cq = first_current_quench(tt * 1.0e3, ip)
    else:
        mean_err = mean_early = max_err = min_ip = max_z = float("nan")
        diverted_all = False
        cq = None
    # Continuity over the first second, step to step.
    cont_fail = []
    if tt.size >= 2:
        for i in range(1, tt.size):
            if tt[i] > t_h + 1.0:
                break
            dip = abs(ip[i] - ip[i - 1]) / max(abs(ip[i - 1]), 1.0)
            dz = abs(float(rows[i]["Z_A"]) - float(rows[i - 1]["Z_A"]))
            if dip > 0.005 or dz > 0.01:
                cont_fail.append({"t_s": float(tt[i]), "dIp": dip, "dZ_m": dz})
    i_cs1 = float(state.I_e[2]) / max(float(turns[2]), 1.0)
    summary = {
        "n_steps": n_steps, "n_half": n_half, "n_fail": n_fail,
        "t_h_s": t_h, "t_end_s": t_end_reached, "t_EOF_s": t_end_reached,
        "wall_s": time.perf_counter() - t_wall0,
        "ip_handover_A": eq_ip,
        "phase": sequence.phase,
        "i_cs1_per_turn_A": i_cs1,
        "termination": sequence.phase == "termination",
        "reached_660": t_end_reached >= 660.0 - 1.0e-3,
        "ip_mean_rel": mean_err,
        "ip_mean_rel_75_90": mean_early,
        "ip_max_rel": max_err,
        "ip_min_A": min_ip,
        "max_abs_Z_minus_0p124_m": max_z,
        "vertical_stop": vertical_stop,
        "diverted_all": diverted_all,
        "first_current_quench_s": None if cq is None else float(cq) * 1.0e-3,
        "continuity_first_1s_fail": cont_fail[:8],
        "continuity_first_1s_ok": len(cont_fail) == 0,
        "n_static_solves": n_static,
        "lam_tol": float(cfg.get("solver", "lam_tol", default=0.5)),
        "outer_accept": float(cfg.get("solver", "outer_accept", default=0.08)),
        "shape_limit": controllers.get("shape_limit"),
        "from_dina": from_dina,
        "resume": resume,
        "wall_budget_s": wall_budget,
        "wall_budget_hit": wall_hit,
        "z_ref_m": z_ref,
        "handoff": handoff_report,
    }
    if controllers.get("sat_steps"):
        n_sat = max(int(controllers["sat_steps"]), 1)
        summary["shape_sat_fraction"] = [float(x) for x in np.asarray(controllers["sat_count"]) / n_sat]
    no_break = (
        n_fail == 0 and not vertical_stop and cq is None and min_ip >= 10.5e6 and diverted_all
        and max_z <= 0.30
    )
    reached = sequence.phase == "termination" or t_end_reached >= min(t_end_s, 660.0) - 1.0e-2
    summary["accept_ip"] = bool(np.isfinite(mean_err) and mean_err < 0.05)
    summary["accept_intact"] = bool(no_break)
    summary["accept_reached"] = bool(reached)
    summary["accept"] = bool(summary["accept_ip"] and summary["accept_intact"] and summary["accept_reached"])
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def ts_dummy():
    """No Thomson file. The ITER path replaces this density."""
    return TSSeries(t_ms=np.array([0.0, 1.0e9]), Te_eV=np.array([100.0, 100.0]), ne=np.array([1.0e19, 1.0e19]))


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m cedes.iter_discharge")
    p.add_argument("config")
    p.add_argument("--t-end-s", type=float, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--set", action="append", default=None, help="dotted override, parsed as YAML")
    p.add_argument("--from-dina", default=None, help="DINA handover directory")
    p.add_argument("--resume", default=None, help="CEDES flattop snapshot directory")
    args = p.parse_args(argv)
    cfg = Config.load(args.config, sets=args.set)
    t_end = float(args.t_end_s if args.t_end_s is not None else cfg.get("scenario", "t_end_s", default=120.0))
    out = Path(args.out or cfg.get("output", "dir", default="runs/iter_A1"))
    if not out.is_absolute():
        out = cfg.root / out
    run(cfg, t_end, out, from_dina=args.from_dina, resume=args.resume)


if __name__ == "__main__":
    main()
