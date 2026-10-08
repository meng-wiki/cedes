"""Initial equilibrium and the time loop."""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from cedes.config import Config, require_alpha, require_beta
from cedes.coupling.state import State
from cedes.coupling.step import StepError, advance
from cedes.equilibrium.geometry import geometry_from_equilibrium
from cedes.equilibrium.profiles import make_profile, resample
from cedes.equilibrium.static import solve_static, solver_for
from cedes.io.adapters.equil_txt import UnitScale, load_equil_txt
from cedes.io.adapters.tokamak_config import load_machine
from cedes.io.experiment import load_experiment, load_turns
from cedes.machine.tables import build_tables
from cedes.cde.solver import init_from_current_jit
from cedes.control.vs_pid import PidState
from cedes.transport.prescribed import (
    KineticState, pressure_factor, pressure_from_pprime, _shape,
)
from cedes.transport.ts import load_ts, sample_ts


def _psi_span_rel(psi, psi_ck, mask, psi_A, psi_B) -> float:
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        m = np.ones(np.shape(psi), dtype=bool)
    span = max(abs(float(psi_A) - float(psi_B)), 1e-8)
    err = np.asarray(psi)[m] - np.asarray(psi_ck)[m]
    return float(np.sqrt(np.mean(err ** 2)) / span)


def _hash_tables(tables) -> str:
    blob = np.ascontiguousarray(np.asarray(tables.M_ee)[:8, :8])
    return hashlib.sha1(blob.tobytes()).hexdigest()[:16]


def build_initial_state(cfg: Config, t_end_override: float | None = None):
    machine = load_machine(
        cfg.path(cfg.get("machine", "config")),
        cfg.path(cfg.get("machine", "gridrange")),
    )
    tables = build_tables(machine, cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="data/exl50u/tables_cache")))
    tables_j = tables.to_jax()
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    exp = load_experiment(
        cfg.path(cfg.get("experiment", "csv")),
        turns,
        t_offset_ms=float(cfg.get("experiment", "t_offset_ms", default=500.0)),
        disconnected=tuple(cfg.get("experiment", "disconnected_circuits", default=[4, 5])),
    )
    exp = _mode_view(cfg, exp)
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot)
    units = UnitScale.from_json(cfg.path(cfg.get("machine", "units")))
    ck = load_equil_txt(cfg.path(cfg.get("resume_from")), units)
    F_edge = exp.F_edge(cfg.t_start_ms, cfg.t_end_ms if t_end_override is None else t_end_override,
                        n_tf=int(cfg.get("machine", "n_tf_turns", default=24)))
    I_known = exp.coils_at(ck.t_ms)
    ref = np.array(ck.I_circ[:11], dtype=np.float64)
    for circ in exp.disconnected:
        ref[int(circ) - 1] = 0.0
    rel = np.max(np.abs(I_known - ref) / np.maximum(np.abs(ref), 1.0))
    if rel > 1.0e-2:
        raise SystemExit(f"known currents differ from the checkpoint by {rel:.3e}")
    if rel > 1.0e-3:
        print(f"warning: known-current relative mismatch {rel:.3e} (spike filter)")
    spec = make_profile(ck.s_nodes, ck.pprime, ck.ffprime, ck.Ip, F_edge)
    solver = solver_for(tables_j)
    t0 = time.perf_counter()
    eq = solve_static(
        tables_j, spec, ck.I_circ[:13], ck.I_pass[:180], ck.psi_pl,
        sign_ip=float(np.sign(ck.Ip) or 1.0), R_ref=ck.R_mag,
        max_iter=30, tol=1e-10, solver=solver,
    )
    print(f"static GS {time.perf_counter()-t0:.1f}s  R={eq.R_A:.4f} Z={eq.Z_A:.4f} "
          f"dR={1e3*(eq.R_A-ck.R_mag):+.2f}mm lam={eq.lam:.4f} conv={eq.converged}")
    if not eq.converged or not eq.has_axis:
        raise SystemExit("static equilibrium did not converge")
    sign = float(np.sign(ck.Ip) or 1.0)
    prof = make_profile(ck.s_nodes, ck.pprime * eq.lam, ck.ffprime * eq.lam, ck.Ip, F_edge)
    geo = geometry_from_equilibrium(
        jnp.asarray(eq.psi), tables_j.R, tables_j.Z, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B,
        bool(eq.diverted), prof, 1.0,
    )
    F_half = 0.5 * (geo.F[:-1] + geo.F[1:])
    u = np.asarray(init_from_current_jit(
        -sign * eq.psi_B, jnp.asarray(geo.I_half), jnp.asarray(F_half),
        jnp.asarray(geo.K_half), geo.h,
    ))
    # Shape fit of the checkpoint pressure against the default density shape.
    p_ck = pressure_from_pprime(ck.s_nodes, ck.pprime * eq.lam, eq.psi_A, eq.psi_B)
    # Map pressure onto rho using s of the checkpoint vs geometry s.
    p_on_rho = resample(ck.s_nodes, p_ck, geo.s)
    ts0 = sample_ts(ts, ck.t_ms)
    t_ck = float(ck.t_ms)
    alpha = require_alpha(cfg.at("transport", "alpha_te", t_ms=t_ck, default=2.0), "alpha_te")
    require_alpha(cfg.at("transport", "alpha_ne", t_ms=t_ck, default=2.0), "alpha_ne")
    beta = require_beta(cfg.at("transport", "beta_te", t_ms=t_ck, default=1.5), "beta_te")
    beta_ne = cfg.at("transport", "beta_ne", t_ms=t_ck, default=1.0)
    require_beta(float(beta_ne), "beta_ne")
    ne_frac = float(cfg.at("transport", "ne_edge_frac", t_ms=t_ck, default=0.4))
    ne_shape = ne_frac + (1.0 - ne_frac) * np.maximum(1.0 - geo.rho ** 2.0, 0.0) ** 1.0
    te_edge = float(cfg.at("transport", "te_edge_eV", t_ms=t_ck, default=20.0))
    te_guess = max(ts0["Te_eV"], te_edge + 1.0)
    m = (geo.rho <= 0.95) & (geo.rho >= 0.0)
    target = p_on_rho[m] / np.maximum(ne_shape[m], 1e-6)
    target = target / max(float(target[0]), 1e-12)
    te_n = _shape(geo.rho[m], te_guess, te_edge, alpha, beta)
    te_n = te_n / max(float(te_n[0]), 1e-12)
    resid = float(np.sqrt(np.mean((target - te_n) ** 2)) / (np.sqrt(np.mean(target ** 2)) + 1e-12))
    print(f"Te shape alpha={alpha:.3f} beta={beta:.3f} resid={resid:.3f}")
    # Core values from the anchor at t0, using the configured Te shape.
    from cedes.coupling.step import _rho_ts
    rho_ts, inside = _rho_ts(eq.psi, tables_j, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B, eq.mask, geo, cfg)
    kin = KineticState(alpha, beta, ts0["Te_eV"], ts0["ne"], 1.0, float(ck.t_ms))
    # r0 = p_ck(0) / p_model(0) once Te0, ne0 are anchored. Compute a provisional model.
    from cedes.transport.prescribed import anchor_core
    te0 = ts0["Te_eV"]
    if inside and rho_ts <= 0.9:
        got = anchor_core(ts0["Te_eV"], te_edge, rho_ts, alpha, beta)
        if got is not None:
            te0 = got
    f = max((1.0 - rho_ts ** 2.0) ** 1.0, 1e-6) if inside else 1.0
    ne0 = ts0["ne"] / max(ne_frac + (1.0 - ne_frac) * f, 1e-6)
    from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
    factor = pressure_factor(
        float(cfg.get("transport", "ti_over_te", default=0.6)),
        zeff_of(coeff_from_cfg(cfg)),
        float(cfg.get("transport", "impurity_z", default=5)),
    )
    from cedes.constants import E_CHARGE
    ne_edge = ne_frac * ne0
    ne = _shape(geo.rho, ne0, ne_edge, 2.0, 1.0)
    Te = _shape(geo.rho, te0, te_edge, alpha, beta)
    p_model0 = E_CHARGE * factor * ne[0] * Te[0]
    r0 = float(p_on_rho[0] / max(p_model0, 1.0))
    I_e = np.concatenate([np.asarray(ck.I_circ[:13], dtype=np.float64),
                          np.asarray(ck.I_pass[:180], dtype=np.float64)])
    Iy = np.asarray(eq.Iy, dtype=np.float64)
    state = State(
        t_ms=float(ck.t_ms), psi_pl=np.asarray(eq.psi_pl), psi_pl_prev=np.asarray(eq.psi_pl),
        I_e=I_e, Iy=Iy, Iy_prev=Iy.copy(), lam=float(eq.lam),
        u=u, Phi_b=float(geo.Phi_b),
        s_ff=np.asarray(geo.s),
        ffprime=resample(ck.s_nodes, ck.ffprime * eq.lam, geo.s),
        s_ck=np.asarray(ck.s_nodes),
        pprime_ck=np.asarray(ck.pprime) * float(eq.lam),
        pid=PidState(), alpha_te=alpha, beta_te=beta, te0=te0, ne0=ne0, r0=r0,
        t0_ms=float(ck.t_ms), R_A=float(eq.R_A), Z_A=float(eq.Z_A),
        psi_A=float(eq.psi_A), psi_B=float(eq.psi_B),         sign_ip=sign, F_edge=float(F_edge), ip=float(eq.Ip),
        yaml_text=json.dumps(cfg.raw), table_hash=_hash_tables(tables),
    )
    bundle = {
        "cfg": cfg, "tables": tables_j, "solver": solver, "exp": exp, "ts": ts,
        "R_phys": np.asarray(tables.R_e), "machine": machine, "eq": eq, "ck": ck,
        "geo0": geo, "shape_resid": resid,
    }
    return state, bundle


def resume_bundle(cfg: Config, path: Path, t_end_override: float | None = None):
    """Load a cedes checkpoint and the machine tables it was built with."""
    state = State.load(path)
    machine = load_machine(
        cfg.path(cfg.get("machine", "config")),
        cfg.path(cfg.get("machine", "gridrange")),
    )
    tables = build_tables(machine, cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="data/exl50u/tables_cache")))
    digest = _hash_tables(tables)
    if state.table_hash and state.table_hash != digest:
        raise SystemExit(f"table hash {digest} does not match checkpoint {state.table_hash}")
    tables_j = tables.to_jax()
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    exp = load_experiment(
        cfg.path(cfg.get("experiment", "csv")),
        turns,
        t_offset_ms=float(cfg.get("experiment", "t_offset_ms", default=500.0)),
        disconnected=tuple(cfg.get("experiment", "disconnected_circuits", default=[4, 5])),
    )
    exp = _mode_view(cfg, exp)
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot)
    return state, {
        "cfg": cfg, "tables": tables_j, "solver": solver_for(tables_j),
        "exp": exp, "ts": ts, "R_phys": np.asarray(tables.R_e),
    }


def run_loop(state, bundle, t_end_ms: float, out_dir: Path, checkpoint_at: list[float] | None = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = bundle["cfg"]
    dt = cfg.dt_ms
    rows = []
    t_wall = []
    every = float(cfg.get("time", "snapshot_every_ms", default=10.0))
    while state.t_ms < t_end_ms - 1e-9:
        step_dt = min(dt, t_end_ms - state.t_ms)
        t1 = time.perf_counter()
        try:
            state, rec = advance(
                state, bundle["tables"], bundle["solver"], bundle["exp"], bundle["ts"],
                cfg, bundle["R_phys"], step_dt,
            )
        except StepError as exc:
            print(f"step at {state.t_ms:.1f} failed ({exc}); retrying as two half steps")
            start = state
            sub = None
            for n_sub in (2, 4):
                try:
                    state, sub = start, []
                    for _ in range(n_sub):
                        state, r = advance(
                            state, bundle["tables"], bundle["solver"], bundle["exp"], bundle["ts"],
                            cfg, bundle["R_phys"], step_dt / n_sub,
                        )
                        sub.append(r)
                    break
                except StepError as exc2:
                    sub = None
                    if n_sub == 4:
                        _dump_failure(out_dir, start, exc2)
                        raise SystemExit(2) from exc2
                    print(f"half steps at {start.t_ms:.1f} failed ({exc2}); retrying as four quarter steps")
            rows.extend(sub[:-1])
            rec = sub[-1]
        wall = time.perf_counter() - t1
        t_wall.append(wall)
        rows.append(rec)
        print(f"t={rec.t_ms:.1f} Ip={rec.Ip/1e3:.2f}kA R={rec.R_A:.4f} Z={rec.Z_A*1e3:.2f}mm "
              f"lam={rec.lam:.4f} geo={rec.n_geo} {wall:.2f}s")
        if checkpoint_at and any(abs(state.t_ms - c) < 0.2 for c in checkpoint_at):
            state.save(out_dir / f"checkpoint_{int(round(state.t_ms))}ms")
        if every > 0 and abs(state.t_ms / every - round(state.t_ms / every)) < 0.2 / every:
            snap = out_dir / "snapshots"
            snap.mkdir(parents=True, exist_ok=True)
            np.savez(
                snap / f"psi_t{int(round(state.t_ms)):04d}.npz",
                t_ms=state.t_ms, psi_pl=state.psi_pl, I_e=state.I_e, ip=state.ip,
            )
    _write_summary(out_dir / "evolution_summary.csv", rows)
    (out_dir / "timing.json").write_text(json.dumps({
        "n_steps": len(rows),
        "wall_s": t_wall,
        "wall_mean_s": float(np.mean(t_wall)) if t_wall else 0.0,
        "wall_total_s": float(np.sum(t_wall)),
    }, indent=2))
    state.save(out_dir / f"checkpoint_{int(round(state.t_ms))}ms")
    return state, rows


def _mode_view(cfg, exp):
    """Predictive runs only ever see the shot file without its measured Ip."""
    from cedes.coupling.step import run_mode
    from cedes.io.experiment import without_ip
    return without_ip(exp) if run_mode(cfg) == "predictive" else exp


def _dump_failure(out_dir: Path, state, exc: BaseException) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state.save(out_dir / "checkpoint_last")
    (out_dir / "fail_diagnostics.json").write_text(json.dumps({
        "t_ms": state.t_ms, "error": str(exc), "trace": traceback.format_exc(),
    }, indent=2))


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(prog="cedes.run")
    parser.add_argument("config")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--t-end", type=float, default=None, help="absolute end time [ms]")
    parser.add_argument("--duration-ms", type=float, default=None,
                        help="run length [ms] measured from the loaded state")
    parser.add_argument("--checkpoint-at-ms", type=float, action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--set", dest="sets", action="append", default=[])
    parser.add_argument("--engine", choices=("host", "pure"), default=None,
                        help="host: Python step loop; pure: traced step under lax.scan (default: solver.engine)")
    args = parser.parse_args(argv)
    cfg = Config.load(args.config, args.sets)
    if args.resume_from:
        cfg.raw["resume_from"] = args.resume_from
    if args.t_end is not None and args.duration_ms is not None:
        raise SystemExit("give only one of --t-end and --duration-ms")
    if args.duration_ms is not None and args.duration_ms <= 0.0:
        raise SystemExit("--duration-ms must be positive")
    if args.t_end is not None:
        cfg.raw.setdefault("time", {})["t_end_ms"] = args.t_end
    out = Path(args.out or cfg.get("output", "dir", default="runs/14795_800_900"))
    if not out.is_absolute():
        out = cfg.root / out
    resume = Path(cfg.raw["resume_from"])
    if not resume.is_absolute():
        resume = cfg.root / resume
    if not resume.exists():
        raise SystemExit(f"checkpoint {resume} not found. Put the 800 ms equil.txt there "
                         "(same format as data/exl50u/checkpoints/14795_v01_800ms/equil.txt).")
    if resume.is_dir() or resume.name == "state.npz":
        state, bundle = resume_bundle(cfg, resume, args.t_end)
    else:
        state, bundle = build_initial_state(cfg, args.t_end)
        (out).mkdir(parents=True, exist_ok=True)
        (out / "init_diagnostics.json").write_text(json.dumps({
            "R_A": state.R_A, "Z_A": state.Z_A,
            "R_ck": float(bundle["ck"].R_mag), "Z_ck": float(bundle["ck"].Z_mag),
            "dR_mm": 1.0e3 * (state.R_A - bundle["ck"].R_mag),
            "dZ_mm": 1.0e3 * (state.Z_A - bundle["ck"].Z_mag),
            "psi_span_rel": _psi_span_rel(bundle["eq"].psi, bundle["ck"].psi, bundle["eq"].mask,
                                          bundle["eq"].psi_A, bundle["eq"].psi_B),
            "lam": state.lam, "Ip": state.ip,
            "alpha_te": state.alpha_te, "beta_te": state.beta_te,
            "shape_resid": bundle["shape_resid"],
            "te0": state.te0, "ne0": state.ne0, "r0": state.r0,
            "table_hash": state.table_hash,
        }, indent=2))
    out.mkdir(parents=True, exist_ok=True)
    # The configuration after --set, so cedes.compare and cedes.calibrate see what actually ran.
    (out / "config_effective.json").write_text(json.dumps({"root": str(cfg.root), "raw": cfg.raw}, indent=2))
    t_end = float(state.t_ms) + float(args.duration_ms) if args.duration_ms is not None else cfg.t_end_ms
    engine = args.engine or str(cfg.get("solver", "engine", default="host"))
    if engine == "pure":
        from cedes.pure.driver import run as run_pure
        run_pure(state, bundle, t_end, out)
    elif engine == "host":
        run_loop(state, bundle, t_end, out, args.checkpoint_at_ms)
    else:
        raise SystemExit(f"solver.engine must be host or pure, got {engine!r}")


def _write_summary(path: Path, rows, extra=()) -> None:
    from cedes.io.writer import write_summary
    write_summary(path, rows, extra)


if __name__ == "__main__":
    main()
