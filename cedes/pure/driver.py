"""Host side of the pure engine: static data, input tables, state conversion, records.

Nothing here runs inside a step. ``build`` turns a configuration and the run
bundle into a ``Model``; ``inputs`` tabulates everything the step reads from
the experiment and the configuration on a quarter-step clock (so half and
quarter retries find their inputs); ``to_pure``/``to_host`` convert states.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cedes.pure.model import N_S, Model, PState

_KNOB_SERIES = ("te_scale", "te_offset", "ne_scale", "ne_offset", "alpha_ne", "beta_ne", "te_edge",
                "ne_edge_frac", "ti_over_te", "f_rad", "chi_c", "sigma_scale")


def _check(cfg):
    from cedes.coupling.ip_fit import is_off
    from cedes.coupling.step import run_mode
    if str(cfg.get("solver", "outer", default="legacy")) != "anderson":
        raise ValueError("solver.engine: pure needs solver.outer: anderson")
    if str(cfg.get("transport", "te_shape", default="analytic")) != "ohmic":
        raise ValueError("solver.engine: pure needs transport.te_shape: ohmic")
    if bool((cfg.get("ec_heating", default=None) or {}).get("enabled", False)):
        raise ValueError("solver.engine: pure does not support ec_heating")
    bs = cfg.get("cde", "bootstrap", default=False)
    if bs not in (None, False) and not (isinstance(bs, str) and bs.lower() in ("false", "off", "none")):
        raise ValueError("solver.engine: pure does not support cde.bootstrap yet; use solver.engine: host")
    for k in ("te0_override", "ne0_override"):
        if cfg.get("transport", k, default=None) not in (None, "null"):
            raise ValueError(f"solver.engine: pure does not support transport.{k}")
    if run_mode(cfg) == "interpretive":
        block = cfg.get("ip_fit", default=None)
        if is_off(block) or (block.get("scalar", "chi_shape") if isinstance(block, dict) else str(block)) != "chi_shape":
            raise ValueError("solver.engine: pure supports ip_fit.scalar: chi_shape in interpretive mode")


def build(cfg, bundle, state) -> Model:
    from cedes.circuits import reduced_resistance
    from cedes.closure import load_closure
    from cedes.coupling.ip_fit import fit_spec
    from cedes.coupling.step import _sawtooth_cfg, _vs_mode, run_mode
    from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
    _check(cfg)
    t = bundle["tables"]
    turns = bundle["exp"].turns
    vs_cfg = cfg.get("vs_pid", default={}) or {}
    coeff = coeff_from_cfg(cfg)
    saw = dict(_sawtooth_cfg(cfg))
    saw.setdefault("ne_relax_ms", 10.0)
    for key, default in (("rho1_min", 0.0), ("s_crit", 0.0)):
        saw.setdefault(key, default)
    t0 = float(state.t_ms)
    if run_mode(cfg) == "predictive":
        cl = load_closure(cfg.path(cfg.get("closure", "params", default="configs/closure_14795.yaml")))
        fit = {"mode": "predictive", "scalar": cl.scalar, "lo": float(cl.bounds[0]), "hi": float(cl.bounds[1]),
               "sigma_base": float(cfg.get("closure", "sigma_base", default=1.0))}
    else:
        sp = fit_spec(cfg, t0)
        fit = {"mode": "interpretive", "scalar": sp.scalar, "kp": sp.kp, "ti_ms": sp.ti_ms, "tf_ms": sp.tf_ms,
               "sign": sp.sign, "lo": sp.lo, "hi": sp.hi, "rate": sp.rate_per_ms, "sigma_base": sp.sigma_base}
    R = np.asarray(t.R)
    Z = np.asarray(t.Z)
    R_ts = float(cfg.get("transport", "ts", "R_m", default=0.8))
    Z_ts = float(cfg.get("transport", "ts", "Z_m", default=-0.02))
    solver = bundle["solver"]
    static = {
        "tables": t, "solver": solver, "sign": float(state.sign_ip), "dt_ms": float(cfg.dt_ms),
        "k_idx": jnp.arange(11, dtype=jnp.int32), "u_idx": jnp.arange(11, 193, dtype=jnp.int32),
        "M_ee": jnp.asarray(t.M_ee), "M_ey": jnp.asarray(t.M_ey),
        "R_e": jnp.asarray(reduced_resistance(bundle["R_phys"], turns)),
        "n_U": 182, "n_e": 193, "n_y": int(np.asarray(t.M_ey).shape[1]),
        "nRi": int(solver.nR) - 2, "nZi": int(solver.nZ) - 2,
        "vs": {"start_ms": float(vs_cfg.get("start_ms", 558.0)), "z_ref": float(vs_cfg.get("z_ref_m", 0.0)),
               "dead": float(vs_cfg.get("deadband_m", 0.001)), "kp": float(vs_cfg.get("kp", 500.0)),
               "ki": float(vs_cfg.get("ki", 0.0)), "kd": float(vs_cfg.get("kd", 6.0)),
               "sign": 1.0 if float(vs_cfg.get("sign", 1.0)) >= 0 else -1.0,
               "vmax": float(vs_cfg.get("vmax", 150.0)), "tau_ms": float(vs_cfg.get("deriv_tau_s", 0.006)) * 1e3,
               "slew": float(vs_cfg.get("slew_v_per_ms", 8.0))},
        "vs_mode": _vs_mode(vs_cfg, cfg), "vs_turns": max(float(turns[11]), 1.0),
        "saw": saw, "fit": fit,
        "knobs_const": {"zeff": float(zeff_of(coeff)), "z_imp": float(cfg.get("transport", "impurity_z", default=5)),
                        "blend_ms": float(cfg.get("transport", "blend_ms", default=5.0)),
                        "te_shape_tau_ms": float(cfg.get("transport", "te_shape_tau_ms", default=10.0))},
        "knob_series": _KNOB_SERIES,
        "coeff": jnp.asarray(coeff), "resistivity": str(cfg.get("cde", "resistivity", default="sauter")),
        "outer": {"m": int(cfg.get("solver", "anderson_m", default=4)),
                  "beta": float(cfg.get("solver", "anderson_beta", default=0.5)),
                  "picard_beta": float(cfg.get("solver", "picard_beta", default=0.3)),
                  "max_it": int(cfg.get("solver", "outer_max_iter", default=8)),
                  "tol": float(cfg.get("solver", "outer_tol", default=1e-3)),
                  "ip_tol": float(cfg.get("solver", "outer_ip_tol", default=2e-4)),
                  "axis_tol": float(cfg.get("solver", "outer_axis_tol_m", default=1e-4)),
                  "accept": float(cfg.get("solver", "outer_accept", default=1e-2))},
        "outer_newton_iter": int(cfg.get("solver", "outer_newton_iter", default=0)) or int(cfg.get("solver", "newton_max_iter", default=8)),
        "newton_max_iter": int(cfg.get("solver", "newton_max_iter", default=8)),
        "tol": float(cfg.get("solver", "tol", default=1e-8)),
        "restart": int(cfg.get("solver", "gmres_restart", default=40)),
        "R_ts": R_ts, "Z_ts": Z_ts,
        "i_ts": int(np.clip(np.round((R_ts - R[0]) / float(t.dR)), 0, R.size - 1)),
        "j_ts": int(np.clip(np.round((Z_ts - Z[0]) / float(t.dZ)), 0, Z.size - 1)),
        "s_fix": jnp.linspace(0.0, 1.0, N_S), "rho": jnp.linspace(0.0, 1.0, N_S),
        "s_ck": jnp.asarray(state.s_ck), "pprime_ck": jnp.asarray(state.pprime_ck),
        "t0_ms": float(state.t0_ms), "F_edge": float(state.F_edge),
    }
    return Model(static)


def default_params(cfg) -> dict:
    """Differentiable parameters: the closure (predictive) and an open-loop VS voltage offset."""
    from cedes.closure import FEATURES, load_closure
    try:
        cl = load_closure(cfg.path(cfg.get("closure", "params", default="configs/closure_14795.yaml")))
        const, coef = float(cl.const), [float(cl.coef.get(k, 0.0)) for k in FEATURES]
    except FileNotFoundError:
        const, coef = 1.0, [0.0] * len(FEATURES)
    return {"closure_const": jnp.asarray(const), "closure_coef": jnp.asarray(coef), "vs_kick": jnp.asarray(0.0)}


def inputs(cfg, bundle, t0_ms: float, n_steps: int) -> dict:
    """Everything the step reads from outside, on a quarter-step clock from ``t0_ms``."""
    from cedes.closure import FEATURES, load_closure
    from cedes.config import lookup
    from cedes.coupling.step import _knobs, run_mode
    from cedes.transport.ts import sample_ts
    exp, ts = bundle["exp"], bundle["ts"]
    dt_in = float(cfg.dt_ms) / 4.0
    T = t0_ms + dt_in * np.arange(4 * n_steps + 5)
    predictive = run_mode(cfg) == "predictive"
    cl = load_closure(cfg.path(cfg.get("closure", "params", default="configs/closure_14795.yaml"))) if predictive else None
    kick = (cfg.get("vs_pid", default={}) or {}).get("kick_v", None)
    tsk = dict(tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)),
               eps_T=float(cfg.get("transport", "ts", "te_rel_err", default=0.10)),
               eps_n=float(cfg.get("transport", "ts", "ne_rel_err", default=0.15)),
               mode=str(cfg.get("transport", "ts", "mode", default="kernel")))
    rows = {k: [] for k in ("I_known", "ts_te", "ts_ne", "ip_exp", "fit_init", "features", "vs_kick")}
    for k in _KNOB_SERIES:
        rows["kn_" + k] = []
    for tt in T:
        p = sample_ts(ts, float(tt), **tsk)
        kn = _knobs(cfg, float(tt))
        rows["I_known"].append(exp.coils_at(float(tt)))
        rows["ts_te"].append(p["Te_eV"])
        rows["ts_ne"].append(p["ne"])
        rows["ip_exp"].append(0.0 if predictive else exp.scalar("Ip", float(tt)))
        rows["fit_init"].append(cfg.at("transport", "chi_shape_c", t_ms=float(tt), default=0.0))
        f = cl.features(exp, float(tt), p) if predictive else {}
        rows["features"].append([float(f.get(k, 0.0)) for k in FEATURES])
        rows["vs_kick"].append(0.0 if kick is None else float(lookup(kick, float(tt))))
        for k in _KNOB_SERIES:
            rows["kn_" + k].append(float(kn[k]))
    series = {k: jnp.asarray(np.asarray(v, dtype=np.float64)) for k, v in rows.items()}
    return {"t": jnp.asarray(T), "t0": jnp.asarray(float(t0_ms)), "dt": jnp.asarray(dt_in), "series": series}


def to_pure(state, cfg) -> PState:
    from cedes.coupling.step import _analytic_shape
    from cedes.config import require_alpha, require_beta
    te = state.te_shape
    if te is None:
        te = _analytic_shape(require_alpha(cfg.at("transport", "alpha_te", t_ms=state.t_ms, default=2.0), "alpha_te"),
                             require_beta(cfg.at("transport", "beta_te", t_ms=state.t_ms, default=1.5), "beta_te"))
    n_phys = int(np.asarray(state.psi_pl).size) + 182 + N_S

    def f(x):
        # Strongly typed, so the state after a step has the same avals as the one before.
        x = np.asarray(x)
        return jnp.asarray(x, dtype=jnp.bool_ if x.dtype == bool else jnp.float64)
    return PState(
        t_ms=f(float(state.t_ms)), psi_pl=f(state.psi_pl), psi_pl_prev=f(state.psi_pl_prev), I_e=f(state.I_e),
        Iy=f(state.Iy), Iy_prev=f(state.Iy_prev), lam=f(float(state.lam)), u=f(state.u), Phi_b=f(float(state.Phi_b)),
        s_ff=f(state.s_ff), ffprime=f(state.ffprime), pid=f(state.pid.as_array()), te0=f(float(state.te0)),
        ne0=f(float(state.ne0)), R_A=f(float(state.R_A)), Z_A=f(float(state.Z_A)), psi_A=f(float(state.psi_A)),
        psi_B=f(float(state.psi_B)), ip=f(float(state.ip)), te_shape=f(np.asarray(te, dtype=np.float64)),
        ne_shape=f(np.zeros(N_S) if state.ne_shape is None else state.ne_shape), ne_has=f(state.ne_shape is not None),
        fit_x=f(0.0 if not np.isfinite(state.fit_x) else float(state.fit_x)), fit_err=f(float(state.fit_err)),
        fit_has=f(bool(np.isfinite(state.fit_x))), rho_mix=f(float(state.rho_mix)),
        x_prev=f(np.zeros(n_phys) if state.x_prev is None else state.x_prev), xprev_ok=f(state.x_prev is not None),
        dt_prev=f(float(state.dt_prev)), ff_fp=f(np.zeros(N_S) if state.ff_fp is None else state.ff_fp),
        fp_ok=f(state.ff_fp is not None),
    )


def to_host(ps: PState, template):
    from dataclasses import replace
    from cedes.control.vs_pid import PidState
    p = jax.device_get(ps)
    a = lambda x: np.asarray(x, dtype=np.float64)
    return replace(
        template, t_ms=float(p.t_ms), psi_pl=a(p.psi_pl), psi_pl_prev=a(p.psi_pl_prev), I_e=a(p.I_e), Iy=a(p.Iy),
        Iy_prev=a(p.Iy_prev), lam=float(p.lam), u=a(p.u), Phi_b=float(p.Phi_b), s_ff=a(p.s_ff), ffprime=a(p.ffprime),
        pid=PidState.from_array(a(p.pid)), te0=float(p.te0), ne0=float(p.ne0), R_A=float(p.R_A), Z_A=float(p.Z_A),
        psi_A=float(p.psi_A), psi_B=float(p.psi_B), ip=float(p.ip), te_shape=a(p.te_shape),
        ne_shape=a(p.ne_shape) if bool(p.ne_has) else None, fit_x=float(p.fit_x) if bool(p.fit_has) else float("nan"),
        fit_err=float(p.fit_err), rho_mix=float(p.rho_mix), x_prev=a(p.x_prev) if bool(p.xprev_ok) else None,
        dt_prev=float(p.dt_prev), ff_fp=a(p.ff_fp) if bool(p.fp_ok) else None,
    )


def records_to_rows(recs) -> list:
    from cedes.coupling.step import StepRecord
    recs = jax.device_get(recs)
    n = int(np.asarray(recs["t_ms"]).shape[0])
    names = StepRecord.__dataclass_fields__
    rows = []
    for i in range(n):
        kw = {}
        for k in names:
            if k in recs:
                v = np.asarray(recs[k])[i]
                kw[k] = bool(v) if v.dtype == bool else (int(v) if np.issubdtype(v.dtype, np.integer) else float(v))
        kw.setdefault("n_geo", 1)
        row = StepRecord(**kw)
        row.n_sub = int(np.asarray(recs["n_sub"])[i])
        row.failed = bool(np.asarray(recs["failed"])[i])
        rows.append(row)
    return rows


def run(state, bundle, t_end_ms: float, out_dir: Path, window: int = 0):
    """Advance with the pure engine in ``lax.scan`` windows; writes the same files as the host loop."""
    from cedes.run import _write_summary
    cfg = bundle["cfg"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = int(round((t_end_ms - float(state.t_ms)) / float(cfg.dt_ms)))
    window = int(window or cfg.get("solver", "pure_window", default=50))
    model = build(cfg, bundle, state)
    params = default_params(cfg)
    ps = to_pure(state, cfg)
    run_jit = jax.jit(model.run, static_argnums=(3,))
    rows, walls = [], []
    done = 0
    while done < n_total:
        n = min(window, n_total - done)
        # Every window has the same length, so it compiles once; the tail is masked.
        inp = inputs(cfg, bundle, float(ps.t_ms), window)
        t1 = time.perf_counter()
        ps, recs = run_jit(params, ps, inp, window, jnp.int32(n))
        jax.block_until_ready(ps)
        wall = time.perf_counter() - t1
        new_rows = records_to_rows(recs)[:n]
        rows.extend(new_rows)
        walls.append({"steps": n, "wall_s": wall})
        last = new_rows[-1]
        print(f"[pure] t={last.t_ms:.1f} Ip={last.Ip/1e3:.2f}kA R={last.R_A:.4f} Z={last.Z_A*1e3:.2f}mm "
              f"{n} steps {wall:.1f}s ({wall/n*1e3:.0f} ms/step) failed={sum(r.failed for r in new_rows)} "
              f"retried={sum(r.n_sub > 1 for r in new_rows)}")
        done += n
        if any(r.failed for r in new_rows):
            print("[pure] a step failed after quarter steps; stopping")
            break
    _write_summary(out_dir / "evolution_summary.csv", rows, extra=("n_sub", "failed"))
    (out_dir / "timing.json").write_text(json.dumps({
        "engine": "pure", "windows": walls, "n_steps": len(rows),
        "wall_total_s": float(sum(w["wall_s"] for w in walls)),
        "wall_s": [w["wall_s"] / w["steps"] for w in walls for _ in range(w["steps"])],
        "wall_mean_s": float(sum(w["wall_s"] for w in walls) / max(len(rows), 1)),
    }, indent=2))
    host = to_host(ps, state)
    host.save(out_dir / f"checkpoint_{int(round(host.t_ms))}ms")
    return host, rows
