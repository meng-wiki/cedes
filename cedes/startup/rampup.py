"""Start-up driver: phase A/B circuits, switch 1, C0 handover and the ramp-up time loop.

    python -m cedes.startup.rampup configs/14795.yaml --out runs/rampup_14795 [--t-end 800]

The flat-top step (``coupling.step.advance``) is used unchanged after switch
1; the ramp-up differs only in configuration (``rampup.step`` is merged into
the shot configuration for the step), in the adaptive time step and in the
switch logic, which lives here in the host loop so that it can fall back.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.constants import E_CHARGE
from cedes.coupling.step import StepError, advance
from cedes.equilibrium.static import solver_for
from cedes.startup import initial_eq as ie
from cedes.startup import switching as sw
from cedes.startup.handover import state_from_equilibrium


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def step_config(cfg: Config) -> Config:
    """The shot configuration with ``rampup.step`` merged in, as the step sees it during the ramp-up."""
    extra = cfg.get("rampup", "step", default={}) or {}
    return Config(raw=_merge(cfg.raw, extra), root=cfg.root)


def flattop_config(cfg: Config) -> Config:
    extra = cfg.get("rampup", "flattop", default={}) or {}
    return Config(raw=_merge(cfg.raw, extra), root=cfg.root)


def prepare(cfg: Config, t1_ms: float) -> dict:
    """Phase A and B up to ``t1_ms`` (CEDES ms), plus tables, solver and Thomson data."""
    from cedes.startup.__main__ import run as run_ab
    from cedes.transport.ts import load_ts
    dt = float(cfg.get("rampup", "ab_dt_ms", default=0.5))
    c = Config(raw=_merge(cfg.raw, {"startup": {"t1_ms": float(t1_ms), "dt_ms": dt}}), root=cfg.root)
    tic = time.perf_counter()
    ab = run_ab(c)
    tables = ab["tables"]
    tj = tables.to_jax()
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot)
    R_phys = np.asarray(tables.R_e, dtype=np.float64).copy()
    from cedes.startup.__main__ import vessel_r_scale
    r = vessel_r_scale(cfg.get("startup", default={}) or {}, ab["machine"].passives)
    if r is not None:
        R_phys[13:] = R_phys[13:] * np.asarray(r)
    return {**ab, "tj": tj, "solver": solver_for(tj), "ts": ts, "R_phys": R_phys,
            "wall_ab_s": time.perf_counter() - tic}


def kinetic_p0(cfg: Config, ts, t_ms: float) -> tuple[float, dict]:
    """Axis-pressure estimate for C0 from the Thomson point (n_e T_e (1 + T_i/T_e) with dilution)."""
    from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
    from cedes.transport.prescribed import pressure_factor
    from cedes.transport.ts import sample_ts
    pt = sample_ts(ts, t_ms, tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)))
    f = pressure_factor(float(cfg.get("transport", "ti_over_te", default=0.6)), zeff_of(coeff_from_cfg(cfg)),
                        float(cfg.get("transport", "impurity_z", default=5)))
    return float(E_CHARGE * f * pt["ne"] * pt["Te_eV"]), pt


def find_switch1(ctx: dict, cfg: Config, t_from: float, sw1: sw.Switch1Params, c0: ie.C0Params,
                 log: list | None = None) -> sw.Probe:
    """Probe every phase-B sample from ``t_from`` until the hold count is met or a guard forces the switch."""
    pb, exp = ctx["phase_b"], ctx["experiment"]
    tj, solver = ctx["tj"], ctx["solver"]
    t_off = float(getattr(exp, "t_offset_ms", 500.0))
    F_edge = exp.F_edge(t_off, t_off + 40.0, n_tf=int(cfg.get("machine", "n_tf_turns", default=24)))
    sign = float(pb.meta.get("sign_ip", 1.0))
    hold = sw.HoldCounter(int(sw1.hold))
    prev, last_ok, I_crit = None, None, None
    t_last = t_off + sw1.latest_exp_ms
    for i in np.flatnonzero((pb.t_ms >= float(t_from) - 1e-9) & (pb.t_ms <= t_last + 1e-9)):
        t = float(pb.t_ms[i])
        Ip = float(pb.Ip[i])
        forced = abs(Ip) >= sw1.latest_Ip
        if abs(Ip) >= sw1.probe_from_frac * sw1.I_min:
            p0, _ = kinetic_p0(cfg, ctx["ts"], t)
            rp_ok = sw.rp_valid_for(exp, t)
            pr = sw.probe(tj, solver, pb.I_e[i], Ip, t, float(pb.R0[i]), float(pb.Z0[i]), F_edge, c0, sw1,
                          prev=prev, rp=float(np.interp(t, exp.t_ms, exp.Rp)), rp_ok=rp_ok, p0=p0,
                          I_crit_guess=I_crit, sign_ip=sign)
            if np.isfinite(pr.I_crit):
                I_crit = pr.I_crit
            if pr.checks.get("solved"):
                prev = pr.result
                last_ok = pr
            if log is not None:
                log.append({"t_ms": t, "Ip": Ip, "I_crit": pr.I_crit, "ok": pr.ok, **pr.checks,
                            **{k: v for k, v in pr.meta.items() if k != "ladder"}})
            if hold.update(pr.ok):
                pr.meta["trigger"] = "criteria"
                return pr
            if forced and last_ok is not None:
                last_ok.meta["trigger"] = "forced_Ip"
                return last_ok
    if last_ok is None:
        raise RuntimeError("switch 1: no static equilibrium found before the latest time")
    last_ok.meta["trigger"] = "forced_time"
    return last_ok


def handover(ctx: dict, cfg: Config, pr: sw.Probe):
    """C0 → State at the probe time, with the conservation table."""
    from cedes.run import _hash_tables
    from cedes.transport.ts import sample_ts
    pb, exp = ctx["phase_b"], ctx["experiment"]
    i = pb.at(pr.t_ms)
    res = pr.result
    scfg = step_config(cfg)
    pt = sample_ts(ctx["ts"], pr.t_ms, tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)))
    t_off = float(getattr(exp, "t_offset_ms", 500.0))
    F_edge = exp.F_edge(t_off, t_off + 40.0, n_tf=int(cfg.get("machine", "n_tf_turns", default=24)))
    state, geo = state_from_equilibrium(scfg, ctx["tj"], res.eq, res.spec, pb.I_e[i], float(pb.t_ms[i]),
                                        F_edge, pt["Te_eV"], pt["ne"], _hash_tables(ctx["tables"]))
    Iy = np.asarray(res.eq.Iy)
    RR = np.asarray(ctx["tables"].RR)[1:-1, 1:-1].ravel()
    ZZ = np.asarray(ctx["tables"].ZZ)[1:-1, 1:-1].ravel()
    Rc = float(np.sum(RR * Iy) / np.sum(Iy))
    Zc = float(np.sum(ZZ * Iy) / np.sum(Iy))
    zd = ctx.get("zerod") or {}
    table = {
        "t_ms": float(pb.t_ms[i]),
        "Ip_seed_A": float(pb.Ip[i]), "Ip_eq_A": float(res.eq.Ip),
        "Ip_rel": float(abs(res.eq.Ip - pb.Ip[i]) / max(abs(pb.Ip[i]), 1.0)),
        "R_cur_m": Rc, "Z_cur_m": Zc, "R_seed_m": float(pb.R0[i]), "Z_seed_m": float(pb.Z0[i]),
        "dR_cur_seed_m": Rc - float(pb.R0[i]), "dZ_cur_seed_m": Zc - float(pb.Z0[i]),
        "R_mid_m": res.R_mid, "RP_m": float(np.interp(pr.t_ms, exp.t_ms, exp.Rp)),
        "Z_exp_m": float(np.interp(pr.t_ms, exp.t_ms, exp.Z)),
        "passive_identical": bool(np.array_equal(state.I_e[13:], pb.I_e[i, 13:])),
        "area_m2": res.area, "gamma": res.gamma, "lam": float(res.eq.lam), "p0_Pa": ie.axis_pressure(res),
        "te_ts_eV": pt["Te_eV"], "ne_ts": pt["ne"],
        "zerod": {f"{p:g}": r.at(pr.t_ms) for p, r in zd.items()},
    }
    return state, geo, table


def _sensor_pickup(ctx, I_e) -> float:
    return float(ctx["sensor"].pickup(np.asarray(I_e)[13:]))


def step_adaptive(state, ctx, scfg, dt_ms: float, dt_min: float = 0.25):
    """``advance`` by ``dt_ms``; on failure halve down to ``dt_min``. Returns (state, records, halved)."""
    dt = float(dt_ms)
    halved = False
    while True:
        try:
            st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"], scfg,
                              ctx["R_phys"], dt)
            return st, [rec], halved
        except StepError as exc:
            if dt / 2.0 < dt_min - 1e-9:
                raise StepError(f"failed at dt={dt:.3f} ms: {exc}") from exc
            dt /= 2.0
            halved = True


def adaptive_dt(rows: list, dt_max: float = 1.0, dt_min: float = 0.25, frac: float = 0.02) -> float:
    """Δt = min(dt_max, frac · Ip / |dIp/dt|), at least dt_min [ms]."""
    if len(rows) < 2:
        return dt_min
    a, b = rows[-2], rows[-1]
    dt = max(b.t_ms - a.t_ms, 1e-6)
    rate = abs(b.Ip - a.Ip) / dt
    if rate <= 0:
        return dt_max
    return float(np.clip(frac * abs(b.Ip) / rate, dt_min, dt_max))


def run(cfg: Config, t_end_ms: float, out_dir: Path | None = None, verbose: bool = True) -> dict:
    """Phase A/B, switch 1 with fallback, then the ramp-up loop to ``t_end_ms``."""
    tic0 = time.perf_counter()
    ru = cfg.get("rampup", default={}) or {}
    sw1 = sw.Switch1Params.from_cfg(ru.get("switch1"))
    c0 = ie.C0Params.from_cfg(ru.get("c0"))
    t_off = float(cfg.get("experiment", "t_offset_ms", default=500.0))
    t_ab = t_off + sw1.latest_exp_ms + (sw1.max_fallback + 1) * sw1.fallback_ms + 2.0
    ctx = prepare(cfg, t_ab)
    scfg = step_config(cfg)
    dt_cfg = ru.get("dt", {}) or {}
    dt_max = float(dt_cfg.get("max_ms", 1.0))
    dt_min = float(dt_cfg.get("min_ms", 0.25))
    frac = float(dt_cfg.get("frac", 0.02))
    probes: list = []
    fallbacks = []
    t_from = float(ru.get("probe_from_ms", ctx["summary"]["events"]["cs_swing_ms"]))
    n_fb = 0
    while True:
        tic = time.perf_counter()
        pr = find_switch1(ctx, cfg, t_from, sw1.raised(n_fb), c0, probes)
        wall_sw = time.perf_counter() - tic
        state, geo, table = handover(ctx, cfg, pr)
        if verbose:
            print(f"switch 1 at {pr.t_ms:.1f} ms ({pr.meta.get('trigger')}): Ip={pr.Ip/1e3:.1f} kA "
                  f"area={pr.result.area:.2f} m² R_mid={pr.result.R_mid:.3f} RP={table['RP_m']:.3f} "
                  f"γ={pr.result.gamma:.2f} ({wall_sw:.1f} s)")
        rows, synth, flags = [], [], []
        ok = True
        reason = ""
        t_sw = state.t_ms
        try:
            while state.t_ms < t_sw + sw1.watch_ms - 1e-9:
                state, recs, halved = step_adaptive(state, ctx, scfg, adaptive_dt(rows, dt_max, dt_min, frac),
                                                    dt_min)
                rows.extend(recs)
                synth.extend([r.Ip + _sensor_pickup(ctx, state.I_e) for r in recs])
                flags.extend([halved] * len(recs))
                r = recs[-1]
                if r.volume <= 0 or r.R_out - r.R_in <= 0:
                    raise StepError("lost the plasma")
                area = np.pi * r.a * r.a * r.kappa
                if area < sw1.area_fail:
                    raise StepError(f"closed area {area:.2f} m² below {sw1.area_fail}")
        except StepError as exc:
            ok, reason = False, str(exc)
        if ok:
            break
        fallbacks.append({"t_ms": pr.t_ms, "reason": reason})
        n_fb += 1
        if verbose:
            print(f"switch 1 fallback {n_fb}: {reason}")
        if n_fb > sw1.max_fallback:
            raise RuntimeError(f"switch 1 failed {n_fb} times: {reason}")
        t_from = pr.t_ms + sw1.fallback_ms
    out = {"ctx": ctx, "switch1": pr, "handover": table, "probes": probes, "fallbacks": fallbacks,
           "state": state, "rows": rows, "synth": synth, "halved": flags, "t_switch1": t_sw,
           "wall_ab_s": ctx["wall_ab_s"], "wall_switch_s": wall_sw}
    out = loop(out, cfg, scfg, t_end_ms, dt_max, dt_min, frac, verbose)
    out["wall_total_s"] = time.perf_counter() - tic0
    if out_dir is not None:
        write_outputs(out, cfg, Path(out_dir))
    return out


def loop(out: dict, cfg: Config, scfg: Config, t_end_ms: float, dt_max: float, dt_min: float, frac: float,
         verbose: bool = True) -> dict:
    """Ramp-up steps from the handover to ``t_end_ms`` with the adaptive step."""
    ctx = out["ctx"]
    state = out["state"]
    rows, synth, flags = out["rows"], out["synth"], out["halved"]
    walls = []
    while state.t_ms < t_end_ms - 1e-9:
        dt = min(adaptive_dt(rows, dt_max, dt_min, frac), t_end_ms - state.t_ms)
        tic = time.perf_counter()
        state, recs, halved = step_adaptive(state, ctx, scfg, dt, dt_min)
        walls.append(time.perf_counter() - tic)
        rows.extend(recs)
        synth.extend([r.Ip + _sensor_pickup(ctx, state.I_e) for r in recs])
        flags.extend([halved] * len(recs))
        r = recs[-1]
        if verbose and (abs(r.t_ms - round(r.t_ms / 10) * 10) < 1e-6):
            ip_exp = float(np.interp(r.t_ms, ctx["experiment"].t_ms, ctx["experiment"].Ip))
            print(f"t={r.t_ms:.1f} Ip={r.Ip/1e3:.1f} synth={synth[-1]/1e3:.1f} exp={ip_exp/1e3:.1f} kA "
                  f"R_in={r.R_in:.3f} R_out={r.R_out:.3f} Z={r.Z_A*1e3:.1f} mm dt={dt:.2f} {walls[-1]:.2f}s")
    out["state"] = state
    out["wall_loop_s"] = float(np.sum(walls))
    return out


def table_of(out: dict):
    import pandas as pd
    ctx = out["ctx"]
    exp = ctx["experiment"]
    rows = out["rows"]
    df = pd.DataFrame([asdict(r) for r in rows])
    df["Ip_synth"] = out["synth"]
    df["ip_exp"] = np.interp(df.t_ms, exp.t_ms, exp.Ip)
    df["halved"] = out["halved"]
    return df


def write_outputs(out: dict, cfg: Config, od: Path) -> None:
    od.mkdir(parents=True, exist_ok=True)
    df = table_of(out)
    df.to_csv(od / "rampup.csv", index=False)
    import pandas as pd
    pb, exp = out["ctx"]["phase_b"], out["ctx"]["experiment"]
    keep = pb.t_ms <= out["t_switch1"] + 1e-9
    pd.DataFrame({"t_ms": pb.t_ms[keep], "Ip": pb.Ip[keep], "pickup": pb.pickup[keep],
                  "R0": pb.R0[keep], "Z0": pb.Z0[keep],
                  "ip_exp": np.interp(pb.t_ms[keep], exp.t_ms, exp.Ip),
                  "rp_exp": np.interp(pb.t_ms[keep], exp.t_ms, exp.Rp)}).to_csv(od / "phase_b_tail.csv", index=False)
    from cedes.startup.__main__ import _jsonable
    summary = {
        "shot": cfg.shot, "t_switch1_ms": out["t_switch1"], "switch1_trigger": out["switch1"].meta.get("trigger"),
        "handover": out["handover"], "fallbacks": out["fallbacks"], "probes": out["probes"],
        "wall_s": {"phase_ab": out["wall_ab_s"], "switch1": out["wall_switch_s"],
                   "loop": out.get("wall_loop_s", 0.0), "total": out.get("wall_total_s", 0.0)},
        "n_steps": int(len(df)),
    }
    for k in ("switch2", "acceptance"):
        if k in out:
            summary[k] = out[k]
    (od / "rampup_summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    out["state"].save(od / f"checkpoint_{int(round(out['state'].t_ms))}ms")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-end", type=float, default=None, help="end time [CEDES ms]")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.sets)
    t_end = args.t_end if args.t_end is not None else float(cfg.get("rampup", "t_end_ms", default=800.0))
    run(cfg, t_end, Path(args.out))


if __name__ == "__main__":
    main()
