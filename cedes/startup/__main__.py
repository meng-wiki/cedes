"""Phase A from CEDES 0 ms: passive currents, synthetic Ip, vacuum field and 0D breakdown.

    python -m cedes.startup configs/14795.yaml --out runs/startup_14795 [--svg DIR]

Writes ``phase_a.csv`` (time series), ``summary.json`` (calibration, events,
diagnostics, breakdown verdicts) and, with ``--svg``, the diagnostic figures.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.closure import gyrotrons_on
from cedes.config import Config
from cedes.io.adapters.tokamak_config import load_machine
from cedes.io.experiment import load_experiment, load_turns
from cedes.machine.tables import build_tables
from cedes.startup import breakdown as bd
from cedes.startup import sensors as sn
from cedes.startup.vacuum import (
    N_CIRC, conductor_resistance, parallel_resistance, run_phase_a, slowest_time_constant,
    toroidal_flux_function, vacuum_diagnostics,
)


def _midplane_limiter(tables, dz: float = 0.1) -> tuple[float, float]:
    R = np.asarray(tables.limiter_samples)[:, 0]
    Z = np.asarray(tables.limiter_samples)[:, 1]
    m = np.abs(Z) < dz
    return float(R[m].min()), float(R[m].max())


def vessel_r_scale(st: dict, passives):
    """Passive resistance multipliers: ``startup.vessel {s_inc, s_ss}`` per material, else ``r_scale``."""
    v = st.get("vessel") or {}
    if v and ("s_inc" in v or "s_ss" in v):
        from cedes.startup.vessel import material_groups, r_scale_vector
        return r_scale_vector(material_groups(passives), float(v.get("s_inc", 1.0)), float(v.get("s_ss", 1.0)))
    r = st.get("r_scale", None)
    return None if r is None else (np.asarray(r, dtype=np.float64) if isinstance(r, list) else float(r))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run(cfg: Config) -> dict:
    st = cfg.get("startup", default={}) or {}
    machine = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    tables = build_tables(machine, cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="data/exl50u/tables_cache")))
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    t_off = float(cfg.get("experiment", "t_offset_ms", default=500.0))
    exp = load_experiment(
        cfg.path(cfg.get("experiment", "csv")), turns, t_offset_ms=t_off,
        disconnected=tuple(cfg.get("experiment", "disconnected_circuits", default=[4, 5])),
        ip_cleaning=str(cfg.get("experiment", "ip_cleaning", default="none")),
        held_samples=str(cfg.get("experiment", "held_samples", default="keep")),
    )
    t0, t1 = float(st.get("t0_ms", 0.0)), float(st.get("t1_ms", 520.0))
    dt = float(st.get("dt_ms", 1.0))
    r_scale = vessel_r_scale(st, machine.passives)
    tic = time.perf_counter()
    res = run_phase_a(tables, exp, tables.R_e, t0, t1, dt, r_scale)
    wall = time.perf_counter() - tic

    scfg = st.get("sensor", {}) or {}
    window = tuple(scfg.get("fit_window_exp_ms", sn.PRE_BREAKDOWN_EXP_MS))
    sensor, cal = sn.calibrate(res, exp, machine.passives, scfg, window)
    ip_meas = np.interp(res.t_ms, exp.t_ms, exp.Ip)
    pickup = sensor.pickup(res.I_pass)
    groups = sn.passive_groups(machine.passives)

    ecfg = st.get("ecrh", {}) or {}
    freq = {int(k): float(v) for k, v in (ecfg.get("freq_ghz") or bd.EC_FREQ_GHZ).items()}
    P_ec = np.interp(res.t_ms, exp.t_ms, bd.ec_power_series(exp))
    t_ecrh = bd.ecrh_on_time(exp, after_ms=t0)
    t_cs = bd.cs_swing_time(exp, after_ms=t_ecrh if np.isfinite(t_ecrh) else t0)

    F = toroidal_flux_function(np.mean(exp.TF[(exp.t_ms >= t0) & (exp.t_ms <= t1)]),
                               int(cfg.get("machine", "n_tf_turns", default=24)))
    R_in, R_out = _midplane_limiter(tables)
    bcfg = st.get("breakdown", {}) or {}
    pressures = tuple(float(p) for p in bcfg.get("pressures_pa", (3e-4, 1e-3, 3e-3)))
    R_probe = float(bcfg.get("R_probe_m", 0.6))
    times = [float(x) for x in bcfg.get("times_ms", [])] or sorted({
        200.0, 400.0, 490.0,
        *([t_ecrh - 5.0, t_ecrh + 5.0] if np.isfinite(t_ecrh) else []),
        *([t_cs + 5.0] if np.isfinite(t_cs) else []),
    })
    diags, verdicts = [], []
    for tt in times:
        if not (t0 + 2.0 <= tt <= t1 - 2.0):
            continue
        d = vacuum_diagnostics(tables, res, tt, F, R_probe)
        p = float(np.interp(tt, res.t_ms, P_ec))
        j = int(np.argmin(np.abs(exp.t_ms - tt)))
        on = [c for c, f in zip(freq, gyrotrons_on(exp, tuple(freq), 10.0, 5.0)[j]) if f > 0.5]
        a = bd.assess(d, F, p, R_in, R_out, pressures, freq, channels_on=on)
        diags.append(asdict(d))
        verdicts.append({**asdict(a), "resonances": [asdict(r) for r in a.resonances]})

    w = sn.pre_breakdown_window(res.t_ms, t_off, window)
    R_e = conductor_resistance(tables.R_e, turns, N_CIRC, r_scale)
    df = pd.DataFrame({
        "t_ms": res.t_ms, "t_exp_ms": res.t_ms - t_off,
        "I_pass_sum": res.passive_sum, "I_circ13": res.I_circ[:, 12],
        **{f"I_{k}": res.I_pass @ v for k, v in groups.items()},
        "ip_exp": ip_meas, "pickup": pickup, "ip_plasma": ip_meas - pickup,
        "p_ec_mw": P_ec,
    })
    summary = {
        "shot": cfg.shot, "t0_ms": t0, "t1_ms": t1, "dt_ms": dt, "wall_s": wall,
        "r_scale": r_scale, "ip_cleaning": exp.ip_cleaning,
        "calibration": cal, "sensor": {"kind": sensor.kind, "label": sensor.label},
        "passive_sum_peak_pre": float(res.passive_sum[w][np.argmax(np.abs(res.passive_sum[w]))]),
        "passive_parallel_ohm": parallel_resistance(R_e[N_CIRC:]),
        "tau_passive_s": slowest_time_constant(tables.M_ee, R_e, tuple(range(N_CIRC))),
        "events": {"ecrh_on_ms": t_ecrh, "cs_swing_ms": t_cs},
        "F_Tm": F, "limiter_midplane_m": [R_in, R_out], "ecrh_freq_ghz": freq,
        "diagnostics": diags, "breakdown": verdicts,
    }
    out = {"summary": summary, "table": df, "result": res, "tables": tables,
           "experiment": exp, "sensor": sensor, "F": F, "machine": machine, "R_e": R_e}
    if st.get("phase_b") is not None:
        out.update(run_phase_b(cfg, out, t_ecrh if np.isfinite(t_ecrh) else t_cs))
    out["summary"] = _jsonable(out["summary"])
    return out


def run_phase_b(cfg, a: dict, t_on: float) -> dict:
    """Circuits with the interpretive seed plasma from ECR breakdown, and the 0D plasma per prefill level.

    IP_EXP − pickup is 5–13 kA during the ECRH-only phase (open-field current), so the plasma
    is switched on at ECRH on, not at the CS swing.
    """
    from cedes.startup import zerod as zd
    from cedes.transport.ts import load_ts, sample_ts
    st = cfg.get("startup", default={}) or {}
    b = st.get("phase_b") or {}
    t0, t1 = float(st.get("t0_ms", 0.0)), float(st.get("t1_ms", 520.0))
    dt = float(st.get("dt_ms", 1.0))
    t_bd = float(b.get("t_bd_ms", t_on))
    tables, exp = a["tables"], a["experiment"]
    tic = time.perf_counter()
    ip = b.get("ip") or {}
    ip_mode = str(ip.get("mode", "measured"))
    shape = dict(sigma=float(b.get("sigma_m", 0.12)),
                 use_measured_centre=bool(b.get("measured_centre", True)),
                 kind=str(b.get("shape", "gauss")), radius=float(b.get("disk_radius_m", 0.25)))
    if ip_mode == "linear":
        t_end = b.get("t_end_ms", None)
        t_b = float(t1 if t_end is None else t_end)
        I0 = None if str(ip.get("start", "")).lower() == "measured" else float(ip.get("start_A", 0.0))
        pb = zd.coupled_circuits_linear(
            tables, exp, a["R_e"], a["sensor"], t0, t1, dt, t_bd, t_b, I0,
            target_cfg=ip.get("target") or {}, **shape)
    elif ip_mode == "measured":
        pb = zd.coupled_circuits(tables, exp, a["R_e"], a["sensor"], t0, t1, dt, t_bd, **shape)
    else:
        raise ValueError(f"startup.phase_b.ip.mode must be measured or linear, got {ip_mode!r}")
    wall_c = time.perf_counter() - tic
    par = zd.ZeroDParams.from_cfg(b.get("zerod"))
    V_v = zd.vessel_volume(tables)
    P_ec = 1.0e6 * np.interp(pb.t_ms, exp.t_ms, bd.ec_power_series(exp))
    t_cmp = float(b.get("compare_ms", 520.0))
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot)
    ts_pt = sample_ts(ts, t_cmp)
    pressures = [float(p) for p in b.get("prefill_pa", [3.0e-4, 1.0e-3, 3.0e-3])]
    rows, runs = [], {}
    tic = time.perf_counter()
    for p in pressures:
        r = zd.run_zerod(par, pb.t_ms, pb.Ip, pb.R0, P_ec, a["F"] / float(np.mean(pb.R0)),
                         zd.plasma_volume(float(np.mean(pb.R0[pb.t_ms >= t_bd])), par), V_v,
                         zd.neutral_density(p), t_bd)
        runs[p] = r
        v = r.at(t_cmp)
        rows.append({"prefill_pa": p, **v, "ne_over_ts": v["ne"] / max(ts_pt["ne"], 1.0),
                     "te_over_ts": v["te_eV"] / max(ts_pt["Te_eV"], 1e-3)})
    wall_0d = time.perf_counter() - tic
    i_cmp = pb.at(t_cmp)
    ia = int(np.argmin(np.abs(a["result"].t_ms - t_cmp)))
    df = pd.DataFrame({"t_ms": pb.t_ms, "ip_plasma": pb.Ip, "pickup": pb.pickup,
                       "ip_synth": pb.Ip + pb.pickup,
                       "ip_exp_smooth": np.interp(pb.t_ms, exp.t_ms, exp.Ip),
                       "R0": pb.R0, "Z0": pb.Z0,
                       "I_pass_sum": pb.I_pass.sum(axis=1),
                       **{f"ne_{p:g}": r.ne for p, r in runs.items()},
                       **{f"te_{p:g}": r.te_eV for p, r in runs.items()}})
    summary = a["summary"]
    summary["phase_b"] = {
        "t_bd_ms": t_bd, "iterations": pb.meta["iterations"], "wall_circuits_s": wall_c, "wall_0d_s": wall_0d,
        "compare_ms": t_cmp, "ts": ts_pt, "zerod": rows, "params": asdict(par), "V_vessel_m3": V_v,
        "ip_plasma_A": float(pb.Ip[i_cmp]),
        "passive_sum_A": float(pb.I_pass[i_cmp].sum()),
        "passive_sum_no_plasma_A": float(a["result"].I_pass[ia].sum()),
        "ip_mode": ip_mode,
        "t_target_ms": float(t_b) if ip_mode == "linear" else None,
        "I_target_A": pb.meta.get("I_target_A"),
        "I_bar_exp_A": pb.meta.get("I_bar_exp_A"),
        "pickup_tb_A": pb.meta.get("pickup_tb_A"),
        "target_residual_A": pb.meta.get("target_residual_A"),
    }
    return {"phase_b": pb, "zerod": runs, "table_b": df}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--svg", default=None, help="directory for the SVG figures")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.sets)
    out = run(cfg)
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    out["table"].to_csv(od / "phase_a.csv", index=False)
    if "table_b" in out:
        out["table_b"].to_csv(od / "phase_b.csv", index=False)
    (od / "summary.json").write_text(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    s = out["summary"]
    print(f"shot {s['shot']}: k={s['calibration']['global_k']:.4f} R²={s['calibration']['global_k_r2']:.3f} "
          f"ΣI_pass peak={s['passive_sum_peak_pre']/1e3:.1f} kA  ECRH on {s['events']['ecrh_on_ms']} ms  "
          f"CS swing {s['events']['cs_swing_ms']} ms  ({s['wall_s']:.2f} s)")
    if "material" in s["calibration"]:
        m = s["calibration"]["material"]
        print(f"  sensor {s['sensor']['label']}  R²={m['r2']:.3f}")
    if "phase_b" in s:
        b = s["phase_b"]
        print(f"  phase B from {b['t_bd_ms']:.1f} ms: Ip_pl({b['compare_ms']:.0f})={b['ip_plasma_A']/1e3:.1f} kA, "
              f"ΣI_pass {b['passive_sum_A']/1e3:.1f} kA (no plasma {b['passive_sum_no_plasma_A']/1e3:.1f}); "
              f"TS ne={b['ts']['ne']:.2e} Te={b['ts']['Te_eV']:.0f} eV")
        for r in b["zerod"]:
            print(f"    prefill {r['prefill_pa']:.1e} Pa: ne={r['ne']:.2e} ({r['ne_over_ts']:.2f}×TS) "
                  f"Te={r['te_eV']:.0f} eV ({r['te_over_ts']:.2f}×TS)")
    for v in s["breakdown"]:
        print(f"  t={v['t_ms']:.0f} ms P_EC={v['p_ec_mw']:.2f} MW E·Bt/Bp={v['E_Bt_over_Bp']:.0f} V/m "
              f"L_c={v['L_c']:.0f} m Townsend ok at {[p for p, x in v['townsend'].items() if x['ok']]} Pa "
              f"Lloyd={v['lloyd']} -> {v['verdict']}")
    if args.svg:
        from cedes.startup.figures import write_figures
        write_figures(out, Path(args.svg))


if __name__ == "__main__":
    main()
