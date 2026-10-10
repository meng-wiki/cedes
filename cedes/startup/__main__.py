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
    return {"summary": _jsonable(summary), "table": df, "result": res, "tables": tables,
            "experiment": exp, "sensor": sensor, "F": F}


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
    (od / "summary.json").write_text(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    s = out["summary"]
    print(f"shot {s['shot']}: k={s['calibration']['global_k']:.4f} R²={s['calibration']['global_k_r2']:.3f} "
          f"ΣI_pass peak={s['passive_sum_peak_pre']/1e3:.1f} kA  ECRH on {s['events']['ecrh_on_ms']} ms  "
          f"CS swing {s['events']['cs_swing_ms']} ms  ({s['wall_s']:.2f} s)")
    if "material" in s["calibration"]:
        m = s["calibration"]["material"]
        print(f"  sensor {s['sensor']['label']}  R²={m['r2']:.3f}")
    for v in s["breakdown"]:
        print(f"  t={v['t_ms']:.0f} ms P_EC={v['p_ec_mw']:.2f} MW E·Bt/Bp={v['E_Bt_over_Bp']:.0f} V/m "
              f"L_c={v['L_c']:.0f} m Townsend ok at {[p for p, x in v['townsend'].items() if x['ok']]} Pa "
              f"Lloyd={v['lloyd']} -> {v['verdict']}")
    if args.svg:
        from cedes.startup.figures import write_figures
        write_figures(out, Path(args.svg))


if __name__ == "__main__":
    main()
