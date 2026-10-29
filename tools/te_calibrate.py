"""Calibrate the two Bohm/gyro-Bohm multipliers on shot 14793.

The discharge file's ``--set`` does not edit ``configs/temperature_exl50u.yaml``.
Each trial writes its own copy of that file and points
``transport.temperature.chi.params`` at the copy. The objective is the weighted
square error of Thomson points that pass rules 1–4 and have ρ < 0.85.

    python tools/te_calibrate.py --window 800 950 --grid 0.3,1,3 --s-edge 0,1 --jobs 4
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cedes.config import Config
from cedes.coupling.step import StepError, advance
from cedes.run import build_initial_state
from cedes.startup.replay import phase_config
from cedes.transport.te_compare import channel_errors, load_chord, weighted_square_error
from cedes.transport.temperature_config import clear_chi_cache, load_chi_file


ROOT = Path(__file__).resolve().parents[1]


def _write_params(path: Path, base: dict, c_b: float, c_gb: float, s_edge: int, H: float | None) -> None:
    raw = copy.deepcopy(base)
    raw["c_b"] = float(c_b)
    raw["c_gb"] = float(c_gb)
    raw["s_edge"] = int(s_edge)
    if H is not None:
        raw.setdefault("scaled_shape", {})["H"] = float(H)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))


def _window(state, bundle, t_end: float, out: Path) -> None:
    """Flat-top steps. Profiles are kept every 10 ms so the chord objective can see them."""
    from dataclasses import asdict
    cfg = bundle["cfg"]
    dt = float(cfg.get("time", "dt_ms", default=1.0))
    rows = []
    profiles = []
    while state.t_ms < t_end - 1e-9:
        step_dt = min(dt, t_end - state.t_ms)
        try:
            state, rec = advance(
                state, bundle["tables"], bundle["solver"], bundle["exp"], bundle["ts"],
                cfg, bundle["R_phys"], step_dt,
            )
        except StepError:
            state, rec = _halve(state, bundle, step_dt)
        rows.append(rec)
        prof = getattr(rec, "profile", None)
        if prof is not None and (not profiles or np.floor(rec.t_ms / 10.0 + 1e-9) > np.floor(profiles[-1][0] / 10.0 + 1e-9)):
            profiles.append((float(rec.t_ms), prof))
    pd.DataFrame([asdict(r) for r in rows]).to_csv(out / "evolution_summary.csv", index=False)
    if profiles:
        keys = [k for k in ("rho", "Te", "Ti", "ne", "rho_ch", "chi_e", "chi_i", "q_oh")
                if all(k in p[1] for p in profiles)]
        np.savez(out / "profiles.npz", t_ms=np.array([p[0] for p in profiles]),
                 **{k: np.stack([p[1][k] for p in profiles]) for k in keys})
    state.save(out / f"checkpoint_{int(round(state.t_ms))}ms")


def _halve(state, bundle, step_dt: float):
    cfg = bundle["cfg"]
    last = None
    for n_sub in (2, 4):
        try:
            cur = state
            rec = None
            for _ in range(n_sub):
                cur, rec = advance(
                    cur, bundle["tables"], bundle["solver"], bundle["exp"], bundle["ts"],
                    cfg, bundle["R_phys"], step_dt / n_sub,
                )
            return cur, rec
        except StepError:
            last = None
            if n_sub == 4:
                raise
    return state, last


def _one(spec: dict) -> dict:
    """One trial. ``spec`` is plain data so a process pool can ship it."""
    try:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        out = Path(spec["out"])
        out.mkdir(parents=True, exist_ok=True)
        params = out / "temperature.yaml"
        _write_params(params, spec["base"], spec["c_b"], spec["c_gb"], spec["s_edge"], spec.get("H"))
        sets = [
            "transport.temperature.model=evolve",
            f"transport.temperature.chi.params={params}",
            f"transport.temperature.chi.model={spec['chi_model']}",
        ]
        cfg = Config.load(spec["config"], sets)
        scfg = phase_config(cfg, spec["phase"])
        # The merged phase config must keep the trial file. phase_config copies raw before the merge.
        scfg.raw.setdefault("transport", {}).setdefault("temperature", {}).setdefault("chi", {})["params"] = str(params)
        scfg.raw["transport"]["temperature"]["model"] = "evolve"
        scfg.raw["transport"]["temperature"]["chi"]["model"] = spec["chi_model"]
        clear_chi_cache()
        state, bundle = build_initial_state(scfg)
        t_end = float(spec["t_end"])
        _window(state, bundle, t_end, out)
        # cedes.run writes evolution_summary.csv, not profiles. The objective uses profiles,
        # so also keep the summary. Channel errors need profiles.npz; the step loop of cedes.run
        # does not write it. Fall back to the point error when profiles are absent.
        chord = load_chord(spec["chord"])
        samples = channel_errors(out, chord, float(spec["t0"]), float(spec["t1"]))
        score = weighted_square_error(samples)
        summary = {
            "c_b": spec["c_b"], "c_gb": spec["c_gb"], "s_edge": spec["s_edge"],
            "H": spec.get("H"), "chi_model": spec["chi_model"],
            "objective": score, "n_points": int(len(samples)),
            "t_start": float(state.t_ms), "t_end": t_end, "out": str(out),
        }
        if not np.isfinite(score):
            from cedes.transport.te_compare import _table, point_relative
            table = _table(out)
            summary["point_rel"] = point_relative(table, float(spec["t0"]), float(spec["t1"]))
            summary["objective"] = summary["point_rel"]
        (out / "trial.json").write_text(json.dumps(summary, indent=2))
        return summary
    except Exception as exc:
        return {
            "c_b": spec["c_b"], "c_gb": spec["c_gb"], "s_edge": spec["s_edge"],
            "H": spec.get("H"), "chi_model": spec["chi_model"],
            "objective": float("inf"), "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(),
        }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "configs/14793.yaml"))
    ap.add_argument("--chord", default=str(ROOT / "data/exl50u/exp/ts_profiles/ts_14793_0_1s.csv"))
    ap.add_argument("--out", default=str(ROOT / "runs/te_calibrate_14793"))
    ap.add_argument("--window", nargs=2, type=float, default=[800.0, 950.0], metavar=("T0", "T1"))
    ap.add_argument("--grid", default="0.3,1,3")
    ap.add_argument("--s-edge", default="0,1")
    ap.add_argument("--phase", default="flattop", choices=("step", "flattop"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--scaled-H", default="", help="comma list; empty skips the scaled_shape scan")
    args = ap.parse_args(argv)
    base = load_chi_file(ROOT / "configs/temperature_exl50u.yaml")
    grid = [float(x) for x in args.grid.split(",") if x]
    edges = [int(float(x)) for x in args.s_edge.split(",") if x]
    out = Path(args.out)
    specs = []
    for s_edge in edges:
        for c_b in grid:
            for c_gb in grid:
                specs.append({
                    "config": args.config, "chord": args.chord, "base": base, "phase": args.phase,
                    "c_b": c_b, "c_gb": c_gb, "s_edge": s_edge, "H": None, "chi_model": "bgb",
                    "t0": args.window[0], "t1": args.window[1], "t_end": args.window[1],
                    "out": str(out / f"bgb_s{s_edge}_cb{c_b:g}_cgb{c_gb:g}"),
                })
    for H in [float(x) for x in args.scaled_H.split(",") if x]:
        specs.append({
            "config": args.config, "chord": args.chord, "base": base, "phase": args.phase,
            "c_b": 1.0, "c_gb": 1.0, "s_edge": 1, "H": H, "chi_model": "scaled_shape",
            "t0": args.window[0], "t1": args.window[1], "t_end": args.window[1],
            "out": str(out / f"scaled_H{H:g}"),
        })
    results = []
    jobs = max(1, int(args.jobs))
    if jobs == 1:
        for spec in specs:
            results.append(_one(spec))
            print(results[-1], flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(_one, spec) for spec in specs]
            for fut in as_completed(futs):
                results.append(fut.result())
                print(results[-1], flush=True)
    ranked = sorted(results, key=lambda r: float(r.get("objective", float("inf"))))
    (out / "grid.json").write_text(json.dumps(ranked, indent=2))
    print("best", ranked[0] if ranked else None)


if __name__ == "__main__":
    main()
