"""Ramp-up acceptance from saved runs: 800 ms table against experiment/EFIT and a reference simulation.

    python -m cedes.startup.report --run 14795=runs/rampup_14795 [--run ...] [--ref DIR --ref-label NAME]
        [--json out.json] [--figure media/rampup.svg]

The run directory holds ``rampup.csv`` from ``python -m cedes.startup.rampup``.
Reference simulations are ``<ref>/<shot>_rampup/key_quantities_<shot>.csv`` with
t_exp_s, ip_sim_kA, rmin_sim_m, rmax_sim_m (CEDES time = t_exp_s·1000 + 500).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.startup.rampup import acceptance


def experiment_of(cfg: Config):
    from cedes.io.experiment import load_experiment, load_turns
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    return load_experiment(
        cfg.path(cfg.get("experiment", "csv")), turns,
        t_offset_ms=float(cfg.get("experiment", "t_offset_ms", default=500.0)),
        disconnected=tuple(cfg.get("experiment", "disconnected_circuits", default=[4, 5])),
        ip_cleaning=str(cfg.get("experiment", "ip_cleaning", default="none")),
        held_samples=str(cfg.get("experiment", "held_samples", default="keep")),
    )


def load_reference(root: Path, shot: int):
    import pandas as pd
    p = Path(root) / f"{shot}_rampup" / f"key_quantities_{shot}.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    df["t_ms"] = df["t_exp_s"] * 1e3 + 500.0
    return df


def reference_at(df, t_ms: float = 800.0, window_ms: float = 20.0) -> dict:
    """Reference Ip (``window_ms`` average) and Rmin/Rmax at ``t_ms``."""
    tg = np.arange(t_ms - 0.5 * window_ms, t_ms + 0.5 * window_ms + 1e-9, 0.25)
    return {"ip_avg_A": float(np.mean(np.interp(tg, df.t_ms, df.ip_sim_kA))) * 1e3,
            "rmin_m": float(np.interp(t_ms, df.t_ms, df.rmin_sim_m)),
            "rmax_m": float(np.interp(t_ms, df.t_ms, df.rmax_sim_m))}


def shot_report(cfg: Config, run_dir: Path, ref_root: Path | None = None, t_ms: float = 800.0) -> dict:
    import pandas as pd
    from cedes.compare import efit_for
    exp = experiment_of(cfg)
    efit = efit_for(exp, cfg)
    df = pd.read_csv(Path(run_dir) / "rampup.csv")
    out = {"shot": cfg.shot, "run": str(run_dir), "t_end_ms": float(df.t_ms.iloc[-1])}
    if out["t_end_ms"] >= t_ms + 10.0 - 1e-6:
        out["acceptance"] = acceptance(df, exp, efit, t_ms=t_ms)
    s = Path(run_dir) / "rampup_summary.json"
    if s.is_file():
        d = json.loads(s.read_text())
        out.update({k: d.get(k) for k in ("t_switch1_ms", "switch2", "wall_s", "n_steps", "n_rescued", "failed")})
    if ref_root is not None:
        dd = load_reference(ref_root, cfg.shot)
        if dd is not None:
            out["reference"] = reference_at(dd, t_ms)
            out["reference"]["ip_rel_avg"] = out["reference"]["ip_avg_A"] / out["acceptance"]["ip_exp_avg_A"] - 1.0 \
                if "acceptance" in out else float("nan")
            r800 = next((r for r in out.get("acceptance", {}).get("shape", []) if r["t_ms"] == t_ms), None)
            if r800 is not None:
                out["reference"]["dRmin"] = out["reference"]["rmin_m"] - r800["efit_Rmin"]
                out["reference"]["dRmax"] = out["reference"]["rmax_m"] - r800["efit_Rmax"]
    return out


def figures(reps: list, directory: Path, ref_root: Path | None = None, t_range=(500.0, 860.0),
            ref_label: str = "reference") -> list[Path]:
    from cedes.compare import efit_for
    from cedes.startup.figures import fit_ni_figure, rampup_figure
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runs, efit, ref, marks = {}, {}, {}, {}
    for r in reps:
        shot = r["shot"]
        runs[shot] = {"CEDES": r["run"]}
        cfg = Config.load(f"configs/{shot}.yaml", [])
        e = efit_for(experiment_of(cfg), cfg)
        efit[shot] = (np.asarray(e["t_ms"]), np.asarray(e["R_in"]), np.asarray(e["R_out"]))
        if ref_root is not None and load_reference(ref_root, shot) is not None:
            ref[shot] = load_reference(ref_root, shot)
        marks[f"#{shot}"] = (r.get("switch2") or {}).get("t_ms")
    paths = [directory / "rampup-shots.svg", directory / "rampup-fit-ni.svg"]
    rampup_figure(runs, paths[0], efit, ref or None, t_range=t_range, ref_label=ref_label)
    fit_ni_figure({f"#{r['shot']}": r["run"] for r in reps}, paths[1], (510.0, t_range[1]), marks)
    return paths


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="shot=run_dir or config.yaml=run_dir")
    ap.add_argument("--ref", type=Path, default=None, help="directory of reference-simulation tables")
    ap.add_argument("--ref-label", default="reference")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None, help="directory for rampup-shots.svg and rampup-fit-ni.svg")
    args = ap.parse_args(argv)
    from cedes.startup.__main__ import _jsonable
    reps = []
    for spec in args.run:
        key, run_dir = spec.split("=", 1)
        cfg = Config.load(key if key.endswith(".yaml") else f"configs/{key}.yaml", [])
        r = shot_report(cfg, Path(run_dir), args.ref)
        reps.append(r)
        a = r.get("acceptance")
        if a is None:
            print(f"{r['shot']}: run ends at {r['t_end_ms']:.1f} ms, no acceptance")
            continue
        s = next(x for x in a["shape"] if x["t_ms"] == 800.0)
        print(f"{r['shot']}: Ip_synth(20 ms)={a['ip_synth_avg_A']/1e3:.1f} kA exp={a['ip_exp_avg_A']/1e3:.1f} kA "
              f"({a['ip_rel_avg']*100:+.2f} %)  R_in={s['R_in']:.3f} (EFIT {s['efit_Rmin']:.3f}, "
              f"{s['dRmin']:+.3f})  R_out={s['R_out']:.3f} (EFIT {s['efit_Rmax']:.3f}, {s['dRmax']:+.3f})  "
              f"κ={s['kappa']:.2f} (EFIT {s['efit_kappa']:.2f})  pass={a['pass']}")
    if args.figure is not None:
        figures(reps, args.figure, args.ref, ref_label=args.ref_label)
    if args.json is not None:
        args.json.write_text(json.dumps(_jsonable(reps), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
