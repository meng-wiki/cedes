"""One step from a saved state, for each ``--variant name:k=v,k=v``.

The first variant is the baseline. Later rows add ‖Δψ‖/‖ψ‖, ‖Δu‖/‖u‖,
the FF' relative 2-norm and ‖ΔI‖/‖I‖ against that baseline.

    python tools/one_step.py configs/14794.yaml --state runs/r2_h14794/state_600.65 \\
        --variant host:solver.engine=host --variant jax:solver.engine=jax --out runs/r4/a3.csv
"""

from __future__ import annotations

import cedes  # before numpy

import argparse
import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.config import Config, apply_set
from cedes.coupling.state import State
from cedes.coupling.step import StepError
from cedes.startup.rampup import host_context
from cedes.startup.replay import phase_config, replay_advance

del cedes


def _phase(cfg: Config, t_ms: float) -> Config:
    rd = float(cfg.get("rampup", "phases", "rampdown_ms", default=1200.0))
    flat = float(cfg.get("rampup", "phases", "flattop_ms", default=800.0))
    if t_ms >= rd - 1e-9:
        return phase_config(cfg, "rampdown")
    if t_ms >= flat - 1e-9:
        return phase_config(cfg, "flattop")
    return phase_config(cfg, "step")


def _apply(cfg: Config, spec: str) -> tuple[str, Config]:
    name, _, body = spec.partition(":")
    raw = copy.deepcopy(cfg.raw)
    if body.strip():
        for item in body.split(","):
            key, _, val = item.partition("=")
            apply_set(raw, key.strip(), val.strip())
    return name.strip() or "run", Config(raw=raw, root=cfg.root)


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--state", required=True)
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg0 = Config.load(args.config)
    ctx = host_context(cfg0)
    state0 = State.load(args.state)
    scfg = _phase(cfg0, float(state0.t_ms))
    rows = []
    base = None
    for spec in args.variant:
        name, cfg = _apply(scfg, spec)
        st = copy.deepcopy(state0)
        try:
            new, rec = replay_advance(
                st, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"],
                cfg, ctx["R_phys"], args.dt, "none")
            row = {"variant": name, "ok": True, "message": ""}
            row.update(asdict(rec))
            if base is None:
                base = new
                row["dpsi"] = 0.0
                row["du"] = 0.0
                row["dff"] = 0.0
                row["dIe"] = 0.0
            else:
                row["dpsi"] = _rel(new.psi_pl, base.psi_pl)
                row["du"] = _rel(new.u, base.u)
                row["dff"] = _rel(new.ffprime, base.ffprime)
                row["dIe"] = _rel(new.I_e, base.I_e)
        except (StepError, ValueError, RuntimeError) as exc:
            row = {"variant": name, "ok": False, "message": str(exc)}
        rows.append(row)
    df = pd.DataFrame(rows)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    keep = [c for c in ("variant", "ok", "Ip", "lam", "R_A", "Z_A", "R_in", "R_out", "n_outer", "dpsi", "dff", "message") if c in df.columns]
    print(df[keep].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
