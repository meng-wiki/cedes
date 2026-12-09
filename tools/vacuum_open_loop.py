"""Open-loop coil step from volt.dat alone, 0 to 1.1 s.

No feedback and no slew. The circuit update is the same call ``run`` uses in
the vacuum loop. This only checks units: sign, turns, and milliseconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cedes.dina.a_dina import MACHINE, SCENARIO, _resistances
from cedes.dina.circuit import step_conductors
from cedes.dina.machine import build_em
from cedes.io.adapters.dina_scenario import load_scenario

NAMES = ("CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6")


def open_loop(scenario=SCENARIO, machine=MACHINE, t_end=1.1, dt=2.0e-3, out=None) -> dict:
    """Advance the passive circuit on the file voltage and write ``open_loop.json``."""
    sc = load_scenario(scenario)
    out_path = Path(out) if out is not None else None
    cache = (out_path / "cache") if out_path is not None else None
    em = build_em(machine, sc.turns, cache_dir=cache)
    turns = np.asarray(sc.turns[:11], dtype=np.float64)
    vmax = np.asarray(sc.v_max[2:13], dtype=np.float64)
    i0 = np.zeros(em.n_cond, dtype=np.float64)
    i0[:11] = sc.coils_Aturns(0.0)
    current = np.array(i0, copy=True)
    t = 0.0
    vessel_peak = 0.0
    while t < float(t_end) - 1.0e-12:
        step = min(float(dt), float(t_end) - t)
        per_turn = np.asarray(sc.voltage_per_turn(t + step)[:11], dtype=np.float64)
        terminal = np.abs(per_turn * turns)
        if np.any(terminal > vmax * (1.0 + 1.0e-5)):
            k = int(np.argmax(terminal / vmax))
            raise AssertionError(
                f"{NAMES[k]} file voltage {terminal[k]} V exceeds Vmax {vmax[k]} at t={t + step}"
            )
        voltage = np.zeros(em.n_cond, dtype=np.float64)
        voltage[:11] = per_turn
        current = step_conductors(em.M, _resistances(em, sc, t + step), current, voltage, step)
        if current.size > 12:
            vessel_peak = max(vessel_peak, float(np.max(np.abs(current[12:]))))
        t += step
    d_open = current[:11] - i0[:11]
    d_scr = sc.coils_Aturns(float(t_end)) - sc.coils_Aturns(0.0)
    coils = []
    for k, name in enumerate(NAMES):
        ratio = None if d_scr[k] == 0.0 else float(d_open[k] / d_scr[k])
        coils.append({
            "name": name,
            "k": k,
            "dI_open": float(d_open[k]),
            "dI_scr": float(d_scr[k]),
            "ratio": ratio,
        })
    result = {
        "scenario": str(scenario),
        "machine": str(machine),
        "t_end": float(t_end),
        "dt": float(dt),
        "t_reached": float(t),
        "coils": coils,
        "max_abs_vessel_A": vessel_peak,
    }
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "open_loop.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Open-loop volt.dat current change, 0–1.1 s")
    p.add_argument("--scenario", default=SCENARIO)
    p.add_argument("--machine", default=MACHINE)
    p.add_argument("--out", required=True)
    p.add_argument("--end", type=float, default=1.1)
    p.add_argument("--dt", type=float, default=2.0e-3)
    args = p.parse_args(argv)
    result = open_loop(args.scenario, args.machine, args.end, args.dt, args.out)
    print(f"{'coil':<6} {'dI_open':>14} {'dI_scr':>14} {'ratio':>10}")
    for c in result["coils"]:
        ratio = "nan" if c["ratio"] is None else f"{c['ratio']:.4f}"
        print(f"{c['name']:<6} {c['dI_open'] / 1.0e6:14.6f} {c['dI_scr'] / 1.0e6:14.6f} {ratio:>10}")
    print(f"max |I_vessel| {result['max_abs_vessel_A']:.6e} A")
    print(Path(args.out) / "open_loop.json")


if __name__ == "__main__":
    main()
