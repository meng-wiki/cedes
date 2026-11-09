"""How much of the supply rail is already in volt.dat.

``audit`` reads one history with ``history_dt = 0`` (one row per step) and
splits the saturated steps into the part the file explains and the part it
does not. The window defaults to 0–1.1 s.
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

from cedes.dina.a_dina import SCENARIO
from cedes.io.adapters.dina_scenario import load_scenario

NAMES = ("CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6")


def _require_every_step(history_csv: Path) -> None:
    summary = history_csv.parent / "summary.json"
    if not summary.is_file():
        raise RuntimeError(f"history_dt must be 0 (one row per step); missing {summary}")
    meta = json.loads(summary.read_text(encoding="utf-8"))
    got = meta.get("history_dt", None)
    if got is None or float(got) != 0.0:
        raise RuntimeError(f"history_dt must be 0 (one row per step); got {got!r}")


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _longest_ms(mask: np.ndarray, dt_s: np.ndarray) -> float:
    best = 0.0
    run = 0.0
    for flag, dt in zip(mask, dt_s):
        if flag:
            run += float(dt)
            if run > best:
                best = run
        else:
            run = 0.0
    return best * 1.0e3


def audit(history_csv, scenario=SCENARIO, t0=0.0, t1=1.1) -> dict:
    """Per-coil rail and tracking numbers on ``[t0, t1]``.

    Writes ``<run>/vacuum_audit.json``. ``history_dt`` must be 0.
    """
    history_csv = Path(history_csv)
    _require_every_step(history_csv)
    h = np.genfromtxt(history_csv, delimiter=",", names=True)
    needed = ["t_s"]
    for k in range(11):
        needed.extend((f"rail_{k}", f"I_c{k}", f"Vff_{k}", f"Vfb_{k}", f"Vterm_{k}", f"ffrail_{k}"))
    missing = [name for name in needed if name not in h.dtype.names]
    if missing:
        raise RuntimeError("history is missing columns: " + ", ".join(missing))
    t_all = np.asarray(h["t_s"], dtype=np.float64)
    if t_all.size < 2 or np.any(np.diff(t_all) <= 0.0):
        raise RuntimeError("t_s must be strictly increasing")
    sc = load_scenario(scenario)
    vmax = np.asarray(sc.v_max[2:13], dtype=np.float64)
    select = (t_all >= float(t0) - 1.0e-12) & (t_all <= float(t1) + 1.0e-12)
    if not np.any(select):
        raise RuntimeError(f"no rows in [{t0}, {t1}]")
    idx = np.flatnonzero(select)
    t = t_all[idx]
    dt_s = np.zeros(t.size, dtype=np.float64)
    for i, row in enumerate(idx):
        if row == 0:
            dt_s[i] = 0.0
        else:
            dt_s[i] = t_all[row] - t_all[row - 1]
    at_t1 = int(np.argmin(np.abs(t - float(t1))))
    if abs(float(t[at_t1]) - float(t1)) > 1.0e-8:
        raise RuntimeError(f"no row at t = {t1}")
    coils = []
    for k, name in enumerate(NAMES):
        vterm = np.asarray(h[f"Vterm_{k}"], dtype=np.float64)[idx]
        vff = np.asarray(h[f"Vff_{k}"], dtype=np.float64)[idx]
        vfb = np.asarray(h[f"Vfb_{k}"], dtype=np.float64)[idx]
        ic = np.asarray(h[f"I_c{k}"], dtype=np.float64)[idx]
        rail = np.asarray(h[f"rail_{k}"], dtype=np.float64)[idx] > 0.5
        ffrail = np.asarray(h[f"ffrail_{k}"], dtype=np.float64)[idx] > 0.5
        on_rail = np.abs(vterm) >= 0.999 * float(vmax[k])
        ffok = np.array([
            bool(ffrail[j]) and _sign(float(vterm[j])) == _sign(float(vff[j]))
            for j in range(t.size)
        ])
        excess = on_rail & ~ffok
        wrong = np.array([
            bool(on_rail[j]) and abs(float(vff[j])) >= 0.5 * float(vmax[k])
            and _sign(float(vterm[j])) != _sign(float(vff[j]))
            for j in range(t.size)
        ])
        scr = np.array([float(sc.coils_Aturns(float(ts))[k]) for ts in t])
        track = np.abs(ic - scr)
        ff_int = float(np.sum(np.abs(vff) * dt_s))
        fb_int = float(np.sum(np.abs(vfb) * dt_s))
        coils.append({
            "name": name,
            "k": k,
            "raw_rail_ms": _longest_ms(rail, dt_s),
            "ff_rail_ms": _longest_ms(ffrail, dt_s),
            "excess_rail_ms": _longest_ms(excess, dt_s),
            "wrong_side_steps": int(np.sum(wrong)),
            "max_track_err": float(np.max(track)),
            "track_err_at_t1": float(track[at_t1]),
            "fb_over_ff": None if ff_int == 0.0 else fb_int / ff_int,
        })
    out = {
        "history": str(history_csv),
        "scenario": str(scenario),
        "t0": float(t0),
        "t1": float(t1),
        "history_dt": 0.0,
        "coils": coils,
        "v1_max": max(c["track_err_at_t1"] for c in coils),
        "v2a_max_excess_ms": max(c["excess_rail_ms"] for c in coils),
        "v2b_wrong_steps": int(sum(c["wrong_side_steps"] for c in coils)),
        "v2c_max_track_err": max(c["max_track_err"] for c in coils),
    }
    dest = history_csv.parent / "vacuum_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _print(result: dict) -> None:
    print(
        f"{'coil':<6} {'raw_ms':>10} {'ff_ms':>10} {'excess_ms':>10} "
        f"{'wrong':>6} {'max|I-scr|':>12} {'|I-scr|(t1)':>12} {'|fb|/|ff|':>10}"
    )
    for c in result["coils"]:
        ratio = c["fb_over_ff"]
        ratio_s = "nan" if ratio is None else f"{ratio:.4f}"
        print(
            f"{c['name']:<6} {c['raw_rail_ms']:10.3f} {c['ff_rail_ms']:10.3f} "
            f"{c['excess_rail_ms']:10.3f} {c['wrong_side_steps']:6d} "
            f"{c['max_track_err'] / 1.0e6:12.6f} {c['track_err_at_t1'] / 1.0e6:12.6f} "
            f"{ratio_s:>10}"
        )
    print(
        f"V1 max {result['v1_max'] / 1.0e6:.6f} MA·turns   "
        f"V2a excess {result['v2a_max_excess_ms']:.3f} ms   "
        f"V2b wrong {result['v2b_wrong_steps']}   "
        f"V2c max {result['v2c_max_track_err'] / 1.0e6:.6f} MA·turns"
    )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Audit supply saturation against volt.dat")
    p.add_argument("history_csv")
    p.add_argument("--scenario", default=SCENARIO)
    p.add_argument("--t0", type=float, default=0.0)
    p.add_argument("--t1", type=float, default=1.1)
    args = p.parse_args(argv)
    result = audit(args.history_csv, args.scenario, args.t0, args.t1)
    _print(result)
    print(Path(args.history_csv).parent / "vacuum_audit.json")


if __name__ == "__main__":
    main()
