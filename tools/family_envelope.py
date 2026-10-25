"""Trajectory envelope and the Ip / Z jitter of one discharge.

Official family: the reference (A2), old JAX ``oni=0``, old JAX ``tol=1e-9``.
A member that does not reach a sample is left out of that sample. The
reference compared with itself is not a deviation. The expanded family is
reported and is not the verdict.

    python tools/family_envelope.py --ref runs/r2_h14794 \\
        --family runs/r3_fam_oni0,runs/r3_fam_tol9 \\
        --expanded runs/r3_h14794 --run runs/r4_m1 --out runs/r4/env_m1.json
"""

from __future__ import annotations

import cedes  # before numpy: Windows XLA import order

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

del cedes

from tools.gate_compare import TRAJ_TIMES, _window_mean

_QUANT = (
    ("ip_rel", 0.005),
    ("dRin", 0.005),
    ("dRout", 0.005),
    ("dZ", 0.002),
    ("dli", 0.02),
    ("q_rel", 0.02),
    ("dfit", 0.02),
)


def _load(directory: Path) -> pd.DataFrame | None:
    path = directory / "rampup.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _reached(df: pd.DataFrame, t_ms: float) -> bool:
    if df is None or df.empty:
        return False
    t = df.t_ms.to_numpy(dtype=np.float64)
    return bool(t.min() <= t_ms + 5.0 and t.max() >= t_ms - 5.0)


def _devs(run: pd.DataFrame, ref: pd.DataFrame, t_ms: float) -> dict:
    ip_r = _window_mean(run, t_ms, "Ip_synth")
    ip_a = _window_mean(ref, t_ms, "Ip_synth")
    ip_rel = abs(ip_r / ip_a - 1.0) if abs(ip_a) > 1.0 else float("nan")
    q_r, q_a = _window_mean(run, t_ms, "q95"), _window_mean(ref, t_ms, "q95")
    q_rel = abs(q_r / q_a - 1.0) if abs(q_a) > 1e-6 else float("nan")
    return {
        "ip_rel": ip_rel,
        "dRin": abs(_window_mean(run, t_ms, "R_in") - _window_mean(ref, t_ms, "R_in")),
        "dRout": abs(_window_mean(run, t_ms, "R_out") - _window_mean(ref, t_ms, "R_out")),
        "dZ": abs(_window_mean(run, t_ms, "Z_A") - _window_mean(ref, t_ms, "Z_A")),
        "dli": abs(_window_mean(run, t_ms, "li1") - _window_mean(ref, t_ms, "li1")),
        "q_rel": q_rel,
        "dfit": abs(_window_mean(run, t_ms, "fit") - _window_mean(ref, t_ms, "fit")),
    }


def _family_max(members: list[pd.DataFrame], ref: pd.DataFrame, t_ms: float) -> dict:
    acc = {name: [] for name, _thr in _QUANT}
    for df in members:
        if df is None or not _reached(df, t_ms):
            continue
        dev = _devs(df, ref, t_ms)
        # The reference against itself is identically zero and is not a member deviation.
        if all((not np.isfinite(v)) or v <= 1e-15 for v in dev.values()):
            continue
        for name, value in dev.items():
            if np.isfinite(value):
                acc[name].append(value)
    return {name: (float(max(vals)) if vals else float("nan")) for name, vals in acc.items()}


def _verdict(dev: dict, fam: dict) -> str:
    if any(not np.isfinite(dev[name]) for name, _thr in _QUANT):
        return "未测到"
    over = [name for name, thr in _QUANT if dev[name] > thr]
    if not over:
        return "通过"
    if any(not np.isfinite(fam[name]) for name in over):
        return "未测到"
    if any(dev[name] > 1.5 * fam[name] for name in over):
        return "超出"
    return "待决定"


def jitter(df: pd.DataFrame, col: str, t0: float = 620.0, t1: float = 1190.0, scale: float = 1.0) -> float:
    """RMS of the second divided difference, scaled. ``scale`` is 1/mean|Ip| or 1e3 for mm."""
    if df is None or df.empty or col not in df.columns:
        return float("nan")
    sub = df[(df.t_ms >= t0) & (df.t_ms <= t1)].sort_values("t_ms")
    t = sub.t_ms.to_numpy(dtype=np.float64)
    y = sub[col].to_numpy(dtype=np.float64)
    if t.size < 5:
        return float("nan")
    h = np.diff(t)
    if np.any(h <= 0):
        return float("nan")
    hbar = float(np.mean(h))
    e = []
    for n in range(1, t.size - 1):
        d1 = (y[n] - y[n - 1]) / h[n - 1]
        d2 = (y[n + 1] - y[n]) / h[n]
        e.append(2.0 * (d2 - d1) / (h[n - 1] + h[n]) * hbar ** 2)
    rms = float(np.sqrt(np.mean(np.square(e))))
    return rms * scale


def envelope(ref: pd.DataFrame, family: list[pd.DataFrame], run: pd.DataFrame) -> list[dict]:
    rows = []
    for t in TRAJ_TIMES:
        if not _reached(run, t) or not _reached(ref, t):
            rows.append({"t_ms": t, "verdict": "未测到", "dev": {}, "family_max": {}})
            continue
        dev = _devs(run, ref, t)
        fam = _family_max(family, ref, t)
        rows.append({
            "t_ms": t, "verdict": _verdict(dev, fam),
            "dev": dev, "family_max": fam,
            "threshold": {name: thr for name, thr in _QUANT},
        })
    return rows


def _split(text: str) -> list[Path]:
    return [Path(p) for p in text.split(",") if p.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=None)
    ap.add_argument("--ref-a", dest="ref_a", default=None)
    ap.add_argument("--family", default="", help="official members besides the reference, comma separated")
    ap.add_argument("--expanded", default="", help="extra members, reported only")
    ap.add_argument("--extra", default="", help="same as --expanded")
    ap.add_argument("--shot", type=int, default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=620.0)
    ap.add_argument("--t1", type=float, default=1190.0)
    args = ap.parse_args(argv)
    ref_dir = args.ref or args.ref_a
    if not ref_dir:
        raise SystemExit("pass --ref or --ref-a")
    ref = _load(Path(ref_dir))
    run = _load(Path(args.run))
    if ref is None or run is None:
        raise SystemExit("ref or run rampup.csv is missing")
    official = [ref] + [_load(p) for p in _split(args.family)]
    expanded_dirs = _split(args.expanded or args.extra)
    expanded = official + [_load(p) for p in expanded_dirs]
    ip_scale = 1.0 / max(float(np.mean(np.abs(run.loc[(run.t_ms >= args.t0) & (run.t_ms <= args.t1), "Ip"]))), 1.0)
    out = {
        "official": envelope(ref, official, run),
        "expanded": envelope(ref, expanded, run),
        "J_Ip": {
            "run": jitter(run, "Ip", args.t0, args.t1, ip_scale),
            "ref": jitter(ref, "Ip", args.t0, args.t1, 1.0 / max(float(np.mean(np.abs(
                ref.loc[(ref.t_ms >= args.t0) & (ref.t_ms <= args.t1), "Ip"]))), 1.0)),
        },
        "J_Z_mm": {
            "run": jitter(run, "Z_A", args.t0, args.t1, 1.0e3),
            "ref": jitter(ref, "Z_A", args.t0, args.t1, 1.0e3),
        },
    }
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
