"""Least-squares cost of one JAX step from a rampup.csv.

Fits, on rows with t_ms in [t0, t1],

    t_core_ms ≈ c0 + c_geo n_geom + c_nt n_newton_tot + c_mv n_gmres_tot + c_ev n_eval_tot

and prints the coefficients, R², and each term's share of the mean step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def fit(df: pd.DataFrame) -> dict:
    y = df["t_core_ms"].to_numpy(dtype=np.float64)
    cols = ["n_geom", "n_newton_tot", "n_gmres_tot", "n_eval_tot"]
    A = np.column_stack([np.ones(len(df)), *(df[c].to_numpy(dtype=np.float64) for c in cols)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    resid = y - pred
    ss_res = float(np.dot(resid, resid))
    ss_tot = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    names = ["c0", "c_geo", "c_nt", "c_mv", "c_ev"]
    mean = {names[i]: float(coef[i]) for i in range(5)}
    shares = {
        "c0": float(coef[0]),
        "geo": float(coef[1] * df["n_geom"].mean()),
        "newton": float(coef[2] * df["n_newton_tot"].mean()),
        "gmres": float(coef[3] * df["n_gmres_tot"].mean()),
        "eval": float(coef[4] * df["n_eval_tot"].mean()),
    }
    total = float(y.mean())
    out = {
        "n": int(len(df)),
        "t0_ms": float(df["t_ms"].min()),
        "t1_ms": float(df["t_ms"].max()),
        "t_core_mean_ms": total,
        "coef": mean,
        "r2": float(r2),
        "share_ms": shares,
        "share_frac": {k: (0.0 if total == 0.0 else v / total) for k, v in shares.items()},
        "counts_mean": {c: float(df[c].mean()) for c in cols},
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--t0", type=float, default=520.0)
    ap.add_argument("--t1", type=float, default=800.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.csv)
    win = df[(df["t_ms"] >= args.t0) & (df["t_ms"] <= args.t1)].copy()
    if win.empty:
        raise SystemExit(f"no rows in [{args.t0}, {args.t1}] ms")
    for col in ("t_core_ms", "n_geom", "n_newton_tot", "n_gmres_tot", "n_eval_tot"):
        if col not in win.columns:
            raise SystemExit(f"missing column {col}")
    result = fit(win)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
