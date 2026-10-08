"""Fit the predictive closure to the scalar curve of an interpretive run.

    python -m cedes.calibrate RUN_DIR --window 800 1000 --out configs/closure_14795.yaml

RUN_DIR must come from ``mode: interpretive`` with ``ip_fit.scalar`` equal to
``--scalar``; its ``fit`` column is the target. Features are rebuilt from the
shot file and the Thomson series exactly as the predictive step builds them.
The lag ``tau_ms`` and the ridge weight are chosen by blocked cross-validation
over contiguous time folds, then the model is refitted on the whole window.
The ECRH coefficient is constrained to be non-negative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.closure import FEATURES, Closure, ridge_fit
from cedes.config import Config
from cedes.coupling.ip_fit import _DEFAULTS
from cedes.io.experiment import load_experiment, load_turns
from cedes.transport.ts import load_ts, sample_ts

TAUS = (0.0, 10.0, 20.0, 40.0, 80.0)
# Heating and current drive can only raise the effective conductivity.
NONNEG = ("ecrh",)
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _design(cl: Closure, exp, t, ts_pts, names):
    rows = [cl.features(exp, float(tt), p) for tt, p in zip(t, ts_pts)]
    return np.array([[r[k] for k in names] for r in rows], dtype=np.float64).reshape(len(t), len(names))


def _fit(X, y, lam, names):
    """Ridge with sign constraints: a feature in NONNEG fitted negative is dropped and the rest refitted."""
    keep = list(range(len(names)))
    while True:
        c0, b = ridge_fit(X[:, keep], y, lam)
        neg = [k for k, bb in zip(keep, b) if names[k] in NONNEG and bb < 0.0]
        if not neg:
            beta = np.zeros(len(names))
            beta[keep] = b
            return c0, beta
        keep = [k for k in keep if k not in neg]


def _blocked_cv(t, y, X, lam, names, n_fold=4):
    edges = np.linspace(t[0], t[-1] + 1e-9, n_fold + 1)
    err = []
    for k in range(n_fold):
        test = (t >= edges[k]) & (t < edges[k + 1])
        if test.sum() < 2 or (~test).sum() < 2:
            continue
        c0, b = _fit(X[~test], y[~test], lam, names)
        err.append(np.mean((c0 + X[test] @ b - y[test]) ** 2))
    return float(np.sqrt(np.mean(err))) if err else float("inf")


def calibrate(run_dir: Path, window, scalar: str, names, channels, threshold_kv: float) -> Closure:
    run_dir = Path(run_dir)
    blob = json.loads((run_dir / "config_effective.json").read_text())
    cfg = Config(raw=blob["raw"], root=Path(blob["root"]))
    if str(cfg.get("mode", default="interpretive")) != "interpretive":
        raise SystemExit("calibration needs an interpretive run")
    fit = cfg.get("ip_fit", default={}) or {}
    used = fit.get("scalar", "chi_shape") if isinstance(fit, dict) else str(fit)
    if used != scalar:
        raise SystemExit(f"run fitted {used!r}, not {scalar!r}")
    sim = pd.read_csv(run_dir / "evolution_summary.csv")
    m = (sim["t_ms"] >= window[0]) & (sim["t_ms"] <= window[1]) & np.isfinite(sim["fit"])
    t = sim["t_ms"][m].to_numpy()
    y = sim["fit"][m].to_numpy()
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    exp = load_experiment(cfg.path(cfg.get("experiment", "csv")), turns,
                          t_offset_ms=float(cfg.get("experiment", "t_offset_ms", default=500.0)))
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot)
    ts_pts = [sample_ts(
        ts, float(tt),
        tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)),
        eps_T=float(cfg.get("transport", "ts", "te_rel_err", default=0.10)),
        eps_n=float(cfg.get("transport", "ts", "ne_rel_err", default=0.15)),
        mode=str(cfg.get("transport", "ts", "mode", default="kernel")),
    ) for tt in t]
    ne_ref = float(np.mean([p["ne"] for p in ts_pts])) / 1.0e19
    te_ref = float(np.mean([p["Te_eV"] for p in ts_pts])) / 1.0e3
    best = None
    for tau in TAUS:
        cl = Closure(scalar=scalar, channels=tuple(channels), threshold_kv=threshold_kv,
                     tau_ms=tau, ne_ref=ne_ref, te_ref=te_ref)
        X = _design(cl, exp, t, ts_pts, names)
        for lam in LAMBDAS:
            cv = _blocked_cv(t, y, X, lam, names)
            if best is None or cv < best[0]:
                best = (cv, tau, lam, X)
    cv, tau, lam, X = best
    c0, beta = _fit(X, y, lam, names)
    pred = c0 + X @ beta
    rms = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = float(1.0 - np.sum((pred - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-300))
    d = _DEFAULTS[scalar]
    return Closure(
        scalar=scalar, const=c0, coef={k: float(b) for k, b in zip(names, beta)},
        channels=tuple(channels), threshold_kv=threshold_kv, tau_ms=tau,
        ne_ref=ne_ref, te_ref=te_ref, bounds=(d["lo"], d["hi"]),
        meta={"shot": cfg.shot, "run": str(run_dir), "window_ms": [float(window[0]), float(window[1])],
              "n": int(t.size), "features": list(names), "lambda": float(lam),
              "rms": rms, "r2": r2, "cv_rms": float(cv),
              "target_mean": float(y.mean()), "target_std": float(y.std())},
    )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="cedes.calibrate")
    p.add_argument("run_dir")
    p.add_argument("--window", nargs=2, type=float, default=(800.0, 1000.0))
    p.add_argument("--scalar", default="sigma_corr", choices=("sigma_corr", "chi_shape"))
    p.add_argument("--features", nargs="*", default=["ecrh", "ne"], choices=FEATURES)
    p.add_argument("--channels", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--threshold-kv", type=float, default=10.0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cl = calibrate(Path(a.run_dir), a.window, a.scalar, a.features, a.channels, a.threshold_kv)
    cl.save(Path(a.out))
    print(json.dumps(cl.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
