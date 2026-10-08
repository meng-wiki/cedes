"""Fit the predictive closure to the scalar curve of an interpretive run.

    python -m cedes.calibrate RUN_DIR [RUN_DIR ...] --window 800 1000 --out configs/closure_14795.yaml

RUN_DIR must come from ``mode: interpretive`` with ``ip_fit.scalar`` equal to
``--scalar``; its ``fit`` column is the target. Features are rebuilt from the
shot file and the Thomson series exactly as the predictive step builds them.
Several runs (shots) are pooled into one fit. The lag ``tau_ms`` and the ridge
weight are chosen by cross-validation, leave-one-shot-out when several runs are
given and over four contiguous time blocks otherwise, then the model is refitted
on all data.
EC coefficients carry no sign constraint unless ``--nonneg-ecrh`` is given.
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
# Optional sign constraint (``--nonneg-ecrh``). Off by default: with Te anchored at
# one Thomson point near the axis, central EC heating raises the anchored Te of
# the whole profile, so the fitted conductivity correction can respond to EC
# power with either sign.
NONNEG: tuple = ()
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _design(cl: Closure, exp, t, ts_pts, names):
    rows = [cl.features(exp, float(tt), p) for tt, p in zip(t, ts_pts)]
    return np.array([[r[k] for k in names] for r in rows], dtype=np.float64).reshape(len(t), len(names))


def _fit(X, y, lam, names, nonneg=None):
    """Ridge with sign constraints: a feature in NONNEG fitted negative is dropped and the rest refitted."""
    keep = list(range(len(names)))
    while True:
        c0, b = ridge_fit(X[:, keep], y, lam)
        neg = [k for k, bb in zip(keep, b) if names[k] in (NONNEG if nonneg is None else nonneg) and bb < 0.0]
        if not neg:
            beta = np.zeros(len(names))
            beta[keep] = b
            return c0, beta
        keep = [k for k in keep if k not in neg]


def _cv(groups, y, X, lam, names):
    """RMS of held-out errors: leave one shot out when several runs are pooled,
    otherwise four contiguous time blocks of the single run."""
    err = []
    for g in np.unique(groups):
        test = groups == g
        if test.sum() < 2 or (~test).sum() < 2:
            continue
        c0, b = _fit(X[~test], y[~test], lam, names)
        err.append(np.mean((c0 + X[test] @ b - y[test]) ** 2))
    return float(np.sqrt(np.mean(err))) if err else float("inf")


def _load_run(run_dir: Path, window, scalar: str):
    run_dir = Path(run_dir)
    blob = json.loads((run_dir / "config_effective.json").read_text())
    cfg = Config(raw=blob["raw"], root=Path(blob["root"]))
    if str(cfg.get("mode", default="interpretive")) != "interpretive":
        raise SystemExit(f"{run_dir}: calibration needs an interpretive run")
    fit = cfg.get("ip_fit", default={}) or {}
    used = fit.get("scalar", "chi_shape") if isinstance(fit, dict) else str(fit)
    if used != scalar:
        raise SystemExit(f"{run_dir}: run fitted {used!r}, not {scalar!r}")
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
    return {"shot": cfg.shot, "run": str(run_dir), "t": t, "y": y, "exp": exp, "ts": ts_pts}


def calibrate(run_dirs, window, scalar: str, names, ec: dict | None = None) -> Closure:
    """``ec`` overrides the Closure EC fields (channels, power_mw, theta_deg, thresholds)."""
    ec = dict(ec or {})
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    runs = [_load_run(r, window, scalar) for r in run_dirs]
    y = np.concatenate([r["y"] for r in runs])
    if len(runs) > 1:
        groups = np.concatenate([np.full(r["t"].size, k) for k, r in enumerate(runs)])
    else:
        t = runs[0]["t"]
        edges = np.linspace(t[0], t[-1] + 1e-9, 5)
        groups = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, 3)
    ne_ref = float(np.mean([p["ne"] for r in runs for p in r["ts"]])) / 1.0e19
    te_ref = float(np.mean([p["Te_eV"] for r in runs for p in r["ts"]])) / 1.0e3
    best = None
    for tau in TAUS:
        cl = Closure(scalar=scalar, tau_ms=tau, ne_ref=ne_ref, te_ref=te_ref, **ec)
        X = np.vstack([_design(cl, r["exp"], r["t"], r["ts"], names) for r in runs])
        for lam in LAMBDAS:
            cv = _cv(groups, y, X, lam, names)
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
        tau_ms=tau, **ec,
        ne_ref=ne_ref, te_ref=te_ref, bounds=(d["lo"], d["hi"]),
        meta={"shots": [r["shot"] for r in runs], "runs": [r["run"] for r in runs],
              "window_ms": [float(window[0]), float(window[1])],
              "n": int(y.size), "features": list(names), "lambda": float(lam),
              "cv": "leave-one-shot-out" if len(runs) > 1 else "4 time blocks",
              "nonneg": list(NONNEG),
              "rms": rms, "r2": r2, "cv_rms": float(cv),
              "target_mean": float(y.mean()), "target_std": float(y.std())},
    )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="cedes.calibrate")
    p.add_argument("run_dirs", nargs="+", help="one or more interpretive runs; several are pooled")
    p.add_argument("--window", nargs=2, type=float, default=(800.0, 1000.0))
    p.add_argument("--scalar", default="sigma_corr", choices=("sigma_corr", "chi_shape"))
    p.add_argument("--features", nargs="*", default=["ecrh", "ne"], choices=FEATURES)
    p.add_argument("--channels", nargs="*", type=int, default=None, help="default: ECRH0, ECRH3")
    p.add_argument("--power-mw", nargs="*", type=float, default=None, help="rated power per channel")
    p.add_argument("--theta-deg", nargs="*", type=float, default=None, help="launch angle per channel")
    p.add_argument("--nonneg-ecrh", action="store_true", help="constrain EC coefficients to be non-negative")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    global NONNEG
    NONNEG = ("ecrh", "eccd") if a.nonneg_ecrh else ()
    ec = {k: tuple(v) for k, v in (("channels", a.channels), ("power_mw", a.power_mw),
                                   ("theta_deg", a.theta_deg)) if v is not None}
    cl = calibrate([Path(r) for r in a.run_dirs], a.window, a.scalar, a.features, ec)
    cl.save(Path(a.out))
    print(json.dumps(cl.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
