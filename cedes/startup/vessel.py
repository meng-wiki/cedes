"""Vessel resistance and Ip-sensor calibration on the pre-breakdown window.

The 180 passive conductors are of two materials: the centre post and its
corners are Inconel (ρ ≈ 1.29 μΩ·m), the rest 316L (ρ ≈ 0.79 μΩ·m). Each
material gets one resistance multiplier (``s_inc``, ``s_ss``) and the sensor
one weight per material (``k_in`` on the Inconel sum, ``k_out`` on the 316L
sum), so

    I_synth = I_p + k_in Σ_inc I_j + k_out Σ_ss I_j.

Before breakdown I_p = 0 and IP_EXP is pure pickup. For given multipliers the
weights follow from a non-negative linear least-squares fit; the multipliers
minimise the misfit over several shots plus a soft constraint on the peak
net vessel current during the CS ramp (120 ± 25 kA, fibre-optic sensor
measurement on shot 12601).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls

from cedes.startup.sensors import PRE_BREAKDOWN_EXP_MS, IpSensor, pre_breakdown_window, r_squared
from cedes.startup.vacuum import KNOWN, N_CIRC, conductor_resistance, integrate

RHO_SPLIT = 1.0e-6
PEAK_TARGET_A = 120.0e3
PEAK_SIGMA_A = 25.0e3
SCALE_BOUNDS = (0.5, 1.5)


def resistivity(passives) -> np.ndarray:
    """ρ = R W H / (2π R_c) of each passive conductor [Ω·m]."""
    out = np.empty(len(passives))
    for j, p in enumerate(passives):
        w = p.W if p.W > 0 else p.dR
        h = p.H if p.H > 0 else p.dZ
        out[j] = p.resistance * w * h / (2.0 * np.pi * p.R)
    return out


def material_groups(passives, split: float = RHO_SPLIT) -> dict[str, np.ndarray]:
    """``inconel`` and ``ss316`` 0/1 masks from the tabulated resistivity."""
    rho = resistivity(passives)
    inc = (rho > split).astype(np.float64)
    return {"inconel": inc, "ss316": 1.0 - inc}


def r_scale_vector(groups: dict[str, np.ndarray], s_inc: float, s_ss: float) -> np.ndarray:
    return float(s_inc) * groups["inconel"] + float(s_ss) * groups["ss316"]


def sensor_weights(groups: dict[str, np.ndarray], k_in: float, k_out: float) -> np.ndarray:
    return float(k_in) * groups["inconel"] + float(k_out) * groups["ss316"]


def material_sensor(groups, k_in: float, k_out: float) -> IpSensor:
    return IpSensor(sensor_weights(groups, k_in, k_out), "material",
                    f"k_in={k_in:.4f} k_out={k_out:.4f}", {"k_in": float(k_in), "k_out": float(k_out)})


@dataclass
class ShotWindow:
    """Everything phase A needs on the pre-breakdown window of one shot."""
    shot: int
    t_ms: np.ndarray
    I_known: np.ndarray
    ip: np.ndarray
    mask: np.ndarray
    turns: np.ndarray
    meta: dict = field(default_factory=dict)


def shot_window(experiment, shot: int, t0_ms: float = 0.0, window_exp_ms=PRE_BREAKDOWN_EXP_MS,
                dt_ms: float = 1.0) -> ShotWindow:
    t_off = float(getattr(experiment, "t_offset_ms", 500.0))
    t1 = t_off + float(window_exp_ms[1])
    t = np.arange(float(t0_ms), t1 + 0.5 * dt_ms, dt_ms)
    series = experiment.coils_series(include_vs=True)
    I_known = np.column_stack([np.interp(t, experiment.t_ms, series[:, j]) for j in range(series.shape[1])])
    ip = np.interp(t, experiment.t_ms, experiment.Ip)
    return ShotWindow(shot, t, I_known, ip, pre_breakdown_window(t, t_off, window_exp_ms),
                      np.asarray(experiment.turns), {"dt_ms": dt_ms})


def passive_currents(M_ee, R_phys, win: ShotWindow, r_scale) -> np.ndarray:
    R_e = conductor_resistance(R_phys, win.turns, N_CIRC, r_scale)
    dt = float(win.meta.get("dt_ms", 1.0)) * 1e-3
    return integrate(M_ee, R_e, win.I_known, dt, KNOWN)[:, N_CIRC:]


def group_sums(I_pass, groups) -> np.ndarray:
    return np.column_stack([I_pass @ groups["inconel"], I_pass @ groups["ss316"]])


def fit_weights(X_list, y_list) -> tuple[np.ndarray, float]:
    """Non-negative (k_in, k_out) on the stacked windows; returns (k, R² of the stack)."""
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    k, _ = nnls(X, y)
    return k, r_squared(y, X @ k)


@dataclass
class Calibration:
    s_inc: float
    s_ss: float
    k_in: float
    k_out: float
    r2: dict
    peak_A: dict
    objective: float
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"s_inc": self.s_inc, "s_ss": self.s_ss, "k_in": self.k_in, "k_out": self.k_out,
                "r2": self.r2, "peak_A": self.peak_A, "objective": self.objective, **self.meta}


def _evaluate(M_ee, R_phys, wins, groups, s, k=None, peak_weight: float = 1.0):
    Xs, ys, peaks = [], [], {}
    for w in wins:
        Ip = passive_currents(M_ee, R_phys, w, r_scale_vector(groups, *s))
        X = group_sums(Ip[w.mask], groups)
        Xs.append(X)
        ys.append(w.ip[w.mask])
        tot = Ip[w.mask].sum(axis=1)
        peaks[w.shot] = float(tot[np.argmax(np.abs(tot))])
    if k is None:
        k, _ = fit_weights(Xs, ys)
    r2 = {w.shot: r_squared(y, X @ k) for w, X, y in zip(wins, Xs, ys)}
    misfit = sum(float(np.mean((y - X @ k) ** 2) / max(np.var(y), 1e-30)) for X, y in zip(Xs, ys))
    pen = sum(((abs(p) - PEAK_TARGET_A) / PEAK_SIGMA_A) ** 2 for p in peaks.values())
    return misfit + peak_weight * 0.01 * pen, k, r2, peaks


def calibrate_vessel(M_ee, R_phys, wins, groups, peak_weight: float = 1.0,
                     grid: int = 11, bounds=SCALE_BOUNDS) -> Calibration:
    """Grid search over (s_inc, s_ss), then a bounded local refinement.

    The peak penalty is weighted by 0.01 per shot so that one σ of peak
    error costs about as much as 1 % of unexplained pickup variance.
    """
    lo, hi = bounds
    axis = np.linspace(lo, hi, grid)
    best = None
    for a in axis:
        for b in axis:
            f = _evaluate(M_ee, R_phys, wins, groups, (a, b), peak_weight=peak_weight)[0]
            if best is None or f < best[0]:
                best = (f, a, b)

    def obj(x):
        return _evaluate(M_ee, R_phys, wins, groups, tuple(x), peak_weight=peak_weight)[0]

    res = minimize(obj, x0=np.array(best[1:]), method="L-BFGS-B", bounds=[bounds, bounds],
                   options={"maxiter": 40, "eps": 1e-3})
    s = tuple(float(v) for v in res.x) if res.fun <= best[0] else (best[1], best[2])
    f, k, r2, peaks = _evaluate(M_ee, R_phys, wins, groups, s, peak_weight=peak_weight)
    return Calibration(s[0], s[1], float(k[0]), float(k[1]), r2, peaks, float(f),
                       {"shots": [w.shot for w in wins], "peak_weight": peak_weight})


def validate(M_ee, R_phys, wins, groups, cal: Calibration) -> dict:
    """R² and peak current of a frozen calibration on other shots."""
    _f, _k, r2, peaks = _evaluate(M_ee, R_phys, wins, groups, (cal.s_inc, cal.s_ss),
                                  k=np.array([cal.k_in, cal.k_out]))
    return {"r2": r2, "peak_A": peaks}


def per_shot(M_ee, R_phys, wins, groups, peak_weight: float = 1.0, grid: int = 7) -> dict:
    """Each shot calibrated on its own, for the scatter of the multipliers."""
    out = {}
    for w in wins:
        c = calibrate_vessel(M_ee, R_phys, [w], groups, peak_weight, grid)
        out[w.shot] = c.as_dict()
    keys = ("s_inc", "s_ss", "k_in", "k_out")
    spread = {}
    for key in keys:
        v = np.array([out[s][key] for s in out])
        spread[key] = float(np.std(v) / max(abs(np.mean(v)), 1e-12)) if v.size > 1 else 0.0
    return {"shots": out, "rel_spread": spread}


def _load(cfg_path: str, csv: Path, shot: int, sets=()):
    from cedes.config import Config
    from cedes.io.experiment import load_experiment, load_turns
    cfg = Config.load(cfg_path, list(sets))
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    exp = load_experiment(csv, turns, t_offset_ms=float(cfg.get("experiment", "t_offset_ms", default=500.0)),
                          disconnected=tuple(cfg.get("experiment", "disconnected_circuits", default=[4, 5])))
    return cfg, exp


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Vessel resistance and Ip-sensor calibration (S2)")
    ap.add_argument("config", help="any shot config; only machine paths are used")
    ap.add_argument("--shots", default="14793,14794,14795")
    ap.add_argument("--holdout", default="14488,14636,14642,15723")
    ap.add_argument("--exp-dir", default="data/exl50u/exp")
    ap.add_argument("--peak-weight", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--svg", default=None, help="directory for vessel-calibration.svg")
    args = ap.parse_args(argv)
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    tic = time.perf_counter()
    cfg, _ = _load(args.config, Path(args.exp_dir) / "14795.csv", 14795)
    machine = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    tables = build_tables(machine, cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="data/exl50u/tables_cache")))
    groups = material_groups(machine.passives)
    exp_dir = cfg.path(args.exp_dir)

    def wins(spec):
        out = []
        for s in [int(x) for x in spec.split(",") if x]:
            _c, e = _load(args.config, exp_dir / f"{s}.csv", s)
            out.append(shot_window(e, s))
        return out

    dev, hold = wins(args.shots), wins(args.holdout)
    M, R = np.asarray(tables.M_ee), np.asarray(tables.R_e)
    base_k, _ = fit_weights([group_sums(passive_currents(M, R, w, None)[w.mask], groups) for w in dev],
                            [w.ip[w.mask] for w in dev])
    base = validate(M, R, dev + hold, groups, Calibration(1.0, 1.0, *base_k, {}, {}, 0.0))
    base["k"] = [float(base_k[0]), float(base_k[1])]
    cal = calibrate_vessel(M, R, dev, groups, args.peak_weight)
    report = {
        "groups": {k: int(v.sum()) for k, v in groups.items()},
        "table_values": base,
        "calibration": cal.as_dict(),
        "holdout": validate(M, R, hold, groups, cal),
        "per_shot": per_shot(M, R, dev, groups, args.peak_weight),
        "wall_s": time.perf_counter() - tic,
    }
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "vessel_calibration.json").write_text(json.dumps(report, indent=2, default=float))
    if args.svg:
        from cedes.startup.figures import vessel_figure
        k0 = np.array([base_k[0], base_k[1]])
        curves = []
        for w in dev + hold:
            X0 = group_sums(passive_currents(M, R, w, None)[w.mask], groups)
            X1 = group_sums(passive_currents(M, R, w, r_scale_vector(groups, cal.s_inc, cal.s_ss))[w.mask], groups)
            k1 = np.array([cal.k_in, cal.k_out])
            y = w.ip[w.mask]
            curves.append({"shot": w.shot, "t_exp": w.t_ms[w.mask] - 500.0, "ip": y,
                           "base": X0 @ k0, "cal": X1 @ k1, "r2_base": r_squared(y, X0 @ k0),
                           "r2_cal": r_squared(y, X1 @ k1), "holdout": w.shot in {h.shot for h in hold}})
        Path(args.svg).mkdir(parents=True, exist_ok=True)
        vessel_figure(curves, Path(args.svg) / "vessel-calibration.svg")
    print(json.dumps({"calibration": report["calibration"], "holdout": report["holdout"],
                      "rel_spread": report["per_shot"]["rel_spread"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
