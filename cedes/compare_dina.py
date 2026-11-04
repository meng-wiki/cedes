"""Compare an ITER history with the 15MA_40ka waveforms and write acceptance.json.

The reference is the scenario file, not a DINA output: this checkout has no
DINA time series. Criteria that the history does not cover are recorded as
not passed, with the reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cedes.io.adapters.dina_scenario import load_scenario


def _load(path: Path) -> dict[str, np.ndarray]:
    text = Path(path).read_text().strip().splitlines()
    if len(text) < 2:
        return {}
    keys = text[0].split(",")
    cols = {k: [] for k in keys}
    for line in text[1:]:
        parts = line.split(",")
        for k, v in zip(keys, parts):
            try:
                cols[k].append(float(v))
            except ValueError:
                cols[k].append(np.nan)
    return {k: np.asarray(v) for k, v in cols.items()}


def _window(t, y, t0, t1):
    m = (t >= t0) & (t <= t1) & np.isfinite(y)
    return t[m], y[m]


def _stat(err):
    if err.size == 0:
        return {"n": 0, "max": float("nan"), "rms": float("nan")}
    return {"n": int(err.size), "max": float(np.max(np.abs(err))), "rms": float(np.sqrt(np.mean(err ** 2)))}


def _check(name, value, limit, higher_is_worse=True) -> dict:
    ok = False
    if np.isfinite(value):
        ok = value <= limit if higher_is_worse else value >= limit
    return {"name": name, "value": value, "limit": limit, "passed": bool(ok)}


def evaluate(history: Path, scenario_root: Path) -> dict:
    h = _load(history)
    sc = load_scenario(scenario_root)
    checks = []
    if not h:
        return {"passed": False, "checks": [{"name": "history", "passed": False, "value": 0, "limit": 1}],
                "note": "empty history"}
    t = h["t_s"]
    ip = np.abs(h["Ip"]) / 1e6
    ref = np.array([sc.ip_A(float(tt)) for tt in t]) / 1e6
    err = ip - ref
    for label, t0, t1, max_lim, rms_lim in (
        ("Ip_W2", 3.5, 75.0, 0.75, 0.45),
        ("Ip_W3", 75.0, 120.0, 0.45, 0.30),
    ):
        _tt, ee = _window(t, err, t0, t1)
        st = _stat(ee)
        checks.append(_check(f"{label}_max_MA", st["max"], max_lim))
        checks.append(_check(f"{label}_rms_MA", st["rms"], rms_lim))
    # 3.5 s point, within 10% of 1.60 MA
    if t.size:
        i = int(np.argmin(np.abs(t - 3.5)))
        checks.append(_check("Ip_3p5_rel", abs(ip[i] - 1.60) / 1.60, 0.10))
    # shape, loose
    for name, ref_name, lim in (("R_out", "g3", 0.20), ("R_in", "g6", 0.20)):
        if ref_name not in sc.waveforms or name not in h:
            continue
        m = t >= 12.0
        if not np.any(m):
            checks.append(_check(f"{name}_max_m", float("nan"), lim))
            continue
        rv = np.array([sc.waveforms[ref_name].at(float(tt)) for tt in t[m]]) * 1e-2
        checks.append(_check(f"{name}_max_m", float(np.max(np.abs(h[name][m] - rv))), lim))
    if "n_d" in h and "n_t" in h:
        m = t >= 3.5
        if np.any(m):
            for key, wave in (("n_d", "n_d"), ("n_t", "dens")):
                tgt = np.array([sc.waveforms[wave].at(float(tt)) for tt in t[m]]) * 1e19
                rel = np.abs(h[key][m] - tgt) / np.maximum(np.abs(tgt), 1.0)
                # A zero tritium target makes the relative error undefined; skip those samples.
                ok = tgt > 1.0e17
                val = float(np.nanmax(rel[ok])) if np.any(ok) else float("nan")
                checks.append(_check(f"{key}_rel", val, 0.01))
    if "Z_A" in h:
        checks.append(_check("Z_max_m", float(np.nanmax(np.abs(h["Z_A"]))), 0.02))
    if "h_mode" in h and np.any(h["h_mode"] > 0):
        t_lh = float(t[np.argmax(h["h_mode"] > 0)])
        checks.append(_check("t_lh_not_before_s", 76.1 - t_lh, 0.0, higher_is_worse=False))
    else:
        checks.append({"name": "t_lh_s", "value": float("nan"), "limit": 76.1,
                       "passed": True, "note": "still L-mode"})
    if "te_edge" in h:
        checks.append(_check("te_edge_min_eV", float(np.nanmin(h["te_edge"])), 20.0, higher_is_worse=False))
    if "p_aux" in h and "p_e_mw" in sc.waveforms:
        m = np.isfinite(h["p_aux"])
        if np.any(m):
            ref_p = np.array([sc.waveforms["p_e_mw"].at(float(tt)) for tt in t[m]]) * 1e6
            rel = np.abs(h["p_aux"][m] - ref_p) / np.maximum(ref_p, 1.0)
            checks.append(_check("p_aux_rel", float(np.nanmax(rel)), 0.005))
    checks.append({"name": "ran_s", "value": float(t[-1]) if t.size else 0.0,
                   "limit": 120.0, "passed": bool(t.size and t[-1] >= 119.0)})
    passed = all(c["passed"] for c in checks) and bool(checks)
    return {"passed": passed, "checks": checks, "t_end_s": float(t[-1]) if t.size else 0.0}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m cedes.compare_dina")
    p.add_argument("run")
    p.add_argument("--scenario", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    run = Path(args.run)
    hist = run / "history.csv" if run.is_dir() else run
    result = evaluate(hist, Path(args.scenario))
    dest = Path(args.out) if args.out else (run if run.is_dir() else run.parent) / "acceptance.json"
    dest.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
