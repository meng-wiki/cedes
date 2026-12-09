"""Precision gates for one discharge against a reference run.

``--ref-a a,b`` concatenates ``a`` up to 1200 ms with ``b`` after 1200 ms
(reference A2). The run under test is checked against sections 6.3–6.5 of
the round-2 plan. Thresholds are the plan's numbers; this tool does not
relax them.

    python tools/gate_compare.py --ref-a runs/r2_h14794,runs/r2_e1_14794 ^
        --run runs/r2_j14794 --shot 14794 --out runs/r2/gates_14794.json
"""

from __future__ import annotations

import cedes  # before numpy: Windows XLA import order

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

del cedes

# Reference B, recorded in the first-round plan from the Linux 0.11.2 shots.
REF_B = {
    14794: {
        "ip_rel": -0.004, "dRmin_m": 0.0024, "dRmax_m": -0.049,
        "t_cq_ms": 1375.5, "end_ms": 1382.0, "end_min_ms": None,
        "ip_check_ms": 1370.0, "ip_rel_max": 0.03,
        "rout_ms": 1370.0, "rout_m": 1.110, "rout_tol_m": 0.02,
        "z_ramp_mm": 12.2,
    },
    14795: {
        "ip_rel": -0.003, "dRmin_m": 0.0026, "dRmax_m": 0.0040,
        "t_cq_ms": 1425.5, "end_ms": None, "end_min_ms": 1429.6,
        "ip_check_ms": 1424.9, "ip_rel_max": 0.08, "ip_rel_lower": None,
        "rout_ms": 1424.9, "rout_m": 0.861, "rout_tol_m": 0.02,
        "z_ramp_mm": 3.4,
    },
}

TRAJ_TIMES = (530.0, 560.0, 600.0, 650.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1190.0)


def _load_run(directory: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(directory / "rampup.csv")
    summary = json.loads((directory / "rampup_summary.json").read_text(encoding="utf-8"))
    return df, summary


def concat_ref(dirs: list[Path]) -> tuple[pd.DataFrame, dict]:
    """First directory through 1200 ms, second directory after 1200 ms."""
    frames = []
    summaries = []
    for i, directory in enumerate(dirs):
        df, summary = _load_run(directory)
        if len(dirs) == 2 and i == 0:
            df = df[df.t_ms <= 1200.0 + 1e-9]
        elif len(dirs) == 2 and i == 1:
            df = df[df.t_ms > 1200.0 + 1e-9]
        frames.append(df)
        summaries.append(summary)
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("t_ms").drop_duplicates("t_ms", keep="last")
    return out, summaries[-1]


def _window_mean(df: pd.DataFrame, t_ms: float, col: str, half: float = 5.0) -> float:
    m = (df.t_ms >= t_ms - half) & (df.t_ms <= t_ms + half)
    if not np.any(m):
        return float("nan")
    return float(np.mean(df.loc[m, col].to_numpy(dtype=np.float64)))


def _at(df: pd.DataFrame, t_ms: float, col: str) -> float:
    """Value at ``t_ms``. Outside the recorded times this is NaN, not a clamped end point."""
    if df.empty:
        return float("nan")
    t = df.t_ms.to_numpy(dtype=np.float64)
    if t_ms < float(t[0]) - 1e-6 or t_ms > float(t[-1]) + 1e-6:
        return float("nan")
    return float(np.interp(t_ms, t, df[col].to_numpy(dtype=np.float64)))


def _bool_series(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)
    s = df[col]
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.lower().isin(("true", "1")).to_numpy()


def _stall_fraction(df: pd.DataFrame) -> tuple[float, float]:
    """Fraction of steps that stall, and the share of outer iterations those steps use."""
    if df.empty or "outer_conv" not in df.columns:
        return float("nan"), float("nan")
    stall = ~_bool_series(df, "outer_conv")
    n = max(len(df), 1)
    step_frac = float(np.sum(stall) / n)
    n_outer = df.n_outer.to_numpy(dtype=np.float64) if "n_outer" in df.columns else np.ones(len(df))
    denom = float(np.sum(n_outer))
    iter_frac = float(np.sum(n_outer[stall]) / denom) if denom > 0 else float("nan")
    return step_frac, iter_frac


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "pass": bool(ok), "detail": detail}


def _traj(run: pd.DataFrame, ref: pd.DataFrame) -> tuple[list[dict], bool]:
    rows = []
    only_1190 = True
    any_fail = False
    for t in TRAJ_TIMES:
        ip_r = _window_mean(run, t, "Ip_synth")
        ip_a = _window_mean(ref, t, "Ip_synth")
        ip_rel = abs(ip_r / ip_a - 1.0) if abs(ip_a) > 1.0 else float("nan")
        rin = abs(_window_mean(run, t, "R_in") - _window_mean(ref, t, "R_in"))
        rout = abs(_window_mean(run, t, "R_out") - _window_mean(ref, t, "R_out"))
        za = abs(_window_mean(run, t, "Z_A") - _window_mean(ref, t, "Z_A"))
        li = abs(_window_mean(run, t, "li1") - _window_mean(ref, t, "li1"))
        q_r, q_a = _window_mean(run, t, "q95"), _window_mean(ref, t, "q95")
        q_rel = abs(q_r / q_a - 1.0) if abs(q_a) > 1e-6 else float("nan")
        fit = abs(_window_mean(run, t, "fit") - _window_mean(ref, t, "fit"))
        ok = (ip_rel <= 0.005 and rin <= 0.005 and rout <= 0.005 and za <= 0.002
              and li <= 0.02 and q_rel <= 0.02 and fit <= 0.02)
        if not ok:
            any_fail = True
            if abs(t - 1190.0) > 1e-6:
                only_1190 = False
        rows.append(_check(
            f"traj_{t:.0f}", ok,
            f"ip_rel={ip_rel:.3e} dRin={rin:.3e} dRout={rout:.3e} dZ={za:.3e} "
            f"dli={li:.3e} q_rel={q_rel:.3e} dfit={fit:.3e}",
        ))
    allowed = (not any_fail) or only_1190
    rows.append(_check(
        "traj_1190_exception", allowed,
        "only the 1190 ms sample may miss; every other sample must pass" if any_fail else "all samples passed",
    ))
    return rows, allowed


def _acceptance_errors(summary: dict) -> dict | None:
    acc = summary.get("acceptance")
    if not isinstance(acc, dict) or "pass" not in acc:
        return None
    shape = acc.get("shape") or []
    at = next((r for r in shape if abs(float(r["t_ms"]) - 800.0) < 1e-6), None)
    if at is None:
        return None
    return {
        "ip_rel": float(acc["ip_rel_avg"]),
        "dRmin_m": float(at["dRmin"]),
        "dRmax_m": float(at["dRmax"]),
        "hard": bool(acc["pass"].get("all")),
    }


def _z_ramp(run: pd.DataFrame, shot: int, cfg, exp) -> list[dict]:
    from cedes.coupling.step import _experiment_z_ref
    from cedes.startup.replay import phase_config

    vs = phase_config(cfg, "rampdown").get("vs_pid", default={}) or {}
    zr = dict(vs.get("z_ref") or {})
    zr["ramp_ms"] = 0.0
    bare_cfg = {**vs, "z_ref": zr}
    t_cq = float("nan")
    if "post_cq" in run.columns:
        post = _bool_series(run, "post_cq")
    else:
        post = np.zeros(len(run), dtype=bool)
    diffs = []
    late = []
    for i, row in enumerate(run.itertuples(index=False)):
        t = float(row.t_ms)
        if t < 1200.0 - 1e-9:
            continue
        got = _experiment_z_ref(bare_cfg, exp, t, t_cq, bool(post[i]))
        bare = float(got.get("z_ref_m", 0.0))
        actual = float(row.z_ref)
        delta = abs(actual - bare)
        if t <= 1220.0 + 1e-9:
            diffs.append(delta)
        else:
            late.append(delta)
    cap = REF_B[shot]["z_ramp_mm"] * 1e-3
    max_early = max(diffs) if diffs else 0.0
    max_late = max(late) if late else 0.0
    return [
        _check("z_ramp_1200_1220", max_early <= cap + 1e-9, f"max |Δz|={max_early * 1e3:.3f} mm cap {cap * 1e3:.1f}"),
        _check("z_ramp_after_1220", max_late == 0.0, f"max |Δz|={max_late:.3e} m"),
    ]


def _flat_for_climb(run_df: pd.DataFrame, run_sum: dict, ref_dirs: list[Path]) -> tuple[pd.DataFrame, dict]:
    """600–1190 ms table for sections 6.3 and 6.4.

    A continuation that resumes at 1200 ms has no rows in that window.
    E1 and E2 do not change 0–1200 ms, so those rows come from the first
    reference directory. A full shot already covers the window and is used
    as recorded.
    """
    if len(run_df):
        covers = bool(((run_df.t_ms >= 600.0) & (run_df.t_ms <= 1190.0)).any())
    else:
        covers = False
    if covers or not ref_dirs:
        return run_df, run_sum
    head, head_sum = _load_run(ref_dirs[0])
    head = head[head.t_ms <= 1200.0 + 1e-9]
    tail = run_df[run_df.t_ms > 1200.0 + 1e-9] if len(run_df) else run_df
    flat = pd.concat([head, tail], ignore_index=True)
    flat = flat.sort_values("t_ms").drop_duplicates("t_ms", keep="last")
    acc_sum = run_sum if _acceptance_errors(run_sum) is not None else head_sum
    return flat, acc_sum


def evaluate(run_dir: Path, ref_dirs: list[Path], shot: int, k5: bool) -> dict:
    from cedes.config import Config

    run_df, run_sum = _load_run(run_dir)
    ref_df, _ref_sum = concat_ref(ref_dirs)
    flat_df, acc_sum = _flat_for_climb(run_df, run_sum, ref_dirs)
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root / f"configs/{shot}.yaml")
    refb = REF_B[shot]
    checks = []

    failed = run_sum.get("failed")
    t_end = float(run_df.t_ms.iloc[-1]) if len(run_df) else float("nan")
    if refb["end_ms"] is not None:
        checks.append(_check("end_time", failed is None and abs(t_end - refb["end_ms"]) < 1e-6,
                             f"t_end={t_end} failed={failed is not None}"))
    else:
        checks.append(_check("end_time", failed is None and t_end + 1e-9 >= refb["end_min_ms"],
                             f"t_end={t_end} need>={refb['end_min_ms']} failed={failed is not None}"))
    t_cq = float(run_sum.get("t_cq_ms", float("nan")))
    checks.append(_check("t_cq", abs(t_cq - refb["t_cq_ms"]) <= 1.0 + 1e-9, f"t_cq={t_cq}"))

    ip_s = _at(run_df, refb["ip_check_ms"], "Ip_synth")
    ip_e = _at(run_df, refb["ip_check_ms"], "ip_exp")
    ip_rel = ip_s / ip_e - 1.0 if abs(ip_e) > 1.0 else float("nan")
    if shot == 14795:
        ip_ok = ip_rel <= refb["ip_rel_max"] + 1e-12
    else:
        ip_ok = abs(ip_rel) <= refb["ip_rel_max"] + 1e-12
    checks.append(_check("ip_at_check", ip_ok, f"rel={ip_rel:.4f} at {refb['ip_check_ms']} ms"))
    rout = _at(run_df, refb["rout_ms"], "R_out")
    checks.append(_check(
        "rout_at_check", abs(rout - refb["rout_m"]) <= refb["rout_tol_m"] + 1e-12,
        f"R_out={rout:.4f} target {refb['rout_m']}",
    ))

    # 1200 ms to t_cq - 5 ms, synthetic Ip against the experiment.
    t1 = (t_cq - 5.0) if np.isfinite(t_cq) else float(run_df.t_ms.iloc[-1])
    seg = run_df[(run_df.t_ms >= 1200.0) & (run_df.t_ms <= t1)]
    if len(seg) and "Ip_synth" in seg.columns:
        rel = seg.Ip_synth.to_numpy() / np.where(np.abs(seg.ip_exp.to_numpy()) > 1e3, seg.ip_exp.to_numpy(), np.nan) - 1.0
        rms = float(np.sqrt(np.nanmean(rel ** 2)))
    else:
        rms = float("nan")
    checks.append(_check("ip_rel_rms_descent", rms <= 0.03, f"rms={rms:.4f}"))

    hold = _bool_series(run_df, "vs_hold")
    if np.any(hold):
        dz = np.abs(run_df.Z_A.to_numpy()[hold] - run_df.z_ref.to_numpy()[hold])
        zmax = float(np.max(dz))
    else:
        zmax = 0.0
    checks.append(_check("z_hold", zmax <= 5.0e-4 + 1e-12, f"max |Z_A-z_ref|={zmax * 1e3:.3f} mm"))

    n_rescued = int(run_sum.get("n_rescued", 0))
    checks.append(_check("n_rescued", n_rescued <= 3, f"n_rescued={n_rescued}"))

    ref_seg = ref_df[(ref_df.t_ms >= 1200.0) & (ref_df.t_ms <= t1 if np.isfinite(t1) else True)]
    run_seg = run_df[(run_df.t_ms >= 1200.0) & (run_df.t_ms <= t1 if np.isfinite(t1) else True)]
    run_frac, _ = _stall_fraction(run_seg)
    ref_frac, _ = _stall_fraction(ref_seg)
    stall_ok = run_frac <= 1.3 * ref_frac + 1e-12
    checks.append(_check("stall_fraction", stall_ok, f"run={run_frac:.4f} ref={ref_frac:.4f} cap={1.3 * ref_frac:.4f}"))

    if k5:
        def med(df):
            if df.empty:
                return float("nan")
            stall = ~_bool_series(df, "outer_conv")
            vals = df.outer_res.to_numpy(dtype=np.float64)[stall]
            return float(np.median(vals)) if vals.size else float("nan")
        a, b = med(run_seg), med(ref_seg)
        ok = (not np.isfinite(a)) or (np.isfinite(b) and a <= 1.5 * b + 1e-15)
        checks.append(_check("k5_stall_residual", ok, f"median run={a:.3e} ref={b:.3e}"))

    traj, traj_ok = _traj(flat_df, ref_df)
    checks.extend(traj)

    acc = _acceptance_errors(acc_sum)
    if acc is None:
        checks.append(_check("accept_800", False, "run has no 800 ms acceptance block"))
    else:
        hard = (abs(acc["ip_rel"]) < 0.03 and abs(acc["dRmin_m"]) < 0.10 and abs(acc["dRmax_m"]) < 0.05)
        checks.append(_check("accept_800_hard", hard,
                             f"ip={acc['ip_rel']:.4f} dRmin={acc['dRmin_m']:.4f} dRmax={acc['dRmax_m']:.4f}"))
        dip = abs(acc["ip_rel"]) - abs(refb["ip_rel"])
        dmin = abs(acc["dRmin_m"]) - abs(refb["dRmin_m"])
        dmax = abs(acc["dRmax_m"]) - abs(refb["dRmax_m"])
        worse_ok = dip <= 0.005 + 1e-12 and dmin <= 0.01 + 1e-12 and dmax <= 0.01 + 1e-12
        checks.append(_check("accept_800_vs_ref_b", worse_ok,
                             f"Δ|ip|={dip:.4f} Δ|Rmin|={dmin:.4f} Δ|Rmax|={dmax:.4f}"))

    from cedes.compare import efit_for
    from cedes.startup.discharge_figures import errors
    from cedes.startup.rampup import host_context
    exp = host_context(cfg)["experiment"]
    efit = efit_for(exp, cfg)
    err_run = errors(flat_df, exp, efit, (600.0, 1190.0))
    err_ref = errors(ref_df, exp, efit, (600.0, 1190.0))
    for key, cap, scale in (
        ("ip_rel_rms", 0.003, 1.0),
        ("R_in_rms", 0.005, 1.0),
        ("R_out_rms", 0.005, 1.0),
        ("Z_rms_mm", 1.0, 1.0),
    ):
        a, b = float(err_run.get(key, float("nan"))), float(err_ref.get(key, float("nan")))
        ok = a <= b + cap + 1e-12
        checks.append(_check(f"errors_{key}", ok, f"run={a:.6g} ref={b:.6g} cap=+{cap}"))

    try:
        checks.extend(_z_ramp(run_df, shot, cfg, exp))
    except Exception as exc:  # the gate should report the failure, not hide it
        checks.append(_check("z_ramp", False, f"{type(exc).__name__}: {exc}"))

    passed = all(c["pass"] for c in checks) and traj_ok
    return {
        "shot": shot, "run": str(run_dir), "ref": [str(p) for p in ref_dirs],
        "pass": bool(passed), "t_end_ms": t_end, "t_cq_ms": t_cq,
        "checks": checks,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref-a", required=True, help="one directory, or two joined at 1200 ms")
    ap.add_argument("--run", required=True)
    ap.add_argument("--shot", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k5", action="store_true", help="apply the stall-residual median gate")
    ap.add_argument("--concat", action="store_true", help="accepted for the plan's command; two --ref-a dirs always concatenate")
    args = ap.parse_args(argv)
    refs = [Path(s) for s in args.ref_a.split(",") if s.strip()]
    report = evaluate(Path(args.run), refs, int(args.shot), bool(args.k5))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{'PASS' if report['pass'] else 'FAIL'} {report['shot']} -> {out}")
    for row in report["checks"]:
        flag = "ok" if row["pass"] else "FAIL"
        print(f"  {flag:4} {row['name']}: {row['detail']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
