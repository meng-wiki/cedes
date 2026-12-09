"""0–100 s closed loop with the scheduled CS1 burnout.

    CEDES_CS1_BURN_START_S=90 python tools/run_dmod_100s.py --t-end 100000 --out /tmp/cedes-100s-run

Single thread. The Ip comparison with the DINA reference uses the threshold
0.5 only while the reference exists (through 50 s). After that there is no
reference to compare with. The closed loop does not call libdina and does
not read DINA run directories.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("CEDES_CS1_BURN_START_S", "90")

import numpy as np  # noqa: E402

from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod import scenario_time as sc  # noqa: E402
import dmod_run as D  # noqa: E402

FORBIDDEN = ("libdina", "DINA-IMAS-standalone-workflow", "/python/runs")


def audit():
    maps = open("/proc/self/maps").read().splitlines()
    bad_maps = [ln for ln in maps if any(s in ln for s in FORBIDDEN)]
    fds = []
    for name in os.listdir("/proc/self/fd"):
        try:
            tgt = os.readlink("/proc/self/fd/" + name)
        except OSError:
            continue
        if any(s in tgt for s in FORBIDDEN):
            fds.append(tgt)
    return bad_maps, fds


def rel_err(y, ref):
    return abs(y - ref) / max(abs(ref), 1.0)


def mean_max(t, y, tr, yr, t0, t1, floor):
    m = (t >= t0) & (t <= t1) & (t >= tr[0]) & (t <= tr[-1])
    if int(m.sum()) < 2:
        return None
    yi = np.interp(t[m], tr, yr)
    abs_e = np.abs(y[m] - yi)
    rel = abs_e / np.maximum(np.abs(yi), floor)
    span = float(t[m][-1] - t[m][0])
    return {
        "n": int(m.sum()),
        "mean_abs": float(np.trapezoid(abs_e, t[m]) / span),
        "max_abs": float(np.max(abs_e)),
        "mean_rel": float(np.trapezoid(rel, t[m]) / span),
        "max_rel": float(np.max(rel)),
    }


def sample_at(hist, t_ms):
    if not hist:
        return None
    return min(hist, key=lambda r: abs(r["time_ms"] - t_ms))


def save_history(path, hist, stop, ctrl, timer):
    with open(path, "w") as fh:
        json.dump({"hist": hist, "stop": stop, "xpt_switch_time_ms": ctrl.xpt_switch_time_ms,
                   "timer": {k: [timer.n.get(k, 0), timer.t.get(k, 0.0)] for k in timer.t}}, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-end", type=float, default=100000.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--ip-stop", type=float, default=0.5)
    args = ap.parse_args()
    assert sc.burn_scheduled(), sc.CS1_BURN_START_S
    g_ref = sc.extension_gains(47.192)
    g_flat = sc.extension_gains(75.0)
    g_end = sc.extension_gains(100.0)
    assert g_ref == (0.25, 1300.0, 1.0, 100.0), g_ref
    assert abs(g_flat[0] - 0.25) < 1e-12 and abs(g_flat[1] - 1300.0) < 1e-6
    assert abs(g_flat[2] - 1.0) < 1e-12 and abs(g_end[3] - 6000.0) < 1e-9
    assert sc.gate_cs1_current_latch(47.192, 1.0) == 0.0
    assert sc.gate_cs1_current_latch(90.0, 0.0) == 1.0

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    ref = D.dina_reference()
    ref_end = float(ref["time_ms"][-1])
    print(f"burn_start_s={sc.CS1_BURN_START_S} ref_end_ms={ref_end} tree={TREE}", flush=True)

    if args.resume:
        with open(args.resume, "rb") as fh:
            ck = pickle.load(fh)
        S, hist, ctrl_hist = ck["S"], ck["hist"], ck["ctrl_hist"]
        st = D.init_static()
        st["ves3"] = ck["ves3"]
        st.memo.update(ck["memo"])
        timer = m9.Timer()
        timer.t, timer.n = ck.get("timer_t", {}), ck.get("timer_n", {})
        last = ck["last"]
        print(f"resume at tt={float(S.ge2.tt)} hist={len(hist)}", flush=True)
    else:
        S = D.start_state()
        st = D.init_static()
        hist, ctrl_hist, last = [], [], None
        timer = m9.Timer()
    R = m9.registry(st, timer)
    ctrl = D.make_controller(S)
    for h in ctrl_hist:
        ctrl.get_voltages(h, {})
    tt_dw0 = float(S.vic_005.tt_dw)
    tt_dw_prev = tt_dw0
    latches = []
    audits = []
    loads = []
    ctrl_sum = 0.0
    vmax_seen = 0.0
    coil_names = ["CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6", "VS3"]
    coil_max = [0.0] * 12
    coil_at = [0.0] * 12
    t_wall0 = time.perf_counter()
    stop = ""
    bad_maps, fds = audit()
    audits.append({"when": "after_init", "maps": bad_maps, "fds": fds})
    print(f"tt_dw_initial_ms={tt_dw0}", flush=True)
    try:
        while True:
            if int(S.c_ien_dina2.i_en) < 2:
                v = None
                cdt = 0.0
            else:
                cs = D.controller_state(last, S)
                c0 = time.perf_counter()
                v = ctrl.get_voltages(cs, {})
                cdt = time.perf_counter() - c0
                ctrl_hist.append(cs)
                if v is not None:
                    vmax_seen = max(vmax_seen, float(np.max(np.abs(v))))
                    for i in range(min(12, len(v))):
                        a = abs(float(v[i]))
                        if a > coil_max[i]:
                            coil_max[i] = a
                            coil_at[i] = float(cs.get("time_ms", 0.0))
            ctrl_sum += cdt
            t0 = time.perf_counter()
            last = m9.dina2(S, st, R, pf_voltages=v)
            dt = time.perf_counter() - t0
            t = float(last["tt"])
            tt_dw = float(S.vic_005.tt_dw)
            if tt_dw != tt_dw_prev:
                latches.append({"step_end_ms": t, "tt_dw_ms": tt_dw, "prev_ms": tt_dw_prev})
                print(f"[CS1] step_end={t:.3f} ms tt_dw={tt_dw:.6f} prev={tt_dw_prev:.6f}", flush=True)
                tt_dw_prev = tt_dw
            row = {
                "time_ms": t, "ip_A": float(last["tpl"]), "xleft_m": float(last["xleft"]),
                "xright_m": float(last["xright"]), "elong": float(last["elong"]),
                "zmag_m": float(S.cont13.zmag) * 1.0e-2,
                "gaps_m": [float(g) for g in np.asarray(last["gaps"], float)[:6]],
                "step_s": dt, "ctrl_s": cdt,
            }
            hist.append(row)
            ip_ref = float(np.interp(min(t, ref_end), ref["time_ms"], ref["ip_A"]))
            rel = rel_err(row["ip_A"], ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
            if len(hist) % 25 == 0:
                load = open("/proc/loadavg").read().strip()
                loads.append({"t_ms": t, "load": load, "wall_s": time.perf_counter() - t_wall0, "vmax": vmax_seen})
                print(
                    f"t={t:8.1f} ms Ip={row['ip_A']:.6e} ref={ip_ref:.6e} rel={rel:.3e} "
                    f"R={row['xleft_m']:.4f}/{row['xright_m']:.4f} k={row['elong']:.4f} "
                    f"Z={row['zmag_m']:.5f} step={dt*1e3:.0f} ms vmax={vmax_seen:.1f} "
                    f"load={load.split()[0]}",
                    flush=True,
                )
            if len(hist) % 500 == 0:
                bm, fd = audit()
                audits.append({"when": f"t={t}", "maps": bm, "fds": fd})
                if bm or fd:
                    print(f"[AUDIT] maps={len(bm)} fds={fd}", flush=True)
            if len(hist) % 2500 == 0:
                save_history(os.path.join(out_dir, "history.json"), hist, stop, ctrl, timer)
            if t >= 40000.0 - 1e-6 and abs(t / 10000.0 - round(t / 10000.0)) < 1e-6:
                ck_path = os.path.join(out_dir, f"ckpt_t{t:08.1f}.pkl")
                if not os.path.exists(ck_path):
                    with open(ck_path, "wb") as fh:
                        pickle.dump({"S": S, "hist": hist, "ctrl_hist": ctrl_hist, "ves3": st["ves3"],
                                     "memo": dict(st.memo), "last": last,
                                     "timer_t": timer.t, "timer_n": timer.n}, fh)
                    print(f"[ckpt] {ck_path}", flush=True)
            if t <= ref_end + 1e-9 and rel > args.ip_stop:
                stop = f"early stop: Ip rel {rel:.3f} > {args.ip_stop} at t={t} ms"
                break
            if 2000.0 < t < 40000.0 and rel > 1.0e-3:
                stop = f"early match broken: Ip rel {rel:.3e} > 1e-3 at t={t} ms"
                break
            if t >= args.t_end - 1e-9:
                break
    except Exception as e:  # noqa: BLE001
        stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
        traceback.print_exc()
    wall = time.perf_counter() - t_wall0
    bm, fd = audit()
    audits.append({"when": "end", "maps": bm, "fds": fd})
    save_history(os.path.join(out_dir, "history.json"), hist, stop, ctrl, timer)
    t = np.array([r["time_ms"] for r in hist], float) if hist else np.zeros(0)
    summary = {
        "n": len(hist),
        "t_end_ms": hist[-1]["time_ms"] if hist else None,
        "stop": stop,
        "wall_s": wall,
        "wall_min": wall / 60.0,
        "dina2_s": float(sum(r["step_s"] for r in hist)),
        "ctrl_s": ctrl_sum,
        "xpt_switch_time_ms": ctrl.xpt_switch_time_ms,
        "burn_start_s": sc.CS1_BURN_START_S,
        "tt_dw_initial_ms": tt_dw0,
        "tt_dw_final_ms": float(S.vic_005.tt_dw),
        "latches": latches,
        "vmax_V": vmax_seen,
        "coil_max_V": {n: {"abs": coil_max[i], "at_ms": coil_at[i]} for i, n in enumerate(coil_names)},
        "errors": {},
        "samples": {},
        "loads": loads[:: max(1, len(loads) // 25)] if loads else [],
        "audit_hits": [a for a in audits if a["maps"] or a["fds"]],
        "audit_samples": len(audits),
        "head": open("/proc/sys/kernel/hostname").read().strip(),
        "load_end": open("/proc/loadavg").read().strip(),
    }
    if len(hist) > 10:
        cols = {
            "ip_A": (np.array([r["ip_A"] for r in hist]), ref["ip_A"], 1.0),
            "xleft_m": (np.array([r["xleft_m"] for r in hist]), ref["xleft_m"], 1.0e-6),
            "xright_m": (np.array([r["xright_m"] for r in hist]), ref["xright_m"], 1.0e-6),
            "elong": (np.array([r["elong"] for r in hist]), ref["elong"], 1.0e-6),
            "zmag_m": (np.array([r["zmag_m"] for r in hist]), ref["zmag_m"], 1.0e-2),
        }
        for name, (y, yr, floor) in cols.items():
            summary["errors"][name] = {
                "to_47s": mean_max(t, y, ref["time_ms"], yr, 1202.0, 47192.0, floor),
                "to_50s": mean_max(t, y, ref["time_ms"], yr, 1202.0, 50000.0, floor),
            }
        for mark in (75000.0, 90000.0, 100000.0, 50000.0):
            srow = sample_at(hist, mark)
            if srow is not None:
                summary["samples"][f"{mark:.0f}"] = {k: srow[k] for k in
                                                      ("time_ms", "ip_A", "xleft_m", "xright_m", "elong", "zmag_m")}
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print("STOP:", stop or "reached t_end", flush=True)
    print("WALL_MIN", round(wall / 60.0, 3), "T_END", summary["t_end_ms"], "TT_DW", summary["tt_dw_final_ms"], flush=True)


if __name__ == "__main__":
    main()
