"""0–Ip=0 discharge with burnout at 200 s, and a per-step module timing table.

    CEDES_CS1_BURN_START_S is set to 200 in this process only. The 47.192 s
    default in scenario_time is unchanged. dtpl_term_l stays 70 s.

Single thread. One process. The closed loop does not call libdina.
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

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["CEDES_CS1_BURN_START_S"] = "200"

import numpy as np  # noqa: E402

from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod import scenario_time as sc  # noqa: E402
import dmod_run as D  # noqa: E402

# Loss of the adopted equilibrium, not the slow kappa drift of the flattop.
KAPPA_LO = 0.5
KAPPA_HI = 4.0
ZMAG_M = 0.20


def _save_npz(path, n, cols, mod_names, mod):
    payload = {k: v[:n].copy() for k, v in cols.items()}
    payload["module_s"] = mod[:n].copy()
    payload["module_names"] = np.asarray(mod_names)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="compressed per-step table (.npz)")
    ap.add_argument("--ckpt-dir", default="/tmp/cedes-200s-run")
    ap.add_argument("--resume", default="")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    assert sc.CS1_BURN_START_S == 200.0, sc.CS1_BURN_START_S
    assert sc.burn_scheduled()
    assert sc.extension_gains(47.192) == (0.25, 1300.0, 1.0, 100.0)
    assert sc.BURN_DESCENT_S == 10.0

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    ref = D.dina_reference()
    ref_end = float(ref["time_ms"][-1])

    if args.resume:
        with open(args.resume, "rb") as fh:
            ck = pickle.load(fh)
        S, ctrl_hist, last = ck["S"], ck["ctrl_hist"], ck["last"]
        st = D.init_static()
        st["ves3"] = ck["ves3"]
        st.memo.update(ck["memo"])
        n0 = int(ck["n"])
        prev = dict(np.load(ck["npz"]))
        print(f"resume n={n0} tt={float(S.ge2.tt)}", flush=True)
    else:
        S = D.start_state()
        st = D.init_static()
        ctrl_hist, last = [], None
        prev, n0 = None, 0
    c1 = S.c_tt_kavin2_c1
    dtpl = float(c1.dtpl_term_l_c1)
    cip = float(c1.cip_end_c1)
    assert abs(dtpl - 70.0) < 1.0e-6, dtpl
    assert abs(cip - 1.5) < 1.0e-6, cip
    print(f"burn_s={sc.CS1_BURN_START_S} dtpl_term_l={dtpl} cip_end={cip} ref_end_ms={ref_end}", flush=True)

    timer = m9.Timer()
    R = m9.registry(st, timer)
    names = sorted(R.keys())
    nmod = len(names)
    ctrl = D.make_controller(S)
    for h in ctrl_hist:
        ctrl.get_voltages(h, {})

    cap = max(n0 + 50000, 400000)
    cols = {
        "time_ms": np.empty(cap, np.float64),
        "wall_s": np.empty(cap, np.float64),
        "ctrl_s": np.empty(cap, np.float64),
        "ip_A": np.empty(cap, np.float64),
        "rmin_m": np.empty(cap, np.float64),
        "rmax_m": np.empty(cap, np.float64),
        "kappa": np.empty(cap, np.float64),
        "zmag_m": np.empty(cap, np.float64),
        "ptoke1_n": np.empty(cap, np.int16),
    }
    mod = np.zeros((cap, nmod), np.float32)
    if prev is not None:
        n_prev = int(prev["time_ms"].shape[0])
        for k in cols:
            cols[k][:n_prev] = prev[k]
        mod[:n_prev] = prev["module_s"]
    n = n0
    seen = {k: float(timer.t.get(k, 0.0)) for k in names}
    seen_n = int(timer.n.get("ptoke1", 0))
    tt_dw_prev = float(S.vic_005.tt_dw)
    latch_ms = None
    stop = ""
    t_wall0 = time.perf_counter()
    print(f"modules={nmod} tt_dw0_ms={tt_dw_prev}", flush=True)

    def grow():
        nonlocal cap, cols, mod
        cap = cap + 100000
        cols = {k: np.resize(v, cap) for k, v in cols.items()}
        bigger = np.zeros((cap, nmod), np.float32)
        bigger[: mod.shape[0]] = mod
        mod = bigger

    def flush():
        _save_npz(out_path, n, cols, names, mod)
        status = {
            "n": n,
            "t_ms": float(cols["time_ms"][n - 1]) if n else None,
            "ip_A": float(cols["ip_A"][n - 1]) if n else None,
            "kappa": float(cols["kappa"][n - 1]) if n else None,
            "zmag_m": float(cols["zmag_m"][n - 1]) if n else None,
            "latch_ms": latch_ms,
            "stop": stop,
            "wall_s": time.perf_counter() - t_wall0,
            "dtpl_term_l_s": dtpl,
            "cip_end_kA": cip,
            "burn_start_s": sc.CS1_BURN_START_S,
        }
        with open(out_path + ".status.json", "w") as fh:
            json.dump(status, fh)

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
            t0 = time.perf_counter()
            last = m9.dina2(S, st, R, pf_voltages=v)
            dt = time.perf_counter() - t0
            if n >= cap:
                grow()
            t = float(last["tt"])
            ip = float(last["tpl"])
            kappa = float(last["elong"])
            zmag = float(S.cont13.zmag) * 1.0e-2
            cols["time_ms"][n] = t
            cols["wall_s"][n] = dt
            cols["ctrl_s"][n] = cdt
            cols["ip_A"][n] = ip
            cols["rmin_m"][n] = float(last["xleft"])
            cols["rmax_m"][n] = float(last["xright"])
            cols["kappa"][n] = kappa
            cols["zmag_m"][n] = zmag
            pn = int(timer.n.get("ptoke1", 0))
            cols["ptoke1_n"][n] = pn - seen_n
            seen_n = pn
            for i, name in enumerate(names):
                now = float(timer.t.get(name, 0.0))
                mod[n, i] = now - seen[name]
                seen[name] = now
            n += 1
            tt_dw = float(S.vic_005.tt_dw)
            if latch_ms is None and tt_dw != tt_dw_prev:
                latch_ms = tt_dw
                print(f"[CS1] tt_dw_ms={tt_dw:.6f} step_end_ms={t:.3f}", flush=True)
                tt_dw_prev = tt_dw
            if n % 1000 == 0:
                print(
                    f"t={t:10.1f} Ip={ip:.6e} R={cols['rmin_m'][n-1]:.4f}/{cols['rmax_m'][n-1]:.4f} "
                    f"k={kappa:.4f} Z={zmag:.4e} step={(dt+cdt)*1e3:.1f} ms",
                    flush=True,
                )
            if n % 2000 == 0:
                flush()
            if n % 5000 == 0:
                ck_path = os.path.join(args.ckpt_dir, "ckpt_latest.pkl")
                with open(ck_path, "wb") as fh:
                    pickle.dump({
                        "S": S, "ctrl_hist": ctrl_hist, "ves3": st["ves3"],
                        "memo": dict(st.memo), "last": last, "n": n, "npz": out_path,
                    }, fh)
                print(f"[ckpt] n={n} {ck_path}", flush=True)
            if t <= ref_end + 1e-9:
                ip_ref = float(np.interp(t, ref["time_ms"], ref["ip_A"]))
                rel = abs(ip - ip_ref) / abs(ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
                if rel > 0.5:
                    stop = f"Ip rel {rel:.3f} > 0.5 at t={t} ms"
                    break
                if 2000.0 < t < 40000.0 and rel > 1.0e-3:
                    stop = f"early match broken: Ip rel {rel:.3e} > 1e-3 at t={t} ms"
                    break
            if t > 6.0e5:
                stop = f"still advancing at t={t} ms with Ip={ip} A"
                break
            if args.max_steps and n >= args.max_steps:
                stop = f"max-steps {args.max_steps}"
                break
            if not np.isfinite(kappa) or not np.isfinite(zmag) or kappa < KAPPA_LO or kappa > KAPPA_HI or abs(zmag) > ZMAG_M:
                stop = f"kappa/Zmag lost at t={t} ms kappa={kappa} Zmag_m={zmag}"
                break
            if ip <= 0.0:
                stop = f"Ip reached {ip} A at t={t} ms"
                break
    except Exception as e:  # noqa: BLE001
        stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
        traceback.print_exc()
    flush()
    wall = time.perf_counter() - t_wall0
    summary = {
        "n": n,
        "stop": stop,
        "wall_s": wall,
        "latch_ms": latch_ms,
        "tt_dw_final_ms": float(S.vic_005.tt_dw),
        "dtpl_term_l_s": dtpl,
        "cip_end_kA": cip,
        "burn_start_s": sc.CS1_BURN_START_S,
        "t_end_ms": float(cols["time_ms"][n - 1]) if n else None,
        "ip_A": float(cols["ip_A"][n - 1]) if n else None,
        "rmin_m": float(cols["rmin_m"][n - 1]) if n else None,
        "rmax_m": float(cols["rmax_m"][n - 1]) if n else None,
        "kappa": float(cols["kappa"][n - 1]) if n else None,
        "zmag_m": float(cols["zmag_m"][n - 1]) if n else None,
        "out": out_path,
    }
    with open(out_path + ".summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print("STOP:", stop or "loop ended", flush=True)
    print("WALL_S", round(wall, 3), "N", n, "T_END", summary["t_end_ms"], "IP", summary["ip_A"], flush=True)


if __name__ == "__main__":
    main()
