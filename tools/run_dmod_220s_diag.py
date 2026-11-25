"""Diagnostics from 20.002 s through 220.000 s, one row per 2 ms step.

The 20.000 s checkpoint is the resume point and is not written into the
table. The next step is 20.002 s. The last row is 220.000 s. That is
100000 rows. Flux loops are the 24 channels in use. Probes are the 48
channels in use, in tesla.

``CEDES_CS1_BURN_START_S`` is 300 s, so the Ip descent stays after this
window. The 47.192 s reference path is not this process.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
import zipfile
import zlib

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["CEDES_CS1_BURN_START_S"] = "300"

import numpy as np  # noqa: E402

from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod import scenario_time as sc  # noqa: E402
import dmod_run as D  # noqa: E402

COLS = (
    "time_ms", "ip_A", "rmin_m", "rmax_m", "rmag_m", "zmag_m", "kappa",
    "q0", "q95", "li", "wen2", "beta_p", "te0_eV", "ti0_eV", "ne0",
)
T_RESUME_MS = 20000.0
T_FIRST_MS = 20002.0
T_LAST_MS = 220000.0
N_ROWS = 100000


def _sample(last, S):
    if int(S.loop1.kloop) != 24 or int(S.probe1.kprobe) != 48:
        raise RuntimeError(f"kloop={int(S.loop1.kloop)} kprobe={int(S.probe1.kprobe)}")
    return {
        "time_ms": float(last["tt"]),
        "ip_A": float(last["tpl"]),
        "rmin_m": float(last["xleft"]),
        "rmax_m": float(last["xright"]),
        "rmag_m": float(S.cont13e.rmag) * 1.0e-2,
        "zmag_m": float(S.cont13.zmag) * 1.0e-2,
        "kappa": float(last["elong"]),
        "q0": float(S.dfm4.q[1]),
        "q95": float(S.halo5.q_95),
        "li": float(S.dfm15.uli),
        "wen2": float(S.en28.wen2),
        "beta_p": float(S.dfm12.betj),
        "te0_eV": float(S.en2.te0[0]),
        "ti0_eV": float(S.en2.tq0[0]),
        # Same index as te0. ENERGY copies pne[0] from pne[1]. Unit is 1e19 m^-3.
        "ne0": float(S.en1.pne[0]),
        "psloop": np.array(S.loop1.psloop[:24], dtype=np.float64, copy=True),
        "bprobe": np.array(S.probe1.bprobe[:48], dtype=np.float64, copy=True),
    }


def _save_npz(path, rows):
    payload = {k: np.asarray([r[k] for r in rows], np.float64) for k in COLS}
    ps = np.stack([r["psloop"] for r in rows])
    bp = np.stack([r["bprobe"] for r in rows])
    if ps.shape[1] != 24 or bp.shape[1] != 48:
        raise RuntimeError(f"magnetic channels {ps.shape} {bp.shape}, expected (*, 24) and (*, 48)")
    payload["psloop"] = ps
    payload["bprobe"] = bp
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def _restore_ctrl(ctrl, saved):
    k = ctrl.kav
    k.B, k.DW, k.K = saved["B"], saved["DW"], saved["K"]
    k.U, k.Y = k._alloc("U"), k._alloc("Y")
    k._volt = [[0.0] * 20 for _ in range(500)]
    k._pf = {"t": [0.0] * 9997, "tpl": [0.0] * 9997, "pf": [[0.0] * 15 for _ in range(9997)],
             "t_val": [0.0] * 9997, "tpl_val": [0.0] * 9997, "pf_val": [0.0] * 9997}
    k._gaps = [[[0.0, 0.0] for _ in range(50)] for _ in range(7)]
    k._gaps_term = [[[0.0, 0.0] for _ in range(50)] for _ in range(7)]
    k.i_en, k.stop = saved["i_en"], list(saved["stop"])
    k._st, k._cache, k._volt_calls = saved["_st"], saved["_cache"], saved["_volt_calls"]
    ctrl.xpt_in_vessel = saved["xpt_in_vessel"]
    ctrl.xpt_switch_time_ms = saved["xpt_switch_time_ms"]
    ctrl._xpt_count = saved["_xpt_count"]
    ctrl._call_count = saved["_call_count"]
    ctrl.v_max = saved["v_max"]


def _load_ckpt(path):
    """Load a per-block zlib checkpoint. The 20.000 s file uses this layout."""
    with zipfile.ZipFile(path, "r") as z:
        meta = json.loads(z.read("meta.json"))
        if "codec" in meta:
            raise RuntimeError("this diagnostic resumes the zlib checkpoint, not a later codec")
        blocks = {name: zlib.decompress(z.read(f"b/{name}")) for name in meta["blocks"]}
        ctrl = pickle.loads(zlib.decompress(z.read("ctrl.pkl")))
        memo = pickle.loads(zlib.decompress(z.read("memo.pkl")))
        ves3_b = pickle.loads(zlib.decompress(z.read("ves3_b.pkl")))
        last = pickle.loads(z.read("last.pkl"))
    S = D.start_state()
    for name, raw in blocks.items():
        S.set_raw(name + "_", np.frombuffer(raw, dtype=np.uint8).copy())
    st = D.init_static()
    st["ves3"].b = ves3_b
    st.memo.update(memo)
    ctrl_obj = D.make_controller(S)
    _restore_ctrl(ctrl_obj, ctrl)
    return S, st, ctrl_obj, last, float(meta["t_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="/tmp/cedes-20s-ckpt/ckpt_t020000.0.zip")
    ap.add_argument("--out", default=os.path.join(TREE, "cedes/dmod/data/timing/cedes-220s-diagnostics.npz"))
    ap.add_argument("--ip-stop", type=float, default=0.5)
    args = ap.parse_args()
    assert sc.CS1_BURN_START_S == 300.0
    assert sc.burn_scheduled()
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ref = D.dina_reference()
    ref_end = float(ref["time_ms"][-1])

    S, st, ctrl, last, t_ck = _load_ckpt(args.resume)
    if abs(t_ck - T_RESUME_MS) > 1.0e-6:
        raise RuntimeError(f"checkpoint time {t_ck} is not {T_RESUME_MS}")
    print(f"resume t={t_ck:.1f} from {args.resume}; table starts at the next step", flush=True)
    R = m9.registry(st, None)
    rows = []
    stop = ""
    t_wall0 = time.perf_counter()
    try:
        while True:
            v = ctrl.get_voltages(D.controller_state(last, S), {})
            last = m9.dina2(S, st, R, pf_voltages=v)
            row = _sample(last, S)
            t = row["time_ms"]
            if t <= T_RESUME_MS + 1.0e-9:
                raise RuntimeError(f"refusing to store the resume step t={t}")
            rows.append(row)
            if len(rows) == 1 and abs(t - T_FIRST_MS) > 1.0e-6:
                raise RuntimeError(f"first stored step is {t}, expected {T_FIRST_MS}")
            if len(rows) % 1000 == 0:
                print(
                    f"t={t:8.1f} Ip={row['ip_A']:.6e} R={row['rmin_m']:.4f}/{row['rmax_m']:.4f} "
                    f"k={row['kappa']:.4f} Z={row['zmag_m']:.3e} n={len(rows)}",
                    flush=True,
                )
            if len(rows) % 10000 == 0:
                _save_npz(out_path, rows)
                print(f"[partial] {out_path} rows={len(rows)}", flush=True)
            if t <= ref_end + 1.0e-9:
                ip_ref = float(np.interp(t, ref["time_ms"], ref["ip_A"]))
                rel = abs(row["ip_A"] - ip_ref) / abs(ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
                if rel > args.ip_stop:
                    stop = f"Ip rel {rel:.3f} > {args.ip_stop} at t={t} ms"
                    break
                if 2000.0 < t < 40000.0 and rel > 1.0e-3:
                    stop = f"early match broken: Ip rel {rel:.3e} > 1e-3 at t={t} ms"
                    break
            if t >= T_LAST_MS - 1.0e-9:
                stop = f"reached {T_LAST_MS}"
                break
            if len(rows) > N_ROWS:
                stop = f"row count exceeded {N_ROWS} at t={t}"
                break
    except Exception as e:  # noqa: BLE001
        stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
        traceback.print_exc()
    if rows:
        _save_npz(out_path, rows)
    wall = time.perf_counter() - t_wall0
    print("STOP:", stop, "N", len(rows), "WALL_S", round(wall, 3), "OUT", out_path, flush=True)
    if len(rows) != N_ROWS:
        print(f"ROW_COUNT {len(rows)} expected {N_ROWS}", flush=True)
        return 1
    t = np.asarray([r["time_ms"] for r in rows], np.float64)
    if abs(t[0] - T_FIRST_MS) > 1.0e-6 or abs(t[-1] - T_LAST_MS) > 1.0e-6:
        print(f"TIME_SPAN {t[0]} {t[-1]}", flush=True)
        return 1
    if not np.all(np.diff(t) == 2.0):
        print("DT_NOT_2MS", flush=True)
        return 1
    z = np.load(out_path)
    if z["psloop"].shape != (N_ROWS, 24) or z["bprobe"].shape != (N_ROWS, 48):
        print(f"SHAPE {z['psloop'].shape} {z['bprobe'].shape}", flush=True)
        return 1
    print(
        "OK", N_ROWS, "psloop", z["psloop"].shape, "bprobe", z["bprobe"].shape,
        "bytes", os.path.getsize(out_path),
        "Ip", rows[-1]["ip_A"], "R", rows[-1]["rmin_m"], rows[-1]["rmax_m"],
        "k", rows[-1]["kappa"], "Z", rows[-1]["zmag_m"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
