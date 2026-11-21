"""Closed-loop run of the modular DINA reproduction (``cedes.dmod``) with the
standalone workflow's KMC controller, from DINA's first ``dina2`` input state.

    python tools/dmod_run.py --t-end 1500 --out /tmp/dmod_run
    python tools/dmod_run.py --resume /tmp/dmod_run/ckpt_t001200.0.pkl --t-end 1500 --out ...

Same sequence as ``DinaWorkflow.run``: two warm-up ``dina2`` calls without
controller input, then each step ``KMCController.get_voltages(previous
output)`` and ``dina2``. The controller is ``kav_contr`` (Simulink C) from
``libdina.so``; nothing of DINA's physics in that library is called.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np

from cedes.dmod import m9_driver as m9
from cedes.dmod import static as static_mod
from cedes.dmod.commons import decode
from cedes.dmod.fixtures import RUNS, CallLog
from cedes.dmod.state import Block
from cedes.dmod.static import Static

DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
CORE = os.path.join(DINA, "python", "core")
REF_RUN = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_dump1p5")
EARLY_TAP = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_tap_early", "calls")
CTRL_FILES = ("control_init_1.dat", "scr_data.dat", "volt.dat")


def dina_reference():
    with open(os.path.join(REF_RUN, "output", "evolution_history.json")) as fh:
        h = json.load(fh)
    rows = h if isinstance(h, list) else h.get("history", h)
    keys = ("time_ms", "ip_A", "xleft_m", "xright_m", "elong", "zmag_m")
    ref = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in keys}
    ref["gaps_m"] = np.array([np.r_[np.asarray(r.get("gaps_m", [np.nan] * 6), float)[:6]] for r in rows])
    return ref


def controller_state(out, S):
    return {
        "time_ms": out["tt"], "ip_A": out["tpl"], "z_cur_m": out["z_cur"], "elong": out["elong"],
        "xleft_m": out["xleft"], "xright_m": out["xright"], "rsep_m": out["rsep"], "zsep": out["zsep"],
        "klim": out["klim"], "ntay": out["ntay"], "ncam": out["ncam"], "gaps_m": np.asarray(out["gaps"]),
        "pf_currents_A": np.asarray(out["pf"]), "zmag_m": float(S.cont13.zmag) * 1.0e-2,
    }


def make_controller(S, work):
    sys.path.insert(0, CORE)
    from controller import KMCController  # noqa: E402

    os.makedirs(work, exist_ok=True)
    for f in CTRL_FILES:
        shutil.copy(os.path.join(REF_RUN, f), os.path.join(work, f))
    os.chdir(work)
    ke = int(S.eq2.ke)
    xw, yw = S.eq2.xu[:ke] / 100.0, S.eq2.yu[:ke] / 100.0

    class Ctrl(KMCController):
        def _read_wall(self):
            return np.r_[xw, xw[0]], np.r_[yw, yw[0]]

    ctrl = Ctrl(num_pf_coils=int(S.pf1.npf), lib=ctypes.CDLL(os.path.join(CORE, "libdina.so")))
    ctrl.init()
    return ctrl


def init_static():
    st = Static()
    st["ves3"] = Block(decode("ves3_", static_mod._npz()["init:ves3_"]))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-end", type=float, default=1500.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--ckpt-from", type=float, default=1190.0)
    ap.add_argument("--ip-stop", type=float, default=0.5)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    ref = dina_reference()
    timer = m9.Timer()

    if args.resume:
        with open(args.resume, "rb") as fh:
            ck = pickle.load(fh)
        S, hist, ctrl_hist = ck["S"], ck["hist"], ck["ctrl_hist"]
        st = init_static()
        st["ves3"] = ck["ves3"]
        st.memo.update(ck["memo"])
        timer.t, timer.n = ck.get("timer_t", {}), ck.get("timer_n", {})
        last = ck["last"]
    else:
        S = CallLog(2.0, tap_dir=EARLY_TAP).state_at(0).copy()
        st = init_static()
        hist, ctrl_hist, last = [], [], None
    if "fluxc1" not in S.blocks:
        # 1.2 MB contour scratch (xp1/yp1), outside the per-step dumps
        S.set_raw("fluxc1_", static_mod._npz()["init:fluxc1_"].copy())
    R = m9.registry(st, timer)
    ctrl = make_controller(S, os.path.join(out_dir, "ctrl"))
    for h in ctrl_hist:
        ctrl.get_voltages(h, {})

    step_t = []
    stop = ""
    while True:
        if int(S.c_ien_dina2.i_en) < 2:
            v = None
        else:
            cs = controller_state(last, S)
            v = ctrl.get_voltages(cs, {})
            ctrl_hist.append(cs)
        t0 = time.perf_counter()
        try:
            last = m9.dina2(S, st, R, pf_voltages=v)
        except Exception as e:  # noqa: BLE001
            stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
            import traceback
            traceback.print_exc()
            break
        dt = time.perf_counter() - t0
        t = float(last["tt"])
        step_t.append((t, dt))
        row = {"time_ms": t, "ip_A": float(last["tpl"]), "xleft_m": float(last["xleft"]),
               "xright_m": float(last["xright"]), "elong": float(last["elong"]),
               "zmag_m": float(S.cont13.zmag) * 1.0e-2, "gaps_m": [float(g) for g in last["gaps"][:6]],
               "step_s": dt}
        hist.append(row)
        ip_ref = float(np.interp(t, ref["time_ms"], ref["ip_A"]))
        rel = abs(row["ip_A"] - ip_ref) / abs(ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
        if len(hist) % 25 == 0 or t >= 1196:
            print(f"t={t:7.1f} ms Ip={row['ip_A']:.4e} ref={ip_ref:.4e} rel={rel:.3e} "
                  f"Rmin={row['xleft_m']:.4f} Rmax={row['xright_m']:.4f} k={row['elong']:.4f} "
                  f"step={dt*1e3:.0f} ms", flush=True)
        if t >= args.ckpt_from - 1e-9 and (t < 1230 or abs(t % 50) < 1e-6):
            with open(os.path.join(out_dir, f"ckpt_t{t:08.1f}.pkl"), "wb") as fh:
                pickle.dump({"S": S, "hist": hist, "ctrl_hist": ctrl_hist, "ves3": st["ves3"],
                             "memo": dict(st.memo), "last": last,
                             "timer_t": timer.t, "timer_n": timer.n}, fh)
        if rel > args.ip_stop:
            stop = f"early stop: Ip rel {rel:.3f} > {args.ip_stop} at t={t} ms"
            break
        if t >= args.t_end - 1e-9:
            break
    with open(os.path.join(out_dir, "history.json"), "w") as fh:
        json.dump({"hist": hist, "stop": stop,
                   "timer": {k: [timer.n[k], timer.t[k]] for k in timer.t}}, fh)
    print("STOP:", stop or "reached t_end", flush=True)


if __name__ == "__main__":
    main()
