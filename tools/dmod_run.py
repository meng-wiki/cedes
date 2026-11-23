"""Closed-loop run of the modular DINA reproduction (``cedes.dmod``) with the KMC
controller, from DINA's first ``dina2`` input state. Repo data only.

    python tools/dmod_run.py --t-end 1500 --out /tmp/dmod_run
    python tools/dmod_run.py --resume /tmp/dmod_run/ckpt_t001200.0.pkl --t-end 1500 --out ...

Same sequence as ``DinaWorkflow.run``: two warm-up ``dina2`` calls without
controller input, then each step ``KMCController.get_voltages(previous
output)`` and ``dina2``.

Start state: ``cedes/dmod/data/start_t2ms.npz`` (every COMMON block after
event 0 of DINA's 2.0 ms tap, see ``tools/dmod_pack_start.py``). Controller:
``cedes.dmod.m1_kmc`` (``kav_contr``/``t15_2`` in Python). Ip reference for the
early stop: ``cedes/dmod/data/dina_ref_50s.json.gz``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import time

import numpy as np

from cedes.dmod import m9_driver as m9
from cedes.dmod import static as static_mod
from cedes.dmod.commons import decode
from cedes.dmod.m1_kmc import KMCController
from cedes.dmod.state import Block, DState
from cedes.dmod.static import Static

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cedes", "dmod", "data")
START = os.path.join(DATA, "start_t2ms.npz")
REF = os.path.join(DATA, "dina_ref_50s.json.gz")


def dina_reference():
    with gzip.open(REF, "rt") as fh:
        cols = json.load(fh)
    ref = {k: np.asarray(cols[k], float) for k in ("time_ms", "ip_A", "xleft_m", "xright_m", "elong", "zmag_m")}
    ref["gaps_m"] = np.asarray(cols["gaps_m"], float)[:, :6]
    return ref


def start_state():
    z = np.load(START)
    return DState({k: z[k] for k in z.files if k != "meta"})


def controller_state(out, S):
    return {
        "time_ms": out["tt"], "ip_A": out["tpl"], "z_cur_m": out["z_cur"], "elong": out["elong"],
        "xleft_m": out["xleft"], "xright_m": out["xright"], "rsep_m": out["rsep"], "zsep": out["zsep"],
        "klim": out["klim"], "ntay": out["ntay"], "ncam": out["ncam"], "gaps_m": np.asarray(out["gaps"]),
        "pf_currents_A": np.asarray(out["pf"]), "zmag_m": float(S.cont13.zmag) * 1.0e-2,
    }


def make_controller(S):
    ke = int(S.eq2.ke)
    return KMCController(S.eq2.xu[:ke] / 100.0, S.eq2.yu[:ke] / 100.0, num_pf_coils=int(S.pf1.npf))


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
    ap.add_argument("--ckpt-every", type=float, default=50.0)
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
        S = start_state()
        st = init_static()
        hist, ctrl_hist, last = [], [], None
    R = m9.registry(st, timer)
    ctrl = make_controller(S)
    for h in ctrl_hist:
        ctrl.get_voltages(h, {})
    xpt_seen = ctrl.xpt_switch_time_ms

    stop = ""
    while True:
        if int(S.c_ien_dina2.i_en) < 2:
            v = None
        else:
            cs = controller_state(last, S)
            v = ctrl.get_voltages(cs, {})
            ctrl_hist.append(cs)
            if xpt_seen is None and ctrl.xpt_switch_time_ms is not None:
                xpt_seen = ctrl.xpt_switch_time_ms
                print(f"[KMC] divertor controller from t={xpt_seen:.1f} ms", flush=True)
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
        row = {"time_ms": t, "ip_A": float(last["tpl"]), "xleft_m": float(last["xleft"]),
               "xright_m": float(last["xright"]), "elong": float(last["elong"]),
               "zmag_m": float(S.cont13.zmag) * 1.0e-2, "gaps_m": [float(g) for g in last["gaps"][:6]],
               "step_s": dt}
        hist.append(row)
        ip_ref = float(np.interp(t, ref["time_ms"], ref["ip_A"]))
        rel = abs(row["ip_A"] - ip_ref) / abs(ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
        if len(hist) % 25 == 0:
            print(f"t={t:7.1f} ms Ip={row['ip_A']:.4e} ref={ip_ref:.4e} rel={rel:.3e} "
                  f"Rmin={row['xleft_m']:.4f} Rmax={row['xright_m']:.4f} k={row['elong']:.4f} "
                  f"step={dt*1e3:.0f} ms", flush=True)
        if t >= args.ckpt_from - 1e-9 and abs(t % args.ckpt_every) < 1e-6:
            with open(os.path.join(out_dir, f"ckpt_t{t:08.1f}.pkl"), "wb") as fh:
                pickle.dump({"S": S, "hist": hist, "ctrl_hist": ctrl_hist, "ves3": st["ves3"],
                             "memo": dict(st.memo), "last": last,
                             "timer_t": timer.t, "timer_n": timer.n}, fh)
        if t <= float(ref["time_ms"][-1]) + 1e-9 and rel > args.ip_stop:
            stop = f"early stop: Ip rel {rel:.3f} > {args.ip_stop} at t={t} ms"
            break
        if t >= args.t_end - 1e-9:
            break
    with open(os.path.join(out_dir, "history.json"), "w") as fh:
        json.dump({"hist": hist, "stop": stop, "xpt_switch_time_ms": ctrl.xpt_switch_time_ms,
                   "timer": {k: [timer.n[k], timer.t[k]] for k in timer.t}}, fh)
    print("STOP:", stop or "reached t_end", flush=True)


if __name__ == "__main__":
    main()
