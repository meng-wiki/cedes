"""Rerun d15ma with per-call COMMON capture through ``libdinatap.so``.

Inside ``[--t0, --t1]`` (ms, time of the step being computed) every wrapped
subroutine call records the exported COMMON blocks (< 1 MB) before and
after the real routine. Only blocks whose bytes changed since the last
record are stored. One ``calls_t<ms>.npz`` per step: ``events`` (JSON list of
``[seq, routine, phase, {block: key}]``) plus the stored block bytes.
``--windows`` gives several such ranges; ``--names`` writes only the routine
call sequence of each step (``call_names.txt``). ``--py-kmc`` drives DINA with
``cedes.dmod.m1_kmc`` (the reference run's v8 controller) instead of the
controller in the local ``libdina.so``.

The process re-executes itself with ``LD_PRELOAD`` set; no DINA source or
library is modified.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAP = os.path.join(HERE, "dina_tap", "libdinatap.so")
DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
CORE = os.path.join(DINA, "python", "core")
BASE = os.path.join(CORE, "libdina.base.so")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=612)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=1198.0)
    ap.add_argument("--t1", type=float, default=1226.0)
    ap.add_argument("--windows", default="", help="t0:t1[,t0:t1...] ms; overrides --t0/--t1")
    ap.add_argument("--names", default="", help="t0:t1 ms: record only the call sequence (no blocks)")
    ap.add_argument("--py-kmc", action="store_true",
                    help="drive with cedes.dmod.m1_kmc (the reference run's v8 controller) instead of libdina's")
    ap.add_argument("--timing", action="store_true",
                    help="only time every wrapped call (inclusive ns per routine and step) into timing.json")
    args = ap.parse_args()
    if os.environ.get("LD_PRELOAD", "") != TAP:
        env = dict(os.environ, LD_PRELOAD=TAP, TAP_WRAPPER=os.path.join(CORE, "libdina.so"), TAP_BASE=BASE)
        os.execve(sys.executable, [sys.executable] + sys.argv, env)

    out = os.path.abspath(args.out)
    calls = os.path.join(out, "calls")
    os.makedirs(calls, exist_ok=True)
    sys.path.insert(0, CORE)
    from controller import KMCController  # noqa: E402
    from workflow import DinaWorkflow  # noqa: E402

    wf = DinaWorkflow(os.path.join(CORE, "libdina.so"), out, os.path.join(out, "output"),
                      machine="iter", scenario="15MA_40ka", debug=False)
    if args.py_kmc:
        sys.path.insert(0, os.path.dirname(HERE))
        from cedes.dmod import m1_kmc
        z = np.load(os.path.join(os.path.dirname(HERE), "cedes", "dmod", "data", "start_t2ms.npz"))
        from cedes.dmod.state import DState
        S0 = DState({k: z[k] for k in ("eq2_", "pf1_")})
        ke = int(S0.eq2.ke)
        wf.set_controller(m1_kmc.KMCController(S0.eq2.xu[:ke] / 100.0, S0.eq2.yu[:ke] / 100.0,
                                               num_pf_coils=int(S0.pf1.npf)))
    else:
        wf.set_controller(KMCController(num_pf_coils=wf.num_pf_coils))
    wins = [tuple(float(v) for v in w.split(":")) for w in args.windows.split(",") if w] or [(args.t0, args.t1)]
    names_win = tuple(float(v) for v in args.names.split(":")) if args.names else None
    seq_log = open(os.path.join(out, "call_names.txt"), "a") if names_win else None
    lib = wf.dina.lib
    tap = ctypes.CDLL(TAP)
    count = ctypes.c_int.in_dll(tap, "tap_count").value
    names_arr = (ctypes.c_char_p * count).in_dll(tap, "tap_names")
    names = [names_arr[i].decode() for i in range(count)]

    sym = subprocess.run(["nm", "-S", "-D", "--defined-only", BASE], capture_output=True, text=True).stdout
    blocks = []
    for line in sym.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in "BD" and int(p[1], 16) < 1_000_000:
            try:
                blocks.append((p[3], ctypes.addressof(ctypes.c_char.in_dll(lib, p[3])), int(p[1], 16)))
            except ValueError:
                pass
    tt = ctypes.c_double.in_dll(lib, "ge2_")  # /ge2/NTAY,TAY,TT : first is integer
    ge2 = ctypes.addressof(tt)

    st = {"on": False, "seq": 0, "events": [], "store": {}, "crc": {}, "t": 0.0, "names": False, "seq_names": []}

    def record(rid, phase):
        changed = {}
        for name, addr, size in blocks:
            b = ctypes.string_at(addr, size)
            c = zlib.crc32(b)
            if st["crc"].get(name) != c:
                st["crc"][name] = c
                key = f"{name}#{st['seq']}"
                st["store"][key] = np.frombuffer(b, dtype=np.uint8)
                changed[name] = key
        st["events"].append([st["seq"], names[rid], phase, changed])
        st["seq"] += 1

    CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)

    import time
    timing = {}
    open_t = {}

    def cb(rid, phase, a0, a1, a2):
        if args.timing:
            now = time.perf_counter_ns()
            name = names[rid]
            if phase == 0:
                open_t.setdefault(name, []).append(now)
            elif open_t.get(name):
                t0_ = open_t[name].pop()
                rec = timing.setdefault(f"{st['t']:.1f}", {}).setdefault(name, [0, 0])
                if not open_t[name]:
                    rec[1] += now - t0_
                rec[0] += 1
            return
        if st["on"]:
            record(rid, phase)
        elif st["names"] and phase == 0:
            st["seq_names"].append(names[rid][:-1])

    cfun = CB(cb)
    tap.tap_set_callback(cfun)

    step0 = wf.dina.step

    def flush():
        if st["events"]:
            np.savez_compressed(os.path.join(calls, f"calls_t{st['t']:08.1f}.npz"),
                                events=np.frombuffer(json.dumps(st["events"]).encode(), dtype=np.uint8),
                                **st["store"])
        st["events"], st["store"], st["seq"] = [], {}, 0

    def step(*a, **k):
        # tt at entry is the previous time; the step computes tt + tay.
        tt_in = ctypes.c_double.from_address(ge2 + 16).value
        tay = ctypes.c_double.from_address(ge2 + 8).value
        t_next = tt_in + tay
        st["on"] = any(a0 - 1e-6 <= t_next <= a1 + 1e-6 for a0, a1 in wins)
        st["names"] = bool(names_win) and names_win[0] - 1e-6 <= t_next <= names_win[1] + 1e-6
        st["t"] = t_next
        if args.timing:
            t0_ = time.perf_counter_ns()
            state = step0(*a, **k)
            timing.setdefault(f"{t_next:.1f}", {})["step"] = [1, time.perf_counter_ns() - t0_]
            return state
        if st["on"]:
            st["crc"] = {}
            record(names.index("equil_"), -1)
        state = step0(*a, **k)
        if st["on"]:
            record(names.index("equil_"), 2)
            flush()
        if st["names"]:
            seq_log.write(f"{t_next:.1f} " + " ".join(st["seq_names"]) + "\n")
            seq_log.flush()
            st["seq_names"] = []
        st["on"] = False
        return state

    wf.dina.step = step
    wf.run(total_steps=args.steps)
    if args.timing:
        with open(os.path.join(out, "timing.json"), "w") as fh:
            json.dump(timing, fh)
    print("[TAP] done", flush=True)


if __name__ == "__main__":
    main()
