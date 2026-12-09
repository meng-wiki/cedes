"""Rerun the d15ma DINA case with per-step COMMON snapshots.

Uses the standalone workflow, its KMC controller and its libdina (the
145 KB wrapper over ``libdina.base.so``) unchanged. After every
``dina_step`` the exported COMMON blocks smaller than 1 MB are copied out;
at the listed key times the static locals (``save`` state) are copied too.
No Fortran is modified.

    python tools/dina_dump_run.py --steps 748 --out <run dir>
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
CORE = os.path.join(DINA, "python", "core")
BASE = os.path.join(CORE, "libdina.base.so")
KEY_MS = (1100, 1150, 1198, 1200, 1202, 1204, 1206, 1208, 1212, 1222, 1300, 1400, 1500)


def _symbols(path, kinds, dynamic):
    cmd = ["nm", "-S"] + (["-D", "--defined-only"] if dynamic else []) + [path]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[2] in kinds:
            rows.append((parts[3], int(parts[0], 16), int(parts[1], 16)))
    return rows


def _load_bias(path):
    with open("/proc/self/maps") as fh:
        starts = [int(l.split("-")[0], 16) for l in fh if l.rstrip().endswith(path)]
    return min(starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=748)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every-before", type=int, default=50)
    ap.add_argument("--dense-from-ms", type=float, default=1096.0)
    ap.add_argument("--big-at-ms", type=float, default=0.0)
    ap.add_argument("--stop-after-big", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    dump = os.path.join(out, "dump")
    os.makedirs(dump, exist_ok=True)
    sys.path.insert(0, CORE)
    from controller import KMCController  # noqa: E402
    from workflow import DinaWorkflow  # noqa: E402

    wf = DinaWorkflow(os.path.join(CORE, "libdina.so"), out, os.path.join(out, "output"),
                      machine="iter", scenario="15MA_40ka", debug=True)
    wf.set_controller(KMCController(num_pf_coils=wf.num_pf_coils))
    lib = wf.dina.lib

    commons = [(n, s) for n, _v, s in _symbols(BASE, {"B", "D"}, True) if s < 1_000_000]
    locals_ = [(n, v, s) for n, v, s in _symbols(BASE, {"b", "d"}, False) if s < 1_000_000]
    addr = {}
    for name, size in commons:
        try:
            addr[name] = (ctypes.addressof(ctypes.c_char.in_dll(lib, name)), size)
        except ValueError:
            pass
    bias = None

    step0 = wf.dina.step

    def step(*a, **k):
        nonlocal bias
        state = step0(*a, **k)
        t_ms = float(state.get("time_ms", 0.0))
        n = wf.dina._step_count
        dense = t_ms >= args.dense_from_ms
        if dense or n % args.every_before == 0:
            blob = {name: np.frombuffer(ctypes.string_at(p, s), dtype=np.uint8)
                    for name, (p, s) in addr.items()}
            if any(abs(t_ms - k_) < 1e-6 for k_ in KEY_MS):
                if bias is None:
                    bias = _load_bias(BASE)
                for name, v, s in locals_:
                    blob["L:" + name] = np.frombuffer(ctypes.string_at(bias + v, s), dtype=np.uint8)
            np.savez_compressed(os.path.join(dump, f"t{t_ms:08.1f}.npz"), **blob)
        if args.big_at_ms and abs(t_ms - args.big_at_ms) < 1e-6:
            big = {}
            for name, _v, s in _symbols(BASE, {"B", "D"}, True):
                if s >= 1_000_000 and not name.startswith("c_imas_"):
                    p = ctypes.addressof(ctypes.c_char.in_dll(lib, name))
                    big[f"late:{name}"] = np.frombuffer(ctypes.string_at(p, s), dtype=np.uint8)
            np.savez_compressed(os.path.join(out, "static_late.npz"), **big)
            if args.stop_after_big:
                raise SystemExit(0)
        return state

    wf.dina.step = step
    t0 = time.time()
    wf.run(total_steps=args.steps)
    print(f"[DUMP] {len(addr)} commons, {len(locals_)} locals, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
