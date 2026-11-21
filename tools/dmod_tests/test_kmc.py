"""KMC controller: Python ``kav_contr``/``t15_2`` against DINA's compiled one.

The fixture ``tools/dmod_tests/data/kmc_io_5s.npz`` holds, for every 2 ms
controller call of the DINA run 0-5 s, the ``kav_contr`` inputs (``In1``,
``In2``) and outputs (``to_DINA[38]``) of ``libdina.base.so``. The inputs are
built from DINA's ``evolution_history.json`` the way the standalone workflow's
``KMCController`` builds them.

    python tools/dmod_tests/test_kmc.py            # compare the port with the fixture
    python tools/dmod_tests/test_kmc.py --record   # rebuild the fixture (needs DINA, libdina)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
FIXTURE = os.path.join(ROOT, "tools", "dmod_tests", "data", "kmc_io_5s.npz")
HIST = os.path.join(ROOT, "cedes", "dmod", "data", "dina_ref_5s.json")


def history():
    with open(HIST) as fh:
        h = json.load(fh)
    keys = list(h)
    n = len(h["time_ms"])
    return [{k: h[k][i] for k in keys} for i in range(n)]


def record():
    from cedes.dmod.m1_kmc import KMCController, DATA
    dina = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow/python/core"
    lib = ctypes.CDLL(os.path.join(dina, "libdina.base.so"))
    D = ctypes.POINTER(ctypes.c_double)
    lib.kmc_step_standalone.argtypes = [D, D, D, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    packer = KMCController(np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    cwd = os.getcwd()
    os.chdir(DATA)
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    in1, in2, out = [], [], []
    try:
        for cs in history():
            i1, i2 = packer.inputs(cs)
            o = np.zeros(38)
            os.dup2(devnull, 1)
            lib.kmc_step_standalone(i1.ctypes.data_as(D), i2.ctypes.data_as(D), o.ctypes.data_as(D), 15, 200, 38)
            os.dup2(saved, 1)
            in1.append(i1.copy())
            in2.append(i2[:123].copy())
            out.append(o)
    finally:
        os.dup2(saved, 1)
        os.chdir(cwd)
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    np.savez_compressed(FIXTURE, in1=np.array(in1), in2=np.array(in2), out=np.array(out))
    print(f"recorded {len(out)} calls -> {FIXTURE}")


def compare():
    from cedes.dmod.m1_kmc import KavContr
    z = np.load(FIXTURE)
    kav = KavContr()
    worst, nbad, first = 0.0, 0, None
    t0 = time.perf_counter()
    for k in range(len(z["out"])):
        c1 = np.zeros(200)
        c2 = np.zeros(200)
        c1[:15] = z["in1"][k]
        c2[:123] = z["in2"][k]
        o = np.array(kav(c1, c2))
        ref = z["out"][k]
        if not np.array_equal(o, ref):
            nbad += 1
            d = np.max(np.abs(o - ref) / np.maximum(np.abs(ref), 1e-300))
            worst = max(worst, d)
            if first is None:
                first = (k, z["in1"][k][8], np.nonzero(o != ref)[0][:6], o[:12], ref[:12])
    dt = (time.perf_counter() - t0) / len(z["out"])
    print(f"kav_contr: {len(z['out'])} calls, {nbad} differ (worst rel {worst:.3e}), {dt * 1e3:.2f} ms/call")
    if first:
        k, t, idx, o, r = first
        print(f"first difference at call {k} (t={t} ms), outputs {idx}")
        print("  port:", o)
        print("  DINA:", r)
    print("PASS" if nbad == 0 else "FAIL")
    return nbad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.record:
        record()
    sys.exit(0 if compare() else 1)
