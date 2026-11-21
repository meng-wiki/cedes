"""Fixture test of cedes.dmod.m7_dopp.dopp_kav (DINA DOPP_kav).

The hidden ``save`` locals are seeded once from DINA's static-local dump
(``L:<name>.<n>`` keys; the symbol of each routine was identified by
disassembling libdina.base.so) at the step before the first tested one, then
carried by the module itself through every later call (1204 ... 1222 ms).
"""
import os
import sys
import time

import numpy as np

from cedes.dmod import m7_dopp as m7
from cedes.dmod.fixtures import DUMP_DIR, check
from cedes.dmod.static import Static

LOCALS = {
    "dopp_kav.i_en": "i_en.307", "dopp_kav.vs_0": "vs_0.180", "dopp_kav.gfus": "gfus.131",
    "wdit.i_en": "i_en.34", "wdit.pvs3": "pvs3.11",
    "tri_filter.time": "time.213", "tri_filter.f9a": "f9a.212", "tri_filter.e1": "e1.211",
    "tri_filter.f9af": "f9af.210", "tri_filter.v1": "v1.209", "tri_filter.time1": "time1.208",
    "tri_filter.i_en": "i_en.207",
}


def seed_memo(memo, t_dump, keys=LOCALS):
    z = np.load(os.path.join(DUMP_DIR, f"t{t_dump:08.1f}.npz"))
    for k, sym in keys.items():
        raw = z["L:" + sym]
        memo[k] = int(raw.view("<i4")[0]) if k.endswith("i_en") else float(raw.view("<f8")[0])


def run(steps, rows):
    st = Static()
    times = []

    def fn(S):
        t0 = time.perf_counter()
        m7.dopp_kav(S, st)
        times.append(time.perf_counter() - t0)

    seed_memo(st.memo, steps[0] - 2)
    for T in steps:
        times.clear()
        w, _r, n = check(fn, "dopp_kav", T, quiet=False)
        rows.append(("dopp_kav", T, n, w, 1e3 * np.mean(times) if times else 0.0))


def main(argv):
    rows = []
    groups = [[1200.0]]
    groups.append([float(t) for t in range(1204, 1224, 2)])
    for g in groups:
        run(g, rows)
    keep = {float(a) for a in argv} or {1200.0, 1204.0, 1212.0, 1222.0}
    print(f"{'routine':12s} {'t_ms':>7s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}")
    for r, T, n, w, ms in rows:
        if T in keep:
            print(f"{r:12s} {T:7.0f} {n:5d} {w:10.2e} {ms:8.2f}")
    print("all steps 1204..1222 worst:", f"{max(w for _, T, _, w, _ in rows if T >= 1204):.2e}")


if __name__ == "__main__":
    main(sys.argv[1:])
