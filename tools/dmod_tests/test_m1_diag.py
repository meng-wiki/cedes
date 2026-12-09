"""Fixture test of cedes.dmod.m1_diag (v_sec, loopflux, probefield, dopp_in).

Every decoded COMMON block is compared after each call, so writes that DINA
does not make are caught too. ``dopp_in`` is not tapped: it is the only
routine DINA runs between the ``equil`` entry event and ``shape_pfres`` in
the vacuum-phase steps (t = 4..14 ms), so that event gap is its call;
``c_eq_state`` (a counter of the caller) is excluded there.
"""
import os
import time

import numpy as np

from cedes.dmod import m1_diag as m1
from cedes.dmod.fixtures import RUNS, CallLog
from cedes.dmod.state import compare
from cedes.dmod.static import Static

EARLY = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_tap_early", "calls")
SCRATCH = ()


def check_full(fn, log, pairs, exclude=(), skip=SCRATCH):
    worst, worst_rows, times = 0.0, [], []
    for k0, k1 in pairs:
        pre, post = log.state_at(k0), log.state_at(k1)
        mine = pre.copy()
        t0 = time.perf_counter()
        fn(mine)
        times.append(time.perf_counter() - t0)
        rows = []
        for name, ref in post.blocks.items():
            if name in exclude:
                continue
            rows += [r for r in compare(name, mine.blocks[name], ref, skip=skip) if r[1] > 0 or r[2] > 0]
        rel = max((r[2] for r in rows), default=0.0)
        if rel >= worst:
            worst, worst_rows = rel, rows
    return worst, worst_rows, len(pairs), 1e3 * float(np.mean(times)) if times else 0.0


def main():
    st = Static()
    out = []

    def tapped(routine, fn, T, tap_dir=None):
        log = CallLog(T, tap_dir=tap_dir) if tap_dir else CallLog(T)
        res = check_full(fn, log, log.calls(routine))
        out.append((routine, T, res))

    for T in (2.0, 4.0, 14.0, 1200.0, 1204.0, 1212.0, 1222.0):
        d = EARLY if T < 100 else None
        tapped("v_sec", lambda S: m1.v_sec(S, st), T, d)
        tapped("loopflux", lambda S: m1.loopflux(S, st), T, d)
        tapped("probefield", lambda S: m1.probefield(S, st), T, d)

    st.memo.update({"dopp_in.i_en": 1, "dopp_in.te0_1": 1.0e-2, "dopp_in.tq0_1": 1.0e-2,
                    "dopp_in.tqc": 1.0e-2, "wdit.i_en": 1, "wdit.pvs3": 0.0, "tri_filter.i_en": 1})
    for T in (4.0, 6.0, 8.0, 10.0, 12.0, 14.0):
        log = CallLog(T, tap_dir=EARLY)
        names = [e[1] for e in log.events]
        k1 = names.index("shape_pfres_")
        res = check_full(lambda S: m1.dopp_in(S, st), log, [(k1 - 1, k1)], exclude={"c_eq_state"})
        out.append(("dopp_in", T, res))

    print(f"{'routine':12s} {'t_ms':>7s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}")
    for r, T, (w, rows, n, ms) in out:
        print(f"{r:12s} {T:7.0f} {n:5d} {w:10.2e} {ms:8.2f}")
        for name, dm, rel in sorted(rows, key=lambda x: -x[2])[:4]:
            if rel > 1e-12:
                print(f"    {name:28s} max|d|={dm:.3e} rel={rel:.3e}")


if __name__ == "__main__":
    main()
