"""separ_coor, separ_coor2, get_gaps against the per-step DINA dumps.

The dump of step t is taken after dina2 ran these routines (psi, psep, pol4
unchanged since), so each routine is re-run on a copy of that state and its
output blocks are compared with the dump. Gaps are also checked against
evolution_history.json (gaps_m, metres).

Steps run in time order with one ``Static`` so ``st.memo`` carries DINA's
``save`` locals (``znak`` of get_gaps_s_c is reused when no separatrix segment
qualifies for gap 1 or 2); the memo ``znak`` is checked against the dumped
local ``L:znak.4``. fluxc1 (1.2 MB, scratch of every fluxcont call) is not in
the per-step dumps: it is seeded from static.npz and not compared.
Usage: test_gaps.py [t0_ms t1_ms]   (default: every 2 ms step 1200..1500)
"""
import copy
import json
import os
import sys
import time

import numpy as np

from cedes.dmod.fixtures import DUMP_DIR
from cedes.dmod.state import DState, compare
from cedes.dmod.static import Static
from cedes.dmod.m9_gaps import get_gaps, separ_coor, separ_coor2

HIST = os.path.join(os.path.dirname(DUMP_DIR), "output", "evolution_history.json")
OUT = {
    "separ_coor": ["sep_points"],
    "separ_coor2": ["sep_points2", "c_ramp2"],
    "get_gaps": ["cont20"],
}
FNS = {"separ_coor": separ_coor, "separ_coor2": separ_coor2, "get_gaps": get_gaps}
ZNAK_LOCAL = "L:znak.4"


def load(t):
    z = np.load(os.path.join(DUMP_DIR, f"t{t:08.1f}.npz"))
    S = DState({k: z[k] for k in z.files if not k.startswith("L:")})
    znak = np.frombuffer(z[ZNAK_LOCAL].tobytes(), "f8") if ZNAK_LOCAL in z.files else None
    return S, znak


def main(times):
    hist = {r["time_ms"]: r["gaps_m"] for r in json.load(open(HIST))}
    worst = {}
    ms = {r: [] for r in FNS}
    hist_err = znak_err = 0.0
    n_run = n_znak = 0
    st = Static()
    fluxc1 = copy.deepcopy(st["fluxc1"])
    for t in times:
        ref, znak_ref = load(t)
        tt_call = float(ref.ge2.tt) - float(ref.ge2.tay)
        if not tt_call > float(ref.ge2e.t_end) + float(ref.ge2.tay):
            print(f"t={t}: tt={tt_call} <= t_end+tay, dina2 does not call these routines, skipped")
            continue
        n_run += 1
        mine = ref.copy()
        mine.blocks["fluxc1"] = fluxc1
        for r, fn in FNS.items():
            t0 = time.perf_counter()
            fn(mine, st)
            ms[r].append((time.perf_counter() - t0) * 1e3)
        for r, blks in OUT.items():
            for b in blks:
                for name, dm, rel in compare(b, mine.blocks[b], ref.blocks[b]):
                    w = worst.get(name, (0.0, 0.0, None))
                    if rel >= w[1]:
                        worst[name] = (dm, rel, t)
        if znak_ref is not None:
            n_znak += 1
            znak_err = max(znak_err, float(np.max(np.abs(st.memo["znak_s"] - znak_ref))))
        n_ga = int(ref.cont21.n_ga)
        if t in hist:
            g = np.asarray(hist[t][:n_ga])
            hist_err = max(hist_err, float(np.max(np.abs(mine.cont20.gaps[:n_ga] * 1e-2 - g))))
    print(f"steps checked: {n_run} ({times[0]:.0f}..{times[-1]:.0f} ms)")
    print(f"{'variable':24s} {'max|d|':>10s} {'worst rel':>10s} {'at t':>7s}")
    for name, (dm, rel, t) in sorted(worst.items()):
        print(f"{name:24s} {dm:10.3e} {rel:10.3e} {t:7.0f}")
    print(f"{'routine':12s} {'calls':>5s} {'ms/call':>8s}")
    for r, v in ms.items():
        print(f"{r:12s} {len(v):5d} {np.mean(v):8.3f}")
    print(f"znak (save local of get_gaps_s_c) vs dump {ZNAK_LOCAL} ({n_znak} steps): max|d| = {znak_err:.1e}")
    print(f"gaps vs evolution_history gaps_m: max|d| = {hist_err:.3e} m")
    return max(max(rel for _, rel, _ in worst.values()), znak_err)


if __name__ == "__main__":
    t0, t1 = (float(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (1200.0, 1500.0)
    w = main([float(t) for t in np.arange(t0, t1 + 1, 2.0)])
    print("PASS" if w <= 1e-9 else "FAIL", f"worst rel {w:.3e}")
