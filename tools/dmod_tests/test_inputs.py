"""Unit test of ``cedes.dmod.m7_inputs`` against the DINA tap fixtures.

``pre_energy``: state after the last ``bta`` -> state before the first ``en_01``.
Compares the blocks DINA changed in between, then every decoded block and the
raw bytes of /c_div25/ and /c_div34/ (written by the readers, not decoded).
``time_out``/``time_out_kav``: state after ``time_step_00`` -> next tapped
event (in between DINA runs imp_time_step, neut_time_step, time_out, time_out_kav).
"""
import sys
import time

import numpy as np

from cedes.dmod.fixtures import CallLog
from cedes.dmod.state import compare
from cedes.dmod.static import Static
from cedes.dmod import m7_inputs as M

GATE = 1e-9


def worst(mine, ref, names):
    rows = []
    for name in names:
        if name in ref.blocks:
            rows += compare(name, mine.blocks[name], ref.blocks[name])
    return max((r[2] for r in rows), default=0.0), rows


def raw_equal(mine, ref, syms):
    return all(np.array_equal(mine.raw[s], ref.raw[s]) for s in syms if s in ref.raw)


st = Static()
table = []
for T in [float(a) for a in sys.argv[1:]] or [1204.0, 1206.0, 1212.0, 1222.0, 1226.0]:
    L = CallLog(T)
    k0 = L.calls("bta")[-1][1]
    k1 = L.calls("en_01")[0][0]
    pre, ref = L.state_at(k0), L.state_at(k1)
    mine = pre.copy()
    t0 = time.perf_counter()
    M.pre_energy(mine, st)
    ms = (time.perf_counter() - t0) * 1e3
    changed = [s[:-1] for s in L.changed_between(k0, k1)]
    w, rows = worst(mine, ref, changed)
    w_all, rows_all = worst(mine, ref, sorted(ref.blocks))
    raw_ok = raw_equal(mine, ref, ("c_div25_", "c_div34_"))
    for r in sorted(rows_all, key=lambda r: -r[2])[:5]:
        if r[2] > 0:
            print(f"  t={T:.0f} {r[0]:28s} max|d|={r[1]:.3e} rel={r[2]:.3e}")
    table.append(("pre_energy", T, 1, w, ms, f"all blocks {w_all:.1e}, c_div raw {'eq' if raw_ok else 'DIFF'}"))

    a0 = L.calls("time_step_00")[0][1]
    a1 = a0 + 1
    pre, ref = L.state_at(a0), L.state_at(a1)
    mine = pre.copy()
    t0 = time.perf_counter()
    M.time_out(mine, st)
    M.time_out_kav(mine, st)
    M.pet_tab_wr(mine, st)
    ms = (time.perf_counter() - t0) * 1e3
    w, _ = worst(mine, ref, ["igr", "igr1"])
    other = [s for s in L.changed_between(a0, a1) if s not in ("igr_",)]
    table.append(("time_out(+kav,pet)", T, 1, w, ms, f"igr.igr {pre.igr.igr}->{ref.igr.igr}; other changed: {other}"))

print(f"{'routine':20s} {'t_ms':>6s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}  note")
for name, T, n, w, ms, note in table:
    flag = "" if w <= GATE else "  FAIL"
    print(f"{name:20s} {T:6.0f} {n:5d} {w:10.3e} {ms:8.3f}  {note}{flag}")
