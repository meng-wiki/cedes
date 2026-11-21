"""Fixture test of cedes.dmod.m5_profiles against DINA, all calls at the given steps.

Run: PYTHONPATH=. /tmp/cedes-venv/bin/python tools/dmod_tests/test_m5_profiles.py [t_ms ...]
"""
import sys
import time

import numpy as np

from cedes.dmod import m5_profiles as m5
from cedes.dmod.fixtures import CallLog, check
from cedes.dmod.static import Static

GATE = 1.0e-9
st = Static()

ROUTINES = {
    "ppx_pffx": (m5.ppx_pffx, ()),
    "ppx_pffx_corr2": (m5.ppx_pffx_corr2, ()),
    "map_ps": (lambda S: m5.map_ps(S, st.memo), ()),
    "transf_b_tor": (m5.transf_b_tor, ()),
    "pp_calc": (m5.pp_calc, ()),
    "pff_calc": (m5.pff_calc, ()),
    "trian": (m5.trian, ()),
    "dfmax_calc": (m5.dfmax_calc, ()),
    "index_calc": (m5.index_calc, ()),
    "bta": (m5.bta, ()),
    "q_calc": (lambda S: m5.q_calc(S, st.memo), ()),
}


def save_roundtrip(t_ms):
    """``ppx_pffx_save`` is not tapped: store, scramble, restore must give the input back."""
    log = CallLog(t_ms)
    S = log.state_at(log.calls("ppx_pffx")[0][0])
    ref = S.copy()
    memo = {}
    m5.ppx_pffx_save(S, 1, memo)
    S.pol6.ppx[:] = 0.0
    S.pol6.pffx[:] = 1.0
    S.eq11.psval[:] = -1.0
    m5.ppx_pffx_save(S, 0, memo)
    n = int(S.n_m.n)
    ok = all(np.array_equal(a[:n], b[:n]) for a, b in (
        (S.pol6.ppx, ref.pol6.ppx), (S.pol6.pffx, ref.pol6.pffx), (S.eq11.psval, ref.eq11.psval)))
    return ok


def main(times):
    rows = []
    for name, (fn, skip) in ROUTINES.items():
        for t in times:
            dt = []

            def run(S, fn=fn):
                t0 = time.perf_counter()
                fn(S)
                dt.append(time.perf_counter() - t0)

            if not CallLog(t).calls(name):
                continue
            w, worst_rows, n = check(run, name, t, skip=skip, quiet=True)
            rows.append((name, t, n, w, 1e3 * float(np.mean(dt)), worst_rows))
    print(f"{'routine':16s} {'t_ms':>7s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}  worst variable")
    bad = 0
    for name, t, n, w, ms, wr in rows:
        top = max(wr, key=lambda r: r[2]) if wr else ("-", 0, 0)
        flag = "" if w <= GATE else "  FAIL"
        bad += bool(flag)
        print(f"{name:16s} {t:7.0f} {n:5d} {w:10.2e} {ms:8.2f}  {top[0]}{flag}")
    ok = all(save_roundtrip(t) for t in times)
    print(f"ppx_pffx_save    store/restore round trip: {'ok' if ok else 'FAIL'}")
    return bad + (not ok)


if __name__ == "__main__":
    ts = [float(a) for a in sys.argv[1:]] or [1202.0, 1204.0, 1212.0, 1222.0]
    sys.exit(main(ts))
