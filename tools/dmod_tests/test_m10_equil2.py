"""Fixture test of cedes.dmod.m10_equil2 routines on the equil2 tap (t = 3504..3560 ms).

Each routine runs on DINA's input of every call and is compared with DINA's
output over all decoded blocks. Saved locals live in ``st.memo['m10']`` and
carry over from call to call in time order, as in DINA; the write_data_in_time
filter memo starts from the CEDES 3.5 s checkpoint.

    python tools/dmod_tests/test_m10_equil2.py --tap /tmp/dina_tap_eq2/calls --ckpt /tmp/dmod_v8_3p5/ckpt_t003500.0.pkl
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

from cedes.dmod import m10_equil2 as m10
from cedes.dmod.fixtures import CallLog
from cedes.dmod.state import compare

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dmod_run  # noqa: E402

ROUTINES = {
    "shape_emo": m10.shape_emo,
    "den_read_t": m10.den_read_t,
    "dens_prof": m10.dens_prof,
    "bet_li_dat": m10.bet_li_dat,
    "gamma_z1_read": lambda S, st: m10._gamma_read(S, st, 1),
    "gamma_z2_read": lambda S, st: m10._gamma_read(S, st, 2),
    "gamma_z3_read": lambda S, st: m10._gamma_read(S, st, 3),
    "gamma_z4_read": lambda S, st: m10._gamma_read(S, st, 4),
    "dens_prog_dt": m10.dens_prog_dt,
    "vic_tay": m10.vic_tay,
    "vic_t_edge": m10.vic_t_edge,
    "vic_dens_dt": m10.vic_dens_dt,
    "z_cur_calc": m10.z_cur_calc,
    "time_st_ppx_pffx": m10.time_st_ppx_pffx,
    "enit": m10.enit,
    "energy": m10.energy,
    "dopp": m10.dopp,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", default="/tmp/dina_tap_eq2/calls")
    ap.add_argument("--ckpt", default="/tmp/dmod_v8_3p5/ckpt_t003500.0.pkl")
    ap.add_argument("--t0", type=float, default=3504.0)
    ap.add_argument("--t1", type=float, default=3560.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--top", type=int, default=4)
    args = ap.parse_args()
    with open(args.ckpt, "rb") as fh:
        ck = pickle.load(fh)
    only = set(args.only.split(",")) - {""}
    stats = {}
    stores = {}
    for r in ROUTINES:
        st = dmod_run.init_static()
        st.memo.update(ck["memo"])
        stores[r] = st
    t = args.t0
    while t <= args.t1 + 1e-9:
        log = CallLog(t, tap_dir=args.tap)
        for r, fn in ROUTINES.items():
            if only and r not in only:
                continue
            st = stores[r]
            for k0, k1 in log.calls(r):
                pre, post = log.state_at(k0), log.state_at(k1)
                mine = pre.copy()
                t1 = time.perf_counter()
                try:
                    fn(mine, st)
                    err = None
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                ms = 1e3 * (time.perf_counter() - t1)
                rows = []
                for name, ref in post.blocks.items():
                    rows += [x for x in compare(name, mine.blocks[name], ref) if x[1] > 0 or x[2] > 0]
                rel = max((x[2] for x in rows), default=0.0)
                s = stats.setdefault(r, dict(n=0, worst=0.0, t=None, rows=[], ms=[], err=None))
                s["n"] += 1
                s["ms"].append(ms)
                if err and not s["err"]:
                    s["err"] = f"t={t}: {err}"
                if rel >= s["worst"]:
                    s.update(worst=rel, t=t, rows=rows)
        t += 2.0
    print(f"{'routine':18s} {'calls':>5s} {'worst rel':>10s} {'at t':>7s} {'ms':>7s}")
    for r, s in stats.items():
        print(f"{r:18s} {s['n']:5d} {s['worst']:10.2e} {s['t'] or 0:7.0f} {np.mean(s['ms']):7.2f}"
              + (f"  ERR {s['err']}" if s["err"] else ""))
        for name, dm, rel in sorted(s["rows"], key=lambda x: -x[2])[:args.top]:
            if rel > 1e-13:
                print(f"    {name:30s} max|d|={dm:.3e} rel={rel:.3e}")


if __name__ == "__main__":
    main()
