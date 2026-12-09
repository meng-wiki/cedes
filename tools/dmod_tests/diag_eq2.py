"""``dina2`` steps of the equil2 phase from DINA's entry state, routine call by routine call.

    python tools/dmod_tests/diag_eq2.py --ckpt /tmp/dmod_v8_3p5/ckpt_t003500.0.pkl \
        --tap /tmp/dina_tap_eq2/calls --t0 3504 --t1 3510

Each step starts from DINA's tapped entry state, takes DINA's controller input
(``vchopper`` at the first tapped call inside the step) and compares the whole state after
every wrapped routine call with DINA's. The memo comes from the checkpoint run
one step forward and then carries over between the steps.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod.fixtures import CallLog  # noqa: E402
from cedes.dmod.state import compare  # noqa: E402
import dmod_run  # noqa: E402

SKIP = ("fluxc3.work", "fluxc3.u", "fluxc3.sib", "c_ptoke1_trace", "graf1.tri", "maksim_03.wr")


def worst(S, ref, top=3):
    rows = []
    for name, blk in ref.blocks.items():
        if name in S.blocks and name not in SKIP:
            rows += [r for r in compare(name, S.blocks[name], blk) if r[0] not in SKIP and r[2] > 0]
    rows.sort(key=lambda r: -r[2])
    return rows[:top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tap", required=True)
    ap.add_argument("--t0", type=float, default=3504.0)
    ap.add_argument("--t1", type=float, default=3504.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    with open(args.ckpt, "rb") as fh:
        ck = pickle.load(fh)
    S = ck["S"]
    st = dmod_run.init_static()
    st["ves3"] = ck["ves3"]
    st.memo.update(ck["memo"])
    R0 = m9.registry(st)
    ctrl = dmod_run.make_controller(S)
    for h in ck["ctrl_hist"]:
        ctrl.get_voltages(h, {})
    last = ck["last"]
    while float(S.ge2.tt) < args.t0 - 2.0 - 1e-9:
        v = ctrl.get_voltages(dmod_run.controller_state(last, S), {})
        last = m9.dina2(S, st, R0, pf_voltages=v)

    t = args.t0
    while t <= args.t1 + 1e-9:
        log = CallLog(t, tap_dir=args.tap)
        S_run, S = S, log.state_at(0)
        for name, blk in S_run.blocks.items():
            if name not in S.blocks:
                S.blocks[name] = blk
        posts = {}
        for k, (_s, name, phase, _c) in enumerate(log.events):
            if phase == 1:
                posts.setdefault(name[:-1], []).append(k)
        count = {}

        def wrap(name, fn):
            def run(S_, st_, *a):
                if name == "get_contr_signals":
                    k_in = next(k for k, e in enumerate(log.events) if e[2] == 0)
                    S_.cont1.vchopper[:] = log.state_at(k_in).cont1.vchopper
                    out = None
                else:
                    out = fn(S_, st_, *a)
                n = count.get(name, 0)
                count[name] = n + 1
                ks = posts.get(name)
                if ks is None or n >= len(ks):
                    if not args.quiet:
                        print(f"  {name}#{n}: no DINA record")
                    return out
                w = worst(S_, log.state_at(ks[n]))
                if not args.quiet or (w and w[0][2] > 1e-10):
                    print(f"  {name}#{n}: " + "; ".join(f"{nm} {d:.1e}/{r:.1e}" for nm, d, r in w), flush=True)
                return out
            return run

        R = {k: wrap(k, f) for k, f in R0.items()}
        m9.dina2(S, st, R, pf_voltages=np.zeros(int(S.pf1.npf)))
        ref = log.state_at(len(log.events) - 1)
        w = worst(S, ref, top=6)
        print(f"t={t}: end of step " + "; ".join(f"{nm} {d:.1e}/{r:.1e}" for nm, d, r in w), flush=True)
        for name, ks in posts.items():
            if count.get(name, 0) != len(ks):
                print(f"  call count {name}: CEDES {count.get(name, 0)}, DINA {len(ks)}")
        t += 2.0


if __name__ == "__main__":
    main()
