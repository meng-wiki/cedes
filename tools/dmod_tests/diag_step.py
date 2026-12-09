"""One closed-loop step of ``cedes.dmod`` against a DINA tap, routine call by routine call.

    python tools/dmod_tests/diag_step.py --ckpt /tmp/run/ckpt_t002004.0.pkl --tap /tmp/dina_tap2006/calls --t 2006

Resumes the checkpoint (state, memo, controller history), computes the voltages
as ``tools/dmod_run.py`` does, runs ``dina2`` and, after every wrapped routine
call, compares the whole decoded state with DINA's state after the same call.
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

SKIP = ("fluxc3.work", "fluxc3.u", "fluxc3.sib", "c_ptoke1_trace")


WATCH = ("pf1.pf", "ge1e.tpl", "ves1.tcam", "cont13.zmag", "cont13e.rmag", "pf8.pfres", "pf2.vchopper")


def worst(S, ref, top=3):
    if WATCH:
        out = []
        for key in WATCH:
            b, v = key.split(".")
            if b in S.blocks and b in ref.blocks and v in ref.blocks[b]:
                x, y = np.asarray(S.blocks[b][v], float), np.asarray(ref.blocks[b][v], float)
                d = np.abs(x - y)
                out.append((key, float(d.max()), float((d / np.maximum(np.abs(y), 1e-30)).max()) if d.max() else 0.0))
        return out
    rows = []
    for name, blk in ref.blocks.items():
        if name in S.blocks and name not in SKIP:
            rows += compare(name, S.blocks[name], blk, skip=SKIP)
    rows.sort(key=lambda r: -r[2])
    return rows[:top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tap", required=True)
    ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--dina-entry", action="store_true", help="start from DINA's entry state instead of CEDES's")
    args = ap.parse_args()
    with open(args.ckpt, "rb") as fh:
        ck = pickle.load(fh)
    log = CallLog(args.t, tap_dir=args.tap)
    S = ck["S"]
    st = dmod_run.init_static()
    st["ves3"] = ck["ves3"]
    st.memo.update(ck["memo"])
    ctrl = dmod_run.make_controller(S)
    for h in ck["ctrl_hist"]:
        ctrl.get_voltages(h, {})
    v = ctrl.get_voltages(dmod_run.controller_state(ck["last"], S), {})
    entry = log.state_at(0)
    print("entry state, CEDES vs DINA:", [(n, f"{r:.2e}") for n, _d, r in worst(S, entry)])
    if args.dina_entry:
        for name, blk in entry.blocks.items():
            S.blocks[name] = blk
        S.raw.update(entry.raw)

    posts = {}
    for k, (_s, name, phase, _c) in enumerate(log.events):
        if phase == 1:
            posts.setdefault(name[:-1], []).append(k)
    count = {}
    R = m9.registry(st)

    def wrap(name, fn):
        def run(S_, st_, *a):
            out = fn(S_, st_, *a)
            n = count.get(name, 0)
            count[name] = n + 1
            ks = posts.get(name)
            if ks is None or n >= len(ks):
                print(f"  {name}#{n}: no DINA record")
                return out
            w = worst(S_, log.state_at(ks[n]))
            print(f"  {name}#{n}: " + "; ".join(f"{nm} {d:.1e}/{r:.1e}" for nm, d, r in w), flush=True)
            return out
        return run

    R = {k: wrap(k, f) for k, f in R.items()}
    m9.dina2(S, st, R, pf_voltages=v)
    for name, ks in posts.items():
        if count.get(name, 0) != len(ks):
            print(f"call count {name}: CEDES {count.get(name, 0)}, DINA {len(ks)}")


if __name__ == "__main__":
    main()
