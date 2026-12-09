"""Per-step hashes of every COMMON block, ``st.memo``, the step output and the
controller voltages, from a ``dmod_run.py`` checkpoint.

    PYTHONPATH=<tree> python tools/dmod_bitcheck.py --ckpt ckpt.pkl --steps 100 --out a.json
    python tools/dmod_bitcheck.py --compare a.json b.json

Run it once on the baseline tree and once on the changed tree; ``--compare``
reports the first step and the names whose bytes differ. Bytes are compared,
so this is at least as strict as ``np.array_equal`` on every array.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np


def _h(v, hs):
    if isinstance(v, dict):
        for k in sorted(v, key=str):
            hs.update(str(k).encode())
            _h(v[k], hs)
    elif isinstance(v, (list, tuple)):
        hs.update(b"[%d" % len(v))
        for x in v:
            _h(x, hs)
    elif isinstance(v, (np.ndarray, np.generic, float, int, bool)) or v is None:
        a = np.asarray(v)
        hs.update(a.dtype.str.encode() + str(a.shape).encode())
        hs.update(np.ascontiguousarray(a).tobytes())
    elif isinstance(v, (str, bytes)):
        hs.update(v.encode() if isinstance(v, str) else v)
    else:
        hs.update(pickle.dumps(v))


def digest(v):
    hs = hashlib.sha1()
    _h(v, hs)
    return hs.hexdigest()


def run(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dmod_run as dr
    from cedes.dmod import m9_driver as m9

    st = dr.init_static()
    if args.ckpt == "start":
        S, ctrl_hist, last = dr.start_state(), [], None
    else:
        with open(args.ckpt, "rb") as fh:
            ck = pickle.load(fh)
        S, ctrl_hist, last = ck["S"], ck["ctrl_hist"], ck["last"]
        st["ves3"] = ck["ves3"]
        st.memo.update(ck["memo"])
    R = m9.registry(st)
    ctrl = dr.make_controller(S)
    for h in ctrl_hist:
        ctrl.get_voltages(h, {})
    steps = []
    wall = []
    for _ in range(args.steps):
        if int(S.c_ien_dina2.i_en) < 2:
            v = None
        else:
            v = ctrl.get_voltages(dr.controller_state(last, S), {})
        t0 = time.perf_counter()
        last = m9.dina2(S, st, R, pf_voltages=v)
        wall.append(time.perf_counter() - t0)
        rec = {"tt": float(S.ge2.tt), "v": digest(v), "out": digest(last)}
        for name, blk in S.blocks.items():
            rec["S." + name] = digest(dict(blk))
        for k in st.memo:
            rec["memo." + str(k)] = digest(st.memo[k])
        steps.append(rec)
    with open(args.out, "w") as fh:
        json.dump({"ckpt": args.ckpt, "steps": steps, "wall_s": wall}, fh)
    print(f"{args.out}: {len(steps)} steps, mean dina2 {1e3 * np.mean(wall):.1f} ms", flush=True)


def compare(a, b):
    A = json.load(open(a))["steps"]
    B = json.load(open(b))["steps"]
    if len(A) != len(B):
        print(f"step count differs: {len(A)} vs {len(B)}")
    for i, (x, y) in enumerate(zip(A, B)):
        keys = sorted(set(x) | set(y))
        bad = [k for k in keys if x.get(k) != y.get(k)]
        if bad:
            print(f"DIFF at step {i} tt={x.get('tt')}: {bad[:20]}")
            return 1
    print(f"bitwise equal over {min(len(A), len(B))} steps")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    run(a)
