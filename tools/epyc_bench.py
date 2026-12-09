"""P1: single-thread timing and bitwise checks on this machine.

Thread counts are pinned to 1. ``/proc/loadavg`` is recorded around each run.
Bitwise output is what ``tools/dmod_bitcheck.py`` hashes (every COMMON block,
``st.memo``, the step output and the controller voltages).

    python tools/epyc_bench.py bitcheck --out DIR
    python tools/epyc_bench.py compare DIR_A DIR_B
    python tools/epyc_bench.py segments --out DIR
    python tools/epyc_bench.py quick --ckpt CKPT --steps 3

``segments`` is two passes, same phases as the speed table. Report pass 2.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

SEGMENTS = [
    ("start", "start", "650"),
    ("t2", "/tmp/dmod_fresh50/ckpt_t002000.0.pkl", "100"),
    ("t5", "/tmp/dmod_fresh50b/ckpt_t005000.0.pkl", "100"),
    ("t12", "/tmp/dmod_fresh50b/ckpt_t012000.0.pkl", "100"),
    ("t30", "/tmp/dmod_fresh50c/ckpt_t030000.0.pkl", "100"),
    ("t48", "/tmp/dmod_fresh50c/ckpt_t048000.0.pkl", "100"),
]

PHASES = [
    ("early", "start", "1210",
     '[["vac",0,1096],["ptoke0",1096,1200],["crossing",1200,1202],["free_early",1202,1210]]'),
    ("free", "/tmp/dmod_fresh50/ckpt_t002000.0.pkl", "2200", '[["free",0,1e9]]'),
    ("eq2lim", "/tmp/dmod_fresh50b/ckpt_t005000.0.pkl", "5200", '[["eq2lim",0,1e9]]'),
    ("div12", "/tmp/dmod_fresh50b/ckpt_t012000.0.pkl", "12200", '[["div12",0,1e9]]'),
    ("div30", "/tmp/dmod_fresh50c/ckpt_t030000.0.pkl", "30200", '[["div30",0,1e9]]'),
    ("eob", "/tmp/dmod_fresh50c/ckpt_t048000.0.pkl", "48200", '[["eob",0,1e9]]'),
]


def _env():
    env = os.environ.copy()
    env["PYTHONPATH"] = TREE + os.pathsep + env.get("PYTHONPATH", "")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[k] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _load():
    return open("/proc/loadavg").read().strip()


def _run(cmd):
    print("LOAD", _load(), "CMD", " ".join(cmd[-6:]), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, env=_env())
    print("DONE", round(time.time() - t0, 1), "s rc", r.returncode, "LOAD", _load(), flush=True)
    return r.returncode


def bitcheck(out):
    """One process, so numba compiles once. Hashes match tools/dmod_bitcheck.py."""
    os.makedirs(out, exist_ok=True)
    code = (
        "import os,sys,time,types\n"
        f"sys.path.insert(0,{TREE!r})\n"
        f"sys.path.insert(0,{os.path.join(TREE,'tools')!r})\n"
        "import importlib.util\n"
        f"spec=importlib.util.spec_from_file_location('dmod_bitcheck',{os.path.join(TREE,'tools','dmod_bitcheck.py')!r})\n"
        "mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        f"out={out!r}\n"
        f"jobs={SEGMENTS!r}\n"
        "print('LOAD', open('/proc/loadavg').read().strip(), flush=True)\n"
        "t0=time.time()\n"
        "for name,ck,n in jobs:\n"
        "    print('BEGIN', name, flush=True)\n"
        "    a=types.SimpleNamespace(ckpt=ck, steps=int(n), out=os.path.join(out, name+'.json'))\n"
        "    mod.run(a)\n"
        "print('ALL', round(time.time()-t0,1), 'LOAD', open('/proc/loadavg').read().strip(), flush=True)\n"
    )
    return _run([PY, "-c", code])


def compare(a, b):
    bit = os.path.join(TREE, "tools", "dmod_bitcheck.py")
    rc = 0
    for name, _, _ in SEGMENTS:
        pa, pb = os.path.join(a, name + ".json"), os.path.join(b, name + ".json")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            print("MISSING", name)
            rc = 1
            continue
        print("==", name, flush=True)
        code = _run([PY, bit, "--compare", pa, pb])
        rc = rc or code
    return rc


def segments(out):
    """Two-pass phase timing, one segment at a time (this machine stays near idle)."""
    os.makedirs(out, exist_ok=True)
    seg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "epyc_seg.py")
    rc = 0
    summary = {"load_start": _load(), "tree": TREE}
    for name, ck, tend, phases in PHASES:
        dest = os.path.join(out, name + ".json")
        code = _run([PY, seg, TREE, dest, ck, tend, phases])
        rc = rc or code
        if os.path.exists(dest):
            summary[name] = json.load(open(dest))["pass2"]
    summary["load_end"] = _load()
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    return rc


def quick(ckpt, steps):
    bit = os.path.join(TREE, "tools", "dmod_bitcheck.py")
    dest = "/tmp/epyc_quick.json"
    return _run([PY, bit, "--ckpt", ckpt, "--steps", str(steps), "--out", dest])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bitcheck")
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("segments")
    p.add_argument("--out", required=True)
    p = sub.add_parser("quick")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "bitcheck":
        sys.exit(bitcheck(a.out))
    if a.cmd == "compare":
        sys.exit(compare(a.a, a.b))
    if a.cmd == "segments":
        sys.exit(segments(a.out))
    if a.cmd == "quick":
        sys.exit(quick(a.ckpt, a.steps))


if __name__ == "__main__":
    main()
