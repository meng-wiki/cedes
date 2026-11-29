"""Small batched GPU discharge compared with the CPU closed loop.

Ip, Rmin, Rmax and kappa use a relative limit of 1e-3. Zmag uses that test
only when either side reaches 1e-6 m; otherwise the absolute floor is 1e-6 m.
The loop is ``cedes.dmod`` plus the JAX batch step. It does not call libdina.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

os.environ.setdefault("CEDES_CS1_BURN_START_S", "47.192")
os.environ.setdefault("CEDES_JAX_CACHE", "0")

from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod.jax_batch import run_shots  # noqa: E402
import tools.dmod_run as D  # noqa: E402

REL_LIMIT = 1.0e-3
Z_FLOOR = 1.0e-6
NAMES = ("ip_A", "rmin_m", "rmax_m", "kappa", "zmag_m")


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1.0e-30)


def _z_ok(jax_z, cpu_z):
    if abs(jax_z) < Z_FLOOR and abs(cpu_z) < Z_FLOOR:
        return abs(jax_z - cpu_z) <= Z_FLOOR
    return _rel(jax_z, cpu_z) <= REL_LIMIT


def cpu_steps(S, st, ctrl, last, n_steps):
    R = m9.registry(st, None)
    rows = []
    for _ in range(n_steps):
        v = ctrl.get_voltages(D.controller_state(last, S), {})
        last = m9.dina2(S, st, R, pf_voltages=v)
        rows.append({
            "time_ms": float(last["tt"]),
            "ip_A": float(last["tpl"]),
            "rmin_m": float(last["xleft"]),
            "rmax_m": float(last["xright"]),
            "kappa": float(last["elong"]),
            "zmag_m": float(S.cont13.zmag) * 1.0e-2,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="pickle with S, st memo, ves3, ctrl, last")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    with open(args.checkpoint, "rb") as fh:
        ck = pickle.load(fh)
    S = ck["S"]
    st = D.init_static()
    st["ves3"] = ck["ves3"]
    st.memo.update(ck["memo"] if "memo" in ck else ck["st_memo"])
    ctrl = ck["ctrl"]
    last = ck["last"]
    # CPU reference from a deep copy so the device run sees the original state.
    import copy
    cpu = cpu_steps(copy.deepcopy(S), _clone_st(st), copy.deepcopy(ctrl), copy.deepcopy(last), args.steps)
    t0 = time.perf_counter()
    gpu, wall, device = run_shots(S, st, ctrl, batch=args.batch, n_steps=args.steps)
    del t0
    gpu = {k: np.asarray(v) for k, v in gpu.items()}
    worst = {name: 0.0 for name in NAMES}
    ok = True
    detail = []
    for i in range(args.steps):
        row = {"step": i}
        for name in NAMES:
            a = float(gpu[name][0, i])
            b = float(cpu[i][name])
            if name == "zmag_m":
                good = _z_ok(a, b)
                metric = abs(a - b)
            else:
                metric = _rel(a, b)
                good = metric <= REL_LIMIT
                worst[name] = max(worst[name], metric)
            if name == "zmag_m":
                worst[name] = max(worst[name], metric)
            ok = ok and good
            row[name] = {"jax": a, "cpu": b, "metric": metric, "ok": good}
        detail.append(row)
        print(
            f"t={cpu[i]['time_ms']:.1f} Ip {row['ip_A']['jax']:.6e}/{row['ip_A']['cpu']:.6e} "
            f"R {row['rmin_m']['jax']:.4f}/{row['rmin_m']['cpu']:.4f} "
            f"{row['rmax_m']['jax']:.4f}/{row['rmax_m']['cpu']:.4f} "
            f"k {row['kappa']['jax']:.4f}/{row['kappa']['cpu']:.4f} "
            f"Z {row['zmag_m']['jax']:.3e}/{row['zmag_m']['cpu']:.3e}",
            flush=True,
        )
    summary = {
        "device": device,
        "batch": args.batch,
        "steps": args.steps,
        "wall_s": wall,
        "match": ok,
        "worst": worst,
        "detail": detail,
        "libdina": any("libdina" in m and m.endswith(".so") for m in sys.modules),
    }
    text = json.dumps(summary, indent=2)
    print(text, flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    if not ok:
        raise SystemExit(2)


def _clone_st(st):
    import copy
    out = D.init_static()
    out["ves3"] = copy.deepcopy(st["ves3"])
    out.memo.update(copy.deepcopy(st.memo))
    return out


if __name__ == "__main__":
    main()
