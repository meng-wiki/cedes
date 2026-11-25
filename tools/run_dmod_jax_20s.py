"""20 s closed loop with the JAX kernels, compared to the CPU single run.

The reference is the CEDES CPU diagnostic table (Ip, Rmin, Rmax, kappa, Zmag),
not a DINA output. Relative difference

    |x_jax - x_cpu| / max(|x_cpu|, 1e-30)

above 1e-3 stops the run. ``CEDES_DMOD_JAX`` must be set before import.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("CEDES_CS1_BURN_START_S", "47.192")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CEDES_DMOD_JAX", "1")

import numpy as np  # noqa: E402

from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod import scenario_time as sc  # noqa: E402
from cedes.dmod.jax_kernels import device_name, enabled  # noqa: E402
import dmod_run as D  # noqa: E402

NAMES = ("ip_A", "rmin_m", "rmax_m", "kappa", "zmag_m")
REL_LIMIT = 1.0e-3


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1.0e-30)


def _row(last, S):
    return {
        "time_ms": float(last["tt"]),
        "ip_A": float(last["tpl"]),
        "rmin_m": float(last["xleft"]),
        "rmax_m": float(last["xright"]),
        "kappa": float(last["elong"]),
        "zmag_m": float(S.cont13.zmag) * 1.0e-2,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--t-end", type=float, default=20000.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not enabled():
        raise SystemExit("CEDES_DMOD_JAX is off")
    assert sc.CS1_BURN_START_S == 47.192
    assert not sc.burn_scheduled()
    ref = np.load(args.ref)
    for name in ("time_ms",) + NAMES:
        if name not in ref.files:
            raise SystemExit(f"reference missing {name}")

    S = D.start_state()
    st = D.init_static()
    ctrl = D.make_controller(S)
    R = m9.registry(st, None)
    last = None
    worst = {name: 0.0 for name in NAMES}
    worst_step = {name: -1 for name in NAMES}
    stop = ""
    n = 0
    t_wall0 = time.perf_counter()
    fail = None
    print(f"device {device_name()} jax_on {enabled()}", flush=True)
    try:
        while True:
            if int(S.c_ien_dina2.i_en) < 2:
                v = None
            else:
                v = ctrl.get_voltages(D.controller_state(last, S), {})
            last = m9.dina2(S, st, R, pf_voltages=v)
            row = _row(last, S)
            if n >= len(ref["time_ms"]):
                stop = f"reference ended at step {n}"
                break
            t_ref = float(ref["time_ms"][n])
            if abs(row["time_ms"] - t_ref) > 1.0e-6:
                stop = f"time mismatch step {n}: jax {row['time_ms']} cpu {t_ref}"
                break
            over = None
            for name in NAMES:
                cpu = float(ref[name][n])
                r = _rel(row[name], cpu)
                if r > worst[name]:
                    worst[name] = r
                    worst_step[name] = n
                if r > REL_LIMIT and over is None:
                    over = {
                        "step": n,
                        "time_ms": row["time_ms"],
                        "name": name,
                        "jax": row[name],
                        "cpu": cpu,
                        "rel": r,
                        "abs": abs(row[name] - cpu),
                    }
            n += 1
            if n % 250 == 0 or over is not None:
                print(
                    f"t={row['time_ms']:8.1f} step={n} Ip={row['ip_A']:.6e} "
                    f"R={row['rmin_m']:.4f}/{row['rmax_m']:.4f} k={row['kappa']:.4f} "
                    f"Z={row['zmag_m']:.3e} maxrel={max(worst.values()):.3e}",
                    flush=True,
                )
            if over is not None:
                fail = over
                stop = (
                    f"{over['name']} rel {over['rel']:.6e} > {REL_LIMIT} "
                    f"at step {over['step']} t={over['time_ms']} ms"
                )
                break
            if row["time_ms"] >= args.t_end - 1.0e-9:
                stop = f"reached t_end {args.t_end}"
                break
    except Exception as e:  # noqa: BLE001
        stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
        traceback.print_exc()
    wall = time.perf_counter() - t_wall0
    summary = {
        "device": device_name(),
        "steps": n,
        "wall_s": wall,
        "stop": stop,
        "worst_rel": worst,
        "worst_step": worst_step,
        "fail": fail,
        "max_rel": max(worst.values()) if n else None,
    }
    text = json.dumps(summary, indent=2)
    print(text, flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
            fh.write("\n")
    if fail is not None or not stop.startswith("reached"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
