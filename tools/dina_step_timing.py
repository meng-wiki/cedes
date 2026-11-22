"""Wall-clock time of each DINA step (``dina2``) and of each controller call.

Same setup as ``dina_tap_run.py --py-kmc`` (local ``libdina.so``, the reference
run's v8 controller from ``cedes.dmod.m1_kmc``) but without ``LD_PRELOAD``:
only ``wf.dina.step`` and ``controller.get_voltages`` are timed with
``perf_counter_ns``. ``timing.json`` maps the time of the step being computed
(ms) to ``[dina2_ns, controller_ns]`` and is rewritten every 500 steps.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
CORE = os.path.join(DINA, "python", "core")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=24100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, CORE)
    sys.path.insert(0, os.path.dirname(HERE))
    from workflow import DinaWorkflow  # noqa: E402
    from cedes.dmod import m1_kmc
    from cedes.dmod.state import DState

    wf = DinaWorkflow(os.path.join(CORE, "libdina.so"), out, os.path.join(out, "output"),
                      machine="iter", scenario="15MA_40ka", debug=False)
    z = np.load(os.path.join(os.path.dirname(HERE), "cedes", "dmod", "data", "start_t2ms.npz"))
    S0 = DState({k: z[k] for k in ("eq2_", "pf1_")})
    ke = int(S0.eq2.ke)
    ctl = m1_kmc.KMCController(S0.eq2.xu[:ke] / 100.0, S0.eq2.yu[:ke] / 100.0,
                               num_pf_coils=int(S0.pf1.npf))
    wf.set_controller(ctl)

    lib = wf.dina.lib
    ge2 = ctypes.addressof(ctypes.c_double.in_dll(lib, "ge2_"))
    timing = {}
    pend = {"ctl": 0}
    path = os.path.join(out, "timing.json")

    def dump():
        with open(path + ".tmp", "w") as fh:
            json.dump(timing, fh)
        os.replace(path + ".tmp", path)

    get0 = ctl.get_voltages

    def get_voltages(*a, **k):
        t0 = time.perf_counter_ns()
        v = get0(*a, **k)
        pend["ctl"] = time.perf_counter_ns() - t0
        return v

    ctl.get_voltages = get_voltages
    step0 = wf.dina.step

    def step(*a, **k):
        t_next = ctypes.c_double.from_address(ge2 + 16).value + ctypes.c_double.from_address(ge2 + 8).value
        t0 = time.perf_counter_ns()
        state = step0(*a, **k)
        timing[f"{t_next:.1f}"] = [time.perf_counter_ns() - t0, pend["ctl"]]
        pend["ctl"] = 0
        if len(timing) % 500 == 0:
            dump()
        return state

    wf.dina.step = step
    try:
        wf.run(total_steps=args.steps)
    finally:
        dump()
    print("[TIMING] done", flush=True)


if __name__ == "__main__":
    main()
