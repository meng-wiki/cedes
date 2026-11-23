"""D3 trap: flushing loopflux only after time_step changes loop3 at 1.202 s.

The crossing step (tt 1.200 -> 1.202 s) calls ``loopflux`` and then ``time_step``.
``time_step`` copies ``loop3.psf1a`` into ``psf1a0``. If the loop and probe
products are deferred until ``dina2`` returns, that copy happens first and
``loop3`` no longer matches the immediate calculation.

Default (no environment variable) refreshes at the end of label 2005 and does
not defer the crossing step. ``CEDES_DMOD_LP_DEFER=late`` is the rejected
step-end flush, used only by this check.

    OPENBLAS_NUM_THREADS=1 python tools/dmod_tests/test_lp_defer_trap.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dmod_run as dr
from cedes.dmod import m9_driver as m9


def _loop3_at_1202():
    st = dr.init_static()
    S = dr.start_state()
    R = m9.registry(st)
    ctrl = dr.make_controller(S)
    last = None
    while float(S.ge2.tt) < 1202.0 - 1e-6:
        if int(S.c_ien_dina2.i_en) < 2:
            v = None
        else:
            v = ctrl.get_voltages(dr.controller_state(last, S), {})
        last = m9.dina2(S, st, R, pf_voltages=v)
    L = S.loop3
    return float(S.ge2.tt), float(L.psf1a), float(L.psf1a0), float(L.vloop)


def main():
    os.environ.pop("CEDES_DMOD_LP_DEFER", None)
    tt, a, a0, v = _loop3_at_1202()
    os.environ["CEDES_DMOD_LP_DEFER"] = "late"
    tt2, b, b0, v2 = _loop3_at_1202()
    os.environ.pop("CEDES_DMOD_LP_DEFER", None)
    same = np.array_equal([a, a0, v], [b, b0, v2])
    print(f"default tt={tt} psf1a={a} psf1a0={a0} vloop={v}")
    print(f"late    tt={tt2} psf1a={b} psf1a0={b0} vloop={v2}")
    if tt != 1202.0 or tt2 != 1202.0:
        print("FAIL: did not land on the 1.202 s step")
        return 1
    if same:
        print("FAIL: step-end flush matched the label-2005 flush")
        return 1
    print("PASS: loop3 at 1.202 s differs when refresh waits until step end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
