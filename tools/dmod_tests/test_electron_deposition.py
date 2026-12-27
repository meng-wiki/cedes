#!/usr/bin/env python
"""Unit test for the electron-deposition step-hold schedule (numpy-only, no numba/jax).

Loads ``cedes/dmod/electron_deposition.py`` directly (it imports only numpy), so
it runs on the Windows harness without numba/jax/pytest. Covers the W152 spec:

  1. step-hold boundaries (t < first, in-interval, t >= last)
  2. seconds <-> milliseconds conversion
  3. null-segment vs number-segment switching
  4. three scalar keys backward compatibility (a single value == constant schedule)
  5. default-value behaviour unchanged

    python tools/dmod_tests/test_electron_deposition.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

# -- load the pure module without importing cedes (jax) or dmod (numba) ------
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_path = os.path.join(ROOT, "cedes", "dmod", "electron_deposition.py")
_spec = importlib.util.spec_from_file_location("electron_deposition", _path)
electron_deposition = importlib.util.module_from_spec(_spec)
sys.modules["electron_deposition"] = electron_deposition
_spec.loader.exec_module(electron_deposition)

Deposition = electron_deposition.Deposition
DEFAULT_CENTER = electron_deposition.DEFAULT_CENTER
DEFAULT_RADIUS = electron_deposition.DEFAULT_RADIUS

_failures: list[str] = []


def check(name, cond):
    status = "PASS" if cond else "FAIL"
    print(f"  {status}  {name}")
    if not cond:
        _failures.append(name)


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def main():
    print("== 5. defaults (behaviour unchanged) ==")
    d = Deposition.constant()
    check("default center=0.0", close(DEFAULT_CENTER, 0.0) and d.center == 0.0)
    check("default radius=0.33333", close(DEFAULT_RADIUS, 0.33333) and d.radius == 0.33333)
    check("default power=None (emo.dat)", d.power is None)
    check("default at(any t) == (0.0, 0.33333, None)",
          d.at(123456.0) == (0.0, 0.33333, None))
    check("default band == (0.0, 0.33333)", d.band() == (0.0, 0.33333))
    check("default n_segments == 1", d.n_segments == 1)
    check("default is_constant", d.is_constant)

    print("== 4. scalar keys (constant schedule) ==")
    c = Deposition.constant(0.4, 0.2, 8.0)
    check("constant center/radius/power stored", c.center == 0.4 and c.radius == 0.2 and c.power == 8.0)
    check("constant at(any t) == (0.4, 0.2, 8.0)", c.at(0.0) == (0.4, 0.2, 8.0) and c.at(1e9) == (0.4, 0.2, 8.0))
    check("constant is_constant", c.is_constant)
    c2 = Deposition.constant(0.4, 0.2, None)
    check("constant power=None kept", c2.power is None)
    c3 = Deposition.constant(0.4, 0.2, "")
    check("constant power=\"\" -> None", c3.power is None)

    print("== 2. seconds -> milliseconds ==")
    t = Deposition.from_table([75.0, 75.4, 75.8], [0.0, 0.4, 0.4],
                              [0.33333, 0.2, 0.2], [None, 8.0, 8.0])
    check("time_ms == [75000, 75400, 75800]",
          np.allclose(t.time_ms, [75000.0, 75400.0, 75800.0]))
    check("not constant (time series)", not t.is_constant)
    check("n_segments == 3", t.n_segments == 3)

    print("== 1. step-hold boundaries ==")
    # t < time_s[0] -> value[0]
    check("t<first (74.0s) -> seg0", t.at(74.0 * 1000.0) == (0.0, 0.33333, None))
    # time_s[0] <= t < time_s[1] -> value[0] (boundary closed on the left)
    check("t==first (75.0s) -> seg0", t.at(75.0 * 1000.0) == (0.0, 0.33333, None))
    check("in [75.0,75.4) (75.2s) -> seg0", t.at(75.2 * 1000.0) == (0.0, 0.33333, None))
    # time_s[1] <= t < time_s[2] -> value[1]
    check("t==75.4s -> seg1", t.at(75.4 * 1000.0) == (0.4, 0.2, 8.0))
    check("in [75.4,75.8) (75.6s) -> seg1", t.at(75.6 * 1000.0) == (0.4, 0.2, 8.0))
    # t >= time_s[-1] -> value[-1]
    check("t==last (75.8s) -> seg2", t.at(75.8 * 1000.0) == (0.4, 0.2, 8.0))
    check("t>=last (100.0s) -> seg2", t.at(100.0 * 1000.0) == (0.4, 0.2, 8.0))

    print("== 3. null-segment vs number-segment ==")
    check("seg0 power is None", t.at(75.0 * 1000.0)[2] is None)
    check("seg1 power is 8.0", t.at(75.4 * 1000.0)[2] == 8.0)
    check("seg2 power is 8.0", t.at(75.8 * 1000.0)[2] == 8.0)

    print("== band clamping ==")
    b = Deposition.from_table([75.0, 75.4], [0.0, 0.9], [0.33333, 0.5], [None, 8.0])
    check("band seg0 clamped lo", b.band(75.0 * 1000.0) == (0.0, 0.33333))
    check("band seg1 clamped hi (0.4, 1.0)", b.band(75.4 * 1000.0) == (0.4, 1.0))
    check("band(None) == first segment", b.band() == (0.0, 0.33333))

    print("== validation ==")
    try:
        Deposition.from_table([75.0, 75.4], [0.0, 0.4, 0.4], [0.2, 0.2], [None, 8.0])
        check("unequal length raises", False)
    except ValueError:
        check("unequal length raises", True)
    try:
        Deposition.from_table([75.0, 75.0, 75.4], [0.0, 0.4, 0.4], [0.2, 0.2, 0.2], [None, 8.0, 8.0])
        check("non-increasing time raises", False)
    except ValueError:
        check("non-increasing time raises", True)
    try:
        Deposition.from_table([], [], [], [])
        check("empty time raises", False)
    except ValueError:
        check("empty time raises", True)

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s): {_failures}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
