"""Vacuum voltage path: file units, then the command that reaches the supply.

Items 1 and 2 read ``volt.dat`` only. Item 3 steps the controller with the
scenario current as a measurement and does not advance the circuit.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from cedes.io.adapters.dina_scenario import load_scenario

NAMES = ("CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6")
_ON_RAIL = ("CS3U", "CS2L", "CS3L", "PF2", "PF3", "PF4", "PF5", "PF6")
_OFF_RAIL = ("CS1", "PF1")


def _root() -> Path:
    root = os.environ.get("DINA_ROOT")
    if not root:
        pytest.skip("DINA_ROOT is not set")
    return Path(root)


def _scenario(name: str):
    return load_scenario(_root() / "machines" / "iter" / name)


def _rel(got, expect) -> float:
    got = np.asarray(got, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    if got.shape != expect.shape:
        raise AssertionError(f"shape {got.shape} != {expect.shape}")
    err = np.empty(got.shape, dtype=np.float64)
    zero = expect == 0.0
    err[zero] = np.abs(got[zero])
    err[~zero] = np.abs(got[~zero] - expect[~zero]) / np.abs(expect[~zero])
    if err.size == 0:
        return 0.0
    return float(np.max(err))


def test_voltage_time_unit():
    """``volt.dat`` time is milliseconds. Lookup uses seconds and endpoint hold."""
    sc = _scenario("7.5MA_30ka_ohmic")
    got = sc.voltage_per_turn(0.004)
    assert _rel(got[6], -27.34375) <= 1.0e-12
    got = sc.voltage_per_turn(1.313091)
    assert _rel(got[6], 7.367759) <= 1.0e-12
    early = sc.voltage_per_turn(0.001)
    assert early.shape[0] >= 11
    assert _rel(early[:11], np.zeros(11)) <= 1.0e-12
    t_ms = np.asarray(sc.t_volt_ms, dtype=np.float64)
    v = np.asarray(sc.v_per_turn[:, 6], dtype=np.float64)
    i0 = int(np.argmin(np.abs(t_ms - 1149.455)))
    i1 = int(np.argmin(np.abs(t_ms - 1313.091)))
    assert abs(float(t_ms[i0]) - 1149.455) <= 1.0e-6
    assert abs(float(t_ms[i1]) - 1313.091) <= 1.0e-6
    tq = 1200.0
    hand = float(v[i0] + (tq - t_ms[i0]) / (t_ms[i1] - t_ms[i0]) * (v[i1] - v[i0]))
    assert _rel(sc.voltage_per_turn(1.2)[6], hand) <= 1.0e-12


@pytest.mark.parametrize("name", ("7.5MA_30ka_ohmic", "15MA_40ka"))
def test_voltage_column_and_turns(name):
    """Each column stays inside its own Vmax. A one-place turn shift does not."""
    sc = _scenario(name)
    turns = np.asarray(sc.turns[:11], dtype=np.float64)
    vmax = np.asarray(sc.v_max[2:13], dtype=np.float64)
    ratio = np.max(np.abs(sc.v_per_turn) * turns / vmax, axis=0)
    assert ratio.shape == (11,)
    assert np.all(ratio <= 1.0 + 1.0e-5)
    if name == "7.5MA_30ka_ohmic":
        for coil in _ON_RAIL:
            assert ratio[NAMES.index(coil)] >= 0.99999
        for coil in _OFF_RAIL:
            assert ratio[NAMES.index(coil)] < 0.999
    rolled = np.roll(turns, 1)
    shifted = np.max(np.abs(sc.v_per_turn) * rolled / vmax, axis=0)
    assert np.any(shifted > 1.01)


def _replay_terminal(kmc, fb, ff, i_ma, dt, v_hold):
    """``_current_limit`` then ``_slew``, starting from a saved ``v_hold``."""
    cmd = np.asarray(fb, dtype=np.float64) + np.asarray(ff, dtype=np.float64)
    imax = kmc.imax_kA * kmc.turns
    i_abs = np.abs(np.asarray(i_ma, dtype=np.float64)) * 1.0e3
    span = np.maximum(imax * (1.0 - kmc.c_cur), 1e-6)
    cube = np.clip(((imax - i_abs) / span) ** 3, -1.0, 1.0)
    reduce = cube < kmc.limit_level
    restoring = cmd * i_ma < 0.0
    factor = np.where(reduce & restoring, 1.0, cube)
    cmd = cmd * factor
    target = cmd * kmc.turns
    rate = 2.0 * kmc.vmax / max(kmc.tu, 1e-4)
    hold = np.asarray(v_hold, dtype=np.float64)
    step = np.clip(target - hold, -rate * dt, rate * dt)
    return np.clip(hold + step, -kmc.vmax, kmc.vmax)


def test_command_composition():
    """Zero coil error leaves only the file. A PF2 error is limited and slewed."""
    from cedes.dina.kmc import KMC
    from tools.dina_kmc_extract import extract

    sc = _scenario("7.5MA_30ka_ohmic")
    kmc = KMC(extract(str(_root())), sc)
    dt = 2.0e-3
    t = 0.0
    measured = np.zeros(12, dtype=np.float64)
    while t < 0.5 - 1.0e-15:
        t_call = t + dt
        measured[:11] = sc.coils_Aturns(t_call)
        kmc.step(t_call, dt, 0.0, measured, 0.0, 0.0, 0.0, np.zeros(4), 0.0)
        assert np.max(np.abs(kmc.last_fb)) <= 1.0e-6
        assert np.array_equal(kmc.last_ff, sc.voltage_per_turn(t_call)[:11])
        if t_call >= 0.024 - 1.0e-15:
            assert kmc.last_terminal[6] == -3150.0
            assert bool(kmc.ff_rail[6]) is True
        t = t_call

    probe = KMC(extract(str(_root())), sc)
    t = 0.0
    measured = np.zeros(12, dtype=np.float64)
    while t < 0.3 - 1.0e-15:
        t_call = t + dt
        measured[:11] = sc.coils_Aturns(t_call)
        hold = np.array(probe.v_hold, copy=True)
        if abs(t_call - 0.3) <= 1.0e-12:
            measured[6] += 0.05e6
            probe.step(t_call, dt, 0.0, measured, 0.0, 0.0, 0.0, np.zeros(4), 0.0)
            i_ma = measured[:11] / 1.0e6
            replay = _replay_terminal(probe, probe.last_fb, probe.last_ff, i_ma, dt, hold)
            assert np.array_equal(probe.last_terminal, replay)
            break
        probe.step(t_call, dt, 0.0, measured, 0.0, 0.0, 0.0, np.zeros(4), 0.0)
        t = t_call
    else:
        raise AssertionError("the 0.3 s step was not reached")
