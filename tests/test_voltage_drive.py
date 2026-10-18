"""Six supply voltages, and the flat-top Ip controller that writes them."""

from __future__ import annotations

import numpy as np

from cedes.control.drive import N_SUPPLY, SUPPLY_COILS, apply_coil_voltages, expand_supplies
from cedes.control.interface import Observation
from cedes.control.ip_pid import FlattopPid


def test_six_supplies_share_a_voltage_inside_each_pair():
    u = np.arange(1, 7, dtype=float) * 10.0
    coils = expand_supplies(u)
    assert len(coils) == 11
    for volts, group in zip(u, SUPPLY_COILS):
        for index in group:
            assert coils[index] == volts
    assert coils[1] == coils[2] and coils[9] == coils[10]


def test_voltage_drive_removes_those_coils_from_the_prescribed_current():
    turns = np.array([306.0, 46, 46, 23, 23, 23, 23, 22, 22, 22, 22, 4, 10], dtype=float)
    I = np.arange(11.0) * 100.0
    V = np.zeros(20)
    V[11] = 3.0
    known, unknown, I_known, V_out, volt = apply_coil_voltages(
        I, V, turns, 20, 11, expand_supplies([100.0] + [0.0] * 5))
    # A zero command is still a voltage: every PF coil leaves the current waveform.
    assert known.size == 0 and I_known.size == 0
    assert volt.tolist() == list(range(11))
    assert unknown.tolist() == list(range(20))
    assert V_out[0] == 100.0 / 306.0 and V_out[1] == 0.0
    assert V_out[11] == 3.0


def test_no_voltage_keeps_the_current_driven_partition():
    I = np.arange(11.0)
    known, unknown, I_known, V, volt = apply_coil_voltages(I, np.zeros(16), np.ones(13), 16, 11, None)
    assert known.tolist() == list(range(11))
    assert unknown.tolist() == list(range(11, 16))
    assert I_known.tolist() == I.tolist()
    assert volt.size == 0
    assert V.shape == (16,)


def test_pid_raises_cs_voltage_when_ip_is_above_500():
    bias = np.full(N_SUPPLY, -20.0)
    pid = FlattopPid(bias)
    i0 = np.linspace(100.0, 200.0, 11)
    obs = Observation(800.0, 0.0, 500.0e3, 0.27, 1.25, 1.6, np.zeros(6), i0)
    first = pid(obs, 1.0)
    assert np.allclose(first, np.clip(bias, [-1600] + [-500] * 5, [400] + [500] * 5))
    high = Observation(801.0, 10.0e3, 510.0e3, 0.27, 1.25, 1.6, first, i0)
    second = pid(high, 1.0)
    assert second[0] > first[0]
    i_hi = i0.copy()
    i_hi[1] += 200.0
    i_hi[2] += 200.0
    pair = Observation(802.0, 10.0e3, 510.0e3, 0.27, 1.25, 1.6, second, i_hi)
    third = pid(pair, 1.0)
    assert third[1] < second[1]


def test_outer_gap_lowers_the_pf9_voltage():
    pid = FlattopPid(np.zeros(N_SUPPLY))
    i0 = np.zeros(11)
    first = pid(Observation(800.0, 0.0, 500.0e3, 0.27, 1.25, 1.6, np.zeros(6), i0), 1.0)
    assert np.allclose(first, 0.0)
    wide = Observation(801.0, 0.0, 500.0e3, 0.40, 1.40, 1.6, first, i0)
    second = pid(wide, 1.0)
    assert second[5] < first[5]
