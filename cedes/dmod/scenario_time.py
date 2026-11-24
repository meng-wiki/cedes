"""Scheduled CS1 burnout and the 0–75–90–100 s time program.

``CS1_BURN_START_S`` is the burnout start in seconds. The default, 47.192 s,
selects the reference path: ``equil2`` still latches ``tt_dw`` when the CS1
current per turn crosses ``cs1_eob``, which on this shot is 47191.999 ms, and
the controller, density and heating programs are untouched. Any other value
schedules the latch and splices the programs onto

* 0–75 s ramp (the ``scr_data`` / density / heating tables already do this),
* 75 s until the scheduled start, flattop,
* a descent of ``BURN_DESCENT_S`` (10 s) after the start.

Set ``CEDES_CS1_BURN_START_S`` before importing this module. 90 s is the
100 s case.
"""
from __future__ import annotations

import os

REFERENCE_BURN_S = 47.192
RAMP_END_S = 75.0
BURN_DESCENT_S = 10.0

# Reference controller, then the values reached at 75 s and held after that.
# See the notes in docs for why these particular numbers.
# Vertical loop and the z-hold stay at the reference values. Raising them
# spends VS3, which is already the coil that hits 575 V, and Zmag is already 0.
# The extra gap weight only drives coils that are already on a rail.
VS_GAIN_REF = 0.25
VS_GAIN_FLAT = 0.25
Z_GAIN_REF = 1300.0
Z_GAIN_FLAT = 1300.0
GAP_SHAPE_REF = 1.0
GAP_SHAPE_FLAT = 1.0
# u_c[0] does not couple into elongation. Left at 0.
KAPPA_TRIM = 0.0
ELONG_REF_FLAT = 1.77
# Output trims, V per turn, clipped to the coil table.
# At 60 s CS2L, PF2, PF3, PF5 and PF6 are on the voltage rail and
# CS3U, CS2U, CS1, PF1 are on the current rail. 2 s kicks from 50 s:
# PF4 negative holds kappa, PF2 positive holds g1. VS3 either way lowers kappa.
PF4_INDEX = 8
PF2_INDEX = 6
PF4_V_PER_TURN = 3150.0 / 169.9
PF2_V_PER_TURN = 3150.0 / 115.2
PF4_KAPPA_GAIN = 2500.0
PF2_GAP_GAIN = 250.0
# PF2 positive also raised kappa in the 50 s kicks. Added on top of the g1 term.
PF2_KAPPA_GAIN = 400.0
# PF5 still has voltage left after PF4 has sat at -3150 V. Positive PF5
# raises kappa (the 70 s kicks). 800 V/turn per unit of (1.77 - kappa)
# held the 80–90 s scan near 1.75 without putting PF5 on its rail.
PF5_INDEX = 9
PF5_V_PER_TURN = 3150.0 / 216.8
PF5_KAPPA_GAIN = 800.0
G1_HOLD_M = 0.2477
# Descent only, and only while kappa is above 1.77. Chosen from the 90 s
# checkpoint: CS3L reaches +2100 V once kappa is 0.01 above 1.77, and PF2
# loses 1800 V/turn per unit of that excess. 100 s then sits near 1.79
# instead of 1.84, and the 91 s minimum stays 1.665.
CS3L_INDEX = 4
CS3L_V_PER_TURN = 2100.0 / 554.0
EOB_CS3L_SPAN = 0.01
EOB_PF2_GAIN = 1800.0
EOB_TRIM_S = 90.0
# g4 at 47.192 s was 0.809 m. The dat-file reference is 0.23 m, and the
# saturated shape loop walks the gap down toward that number. Hold the
# reference at the operating point so that voltage is not spent on the walk.
G4_HOLD_CM = 80.87
V_MAX_REF = 100.0
V_MAX_FLAT = 6000.0
V_MAX_RAMP_END_S = 55.0


def _read_start():
    raw = os.environ.get("CEDES_CS1_BURN_START_S", "").strip()
    if not raw:
        return REFERENCE_BURN_S
    return float(raw)


CS1_BURN_START_S = _read_start()


def burn_scheduled():
    """True when this process is not the 47.192 s reference latch."""
    return abs(CS1_BURN_START_S - REFERENCE_BURN_S) > 1.0e-6


def extension_gains(t_s):
    """``(vs_gain, z_gain, gap_shape, v_max)`` at time ``t_s``.

    At and before 47.192 s the numbers are the reference controller. The
    vertical and gap gains stay there: those channels are already on a
    rail after 47 s, and the shape trim is a voltage added outside them.
    The wrapper clip still rises from 100 V to the coil-table maximum
    between 47.192 s and 55 s so a coil command is not cut at 100 V.
    """
    if t_s <= REFERENCE_BURN_S + 1.0e-4:
        return (VS_GAIN_REF, Z_GAIN_REF, GAP_SHAPE_REF, V_MAX_REF)
    span = RAMP_END_S - REFERENCE_BURN_S
    x = (t_s - REFERENCE_BURN_S) / span
    if x > 1.0:
        x = 1.0
    yspan = V_MAX_RAMP_END_S - REFERENCE_BURN_S
    y = (t_s - REFERENCE_BURN_S) / yspan
    if y < 0.0:
        y = 0.0
    if y > 1.0:
        y = 1.0
    vs = VS_GAIN_REF + (VS_GAIN_FLAT - VS_GAIN_REF) * x
    z = Z_GAIN_REF + (Z_GAIN_FLAT - Z_GAIN_REF) * x
    gap = GAP_SHAPE_REF + (GAP_SHAPE_FLAT - GAP_SHAPE_REF) * x
    vmax = V_MAX_REF + (V_MAX_FLAT - V_MAX_REF) * y
    return (vs, z, gap, vmax)


def latch_cs1(S, M, tt, cs1_help):
    """Latch ``vic_005.tt_dw``. Reference path is the current threshold.

    A scheduled start latches on the first step whose ``tt`` has reached that
    time, with the same ``tt - 1 ms`` offset the current threshold uses.
    """
    if M.get("k_cs1", 0) != 0 or tt <= 0.0:
        return
    if not burn_scheduled():
        if cs1_help < M["cs1_eob"]:
            M["k_cs1"] = 1
            M["tt_eob"] = tt - 1.e-3
            S.vic_005.tt_dw = M["tt_eob"]
        return
    if tt + 1.0e-6 >= CS1_BURN_START_S * 1000.0:
        M["k_cs1"] = 1
        M["tt_eob"] = tt - 1.e-3
        S.vic_005.tt_dw = M["tt_eob"]


def apply_heating_after_burn(S, tt):
    """Call after ``shape_emo``.

    The reference cuts ``emoe`` 20 ms after ``tt_dw``. A scheduled burnout
    ramps auxiliary power to zero across the descent window instead: a 20 ms
    cut at 15 MA leaves kappa and Zmag with a beta step.
    """
    tt_dw = float(S.vic_005.tt_dw)
    if not burn_scheduled():
        if tt > tt_dw + float(S.vic_014.dt_term_h) + 20.0:
            S.en14.emoe = 0.0
        return
    if tt <= tt_dw:
        return
    frac = (tt - tt_dw) / (BURN_DESCENT_S * 1000.0)
    if frac < 0.0:
        frac = 0.0
    if frac > 1.0:
        frac = 1.0
    S.en14.emoe = float(S.en14.emoe) * (1.0 - frac)
    S.en14.emoq = float(S.en14.emoq) * (1.0 - frac)


def hold_density_flattop(S, M, tt):
    """Hold the 75 s density until the burnout law snapshots it.

    ``c_nd_c3`` and ``c_dens_c8`` are flat at 2.0 from 75 s to 85 s and then
    rise toward 4.5 at 95 s. The flattop keeps the value read at 75 s until
    ``vic_dens_dt`` has stored ``pcchp_help`` (the step that crosses
    ``tt_dw``). After that the existing 4 s law runs.
    """
    if not burn_scheduled():
        return
    if tt < RAMP_END_S * 1000.0:
        return
    if M.get("vic_dens_dt.key_gamma", 0) != 0:
        return
    if "flat_pd0_p" not in M:
        M["flat_pd0_p"] = float(S.c_imas2.pd0_p)
        M["flat_pt0_p"] = float(S.c_imas2.pt0_p)
    if tt < CS1_BURN_START_S * 1000.0 + float(S.ge2.tay):
        S.c_imas2.pd0_p = M["flat_pd0_p"]
        S.c_imas2.pt0_p = M["flat_pt0_p"]


def held_g4_cm(times_s, value):
    if not burn_scheduled() or times_s <= REFERENCE_BURN_S + 1.0e-4:
        return value
    return G4_HOLD_CM


def _clip(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def shape_voltage_trim(t_s, kappa, g1, v):
    """Add PF4 / PF2 voltage on a scheduled shot after 47.192 s.

    ``v`` is the controller output in V per turn. The default burn time
    returns it unchanged. PF4 is driven negative when kappa is below 1.77.
    Before 90 s it is not driven positive, because that request saturates
    PF4 at +3150 V and kappa falls through 1.77. PF5 takes the remaining
    elongation error while PF4 is on the negative rail. PF2 is driven
    positive when g1 is above its 47.192 s value. Every request is clipped
    to the coil table.
    """
    if not burn_scheduled() or t_s <= REFERENCE_BURN_S + 1.0e-4:
        return v
    k_err = ELONG_REF_FLAT - float(kappa)
    # Positive PF4 lowers kappa. Before 90 s, adding it while kappa is still
    # above 1.77 slams the coil to +3150 V and the elongation falls through
    # the target, so that request is left with the shape loop. Below 1.77,
    # and again after 90 s, PF4 is driven toward the rail that opposes the error.
    if k_err >= 0.0 or t_s >= EOB_TRIM_S:
        v[PF4_INDEX] = _clip(
            float(v[PF4_INDEX]) - PF4_KAPPA_GAIN * k_err,
            -PF4_V_PER_TURN, PF4_V_PER_TURN)
    v[PF2_INDEX] = _clip(
        float(v[PF2_INDEX]) + PF2_GAP_GAIN * (float(g1) - G1_HOLD_M) + PF2_KAPPA_GAIN * k_err,
        -PF2_V_PER_TURN, PF2_V_PER_TURN)
    # PF4 is on -3150 V whenever kappa is a few hundredths below 1.77, and
    # raising that gain does not move it further. PF5 is the coil that still
    # has room and whose positive voltage raises kappa.
    if k_err > 0.0:
        v[PF5_INDEX] = _clip(
            float(v[PF5_INDEX]) + PF5_KAPPA_GAIN * k_err,
            -PF5_V_PER_TURN, PF5_V_PER_TURN)
    # After 90 s, if kappa has gone past 1.77, PF4 is already on its positive
    # rail. CS3L and an extra negative PF2 are the coils that still move it
    # back. This block is off through the flattop.
    if t_s >= EOB_TRIM_S and float(kappa) > ELONG_REF_FLAT:
        excess = float(kappa) - ELONG_REF_FLAT
        v[CS3L_INDEX] = _clip(
            CS3L_V_PER_TURN * min(1.0, excess / EOB_CS3L_SPAN),
            -CS3L_V_PER_TURN, CS3L_V_PER_TURN)
        v[PF2_INDEX] = _clip(
            float(v[PF2_INDEX]) - EOB_PF2_GAIN * excess,
            -PF2_V_PER_TURN, PF2_V_PER_TURN)
    return v


def gate_cs1_current_latch(times_s, below_threshold):
    """Controller-side CS1 latch.

    ``times_s`` is ``B.Times`` (seconds). The reference path returns the
    current comparison unchanged. A scheduled start forces the latch off
    until the burnout time and on from then, so ``u_e`` does not ramp the
    current program down near 50 s.
    """
    if not burn_scheduled():
        return below_threshold
    if times_s * 1000.0 < CS1_BURN_START_S * 1000.0 - 0.5:
        return 0.0
    return 1.0
