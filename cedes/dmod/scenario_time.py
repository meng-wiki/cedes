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
VS_GAIN_REF = 0.25
VS_GAIN_FLAT = 0.45
Z_GAIN_REF = 1300.0
Z_GAIN_FLAT = 2200.0
GAP_SHAPE_REF = 1.0
GAP_SHAPE_FLAT = 1.35
# Added to divertor u_c[0] as gain * (kappa - 1.77). The limiter uses the same
# sign with gain 5. 1.77 is elong_ref from 25 s through 100 s.
KAPPA_TRIM = 2.0
ELONG_REF_FLAT = 1.77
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

    At and before 47.192 s the numbers are the reference controller. From
    there to 75 s the vertical and gap weights rise linearly and then hold.
    The wrapper voltage clip rises from 100 V to the coil-table maximum
    between 47.192 s and 55 s.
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
