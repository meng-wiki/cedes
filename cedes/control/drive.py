"""Prescribe a coil voltage instead of the measured current.

The controller command is six supply voltages: CS, then the five poloidal pairs
PF1+PF2, PF3+PF4, PF5+PF6, PF7+PF8 and PF9+PF10. Both coils in a pair are
advanced with that one voltage. Circuits the caller does not name keep the
measured current. The vertical coil is not in this set: it already has its own
voltage law.
"""

from __future__ import annotations

import numpy as np

from cedes.circuits import reduced_voltage

# Supply order in the shot file and in ``Experiment.coils_at``: CS, then PS1–PS10.
# PS1–PS10 are the poloidal coils PF1–PF10.
COIL_NAMES = ("CS",) + tuple(f"PS{i}" for i in range(1, 11))
_NAME_TO_INDEX = {name: i for i, name in enumerate(COIL_NAMES)}
# One voltage for CS, then one shared voltage for each consecutive PF pair.
SUPPLY_NAMES = ("CS", "PF1+PF2", "PF3+PF4", "PF5+PF6", "PF7+PF8", "PF9+PF10")
SUPPLY_COILS = ((0,), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10))
N_SUPPLY = 6


def expand_supplies(voltage) -> dict[int, float]:
    """Map a length-6 supply command [V] onto the eleven coil indices.

    ``voltage[0]`` is CS. ``voltage[1:]`` are the five pairs; both coils in a
    pair receive that same physical voltage.
    """
    u = np.asarray(voltage, dtype=np.float64).reshape(-1)
    if u.size != N_SUPPLY:
        raise ValueError(f"supply voltage must have length {N_SUPPLY}, got {u.size}")
    if not np.all(np.isfinite(u)):
        raise ValueError("supply voltage must be finite")
    out = {}
    for volts, coils in zip(u, SUPPLY_COILS):
        for index in coils:
            out[index] = float(volts)
    return out


def parse_voltages(voltages, n_prescribed: int = 11) -> list[tuple[int, float]]:
    """Physical volts keyed by coil name or 0-based index. Empty means current drive."""
    if voltages is None or voltages == {}:
        return []
    if not isinstance(voltages, dict):
        raise TypeError(f"voltages must be a dict of coil → volts, got {type(voltages).__name__}")
    out = []
    seen = set()
    for key, value in voltages.items():
        if isinstance(key, str):
            name = key.strip().upper()
            if name not in _NAME_TO_INDEX:
                raise ValueError(f"unknown coil {key!r}; expected one of {COIL_NAMES}")
            index = _NAME_TO_INDEX[name]
        else:
            index = int(key)
        if index < 0 or index >= int(n_prescribed):
            raise ValueError(
                f"coil index {index} is outside the prescribed circuits 0..{int(n_prescribed) - 1}"
            )
        if index in seen:
            raise ValueError(f"coil {index} was given twice")
        seen.add(index)
        out.append((index, float(value)))
    return out


def apply_coil_voltages(I_prescribed, V_e, turns, n_e: int, n_prescribed: int, voltages):
    """Split prescribed circuits into current-driven and voltage-driven.

    Returns ``(known, unknown, I_known, V_e, volt_idx)``. ``known`` indexes the
    circuits whose current is still ``I_known``. ``volt_idx`` indexes the
    circuits whose physical voltage was written into ``V_e`` (single-turn
    normalisation). With no voltages this is the current-driven partition:
    ``known = 0 .. n_prescribed-1``.
    """
    I_full = np.asarray(I_prescribed, dtype=np.float64).ravel()
    if I_full.size != int(n_prescribed):
        raise ValueError(f"expected {n_prescribed} prescribed currents, got {I_full.size}")
    V = np.array(V_e, dtype=np.float64, copy=True)
    n_turns = np.asarray(turns, dtype=np.float64)
    pairs = parse_voltages(voltages, n_prescribed)
    if not pairs:
        known = np.arange(n_prescribed, dtype=np.int32)
        unknown = np.arange(n_prescribed, int(n_e), dtype=np.int32)
        return known, unknown, I_full.copy(), V, np.zeros(0, dtype=np.int32)
    driven = {}
    for index, volts in pairs:
        driven[index] = volts
        V[index] = reduced_voltage(volts, n_turns[index])
    volt_idx = np.array(sorted(driven), dtype=np.int32)
    known = np.array([i for i in range(int(n_prescribed)) if i not in driven], dtype=np.int32)
    unknown = np.concatenate([volt_idx, np.arange(int(n_prescribed), int(n_e), dtype=np.int32)])
    return known, unknown, I_full[known], V, volt_idx
