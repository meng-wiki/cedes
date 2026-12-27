"""Electron deposition schedule: constant or step-hold time series (numpy-only).

The three electron-deposition knobs — ``center``, ``radius``, ``power_MW`` — can
be a single constant (the previous behaviour) or a step-hold (previous/floor)
time series.  This module is kept free of numba/jax so the schedule logic is
unit-testable on the Windows numpy-only harness; ``m10_equil2`` imports it and
keeps its own ``electron_band`` / ``set_electron_deposition`` API.

Step-hold semantics (W152 spec):

* ``t < time_s[0]``                 -> ``value[0]``
* ``time_s[i] <= t < time_s[i+1]``  -> ``value[i]``
* ``t >= time_s[-1]``               -> ``value[-1]``

``time_s`` is given in seconds and stored in milliseconds (the solver clock
``S.ge2.tt`` is milliseconds).
"""
from __future__ import annotations

import numpy as np

DEFAULT_CENTER = 0.0
DEFAULT_RADIUS = 0.33333


def _power_or_none(value):
    """Normalise a power entry: None/"" keeps the emo.dat table, a number is constant MW."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    return float(value)


class Deposition:
    """Step-hold schedule of ``(center, radius, power_MW)``.

    ``time_ms is None`` marks a constant schedule; otherwise it is a strictly
    ascending ``float64`` 1-D array (milliseconds) and ``center``/``radius``/
    ``power`` are equal-length lists (``power`` entries may be ``None``).
    """

    __slots__ = ("time_ms", "center", "radius", "power")

    def __init__(self, time_ms, center, radius, power):
        self.time_ms = time_ms
        self.center = center
        self.radius = radius
        self.power = power

    # -- constructors -------------------------------------------------
    @classmethod
    def constant(cls, center=DEFAULT_CENTER, radius=DEFAULT_RADIUS, power=None):
        """A single constant (the three scalar yaml keys map here)."""
        return cls(None, float(center), float(radius), _power_or_none(power))

    @classmethod
    def from_table(cls, time_s, center, radius, power):
        """Build a step-hold schedule from four equal-length columns (``time_s`` in s)."""
        n = len(time_s)
        if n == 0:
            raise ValueError("electron_deposition.time_s must not be empty")
        if not (len(center) == len(radius) == len(power) == n):
            raise ValueError(
                "electron_deposition columns must be equal length: "
                f"time_s={n} center={len(center)} radius={len(radius)} power_MW={len(power)}"
            )
        time_ms = np.asarray([float(x) for x in time_s], dtype=np.float64) * 1000.0
        if np.any(np.diff(time_ms) <= 0.0):
            raise ValueError(
                "electron_deposition.time_s must be strictly increasing (seconds)"
            )
        return cls(
            time_ms,
            [float(x) for x in center],
            [float(x) for x in radius],
            [_power_or_none(p) for p in power],
        )

    # -- lookup -------------------------------------------------------
    def at(self, tt_ms):
        """``(center, radius, power)`` at ``tt_ms`` (ms) under step-hold."""
        if self.time_ms is None:
            return self.center, self.radius, self.power
        i = int(np.searchsorted(self.time_ms, float(tt_ms), side="right")) - 1
        if i < 0:
            i = 0
        return self.center[i], self.radius[i], self.power[i]

    def band(self, tt_ms=None):
        """``[center-radius, center+radius]`` clamped to ``[0, 1]``."""
        if tt_ms is None:
            tt_ms = self.time_ms[0] if self.time_ms is not None else 0.0
        c, r, _p = self.at(tt_ms)
        lo = float(c) - float(r)
        hi = float(c) + float(r)
        return (0.0 if lo < 0.0 else lo), (1.0 if hi > 1.0 else hi)

    # -- introspection -------------------------------------------------
    @property
    def n_segments(self):
        """Number of step-hold segments (1 for a constant)."""
        return 1 if self.time_ms is None else len(self.time_ms)

    @property
    def is_constant(self):
        return self.time_ms is None
