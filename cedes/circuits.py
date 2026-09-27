"""Single-turn circuit quantities used by the implicit step."""

from __future__ import annotations

import numpy as np


def reduced_resistance(R_phys, turns) -> np.ndarray:
    """Physical ohms to the single-turn normalisation, R_1t = R_phys / N²."""
    R = np.asarray(R_phys, dtype=np.float64).copy()
    n = np.asarray(turns, dtype=np.float64)
    R[: n.size] = R[: n.size] / np.maximum(n, 1.0) ** 2
    return R


def reduced_voltage(v_phys: float, n_turns: float) -> float:
    """Physical volts to V_1t = V_phys / N."""
    return float(v_phys) / max(float(n_turns), 1.0)
