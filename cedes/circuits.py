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


def _turn_vector(n_row: int, turns) -> np.ndarray:
    """Absolute turns for each row. Conductors past ``turns`` are single-turn."""
    n = np.ones(int(n_row), dtype=np.float64)
    nt = np.abs(np.asarray(turns, dtype=np.float64).ravel())
    n[: min(nt.size, n.size)] = np.maximum(nt[: n.size], 1.0)
    return n


def reduced_inductance(M, turns) -> np.ndarray:
    """Winding inductance to the single-turn matrix, M_1t[i,j] = M[i,j] / (N_i N_j)."""
    M = np.array(M, dtype=np.float64, copy=True)
    n = _turn_vector(M.shape[0], turns)
    M /= n[:, None] * n[None, :]
    return M


def reduced_plasma_mutual(Mey, turns) -> np.ndarray:
    """Winding-to-plasma mutual, one factor of N on the conductor row."""
    Mey = np.array(Mey, dtype=np.float64, copy=True)
    n = _turn_vector(Mey.shape[0], turns)
    Mey /= n[:, None]
    return Mey
