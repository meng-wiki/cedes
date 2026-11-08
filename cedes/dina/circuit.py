"""Implicit voltage step for the coils, the vessel and the plasma.

The active-circuit state is ampere-turns. The voltage on the right-hand side
is volts per turn, because ``M`` is the single-turn flux linkage. Passive
conductors are shorted. The plasma equation is

    d/dt (L_p I_p + M_p · I) + R_p (I_p - I_bs) = 0.

Coil currents are the unknowns. They are not replaced by ``scr_data.dat``.
"""

from __future__ import annotations

import numpy as np


def step_conductors(M: np.ndarray, resistance: np.ndarray, I: np.ndarray,
                    voltage: np.ndarray, dt: float) -> np.ndarray:
    """No plasma. Implicit Euler, ``voltage`` is zero on passive rows."""
    A = M + float(dt) * np.diag(resistance)
    rhs = M @ I + float(dt) * voltage
    return np.linalg.solve(A, rhs)


def step_with_plasma(M: np.ndarray, resistance: np.ndarray, I: np.ndarray,
                     voltage: np.ndarray, dt: float, mutual: np.ndarray,
                     inductance: float, resistance_p: float, Ip: float,
                     I_bootstrap: float) -> tuple[np.ndarray, float]:
    """Coils, vessel and plasma together. ``I_bootstrap`` is explicit."""
    n = I.size
    A = np.zeros((n + 1, n + 1), dtype=np.float64)
    A[:n, :n] = M + float(dt) * np.diag(resistance)
    A[:n, n] = mutual
    A[n, :n] = mutual
    A[n, n] = float(inductance) + float(dt) * float(resistance_p)
    A.flat[:: n + 2] += 1.0e-12
    rhs = np.zeros(n + 1, dtype=np.float64)
    rhs[:n] = M @ I + mutual * float(Ip) + float(dt) * voltage
    rhs[n] = float(mutual @ I) + float(inductance) * float(Ip) + float(dt) * float(resistance_p) * float(I_bootstrap)
    x = np.linalg.solve(A, rhs)
    return x[:n], float(x[n])
