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
                     I_bootstrap: float, psi_c_old: np.ndarray,
                     psi_p_old: float) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Flux-conserving step, the same balance as DINA ``gen``.

    ``psi_c_old`` and ``psi_p_old`` are the conductor and plasma fluxes at
    the end of the previous step. The left-hand side uses this iteration's
    ``mutual`` and ``inductance``. The new fluxes are returned for the next step.
    """
    n = int(I.size)
    mutual = np.asarray(mutual, dtype=np.float64)
    A = np.zeros((n + 1, n + 1), dtype=np.float64)
    A[:n, :n] = M + float(dt) * np.diag(resistance)
    A[:n, n] = mutual
    A[n, :n] = mutual
    A[n, n] = float(inductance) + float(dt) * float(resistance_p)
    rhs = np.empty(n + 1, dtype=np.float64)
    rhs[:n] = np.asarray(psi_c_old, dtype=np.float64) + float(dt) * voltage
    rhs[n] = float(psi_p_old) + float(dt) * float(resistance_p) * float(I_bootstrap)
    x = np.linalg.solve(A, rhs)
    i_new = x[:n]
    ip_new = float(x[n])
    psi_c = M @ i_new + mutual * ip_new
    psi_p = float(inductance) * ip_new + float(mutual @ i_new)
    return i_new, ip_new, psi_c, psi_p


def step_prescribed_ip(M: np.ndarray, resistance: np.ndarray, I: np.ndarray,
                       voltage: np.ndarray, dt: float, mutual: np.ndarray,
                       inductance: float, Ip_new: float,
                       psi_c_old: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    """上游 1.100–1.202 s 的 ``tpl`` 是给定的（``n_matlab_kav.f:514, 692``），线圈照样由电路解。"""
    mutual = np.asarray(mutual, dtype=np.float64)
    ip_new = float(Ip_new)
    A = M + float(dt) * np.diag(resistance)
    rhs = np.asarray(psi_c_old, dtype=np.float64) + float(dt) * voltage - mutual * ip_new
    i_new = np.linalg.solve(A, rhs)
    psi_c = M @ i_new + mutual * ip_new
    psi_p = float(inductance) * ip_new + float(mutual @ i_new)
    return i_new, ip_new, psi_c, psi_p


def flux_residual(M, resistance, I, voltage, dt, mutual, inductance, resistance_p,
                  Ip, I_bootstrap, psi_c_old, psi_p_old):
    """How far the discrete circuit misses the stored flux. Zero when the step is exact."""
    I = np.asarray(I, dtype=np.float64)
    mutual = np.asarray(mutual, dtype=np.float64)
    psi_c = M @ I + mutual * float(Ip)
    resid_c = psi_c - np.asarray(psi_c_old, dtype=np.float64) - float(dt) * (
        np.asarray(voltage, dtype=np.float64) - np.asarray(resistance, dtype=np.float64) * I
    )
    psi_p = float(inductance) * float(Ip) + float(mutual @ I)
    resid_p = psi_p - float(psi_p_old) - float(dt) * float(resistance_p) * (
        float(I_bootstrap) - float(Ip)
    )
    return resid_c, float(resid_p)
