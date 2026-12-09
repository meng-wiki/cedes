"""Implicit voltage step for the coils, the vessel and the plasma.

The active-circuit state is ampere-turns. The voltage on the right-hand side
is volts per turn, because ``M`` is the single-turn flux linkage. Passive
conductors are shorted. The plasma equation is

    d/dt (L_p I_p + M_p · I) + R_p (I_p - I_bs) = 0.

``step_conductors``, ``step_with_plasma`` and ``step_prescribed_ip`` solve for
the coil currents. They do not read ``scr_data.dat``. ``--coil-drive scr`` uses
``step_conductors_prescribed`` and ``step_prescribed_coils``: the eleven active
currents are given, and VS3, the vessel and ``Ip`` stay unknown.
``--scr-breakdown-ip`` uses :func:`step_prescribed_coils_ip` from 1.098 s to
1.200 s, when both the eleven currents and ``Ip`` are given.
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


def _active_current(I_act_new, n_act: int) -> np.ndarray:
    got = np.asarray(I_act_new, dtype=np.float64).reshape(-1)
    if got.size != int(n_act):
        raise ValueError(f"I_act_new has {got.size} values, expected {int(n_act)}")
    return got


def step_conductors_prescribed(M: np.ndarray, resistance: np.ndarray, I: np.ndarray,
                               voltage: np.ndarray, dt: float, I_act_new,
                               n_act: int = 11) -> np.ndarray:
    """Vacuum step with the first ``n_act`` currents fixed.

    Passive rows keep the implicit Euler balance of :func:`step_conductors`.
    ``n_act=0`` is that function.
    """
    n_act = int(n_act)
    if n_act == 0:
        return step_conductors(M, resistance, I, voltage, dt)
    M = np.asarray(M, dtype=np.float64)
    resistance = np.asarray(resistance, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    n = int(I.size)
    if n_act < 0 or n_act > n:
        raise ValueError(f"n_act {n_act} is outside 0..{n}")
    I_act = _active_current(I_act_new, n_act)
    n_p = n - n_act
    i_new = np.empty(n, dtype=np.float64)
    i_new[:n_act] = I_act
    if n_p == 0:
        return i_new
    p = slice(n_act, n)
    rhs = (M @ I + float(dt) * voltage)[p] - M[p, :n_act] @ I_act
    A = M[p, p] + float(dt) * np.diag(resistance[p])
    i_new[p] = np.linalg.solve(A, rhs)
    return i_new


def step_prescribed_coils(M: np.ndarray, resistance: np.ndarray, I: np.ndarray,
                          voltage: np.ndarray, dt: float, mutual: np.ndarray,
                          inductance: float, resistance_p: float, Ip: float,
                          I_bootstrap: float, psi_c_old: np.ndarray,
                          psi_p_old: float, I_act_new,
                          n_act: int = 11) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Flux step with the first ``n_act`` currents fixed.

    Passive rows and the plasma row are the partitioned ``gen`` balance.
    Known coil columns move to the right-hand side. ``n_act=0`` is
    :func:`step_with_plasma`. The returned fluxes are rebuilt on every row.
    """
    n_act = int(n_act)
    if n_act == 0:
        return step_with_plasma(
            M, resistance, I, voltage, dt, mutual, inductance, resistance_p, Ip,
            I_bootstrap, psi_c_old, psi_p_old,
        )
    M = np.asarray(M, dtype=np.float64)
    resistance = np.asarray(resistance, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    mutual = np.asarray(mutual, dtype=np.float64)
    psi_c_old = np.asarray(psi_c_old, dtype=np.float64)
    n = int(M.shape[0])
    if n_act < 0 or n_act > n:
        raise ValueError(f"n_act {n_act} is outside 0..{n}")
    I_act = _active_current(I_act_new, n_act)
    p = slice(n_act, n)
    n_p = n - n_act
    A = np.zeros((n_p + 1, n_p + 1), dtype=np.float64)
    if n_p:
        A[:n_p, :n_p] = M[p, p] + float(dt) * np.diag(resistance[p])
        A[:n_p, n_p] = mutual[p]
        A[n_p, :n_p] = mutual[p]
    A[n_p, n_p] = float(inductance) + float(dt) * float(resistance_p)
    rhs = np.empty(n_p + 1, dtype=np.float64)
    coup_m = M[p, :n_act] @ I_act if n_p else np.zeros(0, dtype=np.float64)
    if n_p:
        rhs[:n_p] = psi_c_old[p] + float(dt) * voltage[p] - coup_m
    rhs[n_p] = (
        float(psi_p_old) + float(dt) * float(resistance_p) * float(I_bootstrap)
        - float(mutual[:n_act] @ I_act)
    )
    x = np.linalg.solve(A, rhs)
    i_new = np.empty(n, dtype=np.float64)
    i_new[:n_act] = I_act
    if n_p:
        i_new[p] = x[:n_p]
    ip_new = float(x[n_p])
    psi_c = M @ i_new + mutual * ip_new
    psi_p = float(inductance) * ip_new + float(mutual @ i_new)
    return i_new, ip_new, psi_c, psi_p


def step_prescribed_coils_ip(M, resistance, I, voltage, dt, mutual, inductance,
                             Ip_new, psi_c_old, I_act_new, n_act: int = 11):
    """Breakdown step with the first ``n_act`` currents and ``Ip`` both given.

    Only the passive rows are solved. ``n_act=0`` is :func:`step_prescribed_ip`.
    """
    n_act = int(n_act)
    if n_act == 0:
        return step_prescribed_ip(
            M, resistance, I, voltage, dt, mutual, inductance, Ip_new, psi_c_old,
        )
    M = np.asarray(M, dtype=np.float64)
    resistance = np.asarray(resistance, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    mutual = np.asarray(mutual, dtype=np.float64)
    psi_c_old = np.asarray(psi_c_old, dtype=np.float64)
    n = int(M.shape[0])
    if n_act < 0 or n_act > n:
        raise ValueError(f"n_act {n_act} is outside 0..{n}")
    I_act = _active_current(I_act_new, n_act)
    ip_new = float(Ip_new)
    p = slice(n_act, n)
    n_p = n - n_act
    i_new = np.empty(n, dtype=np.float64)
    i_new[:n_act] = I_act
    if n_p:
        A = M[p, p] + float(dt) * np.diag(resistance[p])
        rhs = (
            psi_c_old[p] + float(dt) * voltage[p]
            - M[p, :n_act] @ I_act - mutual[p] * ip_new
        )
        i_new[p] = np.linalg.solve(A, rhs)
    psi_c = M @ i_new + mutual * ip_new
    psi_p = float(inductance) * ip_new + float(mutual @ i_new)
    return i_new, ip_new, psi_c, psi_p


def flux_residual_passive(M, resistance, I, voltage, dt, mutual, inductance, resistance_p,
                          Ip, I_bootstrap, psi_c_old, psi_p_old, n_act: int = 11):
    """Passive-row and plasma residuals of :func:`flux_residual`. Active rows are dropped."""
    resid_c, resid_p = flux_residual(
        M, resistance, I, voltage, dt, mutual, inductance, resistance_p,
        Ip, I_bootstrap, psi_c_old, psi_p_old,
    )
    return np.asarray(resid_c, dtype=np.float64)[int(n_act):], float(resid_p)
