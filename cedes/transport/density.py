"""Programmed density and helium ash.

Each step rescales n_D and n_T so their volume averages equal the scenario
waveforms. A change of plasma volume conserves particles first, then the
average is imposed. A zero target clears that species. Helium ash is the
implicit balance of the fusion source against τ_α = 3 τ_E / (1 − 0.8 ρ^2).
"""

from __future__ import annotations

import numpy as np

from cedes.transport.sources import reactivity_bosch_hale


def parabolic(rho, edge_frac: float = 0.2, exponent: float = 1.0) -> np.ndarray:
    rho = np.asarray(rho, dtype=np.float64)
    core = np.maximum(1.0 - rho ** 2, 0.0) ** float(exponent)
    return float(edge_frac) + (1.0 - float(edge_frac)) * core


def _dV(V) -> np.ndarray:
    return np.diff(np.asarray(V, dtype=np.float64), prepend=0.0)


def volume_average(n, V) -> float:
    dV = _dV(V)
    n = np.asarray(n, dtype=np.float64)
    return float(np.sum(n * dV) / max(float(np.sum(dV)), 1.0e-30))


def conserve_then_scale(n, V, V_prev, target) -> np.ndarray:
    """Particle-conserving rescale onto ``V``, then set the volume average to ``target``."""
    n = np.asarray(n, dtype=np.float64).copy()
    if target is None or not np.isfinite(target):
        return n
    if float(target) <= 0.0:
        return np.zeros_like(n)
    if V_prev is not None and np.asarray(V_prev).size == n.size:
        old = volume_average(n, V_prev) * float(np.sum(_dV(V_prev)))
        new = volume_average(n, V) * float(np.sum(_dV(V)))
        if new > 0.0:
            n *= old / new
    avg = volume_average(n, V)
    if avg <= 0.0:
        n = parabolic(np.linspace(0.0, 1.0, n.size))
        avg = volume_average(n, V)
    return n * (float(target) / max(avg, 1.0e-30))


def ash_step(n_alpha, n_d, n_t, Ti, rho, tau_E: float, dt: float) -> np.ndarray:
    """Implicit helium update. ``tau_E`` and ``dt`` are in seconds."""
    n = np.asarray(n_alpha, dtype=np.float64)
    S = reactivity_bosch_hale(Ti) * np.asarray(n_d) * np.asarray(n_t)
    rho = np.asarray(rho, dtype=np.float64)
    tau = 3.0 * max(float(tau_E), 1.0e-4) / np.maximum(1.0 - 0.8 * rho ** 2, 0.05)
    dt = max(float(dt), 0.0)
    return (S * dt + n) / (1.0 + dt / tau)


def initial_profiles(rho, n_d_avg: float, n_t_avg: float, V, edge_frac: float = 0.2, exponent: float = 1.0):
    shape = parabolic(rho, edge_frac, exponent)
    # shape's average is not 1; scale each species onto its target.
    n_d = conserve_then_scale(shape, V, None, n_d_avg)
    n_t = conserve_then_scale(shape, V, None, n_t_avg)
    n_a = np.zeros_like(shape)
    return n_d, n_t, n_a
