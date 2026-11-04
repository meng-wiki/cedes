"""Electron-cyclotron deposition and current drive.

A beam box (R, Z, ΔR, ΔZ) is mapped onto ρ. The power is a Gaussian about the
centre of that ρ interval, with a floor on the width. The driven current is
η_cd × P and enters the current diffusion as a non-inductive source. 15MA_40ka
leaves this off in the two-dimensional stage.
"""

from __future__ import annotations

import numpy as np


def rho_interval(rho_of_box: np.ndarray) -> tuple[float, float]:
    r = np.asarray(rho_of_box, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0, 0.0
    return float(np.min(r)), float(np.max(r))


def gaussian_deposition(rho, centre: float, half_width: float, del_ech0: float, power_W: float, dV) -> np.ndarray:
    """W/m^3. The Gaussian is normalised to ``power_W`` on the plasma volume."""
    rho = np.asarray(rho, dtype=np.float64)
    width = max(float(half_width), float(del_ech0), 1.0e-3)
    shape = np.exp(-0.5 * ((rho - float(centre)) / width) ** 2)
    dV = np.asarray(dV, dtype=np.float64)
    w = shape[:-1] if shape.size == dV.size + 1 else shape
    total = float(np.sum(w * dV[: w.size]))
    q = np.zeros(shape.size)
    if total <= 0.0 or power_W == 0.0:
        return q
    q_cell = float(power_W) * w / total
    if shape.size == dV.size + 1:
        q[:-1] = q_cell
    else:
        q = q_cell
    return q


def driven_current(power_W: float, eta_A_per_W: float) -> float:
    """Amperes. ``eta`` is the configured current-drive efficiency."""
    return float(power_W) * float(eta_A_per_W)


def current_shape(rho, centre: float, half_width: float, del_ech0: float, current_A: float) -> np.ndarray:
    """Enclosed-current-style density of the driven current, amperes per unit ρ, summing to ``current_A``."""
    rho = np.asarray(rho, dtype=np.float64)
    width = max(float(half_width), float(del_ech0), 1.0e-3)
    shape = np.exp(-0.5 * ((rho - float(centre)) / width) ** 2)
    h = float(rho[1] - rho[0]) if rho.size > 1 else 1.0
    total = float(np.sum(shape) * h)
    if total <= 0.0:
        return np.zeros_like(rho)
    return shape * (float(current_A) / total)
