"""Fixed-shape plasma current on the grid: Gaussian ring current, its flux and couplings.

Before closed flux surfaces exist the plasma is represented by a toroidal
current of fixed shape, j_φ ∝ exp(-((R-R0)² + (Z-Z0)²) / 2σ²) inside the
limiter, scaled to a total current I_p. It couples to the conductors through
``M_ey`` (mutual inductance per unit current on each interior grid node).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from cedes.constants import MU0, TWOPI

RP_VALID = (0.45, 0.9)
Z_VALID = 0.15


@dataclass(frozen=True)
class SeedShape:
    R0: float = 0.6
    Z0: float = 0.0
    sigma: float = 0.12


def seed_weights(tables, shape: SeedShape) -> np.ndarray:
    """Interior-node current fractions (sum 1), zero outside the limiter."""
    RR = np.asarray(tables.RR)[1:-1, 1:-1]
    ZZ = np.asarray(tables.ZZ)[1:-1, 1:-1]
    inside = np.asarray(tables.inside_limiter)[1:-1, 1:-1] > 0.5
    w = np.exp(-((RR - shape.R0) ** 2 + (ZZ - shape.Z0) ** 2) / (2.0 * shape.sigma ** 2)) * inside
    s = float(w.sum())
    if s <= 0.0:
        raise ValueError(f"seed shape {shape} has no weight inside the limiter")
    return (w / s).ravel()


def seed_current(tables, shape: SeedShape, Ip: float) -> np.ndarray:
    """Grid-node currents I_y [A] (interior nodes, flattened) of a seed carrying ``Ip``."""
    return float(Ip) * seed_weights(tables, shape)


def mutual_with_conductors(tables, shape: SeedShape) -> np.ndarray:
    """M_ep [H]: flux linkage of each conductor per ampere of seed current."""
    return np.asarray(tables.M_ey) @ seed_weights(tables, shape)


def plasma_flux(tables, solver, Iy) -> np.ndarray:
    """ψ_pl on the whole grid from interior node currents, free-space boundary values."""
    Iy = jnp.asarray(Iy)
    nRi, nZi = int(solver.nR) - 2, int(solver.nZ) - 2
    j_int = (Iy / (float(tables.dR) * float(tables.dZ))).reshape((nRi, nZi))
    psi_b = jnp.asarray(tables.G_bnd) @ Iy
    edges = jnp.zeros((solver.nR, solver.nZ)).at[tables.bnd_iR, tables.bnd_iZ].set(psi_b)
    psi_int = solver.solve_dirichlet(solver.rhs_from_current(j_int), edges)
    return np.asarray(solver.assemble(psi_int, edges))


def self_inductance(tables, solver, shape: SeedShape) -> float:
    """L_p = 2π Σ_y w_y ψ_pl,y / I_p for a unit seed current [H]."""
    w = seed_weights(tables, shape)
    psi = plasma_flux(tables, solver, w)
    return float(TWOPI * np.dot(w, psi[1:-1, 1:-1].ravel()))


def shafranov_bv(Ip: float, R0: float, a: float, beta_p: float, li: float) -> float:
    """Vertical field for radial force balance of a large-aspect-ratio ring [T]."""
    return MU0 * float(Ip) / (4.0 * np.pi * R0) * (np.log(8.0 * R0 / a) + beta_p + 0.5 * li - 1.5)


def rp_valid(Rp, Z) -> np.ndarray:
    """RP and Z_EXP are trusted only inside the plasma region (early samples read 0 or the wall)."""
    Rp = np.asarray(Rp, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    return (Rp > RP_VALID[0]) & (Rp < RP_VALID[1]) & (np.abs(Z) < Z_VALID)


def seed_centre(experiment, t_ms, default=(0.6, 0.0), hold_ms: float = 3.0,
                use_measured: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Seed centre (R0, Z0) on ``t_ms``: measured RP/Z once valid for ``hold_ms``, else ``default``.

    After the first valid stretch the last valid value is held through
    later invalid samples, so the shape does not jump back to the default.
    """
    t = np.asarray(t_ms, dtype=np.float64)
    R0 = np.full(t.shape, float(default[0]))
    Z0 = np.full(t.shape, float(default[1]))
    if not use_measured:
        return R0, Z0
    Rp = np.interp(t, experiment.t_ms, experiment.Rp)
    Zp = np.interp(t, experiment.t_ms, experiment.Z)
    ok = rp_valid(Rp, Zp)
    start = None
    last = None
    for i in range(t.size):
        if not ok[i]:
            start = None
        elif start is None:
            start = t[i]
        if start is not None and t[i] - start >= hold_ms - 1e-9:
            last = (Rp[i], Zp[i])
        if last is not None:
            R0[i], Z0[i] = last
    return R0, Z0
