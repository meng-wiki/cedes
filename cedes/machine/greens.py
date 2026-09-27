"""Filament Green's functions for ψ = R A_φ (SI, Wb/rad per ampere)."""

from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk

from cedes.constants import MU0, TWOPI

_MU0_2PI = MU0 / TWOPI
_EPS = 1.0e-30


def _k2(R, Z, Rc, Zc):
    den = (R + Rc) ** 2 + (Z - Zc) ** 2
    return np.clip(4.0 * R * Rc / np.maximum(den, _EPS), 0.0, 1.0 - 1e-16)


def greens_psi(R, Z, Rc, Zc):
    """ψ at (R, Z) due to a unit-current ring at (Rc, Zc)."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    Rc = np.asarray(Rc, dtype=np.float64)
    Zc = np.asarray(Zc, dtype=np.float64)
    k2 = _k2(R, Z, Rc, Zc)
    k = np.sqrt(np.maximum(k2, _EPS))
    K = ellipk(k2)
    E = ellipe(k2)
    return _MU0_2PI * np.sqrt(np.maximum(R * Rc, 0.0)) * ((2.0 - k2) * K - 2.0 * E) / k


def greens_br(R, Z, Rc, Zc):
    """Radial field of a unit-current ring."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    Rc = np.asarray(Rc, dtype=np.float64)
    Zc = np.asarray(Zc, dtype=np.float64)
    dz = Z - Zc
    a2 = (R + Rc) ** 2 + dz ** 2
    b2 = (R - Rc) ** 2 + dz ** 2
    k2 = _k2(R, Z, Rc, Zc)
    K = ellipk(k2)
    E = ellipe(k2)
    den = np.sqrt(np.maximum(a2, _EPS))
    return (_MU0_2PI * dz / (np.maximum(R, 1e-12) * den)
            * (-K + (R ** 2 + Rc ** 2 + dz ** 2) / np.maximum(b2, _EPS) * E))


def greens_bz(R, Z, Rc, Zc):
    """Vertical field of a unit-current ring."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    Rc = np.asarray(Rc, dtype=np.float64)
    Zc = np.asarray(Zc, dtype=np.float64)
    dz = Z - Zc
    a2 = (R + Rc) ** 2 + dz ** 2
    b2 = (R - Rc) ** 2 + dz ** 2
    k2 = _k2(R, Z, Rc, Zc)
    K = ellipk(k2)
    E = ellipe(k2)
    den = np.sqrt(np.maximum(a2, _EPS))
    return (_MU0_2PI / den
            * (K + (Rc ** 2 - R ** 2 - dz ** 2) / np.maximum(b2, _EPS) * E))


def self_inductance(R, dR, dZ):
    """Flux linkage of a thin ring with an equivalent circular section (H)."""
    R = np.asarray(R, dtype=np.float64)
    a_eff = np.sqrt(np.maximum(dR * dZ / np.pi, 1e-12))
    return MU0 * R * (np.log(8.0 * R / a_eff) - 1.75)


def greens_psi_safe(R, Z, Rc, Zc, dR=1e-3, dZ=1e-3):
    """Green's ψ, with the self-field replaced on coincident points."""
    G = greens_psi(R, Z, Rc, Zc)
    dist2 = (R - Rc) ** 2 + (Z - Zc) ** 2
    self_mask = dist2 < (0.25 * (dR ** 2 + dZ ** 2) + 1e-16)
    if np.any(self_mask):
        G = np.array(G, copy=True)
        G[self_mask] = self_inductance(
            np.broadcast_to(np.asarray(Rc, dtype=np.float64), G.shape)[self_mask],
            dR, dZ,
        ) / TWOPI
    return G
