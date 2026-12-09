"""Electromagnetic forces on the coil filaments.

F_R = 2π R I B_Z and F_Z = −2π R I B_R. The field is the total field with the
filament's own singular self-field removed, which for a pair of filaments is
just the field of the other one.
"""

from __future__ import annotations

import numpy as np

from cedes.constants import MU0
from cedes.machine.greens import greens_br, greens_bz


def filament_force(R1, Z1, I1, R2, Z2, I2) -> tuple[float, float]:
    """Force on filament 1 due to filament 2, newtons."""
    br = float(greens_br(np.array([R1]), np.array([Z1]), np.array([R2]), np.array([Z2]))[0]) * float(I2)
    bz = float(greens_bz(np.array([R1]), np.array([Z1]), np.array([R2]), np.array([Z2]))[0]) * float(I2)
    Fr = 2.0 * np.pi * float(R1) * float(I1) * bz
    # Axial force equals I1 I2 ∂M/∂Z. B_R from the Green's function already
    # carries the sign of (Z - Zc), so there is no extra minus.
    Fz = 2.0 * np.pi * float(R1) * float(I1) * br
    return float(Fr), float(Fz)


def coaxial_force_analytic(R, Z, I1, I2) -> float:
    """Axial force on loop 1 from a coaxial loop of the same radius, newtons.

    M is the elliptic-integral mutual inductance. F_Z = I1 I2 ∂M/∂Z, with the
    derivative taken numerically on that closed form so the test is independent
    of the Green's function.
    """
    from scipy.special import ellipe, ellipk

    def mutual(z):
        d = float(z)
        k2 = (4.0 * R * R) / ((2.0 * R) ** 2 + d * d)
        k2 = min(max(k2, 1.0e-12), 1.0 - 1.0e-12)
        k = np.sqrt(k2)
        K = ellipk(k2)
        E = ellipe(k2)
        return MU0 * R * ((2.0 / k - k) * K - 2.0 / k * E)

    dz = 1.0e-5
    dM = (mutual(Z + dz) - mutual(Z - dz)) / (2.0 * dz)
    return float(I1) * float(I2) * float(dM)


def coil_forces(machine, I_circ, BR_plasma=None, BZ_plasma=None) -> list[dict]:
    """Net force on each coil. Plasma field, if given, is sampled at the coil centre."""
    out = []
    I_circ = np.asarray(I_circ, dtype=np.float64)
    for coil in machine.coils:
        w = float(coil.turns_signed) / max(len(coil.R_fil), 1)
        I_fil = w * I_circ[coil.circuit - 1]
        Fr = 0.0
        Fz = 0.0
        for i, (r, z) in enumerate(zip(coil.R_fil, coil.Z_fil)):
            br = 0.0
            bz = 0.0
            for other in machine.coils:
                wo = float(other.turns_signed) / max(len(other.R_fil), 1)
                Io = wo * I_circ[other.circuit - 1]
                # Drop the singular self term of this filament.
                mask = (other is not coil) | (np.arange(len(other.R_fil)) != i)
                if other is coil:
                    sel = np.arange(len(other.R_fil)) != i
                else:
                    sel = np.ones(len(other.R_fil), dtype=bool)
                if not np.any(sel):
                    continue
                br += float(np.sum(greens_br(r, z, other.R_fil[sel], other.Z_fil[sel]) * Io))
                bz += float(np.sum(greens_bz(r, z, other.R_fil[sel], other.Z_fil[sel]) * Io))
            if BR_plasma is not None:
                br += float(BR_plasma)
                bz += float(BZ_plasma)
            Fr += 2.0 * np.pi * float(r) * I_fil * bz
            Fz += -2.0 * np.pi * float(r) * I_fil * br
        out.append({"name": coil.name, "F_R": Fr, "F_Z": Fz, "circuit": coil.circuit})
    return out


def cs_separation(forces: list[dict]) -> dict:
    """Axial force trying to separate the upper and lower central-solenoid segments."""
    groups = {}
    for f in forces:
        groups.setdefault(f["circuit"], 0.0)
        groups[f["circuit"]] += f["F_Z"]
    return {k: v for k, v in groups.items()}
