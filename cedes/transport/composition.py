"""Impurity fractions, electron density and Z_eff(ρ) for one profile.

Fractions in the gamma files are relative to n_D + n_T. Beryllium uses
``gamma_z`` below 1.5 MA and ``gamma_z1`` above it. Helium is the evolved
ash density, not a gamma fraction. Charge states come from the coronal tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.transport.atomic import coronal_profile

# gamma file, atomic number, label
SPECIES = (
    ("He", 2, None),
    ("Be", 4, "be"),
    ("W", 74, "w"),
    ("Ar", 18, "ar"),
    ("Ne", 10, "ne"),
)


@dataclass
class Composition:
    ne: np.ndarray
    ni: np.ndarray
    zeff: np.ndarray
    n: dict
    Z: dict
    Z2: dict
    rad: dict
    sigma_z: np.ndarray


_A = {"He": 4.0, "Be": 9.01, "W": 183.8, "Ar": 39.95, "Ne": 20.18, "D": 2.0, "T": 3.0}


def _safe_div(num, den):
    out = np.zeros_like(np.asarray(num, dtype=np.float64))
    den = np.asarray(den, dtype=np.float64)
    ok = den > 0.0
    out[ok] = np.asarray(num, dtype=np.float64)[ok] / den[ok]
    return out


def compose(n_d, n_t, n_alpha, fractions: dict[str, float], Te, imp_dir, ip_abs: float) -> Composition:
    """``fractions`` keys are ``be_low``, ``be_high``, ``w``, ``ar``, ``ne`` (dimensionless)."""
    n_d = np.asarray(n_d, dtype=np.float64)
    n_t = np.asarray(n_t, dtype=np.float64)
    n_a = np.asarray(n_alpha, dtype=np.float64)
    Te = np.asarray(Te, dtype=np.float64)
    fuel = n_d + n_t
    be_key = "be_low" if abs(float(ip_abs)) < 1.5e6 else "be_high"
    n = {
        "D": n_d,
        "T": n_t,
        "He": n_a,
        "Be": float(fractions.get(be_key, 0.0)) * fuel,
        "W": float(fractions.get("w", 0.0)) * fuel,
        "Ar": float(fractions.get("ar", 0.0)) * fuel,
        "Ne": float(fractions.get("ne", 0.0)) * fuel,
    }
    Z = {}
    Z2 = {}
    rad = {}
    znum = {"He": 2, "Be": 4, "W": 74, "Ar": 18, "Ne": 10}
    for name, z in znum.items():
        path = Path_of(imp_dir, z)
        zm, z2, rd = coronal_profile(path, np.maximum(Te, 1.0))
        Z[name] = zm
        Z2[name] = z2
        rad[name] = rd
    ne = n_d + n_t + Z["He"] * n["He"]
    num = n_d + n_t + Z2["He"] * n["He"]
    for name in ("Be", "W", "Ar", "Ne"):
        ne = ne + Z[name] * n[name]
        num = num + Z2[name] * n[name]
    ne = np.maximum(ne, 1.0)
    zeff = num / ne
    ni = n_d + n_t + n["He"] + n["Be"] + n["W"] + n["Ar"] + n["Ne"]
    # Σ n_s Z_s^2 / (A_s n_e), the exchange weight. Fuel is counted as charge 1.
    sigma = n_d / (_A["D"] * ne) + n_t / (_A["T"] * ne)
    for name in ("He", "Be", "W", "Ar", "Ne"):
        sigma = sigma + n[name] * Z2[name] / (_A[name] * ne)
    return Composition(ne=ne, ni=ni, zeff=zeff, n=n, Z=Z, Z2=Z2, rad=rad, sigma_z=sigma)


def Path_of(imp_dir, z: int) -> str:
    from pathlib import Path
    return str(Path(imp_dir) / f"sp{int(z)}.dat")


def quasineutral_error(comp: Composition) -> np.ndarray:
    """n_e − Σ n_s <Z>_s. Zero by construction, up to roundoff."""
    charge = comp.n["D"] + comp.n["T"]
    for name in ("He", "Be", "W", "Ar", "Ne"):
        charge = charge + comp.Z[name] * comp.n[name]
    return _safe_div(comp.ne - charge, comp.ne)
