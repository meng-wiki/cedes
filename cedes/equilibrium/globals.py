"""Scalar equilibrium diagnostics."""

from __future__ import annotations

import numpy as np

from cedes.constants import MU0


def shape_of_lcfs(R, Z, R_A, Z_A):
    """Minor radius, elongation and triangularity of a closed (R, Z) curve."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    R_in = float(np.min(R))
    R_out = float(np.max(R))
    Z_min = float(np.min(Z))
    Z_max = float(np.max(Z))
    a = 0.5 * (R_out - R_in)
    R_geo = 0.5 * (R_in + R_out)
    kappa = (Z_max - Z_min) / max(R_out - R_in, 1e-8)
    Ru = float(R[np.argmax(Z)])
    Rl = float(R[np.argmin(Z)])
    delta_u = (R_geo - Ru) / max(a, 1e-8)
    delta_l = (R_geo - Rl) / max(a, 1e-8)
    return {
        "a": a, "R_geo": R_geo, "kappa": float(kappa),
        "delta_u": float(delta_u), "delta_l": float(delta_l),
        "R_in": R_in, "R_out": R_out, "Z_min": Z_min, "Z_max": Z_max,
        "Z_geo": 0.5 * (Z_min + Z_max),
    }


def beta_poloidal(p_avg: float, length: float, Ip: float) -> float:
    """β_p = 2 μ0 <p> L² / (μ0 Ip)²."""
    return 2.0 * MU0 * float(p_avg) * float(length) ** 2 / (MU0 * float(Ip)) ** 2


def internal_inductance(bp2_avg: float, bp2_integral: float, length: float,
                        Ip: float, R_A: float, R_geo: float) -> tuple[float, float, float]:
    """li_1 from the perimeter field, li_2 about the axis, li_3 about R_geo."""
    ba2 = (MU0 * abs(float(Ip)) / max(float(length), 1e-8)) ** 2
    li1 = float(bp2_avg) / max(ba2, 1e-18)
    den = (MU0 * float(Ip)) ** 2
    li2 = 2.0 * float(bp2_integral) / max(den * abs(float(R_A)), 1e-18)
    li3 = 2.0 * float(bp2_integral) / max(den * abs(float(R_geo)), 1e-18)
    return li1, li2, li3
