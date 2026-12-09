"""Global scalars: confinement scalings, fusion gain, β_N, inductance, resistance.

These are diagnostics. They are not fed back into the equilibrium except where
the H-mode threshold reads P_sep, and that path uses the powers directly.
"""

from __future__ import annotations

import math

import numpy as np

from cedes.constants import E_CHARGE, MU0


def thermal_energy(ne, Te, ni, Ti, dV) -> float:
    dV = np.asarray(dV, dtype=np.float64)
    n = min(len(ne), len(dV))
    return 1.5 * E_CHARGE * float(np.sum((np.asarray(ne)[:n] * np.asarray(Te)[:n]
                                          + np.asarray(ni)[:n] * np.asarray(Ti)[:n]) * dV[:n]))


def tau_e(W, P) -> float:
    return float(W) / max(float(P), 1.0)


def ipb98y2(Ip_A, B_T, n19, P_MW, R, a, kappa, M=2.5) -> float:
    """IPB98(y,2), seconds. Ip in the formula is MA, P is MW, n is 10^19 m^-3."""
    ip = max(abs(float(Ip_A)) / 1e6, 1e-6)
    return (
        0.0562 * ip ** 0.93 * abs(float(B_T)) ** 0.15 * max(float(n19), 1e-6) ** 0.41
        * max(float(P_MW), 1e-6) ** -0.69 * float(R) ** 1.97 * float(kappa) ** 0.78
        * (float(a) / float(R)) ** 0.58 * float(M) ** 0.19
    )


def iter89p(Ip_A, B_T, n19, P_MW, R, a, kappa, M=2.5) -> float:
    ip = max(abs(float(Ip_A)) / 1e6, 1e-6)
    return (
        0.048 * M ** 0.5 * ip ** 0.85 * float(R) ** 1.2 * float(a) ** 0.3
        * float(kappa) ** 0.5 * max(float(n19), 1e-6) ** 0.1
        * abs(float(B_T)) ** 0.2 * max(float(P_MW), 1e-6) ** -0.5
    )


def iter95l(Ip_A, B_T, n19, P_MW, R, a, kappa, M=2.5) -> float:
    ip = max(abs(float(Ip_A)) / 1e6, 1e-6)
    return (
        0.023 * ip ** 0.96 * abs(float(B_T)) ** 0.03 * max(float(n19), 1e-6) ** 0.40
        * max(float(P_MW), 1e-6) ** -0.73 * float(R) ** 1.83 * float(kappa) ** 0.64
        * (float(a) / float(R)) ** -0.06 * M ** 0.20
    )


def neo_alcator(n19, R, a, q_cyl) -> float:
    return 0.07 * max(float(n19), 1e-6) * float(a) * float(R) ** 2 * float(q_cyl)


def goldston(Ip_A, P_MW, R, a, kappa) -> float:
    ip = max(abs(float(Ip_A)) / 1e6, 1e-6)
    return 0.037 * ip * float(R) ** 1.75 * float(a) ** -0.37 * float(kappa) ** 0.5 * max(float(P_MW), 1e-6) ** -0.5


def lackner_gottardi(Ip_A, n19, P_MW, R, a, q) -> float:
    ip = max(abs(float(Ip_A)) / 1e6, 1e-6)
    return 0.12 * ip ** 0.5 * float(R) ** 1.8 * float(a) ** 0.4 * max(float(n19), 1e-6) ** 0.6 * max(float(q), 0.5) * max(float(P_MW), 1e-6) ** -0.5


def beta_n(beta_tor, a, B_T, Ip_A) -> float:
    """β_N = β_t (%) a B / I_MA."""
    ip = max(abs(float(Ip_A)) / 1e6, 1e-6)
    return 100.0 * float(beta_tor) * float(a) * abs(float(B_T)) / ip


def beta_toroidal(W, volume, B_T) -> float:
    """2 μ0 <p> / B^2 with <p> = (2/3) W / V for a thermal plasma (p = (2/3) * (3/2 p) = W/V * 2/3)."""
    p = (2.0 / 3.0) * float(W) / max(float(volume), 1e-12)
    return 2.0 * MU0 * p / max(float(B_T) ** 2, 1e-12)


def greenwald_fraction(n_m3, Ip_A, a) -> float:
    n_g = float(abs(Ip_A)) / 1e6 / (math.pi * max(float(a), 1e-3) ** 2) * 1.0e20
    return float(n_m3) / max(n_g, 1.0)


def fusion_gain(p_fus, p_aux) -> float:
    return float(p_fus) / max(float(p_aux), 1.0)


def plasma_resistance(v_loop, Ip) -> float:
    return float(v_loop) / max(abs(float(Ip)), 1.0)


def ejima(flux_Wb, R, Ip) -> float:
    """C_ejima = ΔΨ / (μ0 R Ip)."""
    return float(flux_Wb) / max(MU0 * float(R) * abs(float(Ip)), 1e-12)
