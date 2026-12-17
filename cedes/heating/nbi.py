"""1 MeV single-beamline NBI deposition (parametrised), SI units, no DINA dependency.

Physical model per ``docs/source_term_spec.md`` §1 (heating + slowing-down split)
and §2 (NBCD), formulas mirroring ``cedes/dmod/m7_enit.py:234-252`` (Stix 1972).

Everything here is pure physics on 1-D ``rho`` profiles in SI units.  The thin
adapter layer ``cedes/dmod/m7_nbi.py`` converts these into DINA COMMON state.

Units (in/out):
    rho_1d     : normalised minor radius, dimensionless, [0, 1], length n
    R, Z       : flux-surface major radius / elevation, metre, length n
                 (R[0] ~ magnetic axis, R[-1] ~ R_axis + a)
    ne         : electron density, m^-3, length n
    te, ti     : electron / ion temperature, eV, length n
    zeff       : effective charge, dimensionless, length n
    q_beam     : total deposited power density, W/m^3
    q_b_e, q_b_i: split to electrons / ions, W/m^3
    j_b        : fast-ion (beam-driven) current density, A/m^2
    shine_through_W : shine-through power, W
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# --- ITER default geometry (used only when R/Z do not carry a real axis) ---
_DEFAULT_R_AXIS = 6.2   # m
_DEFAULT_A_MINOR = 2.0  # m


@dataclass
class BeamConfig:
    """Input parameters (spec §1.2) plus Stix split and NBCD constants."""

    power_W: float = 33.0e6          # total injected power (2x16.7 MW rep line)
    energy_eV: float = 1.0e6         # beam energy (D0), eV  -> 1 MeV
    species: str = "D"
    R_tan: float = 5.3               # tangency radius, m
    Z_tan: float = 0.4               # tangency elevation, m (HFS up-tilt)
    phi_tan: float = 9.0e-3          # +9 mrad single line
    fractions: tuple = (0.8, 0.14, 0.06)  # E : E/2 : E/3 reference spectrum
    sigma_eff: float = 1.2e-20       # stopping cross-section, m^2 (const approx)

    # --- Stix slowing-down split (mirror m7_enit.py:234-243) ---
    d_D: float = 1.0                 # beam D fraction
    d_T: float = 0.0                 # beam T fraction
    d_H: float = 0.0                 # beam H fraction
    pot: float = 2.5                 # background mean mass number (DT 50/50)

    # --- NBCD (spec §2) ---
    eta_cd: float = 0.035            # bare drive efficiency, A/W (35 kA/MW)
    f_back: float = 1.0              # back-current switch (spec §2.1c)


@dataclass
class NBIDeposition:
    """Deposition profiles on the ``rho_1d`` grid (length n, SI)."""

    q_beam: np.ndarray          # W/m^3  total deposition
    q_b_e: np.ndarray           # W/m^3  -> electrons
    q_b_i: np.ndarray           # W/m^3  -> ions
    j_b: np.ndarray             # A/m^2  fast-ion current density
    shine_through_W: float      # W


def stix_ion_fraction(te_keV: np.ndarray, cfg: BeamConfig, pot=None) -> np.ndarray:
    """Stix 1972 fraction of beam power to ions, ``f_i(Te)`` (spec §1.1b).

    ``u = 14.8 * Te(keV) * z1 / eee`` with
    ``z1 = (2 d_D + 3 d_T + d_H) / pot**(2/3)`` and ``eee`` = beam energy in keV.

    ``pot`` (background mean mass number) may be a scalar (``cfg.pot``) or a
    per-``rho`` array, matching ``m7_enit.py:128`` (``pot = (2 pd0 + 3 pt0 +
    ph0) / pne``), so the adapter can reproduce ``enit_kav``'s split exactly.
    """
    te = np.asarray(te_keV, dtype=np.float64)
    p = cfg.pot if pot is None else np.asarray(pot, dtype=np.float64)
    p = np.maximum(p, 1e-30)
    z1 = (2.0 * cfg.d_D + 3.0 * cfg.d_T + 1.0 * cfg.d_H) / p ** (2.0 / 3.0)
    eee = cfg.energy_eV / 1.0e3  # eV -> keV
    u = 14.8 * te * z1 / eee
    u = np.clip(u, 0.0, None)
    us = np.sqrt(np.maximum(u, 1e-30))
    log_arg = np.maximum((1.0 - us + u) / (1.0 + us) ** 2, 1e-30)
    atan_arg = (2.0 - us) / (np.sqrt(3.0) * np.maximum(us, 1e-30))
    f_i = u * (0.6 + 1.0 / 3.0 * np.log(log_arg) + 1.1547 * np.arctan(atan_arg))
    return np.clip(f_i, 0.0, 1.0)


def _axis_from_flux_surfaces(R, Z, rho):
    """Return (R_axis, a_minor) in metres from flux-surface coordinates."""
    if R is None:
        return _DEFAULT_R_AXIS, _DEFAULT_A_MINOR
    R = np.asarray(R, dtype=np.float64)
    if R.size < 2:
        return _DEFAULT_R_AXIS, _DEFAULT_A_MINOR
    R_axis = float(R[0])
    a_minor = float(np.max(R) - np.min(R))
    if a_minor < 0.01:
        a_minor = _DEFAULT_A_MINOR
    return R_axis, a_minor


def deposit(cfg: BeamConfig, psi_2d, R, Z, rho_1d, ne, te, ti, zeff, pot=None) -> NBIDeposition:
    """Compute the 1-D NBI deposition (spec §1.1, §2).

    Cylindrical-approximation beam attenuation gives ``f_st`` and the Gaussian
    deposition envelope ``g(rho)``; Stix split gives ``q_b_e / q_b_i``; NBCD
    closes ``j_b`` analytically.
    """
    rho = np.asarray(rho_1d, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    te = np.asarray(te, dtype=np.float64)
    n = int(rho.size)

    R_axis, a = _axis_from_flux_surfaces(R, Z, rho)

    # --- (a) beam attenuation, cylindrical approximation (spec §1.1a) ---
    d_axis = math.hypot(cfg.R_tan - R_axis, cfg.Z_tan)
    chord2 = a * a - d_axis * d_axis
    ne0 = float(ne[0]) if n else 0.0
    if chord2 <= 0.0 or ne0 <= 0.0:
        # beam misses the plasma / no target: full shine-through
        return NBIDeposition(
            q_beam=np.zeros(n), q_b_e=np.zeros(n), q_b_i=np.zeros(n),
            j_b=np.zeros(n), shine_through_W=float(cfg.power_W),
        )
    chord = 2.0 * math.sqrt(chord2)                    # m
    tau = ne0 * cfg.sigma_eff * chord                  # optical depth
    f_st = float(math.exp(-tau))
    p_abs = float(cfg.power_W) * (1.0 - f_st)          # W absorbed

    # --- deposition envelope: rho_dep from geometry, width from lambda_eff ---
    lambda_eff = 1.0 / (ne0 * cfg.sigma_eff)           # m
    rho_dep = float(np.clip((d_axis - lambda_eff) / a, 0.02, 0.9))
    d_rho = float(np.clip(lambda_eff / (2.0 * a), 0.05, 0.4))

    g = np.exp(-((rho - rho_dep) / d_rho) ** 2)

    # normalise to volume: dV/drho = 4 pi^2 R_axis a^2 rho (cylindrical torus)
    dvdrho = 4.0 * math.pi ** 2 * R_axis * a * a * rho
    integral = float(np.trapezoid(g * dvdrho, rho)) if n > 1 else 0.0
    if integral <= 0.0:
        return NBIDeposition(
            q_beam=np.zeros(n), q_b_e=np.zeros(n), q_b_i=np.zeros(n),
            j_b=np.zeros(n), shine_through_W=float(cfg.power_W) * f_st,
        )
    q_beam = p_abs * g / integral                       # W/m^3

    # --- (b) Stix split (spec §1.1b) ---
    te_keV = te / 1.0e3                                 # eV -> keV
    f_i = stix_ion_fraction(te_keV, cfg, pot=pot)
    q_b_e = (1.0 - f_i) * q_beam
    q_b_i = f_i * q_beam

    # --- (c) NBCD analytic closure (spec §2) ---
    i_nb = cfg.eta_cd * p_abs * cfg.f_back                # A
    d_rho_j = max(d_rho, 0.15)                            # j_b half-width
    g_j = np.exp(-((rho - rho_dep) / d_rho_j) ** 2)
    dadrho = 2.0 * math.pi * R_axis * a                   # dA/drho (toroidal area)
    j_integral = float(np.trapezoid(g_j * dadrho, rho)) if n > 1 else 0.0
    j_b = (i_nb * g_j / j_integral) if j_integral > 0.0 else np.zeros(n)

    return NBIDeposition(
        q_beam=q_beam, q_b_e=q_b_e, q_b_i=q_b_i, j_b=j_b,
        shine_through_W=float(cfg.power_W) * f_st,
    )
