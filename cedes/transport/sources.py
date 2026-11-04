"""Heating, fusion, cyclotron and line radiation on the ρ mesh.

The DT reactivity used in the energy equation is Bosch–Hale (Nuclear Fusion
32, 1992, 611), in m^3/s. The algebraic fit kept beside it, with the
temperature in eV and one SI scale, lies a few percent from Bosch–Hale.
Alpha energy is 3.5 MeV. The ion share is the Stix slowing-down function of
the critical energy.
"""

from __future__ import annotations

import math

import numpy as np

from cedes.constants import E_CHARGE
from cedes.transport.atomic import line_power_density

# Bosch–Hale DT. θ uses C2,C4,C6 over C3,C5,C7 (the Padé order in the paper).
_BG = 34.3827
_MRC2 = 1124656.0
_C = (1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35e-2, -1.0675e-4, 1.366e-5)


def reactivity_bosch_hale(Ti_eV) -> np.ndarray:
    """⟨σv⟩_DT in m^3/s. Temperature in eV. Zero below 200 eV."""
    T = np.maximum(np.asarray(Ti_eV, dtype=np.float64) / 1.0e3, 0.0)
    C1, C2, C3, C4, C5, C6, C7 = _C
    num = T * (C2 + T * (C4 + T * C6))
    den = 1.0 + T * (C3 + T * (C5 + T * C7))
    frac = np.where(den != 0.0, num / den, 0.0)
    theta = np.where(frac < 0.999, T / np.maximum(1.0 - frac, 1.0e-6), T)
    xi = (_BG ** 2 / (4.0 * np.maximum(theta, 1.0e-6))) ** (1.0 / 3.0)
    sig_cm = C1 * theta * np.sqrt(xi / (_MRC2 * np.maximum(T, 1.0e-6) ** 3)) * np.exp(-3.0 * xi)
    sig_cm = np.where(T >= 0.2, sig_cm, 0.0)
    return sig_cm * 1.0e-6


def reactivity_fit(Ti_eV) -> np.ndarray:
    """Algebraic reactivity fit, temperature in eV, scaled into m^3/s.

    The factor 1.048e-16 converts the expression to m^3/s (1.048e-10 cm^3/s).
    At 10, 20 and 50 keV the worst point is about 5.3% from Bosch–Hale, so the
    heating uses :func:`reactivity_bosch_hale`.
    """
    Ti = np.maximum(np.asarray(Ti_eV, dtype=np.float64), 1.0)
    teti = Ti / 93800.0
    sech = (
        2.56 * Ti ** (-2.0 / 3.0)
        * (1.0 + 7.0 * teti ** 0.75)
        / np.sqrt(1.0 + 242.0 * teti ** (13.0 / 4.0))
        * np.exp(-200.0 / Ti ** (1.0 / 3.0))
    )
    return sech * 1.048e-16


def critical_energy_eV(Te_eV, charge_mass_ratio, A_fast: float = 4.0) -> np.ndarray:
    """E_c = 14.8 A Te ⟨Σ n Z^2/A / n_e⟩^{2/3}, eV. ``charge_mass_ratio`` is that sum."""
    Te = np.maximum(np.asarray(Te_eV, dtype=np.float64), 1.0)
    ratio = np.maximum(np.asarray(charge_mass_ratio, dtype=np.float64), 1.0e-6)
    return 14.8 * float(A_fast) * Te * ratio ** (2.0 / 3.0)


def stix_ion_fraction(Te_eV, charge_mass_ratio, E_fast_eV: float = 3.5e6) -> np.ndarray:
    """Fraction of fast-ion energy delivered to thermal ions."""
    u = critical_energy_eV(Te_eV, charge_mass_ratio) / float(E_fast_eV)
    u = np.clip(u, 1.0e-8, 0.99)
    us = np.sqrt(u)
    log_term = np.log((1.0 - us + u) / (1.0 + us) ** 2)
    atan_term = np.arctan((2.0 - us) / (math.sqrt(3.0) * us))
    frac = u * (0.6 + log_term / 3.0 + 1.1547 * atan_term)
    return np.clip(frac, 0.0, 1.0)


def deposition_shape(rho, h_mode: bool) -> np.ndarray:
    """Un-normalised deposition. L-mode is flat on ρ ∈ [0, 1/3]; H-mode is (1−ρ^1.5)^2."""
    rho = np.asarray(rho, dtype=np.float64)
    if h_mode:
        return np.maximum(1.0 - rho ** 1.5, 0.0) ** 2
    return np.where((rho >= 0.0) & (rho <= 1.0 / 3.0), 1.0, 0.0)


def normalise_power(shape, dV, power_W: float) -> np.ndarray:
    """W/m^3 whose volume integral equals ``power_W``."""
    shape = np.asarray(shape, dtype=np.float64)
    dV = np.asarray(dV, dtype=np.float64)
    # shape is nodal; the cell gets the interior nodes.
    w = shape[:-1] if shape.size == dV.size + 1 else shape
    total = float(np.sum(w * dV))
    if abs(float(power_W)) < 1.0 or total <= 0.0:
        return np.zeros(shape.size)
    q = np.zeros(shape.size)
    q_cell = float(power_W) * w / total
    if shape.size == dV.size + 1:
        q[:-1] = q_cell
        return q
    return q_cell


def alpha_power(n_d, n_t, Ti, Te, charge_mass_ratio) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Electron and ion heating, W/m^3, and the fusion power density of 17.6 MeV."""
    sig = reactivity_bosch_hale(Ti)
    S = np.asarray(n_d, dtype=np.float64) * np.asarray(n_t, dtype=np.float64) * sig
    f_i = stix_ion_fraction(Te, charge_mass_ratio)
    E = 3.5e6 * E_CHARGE
    qe = E * (1.0 - f_i) * S
    qi = E * f_i * S
    pfus = 17.6e6 * E_CHARGE * S
    return qe, qi, pfus


def cyclotron_density(Te_eV, ne, R_m, a_m, B_T, wall_refl: float = 0.0) -> np.ndarray:
    """Cyclotron loss rewritten in SI watts per cubic metre.

    The source expression uses centimetres, kilogauss, eV and n/10^13 cm^-3.
    Dividing by 6.25e-4 recovers W/m^3. ``wall_refl`` multiplies by (1 − R_w);
    0 leaves the expression as written.
    """
    Te = np.maximum(np.asarray(Te_eV, dtype=np.float64), 1.0)
    ne = np.maximum(np.asarray(ne, dtype=np.float64), 1.0)
    a_cm = max(float(a_m), 1.0e-3) * 100.0
    r_cm = max(float(R_m), 1.0e-3) * 100.0
    bt_kg = abs(float(B_T)) * 10.0
    pne = ne / 1.0e19  # 10^19 m^-3 = 10^13 cm^-3
    xt = 710.0 * a_cm / (r_cm * np.sqrt(Te))
    fi = 2.0e-8 * Te ** 1.5 * np.sqrt(bt_kg / np.maximum(a_cm * pne, 1.0e-30)) * np.sqrt(1.0 + xt)
    q_src = 1.5 * 0.265e-5 * bt_kg * bt_kg * Te * fi
    q = q_src / 6.25e-4
    return q * (1.0 - float(wall_refl))


def charge_mass_ratio(comp) -> np.ndarray:
    """Σ n_i Z_i^2 / (A_i n_e) for the critical energy. Fuel is Z = 1."""
    ne = np.maximum(comp.ne, 1.0)
    acc = comp.n["D"] * 1.0 / 2.0 + comp.n["T"] * 1.0 / 3.0
    A = {"He": 4.0, "Be": 9.01, "W": 183.8, "Ar": 39.95, "Ne": 20.18}
    for name, mass in A.items():
        acc = acc + comp.n[name] * comp.Z2[name] / mass
    return acc / ne


def auxiliary_and_radiation(rho, dV, Te, comp, h_mode: bool, p_e_W: float, p_i_W: float,
                            R_m: float, a_m: float, B_T: float, wall_refl: float = 0.0,
                            line_mode: str = "reference", extra_loss_W: float = 0.0):
    """Cell-aligned nodal sources, W/m^3. Radiation is returned as a positive loss."""
    shape = deposition_shape(rho, h_mode)
    qe = normalise_power(shape, dV, p_e_W)
    qi = normalise_power(shape, dV, p_i_W)
    if qe.size == rho.size:
        q_aux_e, q_aux_i = qe, qi
    else:
        q_aux_e = np.zeros(rho.size)
        q_aux_i = np.zeros(rho.size)
        q_aux_e[:-1] = qe
        q_aux_i[:-1] = qi
    ratio = charge_mass_ratio(comp)
    q_ae, q_ai, q_fus = alpha_power(comp.n["D"], comp.n["T"], Te, Te, ratio)
    q_cyc = cyclotron_density(Te, comp.ne, R_m, a_m, B_T, wall_refl)
    q_line = np.zeros(rho.size)
    for name, key in (("He", None), ("Be", "Be"), ("W", "W"), ("Ar", "Ar"), ("Ne", "Ne")):
        frac = comp.n[name] / np.maximum(comp.n["D"] + comp.n["T"], 1.0)
        if name == "He":
            # Helium cooling uses n_α / n_e. The other impurities use n_k / (n_D + n_T).
            frac = comp.n["He"] / np.maximum(comp.ne, 1.0)
        q_line = q_line + line_power_density(comp.rad[name], comp.ne, frac, line_mode)
    q_extra = normalise_power(np.ones(rho.size), dV, extra_loss_W)
    if q_extra.size != rho.size:
        tmp = np.zeros(rho.size)
        tmp[:-1] = q_extra
        q_extra = tmp
    q_e = q_aux_e + q_ae - q_cyc - q_line - q_extra
    q_i = q_aux_i + q_ai
    return {
        "q_e": q_e, "q_i": q_i, "q_fus": q_fus, "q_cyc": q_cyc, "q_line": q_line,
        "q_alpha_e": q_ae, "q_alpha_i": q_ai, "q_aux_e": q_aux_e, "q_aux_i": q_aux_i,
    }
