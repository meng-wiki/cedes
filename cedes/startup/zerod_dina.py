"""Zero-dimensional breakdown, coupled to the conductor circuit.

The plasma is a current ring at the poloidal-field null. Its circuit equation
is d(L_p I_p + Ψ_ext)/dt + R_p I_p = 0. Electrons carry ohmic and electron-cyclotron
power against ionization, radiation, exchange and a confinement loss. Neutrals
are ionised and refuelled with the configured puff gain. Geometry (R, a) comes
from the field null and the first wall and is held during a step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.constants import E_CHARGE, MU0
from cedes.startup.seed_current import SeedShape, mutual_with_conductors


@dataclass
class ZerodState:
    t_s: float
    ne: float
    Te: float
    Ti: float
    n_d: float
    n0: float
    Ip: float
    R: float
    a: float
    Z: float


def spitzer_eta(Te_eV, zeff: float = 2.0, lnL: float = 15.0) -> float:
    """Ohm·m. σ = 1.9e4 Te_eV^1.5 / (Z lnΛ) is the usual Spitzer number, inverted."""
    Te = max(float(Te_eV), 0.1)
    sigma = 1.9e4 * Te ** 1.5 / (max(float(zeff), 1.0) * max(float(lnL), 2.0))
    return 1.0 / sigma


def plasma_inductance(R, a) -> float:
    return MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1e-3)) - 1.5)


def plasma_resistance(R, a, Te_eV, zeff: float = 2.0) -> float:
    """R_p = η · 2R / a², the loop resistance of a uniform current."""
    return spitzer_eta(Te_eV, zeff) * 2.0 * float(R) / max(float(a), 1e-3) ** 2


def ionization_rate(Te_eV) -> float:
    """Electron-impact ionisation of hydrogen, m^3/s. A Voronov fit, SI."""
    Te = max(float(Te_eV), 0.2)
    U = 13.6 / Te
    return 2.0e-13 / (U + 0.1) * math_exp(-U) / (0.73 + U)


def math_exp(x):
    return float(np.exp(np.clip(x, -80.0, 80.0)))


def field_null(R, Z, BR, BZ, inside) -> tuple[float, float]:
    """Grid point inside the wall where |B_p| is smallest, biased toward the midplane."""
    bp = np.hypot(np.asarray(BR), np.asarray(BZ))
    mask = np.asarray(inside) > 0.5
    score = np.where(mask, bp + 0.05 * np.abs(np.asarray(Z)), np.inf)
    idx = np.unravel_index(int(np.argmin(score)), score.shape)
    return float(np.asarray(R)[idx[0]]), float(np.asarray(Z)[idx[1]])


def minor_radius(R0, Z0, wall_R, wall_Z) -> float:
    d = np.hypot(np.asarray(wall_R) - R0, np.asarray(wall_Z) - Z0)
    return float(np.min(d)) * 0.85


def step_zerod(state: ZerodState, dt: float, pec_W: float, M_p, dI_ext, I_ext, gain_puff: float,
               kappa: float = 1.0, zeff: float = 1.5, n0_target: float = 1.0e17,
               ip_override: float | None = None, p_oh_W: float | None = None) -> ZerodState:
    """Advance the 0D plasma. The circuit current is ``ip_override`` when the caller solved it.

    Particles are implicit. Densities and temperatures are held inside a physical range
    so a stiff ionisation step cannot overflow.
    """
    del M_p, dI_ext, I_ext
    dt = max(float(dt), 0.0)
    R, a = float(state.R), float(state.a)
    area = np.pi * a * a * max(float(kappa), 0.2)
    volume = max(2.0 * np.pi * R * area, 1.0)
    n_sub = max(int(np.ceil(dt / 5.0e-5)), 1)
    h = dt / n_sub
    ne, Te, Ti, n_d, n0 = state.ne, state.Te, state.Ti, state.n_d, state.n0
    Ip = state.Ip if ip_override is None else float(ip_override)
    tau_e = max(0.05 * max(a, 0.3), 1.0e-3)
    for _ in range(n_sub):
        Te = float(np.clip(Te, 0.2, 2.0e4))
        Ti = float(np.clip(Ti, 0.2, 2.0e4))
        ne = float(np.clip(ne, 1.0e12, 5.0e20))
        n_d = float(np.clip(n_d, 0.0, 5.0e20))
        n0 = float(np.clip(n0, 1.0e12, 5.0e20))
        Rp = plasma_resistance(R, a, Te, zeff)
        # None keeps the ring resistance. A caller that already has the 2D ohmic power passes it in.
        if p_oh_W is None:
            p_oh = min(Ip ** 2 * Rp, 5.0e8)
        else:
            p_oh = min(float(p_oh_W), 5.0e8)
        siz = ionization_rate(Te)
        # Electron-ion exchange, W/m^3. The prefactor is the one in the energy module
        # (3 m_e/m_p e / 1.09e16) times a Coulomb logarithm of about 15.
        p_ei = 3.6e-37 * ne * ne * (Te - Ti) / max(Te / 1000.0, 1.0e-3) ** 1.5
        p_ion = ne * n0 * siz * 30.0 * E_CHARGE
        p_rad = 5.35e-37 * zeff * ne * ne * np.sqrt(max(Te, 1.0) / 1000.0)
        q_net = p_oh / volume + float(pec_W) / volume - p_ei - p_ion - p_rad
        q_net = float(np.clip(q_net, -1.0e8, 1.0e8))
        neTe = ne * Te + q_net * h / (1.5 * E_CHARGE) - ne * Te * h / tau_e
        neTe = float(np.clip(neTe, ne * 1.0, ne * 2.0e4))
        p_i = p_ei
        nTi = n_d * Ti + float(np.clip(p_i, -1e8, 1e8)) * h / (1.5 * E_CHARGE) - n_d * Ti * h / tau_e
        nTi = float(np.clip(nTi, max(n_d, 1.0) * 1.0, max(n_d, 1.0) * 2.0e4))
        ion = ne * siz
        n_d = (n_d + h * n0 * ion) / (1.0 + h / tau_e)
        recycle = 0.8 * n_d / tau_e
        puff = float(gain_puff) * max(float(n0_target) - n0, 0.0)
        n0 = (n0 + h * (recycle + puff)) / (1.0 + h * ion)
        ne = max(n_d, 1.0e12)
        Te = neTe / max(ne, 1.0)
        Ti = nTi / max(n_d, 1.0)
    return ZerodState(
        state.t_s + dt,
        float(np.clip(ne, 1e12, 5e20)), float(np.clip(Te, 0.2, 2e4)), float(np.clip(Ti, 0.2, 2e4)),
        float(np.clip(n_d, 0.0, 5e20)), float(np.clip(n0, 1e12, 5e20)),
        float(Ip), R, a, state.Z,
    )


def mutual_row(tables, R, Z, a) -> np.ndarray:
    shape = SeedShape(R0=R, Z0=Z, sigma=max(a, 0.05), kind="disk", radius=max(a * 0.5, 0.05))
    return mutual_with_conductors(tables, shape)
