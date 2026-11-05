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
    # Filled by the ITER programmed-density step. The legacy stepper leaves them empty.
    tau_e: float = float("nan")
    zeff: float = float("nan")
    q_edge: float = float("nan")
    tau_branch: str = ""
    p_line: float = float("nan")
    f_be: float = float("nan")
    f_w: float = float("nan")
    n_prog: float = float("nan")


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


def tau_bohm_s(a_m, bt_T, te_eV) -> float:
    """DINA Bohm time, ``break_new.f``: 3e-3 a² Bt / Te with Te in keV."""
    te_keV = max(float(te_eV), 0.2) / 1.0e3
    return 3.0e-3 * max(float(a_m), 1.0e-3) ** 2 * max(abs(float(bt_T)), 1.0e-3) / te_keV


def tau_iter98l_s(ip_A, bt_T, ne_m3, R_m, a_m, kappa, p_W, a_ion: float = 2.0) -> float:
    """ITER-98 L-mode, seconds. Arguments are SI; the scaling wants MA, 10^19 m^-3, MW.

    ``tay_ee2`` in ``break_new.f``. Deuterium mass is 2. The absorbed power
    floor only keeps the denominator finite when the step has no heating yet.
    """
    ip_MA = max(abs(float(ip_A)) / 1.0e6, 1.0e-6)
    ne19 = max(float(ne_m3) / 1.0e19, 1.0e-8)
    p_MW = max(abs(float(p_W)) / 1.0e6, 1.0e-6)
    R = max(float(R_m), 0.05)
    a = max(float(a_m), 1.0e-3)
    eps = max(a / R, 1.0e-3)
    return (
        0.023 * ip_MA ** 0.96 * max(abs(float(bt_T)), 1.0e-3) ** 0.073
        * ne19 ** 0.4 * float(a_ion) ** 0.2
        * R ** 1.83 * eps ** (-0.06)
        * max(float(kappa), 0.2) ** 0.64 / p_MW ** 0.73
    )


def mix_confinement(q_edge, tau_bohm, tau_98) -> tuple[float, str]:
    """``i_min = 0`` blend in ``break_new.f``.

    q > 4 and q < 1 use Bohm. 1 ≤ q < 2 uses ITER-98L. On [2, 4] the two
    rates are interpolated and inverted, so the ends match the pure branches.
    """
    q = float(q_edge)
    q10, dq = 3.0, 1.0
    tb = max(float(tau_bohm), 1.0e-6)
    tl = max(float(tau_98), 1.0e-6)
    if q > q10 + dq:
        return tb, "bohm"
    if q < 1.0:
        return tb, "bohm"
    if q < q10 - dq:
        return tl, "iter98l"
    fbq = (q10 + dq - q) / (2.0 * dq)
    return 1.0 / ((1.0 - fbq) / tb + fbq / tl), "blend"


def q_cylindrical(R_m, a_m, bt_T, ip_A, kappa) -> float:
    """Circular edge q, then the usual elongation factor (1+κ²)/2."""
    ip_MA = max(abs(float(ip_A)) / 1.0e6, 1.0e-8)
    q_circ = 5.0 * max(float(a_m), 1.0e-3) ** 2 * abs(float(bt_T)) / (max(float(R_m), 0.05) * ip_MA)
    return q_circ * (1.0 + max(float(kappa), 0.2) ** 2) / 2.0


def _impurity_0d(te_eV, n_d, f_be, f_w, imp_dir) -> dict:
    """Be and W at the gamma-file fractions. Electron density follows quasineutrality.

    Line power uses the same coronal tables and the reference scaling as the
    one-dimensional ITER step. Missing tables leave the fraction out.
    """
    te = max(float(te_eV), 1.0)
    nd = max(float(n_d), 1.0)
    fb = max(float(f_be), 0.0)
    fw = max(float(f_w), 0.0)
    ne = nd
    ni = nd
    num = nd
    p_line = 0.0
    rows = []
    root = str(imp_dir or "")
    if root and (fb > 0.0 or fw > 0.0):
        from cedes.transport.atomic import coronal, line_power_density
        from cedes.transport.composition import Path_of
        for frac, znum in ((fb, 4), (fw, 74)):
            if frac <= 0.0:
                continue
            tab = coronal(Path_of(root, znum), te)
            rows.append((
                frac,
                float(np.asarray(tab["Z"]).reshape(-1)[0]),
                float(np.asarray(tab["Z2"]).reshape(-1)[0]),
                float(np.asarray(tab["rad"]).reshape(-1)[0]),
            ))
        for frac, z_mean, z2, _rad in rows:
            ne = ne + z_mean * frac * nd
            ni = ni + frac * nd
            num = num + z2 * frac * nd
        ne = max(float(ne), 1.0)
        for frac, _z, _z2, rad in rows:
            q = line_power_density(rad, ne, frac)
            p_line += float(np.asarray(q).reshape(-1)[0])
    ne = max(float(ne), 1.0)
    return {"ne": ne, "ni": max(float(ni), 1.0), "zeff": float(num) / ne, "p_line": float(p_line)}


def step_zerod_dina(state: ZerodState, dt: float, pec_W: float, *, n_d_target: float, bt_T: float,
                    kappa: float = 1.0, ip_override: float | None = None,
                    p_oh_W: float | None = None, q_edge: float | None = None,
                    f_be: float = 0.0, f_w: float = 0.0, imp_dir: str = "",
                    anom: float = 1.0) -> ZerodState:
    """ITER breakdown and phase C. Fuel density is ``n_d.dat``.

    Confinement is the Bohm / ITER-98L mix. Beryllium and tungsten add
    electrons, Zeff and line radiation. The legacy ``step_zerod`` is not used,
    so an EXL-50U call of that function stays on the old particle loop.
    """
    dt = max(float(dt), 0.0)
    R, a = float(state.R), float(state.a)
    kappa = max(float(kappa), 0.2)
    area = np.pi * a * a * kappa
    volume = max(2.0 * np.pi * R * area, 1.0)
    n_d = max(float(n_d_target), 1.0e12)
    Ip = float(state.Ip if ip_override is None else ip_override)
    Te, Ti, n0 = float(state.Te), float(state.Ti), float(state.n0)
    bt = abs(float(bt_T))
    preview = _impurity_0d(max(Te, 0.2), n_d, f_be, f_w, imp_dir)
    thermal = 1.5 * E_CHARGE * preview["ne"] * max(Te, 0.2)
    t_cool = thermal / max(preview["p_line"], 1.0)
    h_want = min(5.0e-5, max(0.2 * t_cool, 1.0e-6))
    n_sub = 1 if dt <= 0.0 else min(max(int(np.ceil(dt / h_want)), 1), 4000)
    h = 0.0 if dt <= 0.0 else dt / n_sub
    branch = ""
    tau = float("nan")
    zeff = float(preview["zeff"])
    q_used = float("nan")
    p_line = float(preview["p_line"])
    ne = float(preview["ne"])
    for _ in range(n_sub):
        Te = float(np.clip(Te, 0.2, 2.0e4))
        Ti = float(np.clip(Ti, 0.2, 2.0e4))
        comp = _impurity_0d(Te, n_d, f_be, f_w, imp_dir)
        ne = float(comp["ne"])
        zeff = float(comp["zeff"])
        p_line = float(comp["p_line"])
        if p_oh_W is None:
            p_oh = min(Ip ** 2 * plasma_resistance(R, a, Te, zeff), 5.0e8)
        else:
            p_oh = min(float(p_oh_W), 5.0e8)
        p_abs = p_oh + float(pec_W)
        if q_edge is not None and np.isfinite(q_edge) and float(q_edge) > 0.0:
            q_used = float(q_edge)
        else:
            q_used = q_cylindrical(R, a, bt, Ip, kappa)
        tau, branch = mix_confinement(
            q_used, tau_bohm_s(a, bt, Te), tau_iter98l_s(Ip, bt, ne, R, a, kappa, p_abs),
        )
        tau = max(float(tau) * float(anom), 1.0e-4)
        p_brem = 5.35e-37 * zeff * ne * ne * np.sqrt(max(Te, 1.0) / 1000.0)
        p_ei = 3.6e-37 * ne * ne * (Te - Ti) / max(Te / 1000.0, 1.0e-3) ** 1.5
        p_loss = p_brem + p_line
        e_dens = 1.5 * E_CHARGE * ne * Te
        if h > 0.0:
            p_loss = min(float(p_loss), 0.5 * e_dens / h)
            p_ei_c = float(np.clip(p_ei, -0.5 * e_dens / h, 0.5 * e_dens / h))
        else:
            p_ei_c = 0.0
        q_net = p_oh / volume + float(pec_W) / volume - p_ei_c - p_loss
        denom = 1.0 + (h / tau if h > 0.0 else 0.0)
        neTe = (ne * Te + q_net * h / (1.5 * E_CHARGE)) / denom
        neTe = float(np.clip(neTe, ne * 0.2, ne * 2.0e4))
        Te = neTe / max(ne, 1.0)
        n_i = max(float(comp["ni"]), 1.0)
        nTi = (n_i * Ti + p_ei_c * h / (1.5 * E_CHARGE)) / denom
        Ti = float(np.clip(nTi / n_i, 0.2, 2.0e4))
    return ZerodState(
        state.t_s + dt,
        float(np.clip(ne, 1e12, 5e20)), float(np.clip(Te, 0.2, 2e4)), float(np.clip(Ti, 0.2, 2e4)),
        float(np.clip(n_d, 0.0, 5e20)), float(np.clip(n0, 1e12, 5e20)),
        float(Ip), R, a, state.Z,
        tau_e=float(tau), zeff=float(zeff), q_edge=float(q_used), tau_branch=str(branch),
        p_line=float(p_line), f_be=float(f_be), f_w=float(f_w), n_prog=float(n_d),
    )
