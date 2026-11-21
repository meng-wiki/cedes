"""Zero-dimensional breakdown, coupled to the conductor circuit.

The plasma is a current ring at the poloidal-field null. Its circuit equation
is d(L_p I_p + Ψ_ext)/dt + R_p I_p = 0. Electrons carry ohmic and electron-cyclotron
power against ionization, radiation, exchange and a confinement loss. Neutrals
are ionised and refuelled with the configured puff gain. Geometry (R, a) comes
from the field null and the first wall and is held during a step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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
    qlos_imp: float = 0.0
    # Previous en_01 volumes. time_step_00 copies V_p and V_v0 into these.
    v_p0: float = float("nan")
    v_v00: float = float("nan")
    # a_filter memory, the rmag en_01 keeps, and the half-width the next call sees.
    en01_filt: dict | None = None
    en01_R: float = float("nan")
    en01_wide: bool = False
    en01_half: float = float("nan")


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


# ``en_01_c`` writes these. Temperatures in that routine are keV.
# ``den_e = n_e*10`` and the 1e19 density convention make ``n_e`` a multiple of 1e20 m^-3.
# ``alfa * n * T`` is then MJ/m^3, and the powers below are MW/m^3.
_EN01_ALFA = 1.5 * 1.6e-2
_EN01_RY = 0.0136
_EN01_WD = 0.03
_EN01_T0 = 2.59e-5
_EN01_AD = 2.0


def _n20(n_m3: float) -> float:
    return max(float(n_m3), 0.0) / 1.0e20


def _en01_qlog(te_keV: float, n20: float, zeff: float) -> float:
    """``break_new.f``: 16.1 above 0.05 keV, 17.6 below."""
    te = max(float(te_keV), 1.0e-8)
    n = max(float(n20), 1.0e-30)
    z = max(float(zeff), 1.0e-6)
    if te > 0.05:
        return 16.1 + float(np.log(te / np.sqrt(n) / z))
    return 17.6 + float(np.log(te ** 1.5 / np.sqrt(n) / z))


def _en01_siz(te_keV: float) -> float:
    """``S_iz = S_iT``. The ``S_ip`` sum is computed and then overwritten."""
    te = max(float(te_keV), 1.0e-8)
    x = te / _EN01_RY
    return 2.0 * float(np.sqrt(te / _EN01_RY)) * math_exp(-_EN01_RY / te) / (6.0 + x)


def en01_powers(te_eV: float, ti_eV: float, ne_m3: float, nd_m3: float, n0_m3: float,
                ip_A: float, R_m: float, a_m: float, kappa: float, zeff: float,
                pec_W: float) -> dict:
    """Ohmic, charge exchange, ionisation, radiation and ECH as ``en_01_c`` writes them.

    ``P_rad_z`` is set to 0 before these lines. ``qlos_imp`` is not one of these
    powers: ``en_01_c`` subtracts ``sel*0.1`` in ``f1_1``. Loop voltage is assigned
    in the source (``vloop = u``) and is not a separate heating term.
    """
    te = max(float(te_eV) / 1.0e3, 1.0e-8)
    ti = max(float(ti_eV) / 1.0e3, 1.0e-8)
    ne, nd, n0 = _n20(ne_m3), _n20(nd_m3), _n20(n0_m3)
    R = max(float(R_m), 1.0e-3)
    a = max(float(a_m), 1.0e-3)
    # Same elong the en_01 print keeps at 1. p_ech and p_oh share this V_p.
    elong = 1.0
    del kappa
    v_p = 2.0 * np.pi * R * np.pi * a * a * elong
    z = max(float(zeff), 1.0)
    qlog = _en01_qlog(te, ne, z)
    sig = 1.65e-3 * z * qlog / te ** 1.5
    sig = sig * 1.25
    r_pl = sig * 2.0 * R / a ** 2
    ip = abs(float(ip_A)) / 1.0e6
    p_oh = (ip ** 2) * r_pl / v_p
    p_ech = (float(pec_W) / 1.0e6) / v_p
    siz = _en01_siz(te)
    v0 = 4.38e5 * float(np.sqrt(_EN01_T0 / _EN01_AD))
    p_lambda = v0 / max(ne * siz * 1.0e7, 1.0e-30)
    x = 2.0 * p_lambda / a
    v_n = v_p * min(float(x), 1.0)
    ratio = v_n / v_p
    s_cx = float(ti ** 0.327)
    p_ch = 2.4e5 * n0 * nd * ratio * s_cx
    p_cx = p_ch * (ti - _EN01_T0)
    p_ion = 1.6e5 * ratio * n0 * ne * siz * _EN01_WD
    p_rad = 5.3e-3 * ne * nd * float(np.sqrt(te))
    return {
        "p_oh": float(p_oh), "p_ech": float(p_ech), "p_cx": float(p_cx),
        "p_ion": float(p_ion), "p_rad": float(p_rad), "p_ch": float(p_ch),
        "qlog": float(qlog), "delta": float(0.245 / _EN01_AD * qlog),
        "v_p": float(v_p), "ne": ne, "nd": nd, "ni": nd, "n0": n0,
        "te": te, "ti": ti,
    }


def en01_eu_m(R, Z, rs0_m: float = 6.2) -> float:
    """Placeholder ``eu`` from ``dina_standalone_init.f``, in metres.

    ``eu = 0.8 * 0.5 * min(rs0−Rlo, Rhi−rs0, 0.5*(Zhi−Zlo))`` with the grid
    in centimetres. On the ITER box that is 1.12 m. ``en_01`` uses
    ``a = eu*1e-2`` until the contour half-width exceeds it.
    """
    r = np.asarray(R, dtype=np.float64).ravel()
    z = np.asarray(Z, dtype=np.float64).ravel()
    rs = float(rs0_m) * 100.0
    rlo, rhi = float(np.min(r)) * 100.0, float(np.max(r)) * 100.0
    zlo, zhi = float(np.min(z)) * 100.0, float(np.max(z)) * 100.0
    eu_cm = 0.5 * min(rs - rlo, rhi - rs, 0.5 * (zhi - zlo))
    return 0.8 * eu_cm / 100.0


def en01_minor_radius(a_half_m: float, eu_m: float) -> float:
    """``a = eu*1e-2`` while the contour is still inside that placeholder."""
    a = abs(float(a_half_m))
    eu = float(eu_m)
    if not np.isfinite(eu) or eu <= 0.0:
        return a
    if not np.isfinite(a) or a < eu:
        return eu
    return a


def en01_a_filter(a_raw: float, t_s: float, tay_s: float, memory: dict | None) -> tuple[float, dict]:
    """``a_filter_c`` in ``add.f``. ``taup = 5*tay``.

    One call per en_01 time. The three calls inside a step repeat the same
    ``tt`` and return the same radius. The first call returns its input.
    """
    st = dict(memory or {})
    st.setdefault("time", -1.0)
    st.setdefault("time1", -1.0)
    st.setdefault("f9a", 0.0)
    st.setdefault("f9af", 0.0)
    st.setdefault("e1", 0.0)
    st.setdefault("v1", 0.0)
    st.setdefault("i_en", 0)
    tt = float(t_s)
    tay = max(float(tay_s), 1.0e-9)
    if st["time"] < tt - 0.5 * tay:
        st["e1"] = st["f9a"]
        st["v1"] = st["f9af"]
        st["time1"] = st["time"]
    st["time"] = tt
    st["f9a"] = float(a_raw)
    st["i_en"] = int(st["i_en"]) + 1
    if st["i_en"] == 1:
        st["e1"] = st["f9a"]
        st["f9af"] = st["e1"]
        st["v1"] = st["f9af"]
        st["time1"] = st["time"]
    taup = 5.0 * tay
    qqp = 0.5 * (st["time"] - st["time1"]) / taup
    st["f9af"] = (qqp * (st["f9a"] + st["e1"]) - (qqp - 1.0) * st["v1"]) / (qqp + 1.0)
    return float(st["f9af"]), st


def en01_geometry(a_half_m: float, eu_m: float, R_geom_m: float, t_s: float, tay_s: float,
                  *, filt: dict | None, held_R: float, wide: bool, half_lag: float):
    """``r`` and ``a`` that this step's ``en_01`` writes into ``V_p``.

    The step that first carries the contour outside ``eu`` does not call
    ``en_01`` (``k_ener`` is still off). ``V_p`` stays on the previous radius,
    so it is the same volume as ``V_p0``. The next call filters the half-width
    that opening step left behind. ``elong`` in the volume is 1, and ``rmag``
    is not replaced by the geometric centre.
    """
    eu = float(eu_m)
    half = abs(float(a_half_m))
    R_hold = float(held_R) if np.isfinite(held_R) else float(R_geom_m)
    if half <= eu:
        R_hold = float(R_geom_m)
    opening = half > eu and not wide
    if opening:
        return float(R_hold), eu, filt, float(R_hold), True, half
    if wide and np.isfinite(half_lag):
        a_raw = en01_minor_radius(half_lag, eu)
    else:
        a_raw = en01_minor_radius(half, eu)
    a_f, filt = en01_a_filter(a_raw, t_s, tay_s, filt)
    return float(R_hold), float(a_f), filt, float(R_hold), bool(wide), half


# ``en_01`` initialises these and the 15MA log keeps them. ``alf_n`` scales the
# hydrogen neutral density inside ``kin_imp``. ``tay_lo`` is the impurity loss
# time in the same unit as ``rates_zog`` (the printed value is 2e5).
_EN01_ALF_N = 0.84
_EN01_TAY_LO = 2.0e5
# ``rates_zog``: coef_o = 1/(1e-13*1e6*1e8). ``en_loss_zog``: 16 times that.
_EN01_COEF_RATE = 0.1
_EN01_COEF_QLOS = 1.6


def _zsvcx(charge: float, ti_keV: float, am_imp: float) -> float:
    """``ZSVCX`` in ``atsv_kav.f``. Charge-exchange rate in 10^-19 m^3/s."""
    q = abs(float(charge))
    if q == 0.0:
        return 0.0
    ti = max(float(ti_keV), 1.0e-6)
    y = math.log10(max((ti / am_imp + ti / 2.0) * q ** (-0.464), 1.0e-30))
    z = 10.0 ** (
        5.51802 + y * (0.43210 + y * (-0.04889 + y * (-0.09448 + y * (
            -0.05491 + y * (-0.0013 + y * (0.00627 + y * 0.0012))))))
    )
    return z * q ** 1.302


@lru_cache(maxsize=8)
def _en01_sp(path: str):
    from cedes.transport.atomic import _read_sp
    return _read_sp(Path(path))


def _en01_species_sel(path: str, te_eV: float, ti_eV: float, den_e: float, den_n: float,
                      gamma: float) -> tuple[float, float]:
    """One impurity's ``sel`` and its electron contribution, in the ``den`` unit.

    ``en_loss_c`` sets ``sel = qlos_e`` from ``en_loss_zog``. ``kin_imp`` builds
    the charge states and scales their sum to ``gamma_z * den_e``. The steady
    balance drops the ``1/tay`` terms, which cancel once the states stop moving.
    ``Qlos`` is the radiation column of ``sp{Z}.dat`` (``10^Sq``), times
    ``coef_o = 1.6``, times ``denz * den_e``.
    """
    from cedes.transport.atomic import _hermite

    raw = _en01_sp(path)
    z = int(raw["Z"])
    if z < 1 or den_e <= 0.0 or gamma <= 0.0:
        return 0.0, 0.0
    t10 = math.log10(max(float(te_eV), 1.05))
    logt = raw["logt"]
    data = raw["data"]

    def rate(state, column):
        log_r = _hermite(t10, logt, data[state, column, :], data[state, column + 1, :])
        return 10.0 ** float(np.clip(log_r, -40.0, 20.0))

    sion = np.array([rate(i, 0) for i in range(z + 1)])
    srec = np.array([rate(i, 2) for i in range(z + 1)])
    qlos = np.array([rate(i, 4) for i in range(z + 1)])
    rin = _EN01_COEF_RATE * sion
    rre = _EN01_COEF_RATE * srec
    ti_keV = max(float(ti_eV), 0.2) / 1.0e3
    amz = 2.0 * z
    rcx = np.zeros(z + 1)
    for charge in range(1, z + 1):
        rcx[charge] = 1.0e-5 * _zsvcx(charge, ti_keV, amz) * _EN01_COEF_RATE
    matrix = np.zeros((z, z))
    source = np.zeros(z)
    loss = 1.0 / _EN01_TAY_LO
    for charge in range(1, z + 1):
        row = charge - 1
        matrix[row, row] = loss + rcx[charge] * den_n
        if charge < z:
            matrix[row, row] += (rin[charge] + rre[charge]) * den_e
        else:
            matrix[row, row] += rre[charge] * den_e
        if charge > 1:
            matrix[row, row - 1] -= rin[charge - 1] * den_e
        if charge < z:
            matrix[row, row + 1] -= rre[charge + 1] * den_e + rcx[charge + 1] * den_n
    source[0] = rin[0] * den_e
    try:
        per_neutral = np.linalg.solve(matrix, source)
    except np.linalg.LinAlgError:
        return 0.0, 0.0
    scale = 1.0 + float(np.sum(per_neutral))
    if not np.isfinite(scale) or scale <= 0.0:
        return 0.0, 0.0
    den_neut = gamma * den_e / scale
    denz = np.concatenate([[den_neut], per_neutral * den_neut])
    if not np.all(np.isfinite(denz)):
        return 0.0, 0.0
    # sel = qlos_e. The 0.1 that converts it to MW/m^3 is applied by en_01_c.
    sel = _EN01_COEF_QLOS * den_e * float(np.dot(qlos, denz))
    electrons = float(np.dot(np.arange(z + 1, dtype=np.float64), denz))
    if not np.isfinite(sel) or sel < 0.0:
        return 0.0, max(electrons, 0.0)
    return float(sel), max(electrons, 0.0)


def en01_qlos_imp(te_eV, ti_eV, n_d_m3, n0_m3, f_be, f_w, imp_dir) -> float:
    """``qlos_imp = (sel(1) + sel(2)) * 0.1`` in ``en_01_c``, MW/m^3.

    ``n_imp_tot = 2``. Species 1 is ``gamma_z`` (beryllium, ``sp4.dat``) and
    species 2 is ``gamma_z2`` (tungsten, ``sp74.dat``). ``den = n / 1e19``
    because ``into_impu`` writes ``den = n_d*10`` with ``n_d`` in 10^20 m^-3.
    A missing table leaves that ``sel`` at 0. No separate volume factor.
    """
    root = str(imp_dir or "")
    if not root:
        return 0.0
    species = ((4, float(f_be), "sp4.dat"), (74, float(f_w), "sp74.dat"))
    den_i = max(float(n_d_m3), 0.0) / 1.0e19
    den_n = max(float(n0_m3), 0.0) / 1.0e19 * _EN01_ALF_N
    if den_i <= 0.0:
        return 0.0
    den_e = den_i
    sel_sum = 0.0
    for _ in range(4):
        sel_sum = 0.0
        electrons = 0.0
        for _z, frac, name in species:
            if frac <= 0.0:
                continue
            path = str(Path(root) / name)
            if not Path(path).is_file():
                continue
            sel, extra = _en01_species_sel(path, te_eV, ti_eV, den_e, den_n, frac)
            sel_sum += sel
            electrons += extra
        den_e = den_i + electrons
    # en_01_c: qlos_imp = qlos_imp + sel(i)*1e-1, alfa_loss = 1.
    return 0.1 * sel_sum


def _en01_temperatures(te_eV, ti_eV, ne_m3, nd_m3, n0_m3, ip_A, R_m, a_m, kappa,
                       zeff, pec_W, dt_s, tau_s, qlos_imp: float = 0.0) -> tuple[float, float]:
    """One ``mat_prep`` step of the electron and ion temperatures. ``i_temp = 1``."""
    if dt_s <= 0.0:
        return float(te_eV), float(ti_eV)
    p = en01_powers(te_eV, ti_eV, ne_m3, nd_m3, n0_m3, ip_A, R_m, a_m, kappa, zeff, pec_W)
    te, ti = p["te"], p["ti"]
    ne, ni, nd = p["ne"], p["ni"], p["nd"]
    delta, alfa = p["delta"], _EN01_ALFA
    tay = max(float(dt_s), 1.0e-9)
    tau = max(float(tau_s), 1.0e-9)
    # f1_1 = -P_ioniz - P_rad - qlos_imp*alfa_loss, and alfa_loss is 1.
    f1_1 = -p["p_ion"] - p["p_rad"] - float(qlos_imp)
    a11 = alfa * ne / tay + delta * ne * ni / te ** 1.5 + alfa * ne / tau - f1_1 / te
    a12 = -delta * ne * nd / te ** 1.5
    a22 = alfa * ni / tay + delta * ne * ni / te ** 1.5 + alfa * ni / tau + p["p_ch"]
    f1 = p["p_oh"] + p["p_ech"] + alfa * ne * te / tay
    f2 = p["p_ch"] * _EN01_T0 + alfa * ni * ti / tay
    det = a11 * a22 - a12 * a12
    if not np.isfinite(det) or abs(det) < 1.0e-30:
        return float(te_eV), float(ti_eV)
    te_n = (f1 * a22 - a12 * f2) / det
    ti_n = (a11 * f2 - a12 * f1) / det
    if not np.isfinite(te_n) or not np.isfinite(ti_n):
        return float(te_eV), float(ti_eV)
    return float(te_n * 1.0e3), float(ti_n * 1.0e3)


# Vessel numbers written in ``en_01_c`` before the EXL override. 15MA does not set that override.
_EN01_RVES = 6.2
_EN01_AVES = 2.09
_EN01_EVES = 1.9
_EN01_PSI_N = 0.99
_EN01_G_GAIN = 50.0


def _en01_volumes(R_m, a_m, kappa, te_eV, ne_m3) -> tuple[float, float, float]:
    """Current ``V_p``, ``V_n`` and ``V_v0`` from the geometry block in ``en_01_c``."""
    te = max(float(te_eV) / 1.0e3, 1.0e-8)
    ne = _n20(ne_m3)
    R = max(float(R_m), 1.0e-3)
    a = max(float(a_m), 1.0e-3)
    # en_01 prints elong = 1 through the expansion. The plasma kappa is not this factor.
    elong = 1.0
    del kappa
    v_p = 2.0 * np.pi * R * np.pi * a * a * elong
    v_v = 2.0 * np.pi * _EN01_RVES * np.pi * _EN01_AVES ** 2 * _EN01_EVES
    siz = _en01_siz(te)
    v0 = 4.38e5 * float(np.sqrt(_EN01_T0 / _EN01_AD))
    p_lambda = v0 / max(ne * siz * 1.0e7, 1.0e-30)
    x = 2.0 * p_lambda / a
    v_n = v_p * min(float(x), 1.0)
    return float(v_p), float(v_n), float(v_v + v_n - v_p)


def en01_particles(n_d_m3, n0_m3, ne_m3, n_prog_m3, R_m, a_m, kappa, dt_s, tau_s, te_eV, t_a_s,
                   v_p0=None, v_v00=None):
    """Particle matrix in ``en_01_c`` when ``i_min = 0``.

    The 1.200 s print is ``k_dm0 = 0``, ``g_v = 0``. ``g_vx = g_gain*V_v`` is
    used only when ``k_dm0 = 1``. With ``g_v = 0`` the gas-puff terms drop out
    of ``a21`` and ``f2``. ``f1`` uses ``V_p0`` and ``f2`` uses ``V_v00``, the
    volumes ``time_step_00`` saved. ``en_01_min_c`` returns before its body.
    """
    if dt_s <= 0.0:
        return float(n_d_m3), float(n0_m3)
    te = max(float(te_eV) / 1.0e3, 1.0e-8)
    ne = _n20(ne_m3)
    nd0 = _n20(n_d_m3)
    n00 = _n20(n0_m3)
    prog = _n20(n_prog_m3)
    v_p, v_n, v_v0 = _en01_volumes(R_m, a_m, kappa, te_eV, ne_m3)
    v_v = 2.0 * np.pi * _EN01_RVES * np.pi * _EN01_AVES ** 2 * _EN01_EVES
    # time_step_00 saved these. The first call has not, so they are the current volumes.
    v_p_old = float(v_p if v_p0 is None or not np.isfinite(v_p0) else v_p0)
    v_v_old = float(v_v0 if v_v00 is None or not np.isfinite(v_v00) else v_v00)
    tay = max(float(dt_s), 1.0e-9)
    tay_p = max(float(tau_s), 1.0e-9)
    t_a = max(float(t_a_s), 0.0)
    # Printed at 1.200 s: k_dm0 = 0, g_v = 0. g_vx = g_gain*V_v only if k_dm0 = 1.
    k_dm0 = 0
    g_v = _EN01_G_GAIN * v_v if k_dm0 == 1 else 0.0
    siz = _en01_siz(te)
    a11 = v_p / tay + v_p / tay_p
    a12 = -ne * siz * 1.0e7 * v_n
    a21 = -_EN01_PSI_N * v_p / tay_p + g_v * (1.0 + t_a / tay)
    a22 = v_v0 / tay + ne * siz * 1.0e7 * v_n
    f1 = v_p_old * nd0 / tay
    f2 = v_v_old / tay * n00 + g_v * (prog + t_a / tay * nd0)
    det = a11 * a22 - a12 * a21
    if not np.isfinite(det) or abs(det) < 1.0e-30:
        return float(n_d_m3), float(n0_m3)
    nd = (f1 * a22 - a12 * f2) / det
    n0 = (a11 * f2 - a21 * f1) / det
    if not np.isfinite(nd) or not np.isfinite(n0):
        return float(n_d_m3), float(n0_m3)
    if n0 < 1.0e-9:
        n0 = 1.0e-9
        nd = (f1 - a12 * n0) / a11
    return float(nd * 1.0e20), float(n0 * 1.0e20)


def step_zerod_dina(state: ZerodState, dt: float, pec_W: float, *, n_d_target: float, bt_T: float,
                    kappa: float = 1.0, ip_override: float | None = None,
                    p_oh_W: float | None = None, q_edge: float | None = None,
                    f_be: float = 0.0, f_w: float = 0.0, imp_dir: str = "",
                    anom: float = 1.0) -> ZerodState:
    """ITER breakdown and phase C. ``equil`` calls ``en_01`` three times.

    ``en_01_min_c`` returns on its first line, so the extra call does nothing.
    Between the three calls the source updates impurities. This step uses the
    existing beryllium and tungsten fractions for that update. ``p_oh_W`` is
    not the heating term. ``step_zerod`` is not used.
    """
    del p_oh_W
    dt = max(float(dt), 0.0)
    R, a = float(state.R), float(state.a)
    kappa = max(float(kappa), 0.2)
    prog = max(float(n_d_target), 1.0e12)
    n_d = max(float(state.n_d), 0.0)
    Ip = float(state.Ip if ip_override is None else ip_override)
    Te, Ti, n0 = float(state.Te), float(state.Ti), float(state.n0)
    bt = abs(float(bt_T))
    t_a = float(getattr(state, "tau_e", 0.0))
    if not np.isfinite(t_a) or t_a < 0.0:
        t_a = 0.0
    tau = 1.0e-4
    branch = ""
    q_used = float("nan")
    ne = max(float(state.ne), 1.0e12)
    zeff = 1.0
    p_line = 0.0
    qlos = 0.0
    # time_step_00 writes n_d0, n00, V_p0 and V_v00 once, after the three calls.
    n_d0 = n_d
    n00 = n0
    v_p0 = float(getattr(state, "v_p0", float("nan")))
    v_v00 = float(getattr(state, "v_v00", float("nan")))
    if not np.isfinite(v_p0) or not np.isfinite(v_v00):
        v_p0, _, v_v00 = _en01_volumes(R, a, kappa, Te, ne)
    v_p_used = float(v_p0)
    v_p_now, v_v0_now = v_p0, v_v00
    for _ in range(3):
        # sel is the value en_loss wrote on the previous pass.
        qlos = en01_qlos_imp(Te, Ti, n_d, n0, f_be, f_w, imp_dir)
        comp = _impurity_0d(max(Te, 0.2), max(n_d, 1.0), f_be, f_w, imp_dir)
        ne = float(comp["ne"])
        zeff = float(comp["zeff"])
        p_line = float(comp["p_line"])
        powers = en01_powers(Te, Ti, ne, n_d, n0, Ip, R, a, kappa, zeff, pec_W)
        p_abs = (powers["p_oh"] + powers["p_ech"]) * 1.0e6 * powers["v_p"]
        if q_edge is not None and np.isfinite(q_edge) and float(q_edge) > 0.0:
            q_used = float(q_edge)
        else:
            q_used = q_cylindrical(R, a, bt, Ip, kappa)
        tau, branch = mix_confinement(
            q_used, tau_bohm_s(a, bt, Te), tau_iter98l_s(Ip, bt, ne, R, a, kappa, p_abs),
        )
        tau = max(float(tau) * float(anom), 1.0e-6)
        if dt > 0.0:
            v_p_now, _, v_v0_now = _en01_volumes(R, a, kappa, Te, ne)
            n_d, n0 = en01_particles(
                n_d0, n00, ne, prog, R, a, kappa, dt, tau, Te, t_a,
                v_p0=v_p0, v_v00=v_v00,
            )
            te_new, ti_new = _en01_temperatures(
                Te, Ti, ne, n_d, n0, Ip, R, a, kappa, zeff, pec_W, dt, tau, qlos,
            )
            # The 1.304 s step wrote 2.6e9 eV and the next Te0 was 1e14 eV.
            # That value is not an en_01 temperature and does not replace the previous one.
            if np.isfinite(te_new) and np.isfinite(ti_new) and 0.2 <= te_new <= 1.0e6 and 0.0 <= ti_new <= 1.0e6:
                Te, Ti = te_new, ti_new
        t_a = tau
    comp = _impurity_0d(Te, max(n_d, 1.0), f_be, f_w, imp_dir)
    ne = float(comp["ne"])
    zeff = float(comp["zeff"])
    p_line = float(comp["p_line"])
    if 1.198 <= state.t_s + dt <= 1.220:
        print(
            f"en01-vol t={state.t_s + dt:.3f} V_p={v_p_now:.4f} V_p0={v_p_used:.4f} "
            f"a={a:.4f} R={R:.4f}",
            flush=True,
        )
    return ZerodState(
        state.t_s + dt,
        float(np.clip(ne, 1e12, 5e20)), float(Te), float(Ti),
        float(np.clip(n_d, 0.0, 5e20)), float(np.clip(n0, 1.0e11, 5e20)),
        float(Ip), R, a, state.Z,
        tau_e=float(tau), zeff=float(zeff), q_edge=float(q_used), tau_branch=str(branch),
        p_line=float(p_line), f_be=float(f_be), f_w=float(f_w), n_prog=float(prog),
        qlos_imp=float(qlos), v_p0=float(v_p_now), v_v00=float(v_v0_now),
        en01_filt=getattr(state, "en01_filt", None),
        en01_R=float(getattr(state, "en01_R", float("nan"))),
        en01_wide=bool(getattr(state, "en01_wide", False)),
        en01_half=float(getattr(state, "en01_half", float("nan"))),
    )
