"""DINA transport pieces used by ``equil2``: density, charge, χ, ENERGY.

L-mode heat transport is Bohm/gyro-Bohm (``Bohm_gyroBohm_L.f``). H-mode heat
transport is Coppi–Tang with the Kessel and pedestal multipliers in
``eni_imp_H.f``. Density is scaled to the volume averages in ``n_d.dat`` and
``dens.dat``. Electron density follows quasineutrality. The current profile
diffuses at the neoclassical conductivity; the drive current is zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.constants import E_CHARGE, MU0
from cedes.dina.conductivity import sauter_sigma
from cedes.transport.atomic import coronal_profile, line_power_density

def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, x)

N_RHO = 31


def rho_grid(n: int = N_RHO) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def shell_dV(R: float, kappa: float, a: float, rho: np.ndarray) -> np.ndarray:
    """Toroidal volume of each shell between ρ nodes, m³."""
    return 2.0 * np.pi ** 2 * float(R) * float(kappa) * float(a) ** 2 * np.diff(rho ** 2)


def volume_average(y: np.ndarray, dV: np.ndarray) -> float:
    shell = 0.5 * (y[:-1] + y[1:])
    tot = float(np.sum(dV))
    if tot <= 0.0:
        return float(y[0])
    return float(np.sum(shell * dV) / tot)


def scale_to_average(y: np.ndarray, dV: np.ndarray, target: float) -> np.ndarray:
    """Multiply the whole profile so its volume average equals ``target``."""
    if target <= 0.0:
        return np.zeros_like(y)
    avg = volume_average(y, dV)
    if avg <= 0.0:
        out = np.full_like(y, float(target))
        return out
    return y * (float(target) / avg)


@dataclass
class Charge:
    ne: np.ndarray
    ni: np.ndarray
    zeff: np.ndarray
    n_imp: dict
    z_mean: dict
    q_line: np.ndarray


def quasineutral(n_d, n_t, n_he, te, fractions: dict[str, float], imp_dir: str, z4: int = 10) -> Charge:
    """n_e = Σ Z n. Fractions multiply n_D + n_T, as in ``eni_imp_H.f``."""
    fuel = np.maximum(n_d + n_t, 0.0)
    rows = []
    species = (
        ("Be", 4, fractions.get("Be", 0.0), False),
        ("W", 74, fractions.get("W", 0.0), False),
        ("Ar", 18, fractions.get("Ar", 0.0), False),
        ("Ne" if z4 == 10 else f"Z{z4}", int(z4), fractions.get("Ne", 0.0), False),
        ("He", 2, 0.0, True),
    )
    for name, znum, frac, is_he in species:
        path = f"{imp_dir}/sp{znum}.dat"
        try:
            zm, z2, rad = coronal_profile(path, te)
        except (OSError, ValueError):
            continue
        nk = np.maximum(n_he, 0.0) if is_he else np.maximum(float(frac), 0.0) * fuel
        rows.append((name, nk, zm, z2, rad, is_he))
    ne = fuel.copy()
    num = fuel.copy()
    ni = fuel + np.maximum(n_he, 0.0)
    n_imp, z_mean = {}, {}
    for name, nk, zm, _z2, _rad, is_he in rows:
        ne = ne + zm * nk
        num = num + _z2 * nk
        if not is_he:
            ni = ni + nk
        n_imp[name] = nk
        z_mean[name] = zm
    ne = np.maximum(ne, 1.0)
    q_line = np.zeros_like(fuel)
    base = np.maximum(fuel, 1.0)
    for _name, nk, _zm, _z2, rad, _is_he in rows:
        # DINA's line term is L_z n_e² f, with f = n_k / (n_D + n_T).
        q_line = q_line + line_power_density(rad, ne, nk / base)
    zeff = np.maximum(num / ne, 1.0)
    return Charge(ne=ne, ni=np.maximum(ni, 1.0), zeff=zeff, n_imp=n_imp, z_mean=z_mean, q_line=q_line)


def q_profile(rho, I_enc, Ip, R, a, kappa, Bt) -> np.ndarray:
    ip_MA = max(abs(float(Ip)) / 1.0e6, 1.0e-8)
    q_a = 5.0 * max(float(a), 1e-3) ** 2 * abs(float(Bt)) / (max(float(R), 0.05) * ip_MA)
    q_a *= (1.0 + max(float(kappa), 0.2) ** 2) / 2.0
    enc = np.maximum(np.asarray(I_enc, dtype=np.float64), 0.0)
    q = np.empty_like(enc)
    ratio = (rho ** 2) * abs(float(Ip)) / np.maximum(enc, 1.0)
    q[1:] = q_a * ratio[1:]
    q[0] = q[1]
    return np.clip(q, 0.05, 200.0)


def ienc_of_psi(rho, psi, R) -> np.ndarray:
    """I_enc = ρ (dΨ/dρ) / (μ0 R), Ψ in weber, from the circular Ampere law."""
    dpsi = np.gradient(np.asarray(psi, dtype=np.float64), rho)
    enc = rho * dpsi / (MU0 * max(float(R), 0.05))
    enc[0] = 0.0
    enc = np.maximum.accumulate(np.maximum(enc, 0.0))
    return enc


def psi_of_ienc(rho, enc, R) -> np.ndarray:
    """Integrate dΨ/dρ = μ0 R I_enc / ρ, with Ψ(1) = 0."""
    dpsi = np.zeros_like(rho)
    dpsi[1:] = MU0 * float(R) * enc[1:] / np.maximum(rho[1:], 1e-8)
    # trapezoid from the edge inward
    psi = np.zeros_like(rho)
    for i in range(rho.size - 2, -1, -1):
        psi[i] = psi[i + 1] + 0.5 * (dpsi[i] + dpsi[i + 1]) * (rho[i + 1] - rho[i])
    return psi


def parabolic_ienc(Ip: float, rho: np.ndarray) -> np.ndarray:
    """j ∝ (1-ρ²) on an elliptical annulus, I_enc(1) = Ip."""
    x = rho ** 2
    # ∫_0^ρ (1-s) s d area-weight: I ∝ ρ² (1 - ρ²/2) normalised at 1
    shape = x * (1.0 - 0.5 * x)
    shape = shape / max(float(shape[-1]), 1e-30)
    return abs(float(Ip)) * shape


def internal_inductance(rho, enc, Ip) -> float:
    ba = 1.0
    # B_θ ∝ I_enc / ρ, B_a ∝ Ip
    b = np.zeros_like(rho)
    b[1:] = enc[1:] / np.maximum(rho[1:], 1e-8) / max(abs(float(Ip)), 1.0)
    # li = 2 ∫ B² ρ dρ / B_a², and B/B_a = b
    integ = float(_trapz(b ** 2 * rho, rho))
    return float(np.clip(2.0 * integ, 0.3, 3.0))


def j_of_ienc(rho, enc, a, kappa) -> np.ndarray:
    """Toroidal current density, A/m². dA = 2π κ a² ρ dρ."""
    denc = np.gradient(enc, rho)
    area_factor = 2.0 * np.pi * max(float(kappa), 0.2) * max(float(a), 1e-3) ** 2
    j = np.zeros_like(rho)
    j[1:] = denc[1:] / (area_factor * np.maximum(rho[1:], 1e-8))
    j[0] = j[1]
    return np.maximum(j, 0.0)


def bootstrap_j(rho, enc, te, ti, ne, ni, a, R, kappa) -> np.ndarray:
    """Order-of-magnitude Sauter bootstrap, same sign as the ohmic current."""
    p = E_CHARGE * (ne * te + ni * ti)
    dp = np.gradient(p, rho) / max(float(a), 1e-3)
    eps = np.clip(rho * float(a) / max(float(R), 0.05), 0.0, 0.8)
    btheta = np.zeros_like(rho)
    btheta[1:] = MU0 * enc[1:] / (2.0 * np.pi * np.maximum(rho[1:] * a, 1e-4))
    btheta[0] = btheta[1]
    raw = 0.5 * np.sqrt(eps) * np.maximum(-dp, 0.0) / np.maximum(btheta, 1e-3)
    return np.maximum(raw, 0.0)


def diffuse_current(rho, enc, te, ne, zeff, q, R, a, kappa, Ip, dt) -> np.ndarray:
    """Resistive relaxation of I_enc at fixed total current. No ECCD source.

    The stationary ohmic current follows σ(ρ). The time constant is the local
    resistive time μ0 (ρ a)² / η. Bootstrap is kept and the ohmic part is what
    diffuses.
    """
    sigma = np.maximum(sauter_sigma(te, ne, q, R, rho * a / max(R, 0.05), zeff), 1.0)
    j = j_of_ienc(rho, enc, a, kappa)
    j_bs = np.minimum(
        bootstrap_j(rho, enc, te, te, ne, ne, a, R, kappa),
        0.8 * np.maximum(j, 0.0) + 1.0,
    )
    eta = 1.0 / sigma
    tau = np.clip(MU0 * np.maximum(rho * a, a / rho.size) ** 2 / eta, 1.0e-4, 1.0e4)
    weight = 2.0 * np.pi * kappa * a ** 2 * np.maximum(rho, 0.0)
    i_bs_raw = float(_trapz(j_bs * weight, rho))
    i_bs = float(np.clip(i_bs_raw, 0.0, 0.45 * abs(Ip)))
    i_ohm = max(abs(float(Ip)) - i_bs, 0.05 * abs(float(Ip)))
    sig_int = float(_trapz(sigma * weight, rho))
    j_ohm_tgt = sigma * (i_ohm / max(sig_int, 1e-12))
    if i_bs_raw > 0.0:
        j_bs = j_bs * (i_bs / i_bs_raw)
    j_tgt = j_ohm_tgt + j_bs
    relax = 1.0 - np.exp(-float(dt) / tau)
    j_new = np.maximum(j + relax * (j_tgt - j), 0.0)
    # Reconstruct I_enc and pin the edge to Ip.
    dI = j_new * 2.0 * np.pi * kappa * a ** 2 * rho
    enc_new = np.zeros_like(rho)
    for i in range(1, rho.size):
        enc_new[i] = enc_new[i - 1] + 0.5 * (dI[i] + dI[i - 1]) * (rho[i] - rho[i - 1])
    if enc_new[-1] > 0.0:
        enc_new *= abs(float(Ip)) / enc_new[-1]
    enc_new[0] = 0.0
    enc_new[-1] = abs(float(Ip))
    return enc_new


def skin_diffuse(rho, enc, te, ne, zeff, q, R, a, kappa, Ip_new, dt) -> np.ndarray:
    """Resistive diffusion of I_enc with the edge held at the new ``Ip``.

    Cylinder of radius ``a√κ`` (the area weight of :func:`j_of_ienc`):
    ∂I/∂t = (ρ / μ0 a²κ) ∂/∂ρ[(η/ρ) ∂I/∂ρ], I(0) = 0, I(1) = Ip_new,
    backward Euler. A change of ``Ip`` enters at the edge and diffuses
    inward, as in the upstream current diffusion after the 2-D handover.
    """
    rho = np.asarray(rho, dtype=np.float64)
    n = rho.size
    h = float(rho[1] - rho[0])
    sigma = np.maximum(sauter_sigma(te, ne, q, R, np.clip(rho * a / max(R, 0.05), 1e-4, 0.9), zeff), 1.0)
    eta = 1.0 / sigma
    eta_h = 0.5 * (eta[:-1] + eta[1:])
    rho_h = 0.5 * (rho[:-1] + rho[1:])
    g = eta_h / rho_h / h
    c = float(dt) * rho / (MU0 * max(float(a), 1e-3) ** 2 * max(float(kappa), 0.2) * h)
    A = np.zeros((n, n), dtype=np.float64)
    b = np.asarray(enc, dtype=np.float64).copy()
    A[0, 0] = 1.0
    b[0] = 0.0
    A[-1, -1] = 1.0
    b[-1] = abs(float(Ip_new))
    for i in range(1, n - 1):
        A[i, i - 1] = -c[i] * g[i - 1]
        A[i, i] = 1.0 + c[i] * (g[i - 1] + g[i])
        A[i, i + 1] = -c[i] * g[i]
    enc_new = np.linalg.solve(A, b)
    enc_new = np.minimum(np.maximum.accumulate(np.maximum(enc_new, 0.0)), abs(float(Ip_new)))
    enc_new[0] = 0.0
    enc_new[-1] = abs(float(Ip_new))
    return enc_new


def bohm_gyrobohm(rho, te, ne, q, a, Bt) -> tuple[np.ndarray, np.ndarray]:
    """χ_e = χ_B + χ_gB, χ_i = 2 χ_B + 0.5 χ_gB, m²/s, on nodes.

    ``hi_Bohm = 2e-4 (a/B) |d(n T)/dρ_m| / n * q²`` and
    ``hi_gBohm = 5e-6 sqrt(Te) / B² |dTe/dρ_m|``, with ρ_m = ρ a in metres.
    """
    te = np.maximum(np.asarray(te, dtype=np.float64), 1.0)
    ne = np.maximum(np.asarray(ne, dtype=np.float64), 1.0)
    q = np.maximum(np.asarray(q, dtype=np.float64), 0.05)
    r = rho * max(float(a), 1e-3)
    d_nT = np.gradient(ne * te, r)
    d_T = np.gradient(te, r)
    btor = max(abs(float(Bt)), 0.05)
    chi_b = 2.0e-4 * (float(a) / btor) * np.abs(d_nT) / ne * q ** 2
    chi_g = 5.0e-6 * np.sqrt(te) / btor ** 2 * np.abs(d_T)
    chi_b[0] = chi_b[1]
    chi_g[0] = chi_g[1]
    # Flat-profile limit from the DINA Bohm time τ = 3e-3 a² B / T_keV,
    # χ ~ T_keV / (3e-3 B). The gradient form is zero on a flat T.
    chi_floor = (te / 1.0e3) / (3.0e-3 * btor)
    chi_e = np.maximum(chi_b + chi_g, np.maximum(chi_floor, 1.0e-5))
    chi_i = np.maximum(2.0 * chi_b + 0.5 * chi_g, np.maximum(chi_floor, 1.0e-5))
    return chi_e, chi_i


def tau_goldston(Ip, R, a, kappa, W, A=2.0) -> float:
    """Goldston L-mode time in seconds. ``A`` is unused.

    ``dop_imp_new.f:511-515`` writes ``tego = alfa4**2 / wen2`` with
    ``pot = 0.5*(2+3)``. The unit factors inside ``duh4`` are:

    | DINA | file unit | factor in ``duh4`` | SI |
    | --- | --- | --- | --- |
    | ``tpl`` | kA | ``* 0.001`` | MA |
    | ``rs`` | cm | ``* 0.01`` inside ``**1.75`` | m |
    | ``eu`` | cm | ``* 0.01`` inside ``**(-0.37)`` | m |
    | ``alfa4`` | ms·kJ^0.5 | ``* 1e3`` | s·MJ^0.5 |
    | ``wen2`` | kJ | — | MJ = J / 1e6 |
    | ``tego`` | ms | ``alfa4**2 / wen2`` | s = alfa_s**2 / W_MJ |

    So ``tau = alfa_s**2 / (W/1e6)`` with
    ``alfa_s = 0.037 Ip[MA] R**1.75 a**(-0.37) κ**0.5 (pot/1.5)**0.5``.
    """
    _ = A
    pot = 0.5 * (2.0 + 3.0)
    ip_MA = abs(float(Ip)) / 1.0e6
    alfa_s = (
        0.037 * ip_MA
        * max(float(R), 1.0e-6) ** 1.75
        * max(float(a), 1.0e-6) ** (-0.37)
        * max(float(kappa), 1.0e-6) ** 0.5
        * (pot / 1.5) ** 0.5
    )
    w_MJ = float(W) / 1.0e6
    if w_MJ <= 0.0 or alfa_s <= 0.0:
        return float("inf")
    return float(alfa_s ** 2 / w_MJ)


def tau_ohmic_neo(nbar20, Ip, R, a, kappa, Bt) -> float:
    """Neo-Alcator ohmic confinement time, seconds.

    ``teoh = 0.14 κ (a R) Bt**1.1 γ / (1 + 0.64 Bt κ**2 γ**2)``,
    ``γ = n̄_20 π a**2 / Ip[MA]``. ``dop_imp_new.f:580-583`` multiplies by
    1000 because DINA time is milliseconds; this returns seconds.
    """
    ip_MA = max(abs(float(Ip)) / 1.0e6, 1.0e-12)
    gamma = float(nbar20) * np.pi * float(a) ** 2 / ip_MA
    bt = abs(float(Bt))
    kap = float(kappa)
    numer = 0.14 * kap * (float(a) * float(R)) * bt ** 1.1 * gamma
    denom = 1.0 + 0.64 * bt * kap ** 2 * gamma ** 2
    return float(numer / denom)


def chi_ohmic_scaled(rho, a, zhib, tau_go):
    """``χ_e = zhib a**2 (0.3+ρ**2) / τ_Go`` in m²/s, ``χ_i = 2 χ_e``.

    Upstream ``higo`` is cm²/ms and ``x_e = 0.1 higo`` converts it. With
    ``a`` in metres and ``τ_Go`` in seconds the 0.1 and the cm/ms factors cancel.
    """
    rho = np.asarray(rho, dtype=np.float64)
    chi_e = float(zhib) * float(a) ** 2 * (0.3 + rho ** 2) / float(tau_go)
    return chi_e, 2.0 * chi_e


def update_zhib(zhib, tau_e, tau_oh) -> float:
    """``zhib ← ½[zhib + zhib(½ + ½ τ_E/τ_oh)]``. ``τ_E`` is capped at 10 s."""
    tene = min(float(tau_e), 10.0)
    tepr = float(tau_oh)
    z0 = float(zhib)
    updated = z0 * (0.5 + 0.5 * tene / tepr)
    return float(0.5 * (z0 + updated))


def edge_conduction_power(rho, T, n, chi, R, a, kappa, t_edge) -> float:
    """Conductive power in W through the last face of ``_conduction_step``.

    Same face conductance as ``_conduction_step`` on the nodal volumes of
    ``energy_step``. Evaluated on the post-step ``T``, which is the flux of the
    last implicit substep.
    """
    rho = np.asarray(rho, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    dV = shell_dV(R, kappa, a, rho)
    vol = np.zeros_like(rho)
    vol[0] = 0.5 * dV[0]
    vol[-1] = 0.5 * dV[-1]
    vol[1:-1] = 0.5 * (dV[:-1] + dV[1:])
    i = int(rho.size - 2)
    drho = float(rho[1] - rho[0])
    surf = vol[i] / max(float(a) * drho, 1e-8)
    n_f = 0.5 * (n[i] + n[i + 1])
    chi_f = 0.5 * (chi[i] + chi[i + 1])
    G = max(n_f, 1.0) * E_CHARGE * max(chi_f, 1e-5) * surf / max(float(a), 1e-3)
    return float(G * (float(T[i]) - float(t_edge)))


def tau_conductive(W, p_cond_e, p_cond_i, tau_oh) -> float:
    """``tene = wen2 / (welt + wiot + 1e-8)``, ``tene <= 0 -> tepr``.

    ``dop_imp_new.f:459, 688-691``. ``1e-8`` MW is 0.01 W. The 10 s cap stays
    in ``update_zhib``.
    """
    tene = float(W) / (float(p_cond_e) + float(p_cond_i) + 0.01)
    if tene <= 0.0:
        return float(tau_oh)
    return float(tene)


def coppi_tang(rho, te, ne, q95, R, a, Bt, p_tot, zeff, h_mode: bool) -> tuple[np.ndarray, np.ndarray]:
    """Coppi–Tang χ, m²/s, with the H-mode pedestal factor and ``coef_kessel``.

    Geometric weights that DINA takes from the equilibrium (``forme``, ``V'``,
    ``|∇Φ|²``) are the circular large-aspect reductions: heating fraction
    inside ρ, V' ∝ ρ, |∇Φ|² from Φ ∝ ρ².
    """
    rho = np.asarray(rho, dtype=np.float64)
    ne = np.maximum(np.asarray(ne, dtype=np.float64), 1.0)
    te = np.maximum(np.asarray(te, dtype=np.float64), 1.0)
    q = float(np.clip(q95, 2.0, 6.0))
    a121, a122, a123, a126 = 0.08, 0.42, 0.5, 1.0
    a3003, a3011, alphar = 0.1, 0.925, 0.5
    alphaq = max(q + a123, 2.0)
    # Cumulative heating fraction for a centrally peaked source.
    forme = np.clip(1.0 - (1.0 - rho ** 2) ** 2, 1.0e-4, 1.0)
    Phi_b = abs(float(Bt)) * np.pi * max(float(a), 1e-3) ** 2
    tflux = rho ** 2
    expo = np.exp(0.667 * alphaq * tflux)
    # V' = dV/dΦ ∝ R a² / (Bt a²) * ρ / ρ = R / Bt on this normalisation,
    # times the ρ Jacobian already inside ``common`` the way eni_imp writes it.
    vprime = np.maximum(2.0 * np.pi * float(R) / max(abs(float(Bt)), 0.05) * np.ones_like(rho), 1e-8)
    common = 8.0 * np.pi ** 2 * (ne[0] / (ne * vprime)) * float(R) * Phi_b * expo
    gzero = abs(float(R) * float(Bt))
    ptot = max(float(p_tot), 1.0)
    chiaux = a121 * 7.5e8 * (ptot / ne[0]) ** 0.6 / ((gzero * q) ** 0.8 * max(float(a), 1e-3) ** 0.2)
    chiohm = (
        a122 * 1.25e20 / ne[0] * max(float(a), 1e-3) * gzero ** 0.3
        * np.maximum(zeff, 1.0) ** 0.2 * (1.0 + 0.25 * alphar)
        / (max(float(R), 1e-3) ** 2.2 * q ** 1.6)
    )
    chi0 = np.sqrt(chiohm ** 2 + chiaux ** 2)
    if h_mode:
        fh = np.where(tflux >= a3011, a3003, 1.0)
        kessel = 1.2
    else:
        fh = np.ones_like(rho)
        kessel = 2.5
    gps = np.maximum((2.0 * rho * Phi_b) ** 2, 1e-10)
    chi = forme * common * chi0 * fh / gps
    chi = chi * kessel
    chi = np.where(rho <= 0.925, chi * 1.55, chi)
    chi = np.maximum(chi, 1.0e-5)
    return chi, a126 * chi


def _conduction_step(rho, T, n, chi, dV_node, a, q_src, dt, t_edge) -> np.ndarray:
    """Implicit finite-volume step. ``T[-1]`` is held at ``t_edge``."""
    nnode = T.size
    T = np.array(T, dtype=np.float64, copy=True)
    T[-1] = t_edge
    # Face conductance: power (W) per eV difference. Area ≈ dV/dr / thickness factor.
    # Use G = n χ S / a, S = dV / (a ρ-shell) roughly  dV_shell / (a dρ) / 1.
    dρ = float(rho[1] - rho[0])
    G = np.zeros(nnode - 1)
    for i in range(nnode - 1):
        n_f = 0.5 * (n[i] + n[i + 1])
        chi_f = 0.5 * (chi[i] + chi[i + 1])
        # shell volume / (a dρ) is the surface area
        if i < dV_node.size:
            surf = dV_node[min(i, dV_node.size - 1)] / max(a * dρ, 1e-8)
        else:
            surf = dV_node[-1] / max(a * dρ, 1e-8)
        # Power flux is n χ e ∇T with T in eV, so the face conductance is in W/eV.
        G[i] = max(n_f, 1.0) * E_CHARGE * max(chi_f, 1e-5) * surf / max(a, 1e-3)
    vol = np.maximum(dV_node, 1e-6)
    # nodes 0..n-2 evolve; capacity 3/2 e n Vol
    m = nnode - 1
    cap = 1.5 * E_CHARGE * np.maximum(n[:m], 1.0) * vol[:m]
    A = np.zeros((m, m))
    rhs = cap * T[:m] + np.asarray(q_src[:m], dtype=np.float64) * vol[:m] * dt
    for i in range(m):
        A[i, i] = cap[i]
        if i > 0:
            g = G[i - 1] * dt
            A[i, i] += g
            A[i, i - 1] -= g
        g_r = G[i] * dt
        A[i, i] += g_r
        if i + 1 < m:
            A[i, i + 1] -= g_r
        else:
            rhs[i] += g_r * t_edge
    try:
        Tn = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        Tn = T[:m]
    out = np.empty(nnode)
    out[:m] = np.clip(Tn, 2.0, 1.0e5)
    out[-1] = t_edge
    return out


def energy_step(rho, te, ti, charge: Charge, chi_e, chi_i, enc, Ip, R, a, kappa,
                p_aux_e, p_aux_i, dt, t_edge, h_mode: bool, q) -> tuple[np.ndarray, np.ndarray, float]:
    """One ENERGY step: ohmic, auxiliary, exchange, radiation, conduction.

    Auxiliary deposition follows ``eni_imp_H.f``: L-mode flat on ρ≤1/3, H-mode
    (1-ρ^1.5)². Both are normalised to the requested watts.
    """
    dV = shell_dV(R, kappa, a, rho)
    # nodal volumes: half-shells
    vol = np.zeros_like(rho)
    vol[0] = 0.5 * dV[0]
    vol[-1] = 0.5 * dV[-1]
    vol[1:-1] = 0.5 * (dV[:-1] + dV[1:])
    sigma = sauter_sigma(
        te, charge.ne, q, R,
        np.clip(rho * a / max(R, 0.05), 1e-4, 0.9), charge.zeff,
    )
    # q profile passed by caller via a dummy; recompute j
    j = j_of_ienc(rho, enc, a, kappa)
    j_bs = bootstrap_j(rho, enc, te, ti, charge.ne, charge.ni, a, R, kappa)
    j_ohm = np.maximum(j - j_bs, 0.0)
    eta = 1.0 / np.maximum(sigma, 1.0)
    q_oh = eta * j_ohm ** 2
    shape = np.zeros_like(rho)
    if h_mode:
        shape = np.maximum(1.0 - rho ** 1.5, 0.0) ** 2
    else:
        shape = np.where(rho <= 1.0 / 3.0, 1.0, 0.0)
    def _deposit(power, shape):
        raw = shape * np.ones_like(rho) if np.ndim(shape) == 0 else shape
        integ = float(np.sum(0.5 * (raw[:-1] + raw[1:]) * dV))
        if integ <= 0.0 or power == 0.0:
            return np.zeros_like(rho)
        return raw * (float(power) / integ)
    q_e = q_oh + _deposit(p_aux_e, shape)
    q_i = _deposit(p_aux_i, shape)
    q_brem = 5.35e-37 * charge.zeff * charge.ne ** 2 * np.sqrt(np.maximum(te, 1.0) / 1.0e3)
    thermal = 1.5 * E_CHARGE * charge.ne * np.maximum(te, 2.0)
    cool_cap = 0.4 * thermal / max(float(dt), 1.0e-6)
    q_e = q_e - np.minimum(q_brem + charge.q_line, cool_cap)
    # collisional exchange, zerod_dina coefficient
    q_ei = 3.6e-37 * charge.ne * charge.ni * (te - ti) / np.maximum(te / 1.0e3, 1.0e-3) ** 1.5
    q_e = q_e - q_ei
    q_i = q_i + q_ei
    nsub = max(int(np.ceil(float(dt) / 2.0e-3)), 1)
    h = float(dt) / nsub
    te_n = np.array(te, copy=True)
    ti_n = np.array(ti, copy=True)
    for _ in range(nsub):
        te_n = _conduction_step(rho, te_n, charge.ne, chi_e, vol, a, q_e, h, t_edge)
        ti_n = _conduction_step(rho, ti_n, charge.ni, chi_i, vol, a, q_i, h, t_edge)
    p_oh = float(np.sum(0.5 * (q_oh[:-1] + q_oh[1:]) * dV))
    return te_n, ti_n, p_oh


def lp_rp(R, a, kappa, li, enc, te, ne, zeff, q, rho) -> tuple[float, float, float]:
    """Plasma inductance (H), resistance (ohm) and bootstrap current (A)."""
    lp = MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1e-3)) - 2.0 + 0.5 * float(li))
    lp = float(np.clip(lp, 1.0e-7, 50.0))
    sigma = sauter_sigma(te, ne, q, R, np.clip(rho * a / max(R, 0.05), 1e-4, 0.9), zeff)
    j = j_of_ienc(rho, enc, a, kappa)
    j_bs = bootstrap_j(rho, enc, te, te, ne, ne, a, R, kappa)
    j_ohm = np.maximum(j - j_bs, 0.0)
    eta = 1.0 / np.maximum(sigma, 1.0)
    dV = shell_dV(R, kappa, a, rho)
    q_oh = eta * j_ohm ** 2
    p_oh = float(np.sum(0.5 * (q_oh[:-1] + q_oh[1:]) * dV))
    ip = max(abs(float(enc[-1])), 1.0)
    rp = float(np.clip(p_oh / ip ** 2, 1.0e-12, 1.0e-2))
    i_bs = float(_trapz(j_bs * 2.0 * np.pi * kappa * a ** 2 * rho, rho))
    i_bs = float(np.clip(i_bs, 0.0, 0.45 * ip))
    return lp, rp, i_bs


def sigma_v_dt(ti_keV) -> np.ndarray:
    """Bosch–Hale DT reactivity, m³/s."""
    T = np.maximum(np.asarray(ti_keV, dtype=np.float64), 0.2)
    BG = 34.3827
    mrc2 = 1124656.0
    C1 = 1.17302e-9
    C2 = 1.51361e-2
    C3 = 7.51886e-2
    C4 = 4.60643e-3
    C5 = 1.35e-2
    C6 = -1.0675e-4
    C7 = 1.366e-5
    theta = T / (1.0 - T * (C2 + T * (C4 + T * C6)) / (1.0 + T * (C3 + T * (C5 + T * C7))))
    xi = (BG ** 2 / (4.0 * theta)) ** (1.0 / 3.0)
    sig_cm3 = C1 * theta * np.sqrt(xi / (mrc2 * T ** 3)) * np.exp(-3.0 * xi)
    return np.maximum(sig_cm3, 0.0) * 1.0e-6


def break_new_energy(te0, ti0, ne, ni, zeff, q_line, p_oh, p_ec, volume, a, R, kappa, Ip, Bt, dt):
    """Zero-dimensional energy step used by ``break_new``.

    Confinement is the Bohm / ITER-98L mix. The parabolic profile is rebuilt
    from the new central temperature so the edge stays at 25 eV.
    """
    t_edge = 25.0
    te_avg = t_edge + 0.5 * (float(te0) - t_edge)
    ti_avg = t_edge + 0.5 * (float(ti0) - t_edge)
    te_avg = max(te_avg, 2.0)
    ti_avg = max(ti_avg, 2.0)
    te_keV = max(te_avg, 0.2) / 1.0e3
    tau_b = 3.0e-3 * max(float(a), 1e-3) ** 2 * max(abs(float(Bt)), 0.05) / te_keV
    ip_MA = max(abs(float(Ip)) / 1.0e6, 1.0e-6)
    ne19 = max(float(ne) / 1.0e19, 1.0e-6)
    p_abs = max(float(p_oh) + float(p_ec), 1.0)
    eps = max(float(a) / max(float(R), 0.05), 1e-3)
    tau_98 = (
        0.023 * ip_MA ** 0.96 * max(abs(float(Bt)), 0.05) ** 0.073
        * ne19 ** 0.4 * (2.0 ** 0.2) * max(float(R), 0.05) ** 1.83
        * eps ** (-0.06) * max(float(kappa), 0.2) ** 0.64
        / max(p_abs / 1.0e6, 1.0e-6) ** 0.73
    )
    q_a = 5.0 * max(float(a), 1e-3) ** 2 * abs(float(Bt)) / (max(float(R), 0.05) * ip_MA)
    q_a *= (1.0 + max(float(kappa), 0.2) ** 2) / 2.0
    q10, dq = 3.0, 1.0
    tb, tl = max(tau_b, 1e-6), max(tau_98, 1e-6)
    if q_a > q10 + dq or q_a < 1.0:
        tau = tb
    elif q_a < q10 - dq:
        tau = tl
    else:
        fbq = (q10 + dq - q_a) / (2.0 * dq)
        tau = 1.0 / ((1.0 - fbq) / tb + fbq / tl)
    vol = max(float(volume), 1e-6)
    rad = max(float(q_line) * vol, 0.0)
    We = 1.5 * E_CHARGE * max(float(ne), 1.0) * te_avg * vol
    Wi = 1.5 * E_CHARGE * max(float(ni), 1.0) * ti_avg * vol
    p_ei = 3.6e-37 * float(ne) * float(ni) * (te_avg - ti_avg) / max(te_avg / 1.0e3, 1e-3) ** 1.5 * vol
    We_n = (We + float(dt) * (float(p_oh) + float(p_ec) - rad - p_ei)) / (1.0 + float(dt) / tau)
    Wi_n = (Wi + float(dt) * p_ei) / (1.0 + float(dt) / tau)
    te_avg_n = float(np.clip(We_n / (1.5 * E_CHARGE * max(float(ne), 1.0) * vol), 2.0, 2.0e4))
    ti_avg_n = float(np.clip(Wi_n / (1.5 * E_CHARGE * max(float(ni), 1.0) * vol), 2.0, 2.0e4))
    te0_n = float(np.clip(t_edge + 2.0 * (te_avg_n - t_edge), 2.0, 2.0e4))
    ti0_n = float(np.clip(t_edge + 2.0 * (ti_avg_n - t_edge), 2.0, 2.0e4))
    return te0_n, ti0_n, float(tau)


def hmode_threshold_mw(nbar_m3, surface_m2) -> float:
    """P_HL in MW. n̄ is converted to 10^19 m⁻³. The 5.3 T factor is fixed."""
    n19 = max(float(nbar_m3) / 1.0e19, 1.0e-6)
    return (0.082 / 2.5) * (n19 / 10.0) ** 0.73 * (5.3 ** 0.74) * max(float(surface_m2), 1.0) ** 0.98
