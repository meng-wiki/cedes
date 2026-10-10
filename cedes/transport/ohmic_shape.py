"""Te shape from the quasi-steady electron power balance with ohmic heating.

On the uniform ρ_tor mesh

    -(1/V') d/dρ ( V'<|∇ρ|²> n_e χ_e e dT_e/dρ ) = (1 - f_rad) Q_OH,

with χ_e = C g(ρ), g = 1 + c ρ². Zero flux on the axis and T_e(1) = T_edge
make the balance an exact quadrature of the enclosed power P(ρ):

    T_e - T_edge = Θ(ρ) / C,   Θ(ρ) = ∫_ρ^1 (1 - f_rad) P / (e n_e g V'<|∇ρ|²>) dρ'.

Θ fixes the shape; one Thomson point fixes C. A uniform f_rad only rescales C.

Q_OH comes from the toroidal Ohm's law averaged over the flux surface,
<E_φ j_φ> = <j_φ/R>² / (σ_∥ <R⁻²>), with <j_φ/R> = 2π dI/dV from the
equilibrium. The metric is V'<|∇ρ|²> = 2π² q ∮R|∇ψ|dl / (ρ Φ_b).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.constants import E_CHARGE, PI, TWOPI


@dataclass
class OhmicShape:
    theta: np.ndarray
    dtheta: np.ndarray
    p_enc: np.ndarray
    p_ohm: float
    g: np.ndarray


def chi_shape(rho, c: float) -> np.ndarray:
    """g(ρ) = 1 + c ρ², kept positive."""
    rho = np.asarray(rho, dtype=np.float64)
    return np.maximum(1.0 + float(c) * rho ** 2, 0.05)


def conduction_metric(rho, q, G, Phi_b: float) -> np.ndarray:
    """V'<|∇ρ|²> on the nodes, zero on the axis."""
    rho = np.asarray(rho, dtype=np.float64)
    out = np.zeros_like(rho)
    m = rho > 0
    out[m] = 2.0 * PI ** 2 * np.asarray(q)[m] * np.asarray(G)[m] / (rho[m] * max(float(Phi_b), 1e-12))
    return out


def enclosed_ohmic_power(V, I_enc, sigma, inv_r2) -> np.ndarray:
    """P(ρ) = ∫_0^ρ Q_OH dV on the nodes, from half-interval current densities."""
    V = np.asarray(V, dtype=np.float64)
    I = np.asarray(I_enc, dtype=np.float64)
    dV = np.maximum(np.diff(V), 1e-18)
    jr = TWOPI * np.diff(I) / dV
    sig_h = 0.5 * (np.asarray(sigma)[1:] + np.asarray(sigma)[:-1])
    ir2_h = 0.5 * (np.asarray(inv_r2)[1:] + np.asarray(inv_r2)[:-1])
    q_oh = jr ** 2 / np.maximum(sig_h * ir2_h, 1e-30)
    return np.concatenate([np.zeros(1), np.cumsum(q_oh * dV)])


def theta_from_power(rho, p_net, ne, g, metric):
    """Θ and dΘ/dρ for zero axis flux and Θ(1) = 0. Units eV m²/s."""
    rho = np.asarray(rho, dtype=np.float64)
    den = E_CHARGE * np.maximum(np.asarray(ne), 1.0) * np.asarray(g) * np.asarray(metric)
    integrand = np.zeros_like(rho)
    m = rho > 0
    integrand[m] = np.asarray(p_net)[m] / np.maximum(den[m], 1e-300)
    seg = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(rho)
    theta = np.concatenate([np.cumsum(seg[::-1])[::-1], np.zeros(1)])
    return theta, -integrand


def mixing_factor(rho, rho_mix: float, factor: float, width: float = 0.03) -> np.ndarray:
    """Smooth step: ``factor`` inside ρ_mix, 1 outside (time-averaged sawtooth mixing)."""
    rho = np.asarray(rho, dtype=np.float64)
    if rho_mix <= 0.0 or factor == 1.0:
        return np.ones_like(rho)
    return 1.0 + (float(factor) - 1.0) * 0.5 * (1.0 - np.tanh((rho - float(rho_mix)) / width))


def ohmic_shape(geo, ne, sigma, chi_c: float, f_rad: float, i_ni_enc=None,
                rho_mix: float = 0.0, chi_mix: float = 1.0, p_aux_enc=None) -> OhmicShape:
    """``i_ni_enc`` is enclosed non-inductive current; only the inductive part heats.

    ``chi_mix`` multiplies χ inside the sawtooth mixing radius ``rho_mix``.
    ``p_aux_enc`` is enclosed auxiliary (EC) heating power [W]; it shapes Θ but
    is not counted in ``p_ohm``.
    """
    I_ind = np.abs(np.asarray(geo.I_enc, dtype=np.float64))
    if i_ni_enc is not None:
        I_ind = I_ind - np.asarray(i_ni_enc, dtype=np.float64)
    p_enc = enclosed_ohmic_power(geo.V, I_ind, sigma, geo.inv_r2)
    g = chi_shape(geo.rho, chi_c) * mixing_factor(geo.rho, rho_mix, chi_mix)
    metric = conduction_metric(geo.rho, geo.q, geo.G, geo.Phi_b)
    p_heat = p_enc if p_aux_enc is None else p_enc + np.asarray(p_aux_enc, dtype=np.float64)
    theta, dtheta = theta_from_power(geo.rho, (1.0 - float(f_rad)) * p_heat, ne, g, metric)
    return OhmicShape(theta=theta, dtheta=dtheta, p_enc=p_enc, p_ohm=float(p_enc[-1]), g=g)


def normalised(theta) -> np.ndarray:
    """f = Θ/Θ(0), so f(0) = 1 and f(1) = 0."""
    theta = np.asarray(theta, dtype=np.float64)
    return theta / max(float(theta[0]), 1e-300)


def relax(f_old, f_new, dt_ms: float, tau_ms: float) -> np.ndarray:
    """First-order lag of the shape with time constant ``tau_ms``."""
    if f_old is None or tau_ms <= 0.0:
        return np.asarray(f_new, dtype=np.float64)
    w = 1.0 - np.exp(-float(dt_ms) / float(tau_ms))
    return np.asarray(f_old) + w * (np.asarray(f_new) - np.asarray(f_old))


def shape_derivative(rho, f) -> np.ndarray:
    df = np.gradient(np.asarray(f, dtype=np.float64), np.asarray(rho, dtype=np.float64), edge_order=2)
    df[0] = 0.0
    return df


def chi_amplitude(theta, rho, rho_ts: float, te_ts: float, te_edge: float) -> float:
    """C in m²/s such that Θ(ρ_ts)/C = T_ts - T_edge."""
    th = float(np.interp(rho_ts, rho, theta))
    return th / max(float(te_ts) - float(te_edge), 1e-6)


def peaking(rho, V, te) -> float:
    """T_e(0) / <T_e>_V."""
    dV = np.diff(np.asarray(V, dtype=np.float64), prepend=0.0)
    avg = float(np.sum(np.asarray(te) * dV) / max(float(np.sum(dV)), 1e-18))
    return float(np.asarray(te)[0]) / max(avg, 1e-12)
