"""Neoclassical bootstrap current as a non-inductive source for the current diffusion.

<j_bs·B> = -F p_e [ L31 (p/p_e) dln p/dψ + L32 dln T_e/dψ + L34 α (1-R_pe)/R_pe dln T_i/dψ ],

with ψ the poloidal flux per radian increasing outward, so peaked profiles give
current along Ip. Coefficients:

    sauter  O. Sauter, C. Angioni, Y.R. Lin-Liu, Phys. Plasmas 6 (1999) 2834,
            eqs. 13–18, with the α correction of the erratum, Phys. Plasmas 9 (2002) 5140.
    redl    A. Redl et al., Phys. Plasmas 28 (2021) 022502, eqs. 10–21
            (L34 = L31 in that fit).

The trapped fraction is the exact surface average from the equilibrium (``geo.ft``).
Collisionalities use Sauter's eq. 18 with main ions of charge 1. The current
carried by a parallel <j·B> has <j_φ/R> = <j·B> F <R⁻²>/<B²>, so the enclosed
toroidal current is I_bs(ρ) = (1/2π) ∫ <j_bs·B> F <R⁻²>/<B²> dV.

Written with jax.numpy so the host step and the pure-JAX engine share it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from cedes.constants import E_CHARGE, PI, TWOPI

MODELS = ("sauter", "redl")


def collisionalities(q, R, eps, ne, te_ev, ni, ti_ev, zeff):
    """ν*_e and ν*_i (Sauter 1999 eq. 18), main ions of charge 1."""
    e15 = jnp.maximum(eps, 1e-4) ** 1.5
    lne = 31.3 - jnp.log(jnp.sqrt(ne) / te_ev)
    lni = 30.0 - jnp.log(jnp.sqrt(ni) / ti_ev ** 1.5)
    nue = 6.921e-18 * q * R * ne * zeff * lne / (te_ev ** 2 * e15)
    nui = 4.90e-18 * q * R * ni * lni / (ti_ev ** 2 * e15)
    return jnp.maximum(nue, 0.0), jnp.maximum(nui, 0.0)


def _f31(X, Z):
    return ((1.0 + 1.4 / (Z + 1.0)) * X - 1.9 / (Z + 1.0) * X ** 2
            + 0.3 / (Z + 1.0) * X ** 3 + 0.2 / (Z + 1.0) * X ** 4)


def sauter_coefficients(ft, nue, nui, Z):
    """L31, L32, L34, α from Sauter 1999 (α as corrected in 2002)."""
    sq = jnp.sqrt(nue)
    X31 = ft / (1.0 + (1.0 - 0.1 * ft) * sq + 0.5 * (1.0 - ft) * nue / Z)
    L31 = _f31(X31, Z)
    Xee = ft / (1.0 + 0.26 * (1.0 - ft) * sq + 0.18 * (1.0 - 0.37 * ft) * nue / jnp.sqrt(Z))
    Xei = ft / (1.0 + (1.0 + 0.6 * ft) * sq + 0.85 * (1.0 - 0.37 * ft) * nue * (1.0 + Z))
    F32ee = ((0.05 + 0.62 * Z) / (Z * (1.0 + 0.44 * Z)) * (Xee - Xee ** 4)
             + 1.0 / (1.0 + 0.22 * Z) * (Xee ** 2 - Xee ** 4 - 1.2 * (Xee ** 3 - Xee ** 4))
             + 1.2 / (1.0 + 0.5 * Z) * Xee ** 4)
    F32ei = (-(0.56 + 1.93 * Z) / (Z * (1.0 + 0.44 * Z)) * (Xei - Xei ** 4)
             + 4.95 / (1.0 + 2.48 * Z) * (Xei ** 2 - Xei ** 4 - 0.55 * (Xei ** 3 - Xei ** 4))
             - 1.2 / (1.0 + 0.5 * Z) * Xei ** 4)
    L32 = F32ee + F32ei
    X34 = ft / (1.0 + (1.0 - 0.1 * ft) * sq + 0.5 * (1.0 - 0.5 * ft) * nue / Z)
    L34 = _f31(X34, Z)
    sqi = jnp.sqrt(nui)
    a0 = -1.17 * (1.0 - ft) / (1.0 - 0.22 * ft - 0.19 * ft ** 2)
    alpha = (((a0 + 0.25 * (1.0 - ft ** 2) * sqi) / (1.0 + 0.5 * sqi) + 0.315 * nui ** 2 * ft ** 6)
             / (1.0 + 0.15 * nui ** 2 * ft ** 6))
    return L31, L32, L34, alpha


def redl_coefficients(ft, nue, nui, Z):
    """L31, L32, L34 (= L31), α from Redl et al. 2021."""
    sq = jnp.sqrt(nue)
    zm = jnp.maximum(Z - 1.0, 0.0)
    X31 = ft / (1.0 + 0.67 * (1.0 - 0.7 * ft) * sq / (0.56 + 0.44 * Z)
                + (0.52 + 0.086 * sq) * (1.0 + 0.87 * ft) * nue / (1.0 + 1.13 * jnp.sqrt(zm)))
    d = Z ** 1.2 - 0.71
    L31 = (1.0 + 0.15 / d) * X31 - 0.22 / d * X31 ** 2 + 0.01 / d * X31 ** 3 + 0.06 / d * X31 ** 4
    X32 = ft / (1.0 + 0.23 * (1.0 - 0.96 * ft) * sq / jnp.sqrt(Z)
                + 0.13 * (1.0 - 0.38 * ft) * nue / Z ** 2
                * (jnp.sqrt(1.0 + 2.0 * jnp.sqrt(zm)) + ft ** 2 * jnp.sqrt((0.075 + 0.25 * zm ** 2) * nue)))
    F32ee = ((0.1 + 0.6 * Z) * (X32 - X32 ** 4) / (Z * (0.77 + 0.63 * (1.0 + zm ** 1.1)))
             + 0.7 / (1.0 + 0.2 * Z) * (X32 ** 2 - X32 ** 4 - 1.2 * (X32 ** 3 - X32 ** 4))
             + 1.3 / (1.0 + 0.5 * Z) * X32 ** 4)
    F32ei = (-(0.4 + 1.93 * Z) / (Z * (0.8 + 0.6 * Z)) * (X32 - X32 ** 4)
             + 5.5 / (1.5 + 2.0 * Z) * (X32 ** 2 - X32 ** 4 - 0.8 * (X32 ** 3 - X32 ** 4))
             - 1.3 / (1.0 + 0.5 * Z) * X32 ** 4)
    L32 = F32ee + F32ei
    sqi = jnp.sqrt(nui)
    a0 = (-(0.62 + 0.055 * zm) / (0.53 + 0.17 * zm) * (1.0 - ft)
          / (1.0 - (0.31 - 0.065 * zm) * ft - 0.25 * ft ** 2))
    alpha = (((a0 + 0.7 * Z * jnp.sqrt(ft) * sqi) / (1.0 + 0.18 * sqi) - 0.002 * nui ** 2 * ft ** 6)
             / (1.0 + 0.004 * nui ** 2 * ft ** 6))
    return L31, L32, L31, alpha


def _ddrho(y, h):
    """Second-order derivative on the uniform mesh, zero on the axis (even profiles)."""
    d = jnp.concatenate([
        jnp.zeros(1),
        (y[2:] - y[:-2]) / (2.0 * h),
        jnp.array([(3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * h)]),
    ])
    return d


def bootstrap_jb(rho, q, Phi_b, F, R, eps, ft, ne, te_ev, ti_over_te, zeff, n_main_frac, p_factor,
                 model: str = "sauter"):
    """<j_bs·B> [A T m⁻²] on the uniform ρ_tor nodes, positive along Ip.

    ``n_main_frac`` is n_i/n_e of the main ions; ``p_factor`` = p / p_e.
    """
    rho = jnp.asarray(rho)
    h = rho[1] - rho[0]
    te = jnp.maximum(jnp.asarray(te_ev), 1.0)
    ne = jnp.maximum(jnp.asarray(ne), 1.0)
    ti = ti_over_te * te
    ni = n_main_frac * ne
    q = jnp.maximum(jnp.asarray(q), 0.05)
    nue, nui = collisionalities(q, jnp.maximum(R, 0.05), eps, ne, te, ni, ti, zeff)
    ftc = jnp.clip(jnp.asarray(ft), 0.0, 0.99)
    coeff = redl_coefficients if model == "redl" else sauter_coefficients
    L31, L32, L34, alpha = coeff(ftc, nue, nui, zeff)
    pe = E_CHARGE * ne * te
    # d/dψ = (dρ/dψ) d/dρ with dψ/dρ = ρ Φ_b / (π q).
    dpsi_drho = jnp.maximum(rho * Phi_b / (PI * q), 1e-30)
    dlnp = _ddrho(jnp.log(ne * te), h) / dpsi_drho      # p = p_factor·p_e with constant factor
    dlnte = _ddrho(jnp.log(te), h) / dpsi_drho
    Rpe = 1.0 / p_factor
    jb = -jnp.abs(F) * pe * (L31 * p_factor * dlnp + L32 * dlnte + L34 * alpha * (1.0 - Rpe) / Rpe * dlnte)
    return jnp.where(rho > 0.0, jb, 0.0)


def enclosed_current(rho, V, jb, F, inv_r2, B2):
    """I_bs(ρ) on the nodes: (1/2π) ∫ <j·B> F <R⁻²>/<B²> dV."""
    dens = jnp.asarray(jb) * jnp.abs(F) * inv_r2 / jnp.maximum(B2, 1e-12) / TWOPI
    seg = 0.5 * (dens[1:] + dens[:-1]) * jnp.diff(jnp.asarray(V))
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(seg)])


def control_volume_source(rho, I_enc, F):
    """s_j = ΔI_j / F_j on the control volumes [ρ_{j-1/2}, ρ_{j+1/2}] (edge: [ρ_{N-1/2}, 1])."""
    rho = jnp.asarray(rho)
    rh = 0.5 * (rho[1:] + rho[:-1])
    I_h = jnp.interp(rh, rho, I_enc)
    edges = jnp.concatenate([jnp.zeros(1), I_h, jnp.array([I_enc[-1]])])
    dI = jnp.diff(edges)
    F = jnp.asarray(F)
    return dI / jnp.where(jnp.abs(F) > 1e-8, F, 1e-8)


bootstrap_jb_jit = jax.jit(bootstrap_jb, static_argnames=("model",))
