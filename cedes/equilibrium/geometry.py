"""Map flux-surface integrals onto the uniform ρ_tor mesh used by the CDE."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from cedes.equilibrium.profiles import N_S, resample, resample_jax
from cedes.equilibrium.surfaces import build_surface_geometry_jit


@dataclass
class Geometry:
    rho: np.ndarray
    h: float
    s: np.ndarray
    F: np.ndarray
    q: np.ndarray
    K: np.ndarray
    K_half: np.ndarray
    V: np.ndarray
    V_half: np.ndarray
    D: np.ndarray
    G: np.ndarray
    I_enc: np.ndarray
    I_half: np.ndarray
    inv_r2: np.ndarray
    B2: np.ndarray
    eps: np.ndarray
    ft: np.ndarray
    R_geo_s: np.ndarray
    Phi_b: float
    psi_A: float
    psi_B: float
    q0: float
    q95: float
    R_in: float
    R_out: float
    Z_min: float
    Z_max: float
    L: float
    Bp2_vol: float
    volume: float
    lcfs_R: np.ndarray
    lcfs_Z: np.ndarray
    monotonic: bool


def _finite_ratio(x, y, power):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ratio = np.zeros_like(y)
    m = x > 1e-6
    ratio[m] = y[m] / np.maximum(x[m], 1e-8) ** power
    if np.any(m):
        ratio[~m] = ratio[m][0]
    return ratio


def _onto(x_src, y, x_dst):
    return resample(x_src, y, x_dst)


def geometry_from_equilibrium(psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted, spec, lam) -> Geometry:
    raw = build_surface_geometry_jit(
        psi, R, Z, float(R_A), float(Z_A), float(psi_A), float(psi_B),
        bool(diverted), spec, float(lam),
    )
    raw = {k: np.asarray(v) for k, v in raw.items()}
    rho_s = np.clip(raw["rho"], 0.0, 1.0)
    rho_s[0] = 0.0
    rho_s[-1] = 1.0
    # Drop any tiny non-monotonicity left by the ray search before interpolating.
    for i in range(1, rho_s.size):
        if rho_s[i] <= rho_s[i - 1]:
            rho_s[i] = min(1.0, rho_s[i - 1] + 1e-6)
    rho_s[-1] = 1.0
    rho = np.linspace(0.0, 1.0, N_S)
    h = float(rho[1] - rho[0])
    rho_h = 0.5 * (rho[1:] + rho[:-1])

    def u(name):
        return _onto(rho_s, raw[name], rho)

    kr = _finite_ratio(rho_s, raw["K"], 1)
    vr = _finite_ratio(rho_s, raw["V"], 2)
    dr = _finite_ratio(rho_s, raw["D"], 2)
    gr = _finite_ratio(rho_s, raw["G"], 2)
    ir = _finite_ratio(rho_s, raw["I_enc"], 2)
    K = _onto(rho_s, kr, rho) * rho
    K[0] = 0.0
    V = np.maximum(_onto(rho_s, vr, rho) * rho ** 2, 0.0)
    D = np.maximum(_onto(rho_s, dr, rho) * rho ** 2, 0.0)
    G = np.maximum(_onto(rho_s, gr, rho) * rho ** 2, 0.0)
    I_enc = np.maximum(_onto(rho_s, ir, rho) * rho ** 2, 0.0)
    kr_u = _onto(rho_s, kr, rho)
    kr_u[0] = kr_u[1]
    K_half = np.maximum(_onto(rho, kr_u, rho_h) * rho_h, 0.0)
    V_half = np.maximum(_onto(rho, V / np.maximum(rho, h) ** 2, rho_h) * rho_h ** 2, 0.0)
    I_half = np.maximum(_onto(rho, np.divide(I_enc, np.maximum(rho, h) ** 2, where=rho > 0, out=np.full_like(I_enc, I_enc[1] / h ** 2)), rho_h) * rho_h ** 2, 0.0)
    R_geo = 0.5 * (u("R_in") + u("R_out"))
    q = np.abs(u("q"))
    # q95 at ψ_N = 0.95, ψ_N = s^2 on this mesh (edge fraction 1 for a limiter).
    psiN = np.clip(raw["psiN"], 0.0, 1.0)
    q95 = float(np.interp(0.95, psiN, np.abs(raw["q"])))
    # Volume-weighted <Bp^2>. Shell volume is the difference of the cumulative volume.
    dV = np.diff(raw["V"], prepend=0.0)
    dV = np.maximum(dV, 0.0)
    vol = float(np.sum(dV))
    bp2 = float(np.sum(raw["Bp2"] * dV) / max(vol, 1e-18))
    geo = Geometry(
        rho=rho, h=h, s=_onto(rho_s, raw["s"], rho),
        F=u("F"), q=q, K=K, K_half=K_half, V=V, V_half=V_half, D=D, G=G,
        I_enc=I_enc, I_half=I_half, inv_r2=np.maximum(u("inv_r2"), 1e-8),
        B2=np.maximum(u("B2"), 1e-8),
        eps=np.maximum(u("eps"), 0.0), ft=np.clip(u("f_t"), 0.0, 0.99),
        R_geo_s=R_geo, Phi_b=float(raw["Phi_b"]),
        psi_A=float(psi_A), psi_B=float(psi_B),
        q0=float(q[0]), q95=q95,
        R_in=float(raw["R_in"][-1]), R_out=float(raw["R_out"][-1]),
        Z_min=float(raw["Z_min"][-1]), Z_max=float(raw["Z_max"][-1]),
        L=float(raw["L"][-1]), Bp2_vol=bp2, volume=vol,
        lcfs_R=np.asarray(raw["lcfs_R"], dtype=np.float64),
        lcfs_Z=np.asarray(raw["lcfs_Z"], dtype=np.float64),
        monotonic=bool(raw["monotonic"]),
    )
    # Flux-surface mesh, before the uniform-ρ interpolation. The monotonicity
    # test lives on this ρ; the step diagnostic reads it when a trial is rejected.
    geo.surf_rho = np.asarray(raw["rho"], dtype=np.float64)
    geo.surf_s = np.asarray(raw["s"], dtype=np.float64)
    geo.surf_q = np.abs(np.asarray(raw["q"], dtype=np.float64))
    geo.surf_L = np.asarray(raw["L"], dtype=np.float64)
    geo.surf_F = np.asarray(raw["F"], dtype=np.float64)
    geo.F_edge = float(spec.F_edge)
    return geo


def _finite_ratio_j(x, y, power):
    x = jnp.asarray(x, dtype=jnp.float64)
    y = jnp.asarray(y, dtype=jnp.float64)
    m = x > 1e-6
    ratio = jnp.where(m, y / jnp.maximum(x, 1e-8) ** power, 0.0)
    idx = jnp.argmax(m)
    return jnp.where(jnp.any(m), jnp.where(m, ratio, ratio[idx]), ratio)


def _monotonic_rho(rho_in):
    """``rho[i] = min(1, rho[i-1] + 1e-6)`` when the ray search steps backward. 65 points."""
    rho = jnp.clip(jnp.asarray(rho_in, dtype=jnp.float64), 0.0, 1.0)
    rho = rho.at[0].set(0.0).at[-1].set(1.0)

    def step(prev, x):
        y = jnp.where(x <= prev, jnp.minimum(1.0, prev + 1e-6), x)
        return y, y

    _carry, mid = lax.scan(step, jnp.float64(0.0), rho[1:])
    out = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), mid])
    return out.at[-1].set(1.0)


def geometry_arrays(raw, F_edge):
    """``geometry_from_equilibrium`` after the surface kernel, entirely in jnp.

    ``raw`` is the dict from ``build_surface_geometry``. ``monotonic`` is the kernel
    flag, before this repair, matching the numpy wrapper.
    """
    rho_s = _monotonic_rho(raw["rho"])
    rho = jnp.linspace(0.0, 1.0, N_S)
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])

    def onto(name):
        return resample_jax(rho_s, raw[name], rho)

    kr = _finite_ratio_j(rho_s, raw["K"], 1)
    vr = _finite_ratio_j(rho_s, raw["V"], 2)
    dr = _finite_ratio_j(rho_s, raw["D"], 2)
    gr = _finite_ratio_j(rho_s, raw["G"], 2)
    ir = _finite_ratio_j(rho_s, raw["I_enc"], 2)
    K = resample_jax(rho_s, kr, rho) * rho
    K = K.at[0].set(0.0)
    V = jnp.maximum(resample_jax(rho_s, vr, rho) * rho ** 2, 0.0)
    D = jnp.maximum(resample_jax(rho_s, dr, rho) * rho ** 2, 0.0)
    G = jnp.maximum(resample_jax(rho_s, gr, rho) * rho ** 2, 0.0)
    I_enc = jnp.maximum(resample_jax(rho_s, ir, rho) * rho ** 2, 0.0)
    kr_u = resample_jax(rho_s, kr, rho)
    kr_u = kr_u.at[0].set(kr_u[1])
    K_half = jnp.maximum(resample_jax(rho, kr_u, rho_h) * rho_h, 0.0)
    V_half = jnp.maximum(resample_jax(rho, V / jnp.maximum(rho, h) ** 2, rho_h) * rho_h ** 2, 0.0)
    i_over = jnp.where(rho > 0.0, I_enc / jnp.maximum(rho, h) ** 2, I_enc[1] / h ** 2)
    I_half = jnp.maximum(resample_jax(rho, i_over, rho_h) * rho_h ** 2, 0.0)
    R_in_u = onto("R_in")
    R_out_u = onto("R_out")
    q = jnp.abs(onto("q"))
    psiN = jnp.clip(raw["psiN"], 0.0, 1.0)
    q95 = jnp.interp(jnp.float64(0.95), psiN, jnp.abs(raw["q"]))
    dV = jnp.maximum(jnp.diff(raw["V"], prepend=0.0), 0.0)
    vol = jnp.sum(dV)
    bp2 = jnp.sum(raw["Bp2"] * dV) / jnp.maximum(vol, 1e-18)
    s = resample_jax(rho_s, raw["s"], rho)
    return {
        "rho": rho, "h": h, "s": s, "F": onto("F"), "q": q, "K": K, "K_half": K_half,
        "V": V, "V_half": V_half, "D": D, "G": G, "I_enc": I_enc, "I_half": I_half,
        "inv_r2": jnp.maximum(onto("inv_r2"), 1e-8),
        "B2": jnp.maximum(onto("B2"), 1e-8),
        "eps": jnp.maximum(onto("eps"), 0.0),
        "ft": jnp.clip(onto("f_t"), 0.0, 0.99),
        "R_geo_s": 0.5 * (R_in_u + R_out_u),
        "Phi_b": raw["Phi_b"], "q0": q[0], "q95": q95,
        "R_in": raw["R_in"][-1], "R_out": raw["R_out"][-1],
        "Z_min": raw["Z_min"][-1], "Z_max": raw["Z_max"][-1],
        "L": raw["L"][-1], "Bp2_vol": bp2, "volume": vol,
        "lcfs_R": raw["lcfs_R"], "lcfs_Z": raw["lcfs_Z"],
        "monotonic": raw["monotonic"],
        "surf_rho": raw["rho"], "surf_s": raw["s"], "surf_q": jnp.abs(raw["q"]),
        "surf_L": raw["L"], "surf_F": raw["F"], "F_edge": jnp.asarray(F_edge, dtype=jnp.float64),
    }


# Keep the import used by callers that already jitted the kernel. The postprocess
# above is inlined into ``step_core``; this alias exists so a test can jit it alone.
geometry_arrays_jit = jax.jit(geometry_arrays)
