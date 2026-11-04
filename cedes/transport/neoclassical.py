"""Parallel conductivity in the Sauter, Angioni and Lin-Liu form.

Te is in eV and ne in m^-3. The trapped fraction is the low-aspect-ratio
circle formula, so it depends only on the inverse aspect ratio. The Spitzer
path sets the trapped-particle correction X to zero.

Coefficients come from configs/resistivity_sauter.yaml. Zeff is the first
entry and is not taken from the discharge transport block.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml

# Order is the contract with the coefficient file. Do not reorder.
COEFF_KEYS = (
    "zeff",
    "spitzer_prefactor",
    "n_offset",
    "n_num",
    "n_den",
    "coulomb_offset",
    "coulomb_floor",
    "nu_prefactor",
    "x_const",
    "x_ft",
    "x_coll",
    "f_lin",
    "f_quad",
    "f_cub",
    "ft_aspect",
)


def coefficient_path(root: Path | None = None) -> Path:
    base = Path(__file__).resolve().parents[2] if root is None else Path(root)
    return base / "configs" / "resistivity_sauter.yaml"


def load_coeff(path: Path | None = None) -> np.ndarray:
    raw = yaml.safe_load(Path(path or coefficient_path()).read_text())
    missing = [k for k in COEFF_KEYS if k not in raw]
    if missing:
        raise KeyError(f"resistivity file missing {missing}")
    return np.array([float(raw[k]) for k in COEFF_KEYS], dtype=np.float64)


def zeff_of(coeff) -> float:
    return float(np.asarray(coeff).reshape(-1)[0])


def coeff_from_cfg(cfg) -> np.ndarray:
    """Shot-fixed coefficients. ``--set`` on the discharge file does not replace them."""
    rel = cfg.get("cde", "coefficients", default="configs/resistivity_sauter.yaml")
    return load_coeff(cfg.path(rel))


def sauter_sigma(Te_eV, ne, q, R, eps, sigma_scale, coeff, kind: str = "sauter"):
    """σ_∥ = sigma_scale * σ_Sp * f_corr. ``coeff`` is the 15-vector from the yaml."""
    c = jnp.asarray(coeff)
    zeff = c[0]
    pref, n0, nnum, nden = c[1], c[2], c[3], c[4]
    clog, cfloor, nupre = c[5], c[6], c[7]
    x0, xft, xcol = c[8], c[9], c[10]
    flin, fquad, fcub, aspect = c[11], c[12], c[13], c[14]
    Te = jnp.maximum(jnp.asarray(Te_eV), 1.0)
    ne = jnp.maximum(jnp.asarray(ne), 1.0)
    q = jnp.maximum(jnp.asarray(q), 0.05)
    R = jnp.maximum(jnp.asarray(R), 0.05)
    e = jnp.clip(jnp.asarray(eps), 1e-4, 0.99)
    Z = jnp.maximum(zeff, 1.0)
    lnL = jnp.maximum(clog - jnp.log(jnp.sqrt(ne) / Te), cfloor)
    charge = n0 + nnum / (nden + Z)
    sig_sp = pref * Te ** 1.5 / (Z * charge * lnL)
    ft = 1.0 - (1.0 - e) ** 2 / (jnp.sqrt(1.0 - e * e) * (1.0 + aspect * jnp.sqrt(e)))
    ft = jnp.clip(ft, 0.0, 0.99)
    nustar = nupre * q * R * ne * Z * lnL / (Te ** 2 * e ** 1.5)
    nustar = jnp.maximum(nustar, 0.0)
    X = ft / (
        1.0
        + (x0 - xft * ft) * jnp.sqrt(nustar)
        + xcol * (1.0 - ft) * nustar / Z ** 1.5
    )
    X = jnp.where(kind == "spitzer", 0.0, X)
    factor = 1.0 - (1.0 + flin / Z) * X + fquad * X ** 2 / Z - fcub * X ** 3 / Z
    return jnp.asarray(sigma_scale) * sig_sp * factor


def sauter_sigma_profile(Te_eV, ne, q, R, eps, sigma_scale, coeff, zeff, ft=None):
    """Same Sauter conductivity as ``sauter_sigma``, with a Z_eff profile.

    ``ft`` replaces the low-aspect circle formula when the equilibrium has
    already computed the trapped fraction. The scalar ``sauter_sigma`` is left
    unchanged so an EXL-50U step does not recompile onto a different trace.
    """
    c = jnp.asarray(coeff)
    pref, n0, nnum, nden = c[1], c[2], c[3], c[4]
    clog, cfloor, nupre = c[5], c[6], c[7]
    x0, xft, xcol = c[8], c[9], c[10]
    flin, fquad, fcub, aspect = c[11], c[12], c[13], c[14]
    Te = jnp.maximum(jnp.asarray(Te_eV), 1.0)
    ne = jnp.maximum(jnp.asarray(ne), 1.0)
    q = jnp.maximum(jnp.asarray(q), 0.05)
    R = jnp.maximum(jnp.asarray(R), 0.05)
    e = jnp.clip(jnp.asarray(eps), 1e-4, 0.99)
    Z = jnp.maximum(jnp.asarray(zeff), 1.0)
    lnL = jnp.maximum(clog - jnp.log(jnp.sqrt(ne) / Te), cfloor)
    charge = n0 + nnum / (nden + Z)
    sig_sp = pref * Te ** 1.5 / (Z * charge * lnL)
    if ft is None:
        ft_use = 1.0 - (1.0 - e) ** 2 / (jnp.sqrt(1.0 - e * e) * (1.0 + aspect * jnp.sqrt(e)))
        ft_use = jnp.clip(ft_use, 0.0, 0.99)
    else:
        ft_use = jnp.clip(jnp.asarray(ft), 0.0, 0.99)
    nustar = nupre * q * R * ne * Z * lnL / (Te ** 2 * e ** 1.5)
    nustar = jnp.maximum(nustar, 0.0)
    X = ft_use / (
        1.0
        + (x0 - xft * ft_use) * jnp.sqrt(nustar)
        + xcol * (1.0 - ft_use) * nustar / Z ** 1.5
    )
    factor = 1.0 - (1.0 + flin / Z) * X + fquad * X ** 2 / Z - fcub * X ** 3 / Z
    return jnp.asarray(sigma_scale) * sig_sp * factor


def spitzer_number():
    """σ_Sp at Te=1 keV, ne=1e19 m^-3, Z=1. Reference value ≈ 3.68e7 S/m."""
    import jax
    coeff = load_coeff()
    coeff = coeff.copy()
    coeff[0] = 1.0
    return float(jax.jit(
        lambda c: sauter_sigma(1000.0, 1.0e19, 1.0, 1.0, 0.1, 1.0, c, kind="spitzer")
    )(jnp.asarray(coeff)))
