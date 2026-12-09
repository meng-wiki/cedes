"""Neoclassical parallel conductivity. The multiplier is 1.

The coefficients are the Sauter–Angioni–Lin-Liu form (Phys. Plasmas 6, 2834,
1999). Nothing here is adjusted to a measured plasma current.
"""

from __future__ import annotations

import numpy as np

# Same numerical coefficients as the published Sauter fit used for ITER,
# with Z_eff supplied per radius rather than frozen.
_PREF = 1.9012e4
_N0, _NNUM, _NDEN = 0.58, 0.74, 0.76
_CLOG, _CFLOOR = 31.3, 5.0
_NUPRE = 6.921e-18
_X0, _XFT, _XCOL = 0.55, 0.1, 0.45
_FLIN, _FQUAD, _FCUB = 0.36, 0.59, 0.23
_ASPECT = 1.46


def sauter_sigma(Te_eV, ne, q, R, eps, zeff, ft=None) -> np.ndarray:
    """σ_∥ in S/m. ``sigma_scale`` is identically 1."""
    Te = np.maximum(np.asarray(Te_eV, dtype=np.float64), 1.0)
    ne = np.maximum(np.asarray(ne, dtype=np.float64), 1.0)
    q = np.maximum(np.asarray(q, dtype=np.float64), 0.05)
    R = np.maximum(np.asarray(R, dtype=np.float64), 0.05)
    e = np.clip(np.asarray(eps, dtype=np.float64), 1.0e-4, 0.99)
    Z = np.maximum(np.asarray(zeff, dtype=np.float64), 1.0)
    lnL = np.maximum(_CLOG - np.log(np.sqrt(ne) / Te), _CFLOOR)
    charge = _N0 + _NNUM / (_NDEN + Z)
    sig_sp = _PREF * Te ** 1.5 / (Z * charge * lnL)
    if ft is None:
        ft_use = 1.0 - (1.0 - e) ** 2 / (np.sqrt(1.0 - e * e) * (1.0 + _ASPECT * np.sqrt(e)))
        ft_use = np.clip(ft_use, 0.0, 0.99)
    else:
        ft_use = np.clip(np.asarray(ft, dtype=np.float64), 0.0, 0.99)
    nustar = _NUPRE * q * R * ne * Z * lnL / (Te ** 2 * e ** 1.5)
    nustar = np.maximum(nustar, 0.0)
    X = ft_use / (
        1.0
        + (_X0 - _XFT * ft_use) * np.sqrt(nustar)
        + _XCOL * (1.0 - ft_use) * nustar / Z ** 1.5
    )
    factor = 1.0 - (1.0 + _FLIN / Z) * X + _FQUAD * X ** 2 / Z - _FCUB * X ** 3 / Z
    return sig_sp * factor
