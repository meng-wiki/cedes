"""Fast solver for the ``buneto`` five-point system (DST-I in Z, tridiagonal in R).

Same system as ``cedes.equilibrium.dina_picard.solve_dirichlet``:

    (1/s + 1) u[i,j] - ap[i] u[i+1,j] - am[i] u[i-1,j] - 0.5 (u[i,j+1] + u[i,j-1]) = rhs[i,j]

on the interior, ``s = (dR/dZ)^2``. The Z coefficients do not depend on ``i``,
so an orthonormal DST-I along Z diagonalises the Z part (eigenvalue
``-cos(pi k / (nZ-1))`` for sine mode ``k``) and each mode is one tridiagonal
system along R. The result equals the sparse LU solution to rounding.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np
# Calling scipy.fft._duccfft.dst directly matched these bytes and was
# 80.5 us versus 83.6 us for this public call (86x86, type 1, ortho).
# That is about 0.1 ms/step, inside the step noise, so the public call stays.
from scipy.fft import dst

_CACHE = {}


@nb.njit(cache=True)
def _thomas_factor(diag_k, ap, am):
    """LU of the R tridiagonals, one per Z mode: returns ``(cp, inv_den)``."""
    nk = diag_k.size
    n = ap.size
    cp = np.empty((nk, n))
    inv = np.empty((nk, n))
    for k in range(nk):
        b = diag_k[k]
        den = b
        inv[k, 0] = 1.0 / den
        cp[k, 0] = -ap[0] * inv[k, 0]
        for i in range(1, n):
            den = b - (-am[i]) * cp[k, i - 1]
            inv[k, i] = 1.0 / den
            cp[k, i] = -ap[i] * inv[k, i]
    return cp, inv


@nb.njit(cache=True)
def _thomas_solve(cp, inv, am, rhat):
    """Solve each mode ``k`` (row of ``rhat.T``) in place; ``rhat`` is (nR-2, nZ-2)."""
    nk, n = cp.shape
    for k in range(nk):
        d = rhat[0, k] * inv[k, 0]
        rhat[0, k] = d
        for i in range(1, n):
            d = (rhat[i, k] - (-am[i]) * d) * inv[k, i]
            rhat[i, k] = d
        for i in range(n - 2, -1, -1):
            rhat[i, k] = rhat[i, k] - cp[k, i] * rhat[i + 1, k]


def _setup(R, Z):
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    key = (R.tobytes(), Z.tobytes())
    c = _CACHE.get(key)
    if c is not None:
        return c
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    s = (dR / dZ) ** 2
    inv_s = 1.0 / s
    nR, nZ = R.size, Z.size
    ap = np.zeros(nR)
    am = np.zeros(nR)
    for i in range(1, nR - 1):
        ap[i] = 0.5 * inv_s * (1.0 - dR / (2.0 * R[i]))
        am[i] = 0.5 * inv_s * (1.0 + dR / (2.0 * R[i]))
    nj = nZ - 2
    lam = -np.cos(math.pi * np.arange(1, nj + 1) / (nj + 1))
    diag_k = (inv_s + 1.0) + lam
    api, ami = ap[1:nR - 1].copy(), am[1:nR - 1].copy()
    cp, inv = _thomas_factor(diag_k, api, ami)
    c = (ap, am, api, ami, cp, inv)
    _CACHE.clear()
    _CACHE[key] = c
    return c


def solve_dirichlet(R, Z, sib, boundary):
    """Drop-in for ``dina_picard.solve_dirichlet``."""
    from cedes.dmod.jax_kernels import enabled, solve_dirichlet as solve_jax

    if enabled():
        return solve_jax(R, Z, sib, boundary)
    ap, am, _api, ami, cp, inv = _setup(R, Z)
    boundary = np.asarray(boundary, dtype=np.float64)
    sib = np.asarray(sib, dtype=np.float64)
    nR, nZ = boundary.shape
    rhs = -sib[1:-1, 1:-1].copy()
    rhs[0, :] += am[1] * boundary[0, 1:-1]
    rhs[-1, :] += ap[nR - 2] * boundary[-1, 1:-1]
    rhs[:, 0] += 0.5 * boundary[1:-1, 0]
    rhs[:, -1] += 0.5 * boundary[1:-1, -1]
    rhat = np.ascontiguousarray(dst(rhs, type=1, axis=1, norm="ortho"))
    _thomas_solve(cp, inv, ami, rhat)
    out = np.array(boundary, copy=True)
    out[1:-1, 1:-1] = dst(rhat, type=1, axis=1, norm="ortho")
    return out
