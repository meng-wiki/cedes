"""Fixed-shape array kernels for one dmod step, in JAX, fp64.

``CEDES_DMOD_JAX=1`` switches the closed loop onto these kernels. The device
is whatever JAX selects. This machine has no GPU, so that is the CPU.

The Poisson solve is the same five-point system as ``_poisson.solve_dirichlet``:
DST-I along Z (ortho), then one tridiagonal system per sine mode along R.
The tridiagonal coefficients are built by the existing NumPy/numba setup so
only the transform and the substitution run in JAX. Green's products that the
CPU path does with a BLAS gemv use ``jnp.matmul``. The circuit product uses
the same j-outer, i-inner multiply-then-add as ``seq_accumulate``, not a
matmul.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update("jax_enable_x64", True)


def enabled() -> bool:
    return os.environ.get("CEDES_DMOD_JAX", "0") not in ("0", "", "false", "False")


def device_name() -> str:
    return str(jax.devices()[0])


def _dst1_ortho(x):
    """DST-I with ``norm='ortho'`` along the last axis.

    ``scipy.fft.dst(x, type=1, norm=None)`` equals ``-imag(fft(z))[1:n+1]``
    for the odd extension ``z`` of length ``2*(n+1)``. The ortho norm divides
    by ``sqrt(2*(n+1))``.
    """
    n = x.shape[-1]
    mlen = 2 * (n + 1)
    z = jnp.zeros(x.shape[:-1] + (mlen,), dtype=jnp.float64)
    z = z.at[..., 1:n + 1].set(x)
    z = z.at[..., n + 2:].set(-jnp.flip(x, axis=-1))
    raw = -jnp.fft.fft(z).imag[..., 1:n + 1]
    return raw / jnp.sqrt(jnp.float64(2.0 * (n + 1)))


def _thomas(cp, inv, ami, rhat):
    """Forward and back substitution, vectorized across Z modes.

    ``rhat`` is ``(nR-2, nZ-2)``. ``cp`` and ``inv`` are ``(nZ-2, nR-2)``.
    The recurrence in R is the one in ``_poisson._thomas_solve``.
    """
    n = rhat.shape[0]
    d = rhat[0] * inv[:, 0]
    cols = [d]
    for i in range(1, n):
        d = (rhat[i] - (-ami[i]) * d) * inv[:, i]
        cols.append(d)
    y = jnp.stack(cols, axis=0)

    def back(i_loop, y):
        i = n - 2 - i_loop
        return y.at[i].set(y[i] - cp[:, i] * y[i + 1])

    return lax.fori_loop(0, n - 1, back, y)


@jax.jit
def _solve_rhs(rhs, cp, inv, ami):
    return _dst1_ortho(_thomas(cp, inv, ami, _dst1_ortho(rhs)))


def _rhs(am, ap, sib, boundary):
    """Same boundary lifting as ``_poisson.solve_dirichlet``."""
    boundary = np.asarray(boundary, dtype=np.float64)
    sib = np.asarray(sib, dtype=np.float64)
    nR = boundary.shape[-2]
    rhs = -sib[..., 1:-1, 1:-1].copy()
    rhs[..., 0, :] += am[1] * boundary[..., 0, 1:-1]
    rhs[..., -1, :] += ap[nR - 2] * boundary[..., -1, 1:-1]
    rhs[..., :, 0] += 0.5 * boundary[..., 1:-1, 0]
    rhs[..., :, -1] += 0.5 * boundary[..., 1:-1, -1]
    return rhs


def solve_dirichlet(R, Z, sib, boundary):
    """Drop-in for ``_poisson.solve_dirichlet``."""
    from cedes.dmod._poisson import _setup

    ap, am, _api, ami, cp, inv = _setup(np.asarray(R, np.float64), np.asarray(Z, np.float64))
    rhs = _rhs(am, ap, sib, boundary)
    interior = _solve_rhs(jnp.asarray(rhs), jnp.asarray(cp), jnp.asarray(inv), jnp.asarray(ami))
    out = np.array(boundary, dtype=np.float64, copy=True)
    out[1:-1, 1:-1] = np.asarray(interior)
    return out


def solve_dirichlet_batch(R, Z, sib, boundary):
    """``sib`` and ``boundary`` are ``(B, nR, nZ)``. One vmap over discharges."""
    from cedes.dmod._poisson import _setup

    ap, am, _api, ami, cp, inv = _setup(np.asarray(R, np.float64), np.asarray(Z, np.float64))
    rhs = _rhs(am, ap, sib, boundary)
    cp_j, inv_j, ami_j = jnp.asarray(cp), jnp.asarray(inv), jnp.asarray(ami)
    interior = jax.vmap(lambda h: _solve_rhs(h, cp_j, inv_j, ami_j))(jnp.asarray(rhs))
    out = np.array(boundary, dtype=np.float64, copy=True)
    out[:, 1:-1, 1:-1] = np.asarray(interior)
    return out


@jax.jit
def _matmul(a, x):
    return jnp.matmul(a, x)


@jax.jit
def _matmul_batch(a, x):
    """``a`` is ``(m, n)``, ``x`` is ``(B, n)``, result ``(B, m)``."""
    return jax.vmap(lambda v: jnp.matmul(a, v))(x)


def matmul(a, x):
    """``a @ x`` in fp64. ``a`` and ``x`` are NumPy arrays."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    return np.asarray(_matmul(jnp.asarray(a), jnp.asarray(x)))


def at(a, b):
    """``a @ b``. JAX matmul when ``CEDES_DMOD_JAX`` is set, otherwise NumPy."""
    if enabled():
        return matmul(a, b)
    return np.asanyarray(a) @ np.asanyarray(b)


def matmul_batch(a, x):
    """Batch of gemvs. ``x`` is ``(B, n)``."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    return np.asarray(_matmul_batch(jnp.asarray(a), jnp.asarray(x)))


@jax.jit
def _seq_gemv(g, c):
    """``y[i] = sum_j g[i, j] * c[j]``, j outer and i inner."""
    nrow = g.shape[0]

    def body(y, j):
        return y + g[:, j] * c[j], None

    y, _ = lax.scan(body, jnp.zeros(nrow, dtype=jnp.float64), jnp.arange(g.shape[1]))
    return y


def seq_gemv(g, c):
    g = np.ascontiguousarray(g, dtype=np.float64)
    c = np.ascontiguousarray(c, dtype=np.float64)
    return np.asarray(_seq_gemv(jnp.asarray(g), jnp.asarray(c)))


def seq_gemv_batch(g, c):
    """``c`` is ``(B, ncol)``."""
    g = np.ascontiguousarray(g, dtype=np.float64)
    c = np.ascontiguousarray(c, dtype=np.float64)
    gj = jnp.asarray(g)

    def one(v):
        return _seq_gemv(gj, v)

    return np.asarray(jax.vmap(one)(jnp.asarray(c)))
