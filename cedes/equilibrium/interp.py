"""Keys bicubic convolution (a = -1/2) and its analytic derivatives."""

from __future__ import annotations

import jax.numpy as jnp


def _weight(z):
    """Kernel value and d(kernel)/dz for z >= 0. a = -1/2."""
    z2 = z * z
    z3 = z2 * z
    near = (1.5 * z3 - 2.5 * z2 + 1.0, 4.5 * z2 - 5.0 * z)
    far = (-0.5 * z3 + 2.5 * z2 - 4.0 * z + 2.0, -1.5 * z2 + 5.0 * z - 4.0)
    w = jnp.where(z <= 1.0, near[0], jnp.where(z <= 2.0, far[0], 0.0))
    dw = jnp.where(z <= 1.0, near[1], jnp.where(z <= 2.0, far[1], 0.0))
    return w, dw


def _axis_weights(coord, origin, step, n):
    """Weights for one axis. ``coord`` broadcasts."""
    f = (coord - origin) / step
    i0 = jnp.floor(f).astype(jnp.int32)
    frac = f - i0.astype(coord.dtype)
    offsets = jnp.array([-1, 0, 1, 2], dtype=jnp.int32)
    idx = jnp.clip(i0[..., None] + offsets, 0, n - 1)
    dist = frac[..., None] - offsets.astype(coord.dtype)
    sign = jnp.where(dist >= 0.0, 1.0, -1.0)
    w, dw = _weight(jnp.abs(dist))
    dw = dw * sign
    return idx, w, dw


def sample(psi, R, Z, rq, zq):
    """ψ, ∂ψ/∂R, ∂ψ/∂Z at arbitrary points. ``psi`` is indexed (iR, iZ)."""
    psi = jnp.asarray(psi)
    R = jnp.asarray(R)
    Z = jnp.asarray(Z)
    dR = R[1] - R[0]
    dZ = Z[1] - Z[0]
    rq = jnp.clip(jnp.asarray(rq), R[0], R[-1])
    zq = jnp.clip(jnp.asarray(zq), Z[0], Z[-1])
    iR, wR, dwR = _axis_weights(rq, R[0], dR, R.size)
    iZ, wZ, dwZ = _axis_weights(zq, Z[0], dZ, Z.size)
    # psi[iR, iZ] gathered over the 4×4 stencil.
    val = psi[iR[..., :, None], iZ[..., None, :]]
    w = wR[..., :, None] * wZ[..., None, :]
    wr = (dwR[..., :, None] / dR) * wZ[..., None, :]
    wz = wR[..., :, None] * (dwZ[..., None, :] / dZ)
    return (
        jnp.sum(val * w, axis=(-2, -1)),
        jnp.sum(val * wr, axis=(-2, -1)),
        jnp.sum(val * wz, axis=(-2, -1)),
    )


def sample_psi(psi, R, Z, rq, zq):
    return sample(psi, R, Z, rq, zq)[0]
