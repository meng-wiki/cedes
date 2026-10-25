"""Last-closed-flux-surface selection and the plasma mask."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax, vmap
from jax.scipy.special import logsumexp

from cedes.equilibrium.interp import sample_psi


def limiter_rays(psi, R, Z, limiter_samples, R_A, Z_A, psi_A, sign_ip):
    """Limiter samples whose ray from the axis has ψ falling monotonically outward."""
    samples = jnp.asarray(limiter_samples)
    return vmap(lambda r1, z1: _ray_monotonic(psi, R, Z, R_A, Z_A, psi_A, sign_ip, r1, z1))(
        samples[:, 0], samples[:, 1])


def _ray_monotonic(psi, R, Z, R_A, Z_A, psi_A, sign_ip, r1, z1):
    t_ray = jnp.linspace(0.0, 1.0, 16)
    rq = R_A + t_ray * (r1 - R_A)
    zq = Z_A + t_ray * (z1 - Z_A)
    p = sample_psi(psi, R, Z, rq, zq)
    outward = sign_ip * (psi_A - p)
    scale = jnp.max(jnp.abs(outward)) + 1e-12
    return jnp.all(jnp.diff(outward) >= -1e-8 * scale)


def plasma_halfplanes(R, Z, x_pts, x_ok, R_A, Z_A):
    """X-point half-planes. A point is kept when every active X-point sees it on the axis side.

    ``x_ok`` is the per-X-point flag ``lcfs_and_mask`` uses for the mask. An inactive
    point does not cut the domain.
    """
    RR, ZZ = jnp.meshgrid(jnp.asarray(R), jnp.asarray(Z), indexing="ij")
    x_pts = jnp.asarray(x_pts)
    x_ok = jnp.asarray(x_ok)

    def halfplane(k):
        hx = ((RR - x_pts[k, 0]) * (x_pts[k, 0] - R_A)
              + (ZZ - x_pts[k, 1]) * (x_pts[k, 1] - Z_A)) <= 0.0
        return jnp.where(x_ok[k], hx, True)

    n_x = int(x_pts.shape[0])
    return jnp.all(vmap(halfplane)(jnp.arange(n_x)), axis=0)


def x_point_flags(psi, R, Z, R_A, Z_A, psi_A, psi_lim, x_pts, valid_x, sign_ip):
    """``(x_ok, x_cand)`` with the same ray test ``lcfs_and_mask`` applies.

    ``x_ok`` is the between-boundary flag used by the half-planes. ``x_cand`` is
    the plasma-side flag that enters the soft maximum for ψ_B.
    """
    psi = jnp.asarray(psi)
    R = jnp.asarray(R)
    Z = jnp.asarray(Z)
    x_pts = jnp.asarray(x_pts)
    valid_x = jnp.asarray(valid_x)

    def ray(r1, z1):
        return _ray_monotonic(psi, R, Z, R_A, Z_A, psi_A, sign_ip, r1, z1)

    def x_ok(k):
        pt = x_pts[k]
        between = (sign_ip * (pt[2] - psi_lim) * sign_ip * (psi_A - pt[2])) >= 0.0
        return valid_x[k] & between & ray(pt[0], pt[1])

    def x_cand(k):
        pt = x_pts[k]
        on_plasma_side = sign_ip * (psi_A - pt[2]) >= 0.0
        return valid_x[k] & on_plasma_side & ray(pt[0], pt[1])

    n_x = int(x_pts.shape[0])
    idx = jnp.arange(n_x)
    return vmap(x_ok)(idx), vmap(x_cand)(idx)


def lcfs_and_mask(
    psi, R, Z, inside_limiter, limiter_samples,
    has_axis, R_A, Z_A, psi_A, x_pts, valid_x, sign_ip, lim_ok=None,
):
    """ψ on the LCFS, diverted flag, plasma mask and normalised flux.

    ``lim_ok`` (from ``limiter_rays``) fixes which limiter samples are seen
    from the axis. The coupled Newton passes the set of its outer pass, like
    the mask: the 16-point ray test at all 512 samples is most of the cost of
    one residual and is piecewise constant in ψ anyway.
    """
    psi = jnp.asarray(psi)
    R = jnp.asarray(R)
    Z = jnp.asarray(Z)
    inside = jnp.asarray(inside_limiter)
    samples = jnp.asarray(limiter_samples)

    def ray_monotonic(r1, z1):
        return _ray_monotonic(psi, R, Z, R_A, Z_A, psi_A, sign_ip, r1, z1)

    psi_lim_s = sample_psi(psi, R, Z, samples[:, 0], samples[:, 1])
    if lim_ok is None:
        lim_ok = vmap(ray_monotonic)(samples[:, 0], samples[:, 1])
    scored = jnp.where(lim_ok, sign_ip * psi_lim_s, -1e30)
    any_lim = jnp.max(scored) > -1e29
    # Several neighbouring samples on a flat limiter segment share almost the
    # same flux. A hard max switches between them and the boundary value jumps
    # by enough to stall the Newton step. logsumexp tracks that max smoothly.
    tau = 1.0e-4
    psi_lim = jnp.where(
        any_lim,
        sign_ip * tau * logsumexp(scored / tau),
        sign_ip * jnp.max(sign_ip * psi_lim_s),
    )

    oks, cand = x_point_flags(
        psi, R, Z, R_A, Z_A, psi_A, psi_lim, x_pts, valid_x, sign_ip,
    )
    psi_x = jnp.where(oks, sign_ip * x_pts[:, 2], -1e30)
    use_x = jnp.max(psi_x) > -1e29
    psi_x_best = sign_ip * jnp.max(psi_x)
    # Near the limited-to-diverted transition a hard max(ψ_lim, ψ_X) has a kink
    # that the Ip and circuit rows inherit through u_b. X-points below ψ_lim
    # still enter the soft max, weighted by e^{-Δψ/τ}, so ψ_B has no jump.
    x_scores = jnp.where(cand, sign_ip * x_pts[:, 2] / tau, -1e30)
    any_x = jnp.max(x_scores) > -1e29
    soft = sign_ip * tau * logsumexp(jnp.concatenate([jnp.array([sign_ip * psi_lim / tau]), x_scores]))
    psi_B = jnp.where(any_x, soft, psi_lim)
    diverted = use_x & (sign_ip * (psi_x_best - psi_lim) > 0.0)

    flux_ok = sign_ip * (psi - psi_B) >= 0.0
    half = plasma_halfplanes(R, Z, x_pts, oks, R_A, Z_A)
    seed = (inside > 0.5) & flux_ok & half
    iA = jnp.clip(jnp.round((R_A - R[0]) / (R[1] - R[0])).astype(jnp.int32), 0, R.size - 1)
    jA = jnp.clip(jnp.round((Z_A - Z[0]) / (Z[1] - Z[0])).astype(jnp.int32), 0, Z.size - 1)
    mask0 = jnp.zeros_like(psi, dtype=bool).at[iA, jA].set(True)

    def grow(mask):
        p = jnp.pad(mask, 1)
        grown = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1]
                 | p[1:-1, :-2] | p[1:-1, 2:])
        return grown & seed

    mask = lax.fori_loop(0, 40, lambda _, m: grow(m), mask0)
    mask = jnp.where(has_axis, mask, jnp.zeros_like(mask))
    den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
    psiN = jnp.clip((psi - psi_A) / den, 0.0, 1.0)
    psiN = jnp.where(mask, psiN, 1.0)
    return psi_B, diverted, mask, psiN
