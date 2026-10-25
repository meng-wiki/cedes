"""O-point and X-point search by one Newton step on the grid stencil."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax


def _dilate(mask, n: int):
    def body(_, m):
        p = jnp.pad(m, 1)
        return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1]
                | p[1:-1, :-2] | p[1:-1, 2:])

    return lax.fori_loop(0, n, body, mask)


def axis_at_node(psi, R, Z, R_A0, Z_A0, sign_ip):
    """Axis from the local quadratic at the node nearest (R_A0, Z_A0).

    The node is fixed by the given position, so ψ_A, R_A and Z_A are smooth
    in ψ. Candidate cells in ``find_critical`` overlap; as the axis crosses
    an overlap edge the selected cell changes and ψ_A jumps by the
    difference between the two quadratic fits.
    """
    psi = jnp.asarray(psi)
    R = jnp.asarray(R)
    Z = jnp.asarray(Z)
    dR = R[1] - R[0]
    dZ = Z[1] - Z[0]
    i = jnp.clip(jnp.round((R_A0 - R[0]) / dR).astype(jnp.int32), 1, R.size - 2)
    j = jnp.clip(jnp.round((Z_A0 - Z[0]) / dZ).astype(jnp.int32), 1, Z.size - 2)
    c = psi[i, j]
    rp, rm = psi[i + 1, j], psi[i - 1, j]
    zp, zm = psi[i, j + 1], psi[i, j - 1]
    pR = (rp - rm) / (2.0 * dR)
    pZ = (zp - zm) / (2.0 * dZ)
    pRR = (rp - 2.0 * c + rm) / dR ** 2
    pZZ = (zp - 2.0 * c + zm) / dZ ** 2
    pRZ = (psi[i + 1, j + 1] - psi[i + 1, j - 1] - psi[i - 1, j + 1] + psi[i - 1, j - 1]) / (4.0 * dR * dZ)
    det = pRR * pZZ - pRZ ** 2
    det_safe = jnp.where(jnp.abs(det) < 1e-8, 1e-8, det)
    d_r = (pRZ * pZ - pZZ * pR) / det_safe
    d_z = (pRZ * pR - pRR * pZ) / det_safe
    has_axis = (det > 0.0) & (sign_ip * pRR < 0.0)
    return has_axis, R[i] + d_r, Z[j] + d_z, c + 0.5 * (pR * d_r + pZ * d_z)


def find_critical(psi, R, Z, inside_limiter, sign_ip, n_x_max: int = 4,
                  x_search_region=None):
    """Return axis, up to ``n_x_max`` X-points, and a validity flag.

    At every interior node the first and second derivatives use second-order
    centred differences. One Newton step locates a stationary point of the
    local quadratic; it is kept when it lands inside that cell.
    """
    psi = jnp.asarray(psi)
    R = jnp.asarray(R)
    Z = jnp.asarray(Z)
    inside = jnp.asarray(inside_limiter) > 0.5
    dR = R[1] - R[0]
    dZ = Z[1] - Z[0]
    pR = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dR)
    pZ = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dZ)
    pRR = (psi[2:, 1:-1] - 2.0 * psi[1:-1, 1:-1] + psi[:-2, 1:-1]) / dR ** 2
    pZZ = (psi[1:-1, 2:] - 2.0 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) / dZ ** 2
    pRZ = (
        psi[2:, 2:] - psi[2:, :-2] - psi[:-2, 2:] + psi[:-2, :-2]
    ) / (4.0 * dR * dZ)
    det = pRR * pZZ - pRZ ** 2
    det_safe = jnp.where(jnp.abs(det) < 1e-8, 1e-8, det)
    d_r = (pRZ * pZ - pZZ * pR) / det_safe
    d_z = (pRZ * pR - pRR * pZ) / det_safe
    in_cell = (jnp.abs(d_r) <= 0.55 * dR) & (jnp.abs(d_z) <= 0.55 * dZ)
    centre = psi[1:-1, 1:-1]
    psi_s = centre + 0.5 * (pR * d_r + pZ * d_z)
    usable = in_cell & (jnp.abs(det) >= 1e-8)
    o_mask = usable & (det > 0.0) & inside[1:-1, 1:-1] & (sign_ip * pRR < 0.0)
    if x_search_region is None:
        x_region = _dilate(inside, 3)[1:-1, 1:-1]
    else:
        x_region = jnp.asarray(x_search_region)[1:-1, 1:-1] > 0.5
    x_mask = usable & (det < 0.0) & x_region

    score_o = jnp.where(o_mask, sign_ip * psi_s, -1e30)
    sp = jnp.pad(score_o, 1, constant_values=-1e30)
    neigh = jnp.max(jnp.stack([
        sp[1:-1, 1:-1], sp[:-2, 1:-1], sp[2:, 1:-1],
        sp[1:-1, :-2], sp[1:-1, 2:],
        sp[:-2, :-2], sp[:-2, 2:], sp[2:, :-2], sp[2:, 2:],
    ]), axis=0)
    o_peak = o_mask & (score_o >= neigh - 1e-15)
    flat = jnp.where(o_peak, score_o, -1e30).ravel()
    idx = jnp.argmax(flat)
    has_axis = jnp.max(jnp.where(o_peak, 1.0, 0.0)) > 0.5
    nZ_i = score_o.shape[1]
    i_sel = idx // nZ_i
    j_sel = idx % nZ_i
    R_A = R[1:-1][i_sel] + d_r.ravel()[idx]
    Z_A = Z[1:-1][j_sel] + d_z.ravel()[idx]
    psi_A = psi_s.ravel()[idx]

    score_x = jnp.where(x_mask, sign_ip * psi_s, -1e30)
    sx = jnp.pad(score_x, 1, constant_values=-1e30)
    xmax = jnp.max(jnp.stack([
        sx[1:-1, 1:-1], sx[:-2, 1:-1], sx[2:, 1:-1],
        sx[1:-1, :-2], sx[1:-1, 2:],
        sx[:-2, :-2], sx[:-2, 2:], sx[2:, :-2], sx[2:, 2:],
    ]), axis=0)
    x_peak = x_mask & (score_x >= xmax - 1e-15)
    work = jnp.where(x_peak.ravel(), score_x.ravel(), -1e30)
    x_pts = jnp.zeros((n_x_max, 3))
    valid = jnp.zeros((n_x_max,), dtype=bool)

    x_ij = jnp.zeros((n_x_max, 2), dtype=jnp.int32)

    def take_one(k, carry):
        work, x_pts, valid, x_ij = carry
        ix = jnp.argmax(work)
        ok = work[ix] > -1e29
        ii = ix // nZ_i
        jj = ix % nZ_i
        pt = jnp.array([
            R[1:-1][ii] + d_r.ravel()[ix],
            Z[1:-1][jj] + d_z.ravel()[ix],
            psi_s.ravel()[ix],
        ])
        return (
            work.at[ix].set(-1e30), x_pts.at[k].set(pt), valid.at[k].set(ok),
            x_ij.at[k].set(jnp.array([ii + 1, jj + 1], dtype=x_ij.dtype)),
        )

    _, x_pts, valid, x_ij = lax.fori_loop(0, n_x_max, take_one, (work, x_pts, valid, x_ij))
    return has_axis, R_A, Z_A, psi_A, x_pts, valid, x_ij


def find_critical_nodes(psi, R, Z, inside_limiter, sign_ip, n_x_max: int = 4,
                        x_search_region=None):
    """``find_critical`` plus the full-grid node ``(i, j)`` of each X-point."""
    return find_critical(
        psi, R, Z, inside_limiter, sign_ip, n_x_max=n_x_max, x_search_region=x_search_region,
    )
