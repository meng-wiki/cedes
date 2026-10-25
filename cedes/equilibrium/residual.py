"""Free-boundary map and the Newton residual of the coupled system."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
from jax.scipy.special import logsumexp

from cedes.constants import MU0
from cedes.control.vs_pid import command
from cedes.equilibrium.boundary import lcfs_and_mask, plasma_halfplanes
from cedes.equilibrium.critical import _dilate, axis_at_node, find_critical, find_critical_nodes
from cedes.equilibrium.interp import _axis_weights
from cedes.equilibrium.profiles import ProfileSpec, evaluate


# Profiles are tabulated in s = √ψ_N, so dj/dψ ∝ 1/s at the axis. A grid
# node within a fraction of a cell of the axis then has an unbounded
# Jacobian and Newton only takes tiny steps. Below about one cell in s the
# profiles are read at s_eff = √(ψ_N + s_c² e^{-ψ_N/s_c²}), which is flat at
# the axis and equals s to 1e-4 for s > 3 s_c.
S_AXIS = 0.06


def plasma_current_density(R, psiN, mask, spec: ProfileSpec, lam, scale: str = "ff"):
    """j_φ = R p' + FF' / (μ0 R) inside the mask.

    ``scale="ff"`` multiplies only FF' by λ (the discharge constraint: p' is
    fixed by the kinetic profiles). ``scale="both"`` multiplies the whole
    current, which is the right constraint when p' and FF' are one stored pair.
    """
    x = jnp.clip(psiN, 0.0, 1.0)
    c2 = S_AXIS * S_AXIS
    s = jnp.sqrt(x + c2 * jnp.exp(-x / c2))
    pprime, ffprime = evaluate(spec, s)
    jp = R * pprime
    jf = ffprime / (MU0 * jnp.maximum(R, 1e-8))
    j = jnp.where(scale == "both", lam * (jp + jf), jp + lam * jf)
    return jnp.where(mask, j, 0.0)


def external_flux(tables, I_circ, I_pass):
    ext = jnp.tensordot(jnp.asarray(I_circ), tables.G_circ, axes=1)
    I_pass = jnp.asarray(I_pass)
    n = min(int(tables.G_pass.shape[0]), int(I_pass.shape[0]))
    if n > 0:
        ext = ext + jnp.tensordot(I_pass[:n], tables.G_pass[:n], axes=1)
    return ext


def profile_current(R, x, spec, lam, scale: str = "ff"):
    """j_φ from a clipped normalised flux, with no mask and no coverage weight."""
    x = jnp.clip(x, 0.0, 1.0)
    c2 = S_AXIS * S_AXIS
    s = jnp.sqrt(x + c2 * jnp.exp(-x / c2))
    pprime, ffprime = evaluate(spec, s)
    jp = R * pprime
    jf = ffprime / (MU0 * jnp.maximum(R, 1e-8))
    return jnp.where(scale == "both", lam * (jp + jf), jp + lam * jf)


def coverage_chi(raw, dpsi_r, dpsi_z, span):
    """C¹ smoothstep of the signed distance to ψ_N = 1, in cell units."""
    w = jnp.maximum((dpsi_r + dpsi_z) / (2.0 * jnp.maximum(jnp.abs(span), 1e-30)), 1e-6)
    y = jnp.clip((1.0 - raw) / w + 0.5, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_current_density(R, psi, psi_A, psi_B, cand, spec, lam, scale: str = "ff"):
    """Profile current times a C¹ coverage χ of the candidate set.

    χ is 1 deep inside the last closed surface and 0 a gradient-length outside
    it. ``cand`` is already the frozen support; nodes outside it stay at zero.
    """
    den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
    raw = (psi - psi_A) / den
    nR, nZ = psi.shape
    i = jnp.arange(nR)
    j = jnp.arange(nZ)
    dpsi_r = jnp.abs(psi[jnp.clip(i + 1, 0, nR - 1), :] - psi[jnp.clip(i - 1, 0, nR - 1), :])
    dpsi_z = jnp.abs(psi[:, jnp.clip(j + 1, 0, nZ - 1)] - psi[:, jnp.clip(j - 1, 0, nZ - 1)])
    chi = coverage_chi(raw, dpsi_r, dpsi_z, psi_B - psi_A)
    j = profile_current(R, raw, spec, lam, scale)
    return jnp.where(cand, j * chi, 0.0)


def _from_boundary(psi, psi_pl, lam, tables, spec, solver, sign_ip, scale,
                   has_axis, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN, x_pts,
                   cand=None, frac=False):
    dA = tables.dR * tables.dZ
    if frac:
        j_phi = fractional_current_density(tables.RR, psi, psi_A, psi_B, cand, spec, lam, scale)
    else:
        j_phi = plasma_current_density(tables.RR, psiN, mask, spec, lam, scale)
    j_int = j_phi[1:-1, 1:-1]
    Iy = j_int.ravel() * dA
    n_int = tables.G_bnd.shape[1]
    Iy = Iy[:n_int]
    psi_b = tables.G_bnd @ Iy
    edges = jnp.zeros_like(psi).at[tables.bnd_iR, tables.bnd_iZ].set(psi_b)
    psi_int = solver.solve_dirichlet(solver.rhs_from_current(j_int), edges)
    psi_new = solver.assemble(psi_int, edges)
    Ip = jnp.sum(j_phi) * dA
    extras = {
        "has_axis": has_axis,
        "R_A": R_A, "Z_A": Z_A, "psi_A": psi_A, "psi_B": psi_B,
        "diverted": diverted, "mask": mask, "psiN": psiN,
        "j_phi": j_phi, "Iy": Iy, "Ip": Ip, "lam": lam,
        "psi_pl": psi_new, "x_points": x_pts,
    }
    return psi_new, extras


def apply_map(psi_pl, lam, psi_ext, tables, spec, solver, sign_ip, scale: str = "ff"):
    """One free-boundary fixed-point evaluation. Returns (ψ_pl_new, extras)."""
    psi = psi_pl + psi_ext
    has_axis, R_A, Z_A, psi_A, x_pts, valid_x, _x_ij = find_critical(
        psi, tables.R, tables.Z, tables.inside_limiter, sign_ip,
        x_search_region=tables.x_search_region,
    )
    psi_B, diverted, mask, psiN = lcfs_and_mask(
        psi, tables.R, tables.Z, tables.inside_limiter, tables.limiter_samples,
        has_axis, R_A, Z_A, psi_A, x_pts, valid_x, sign_ip,
    )
    return _from_boundary(
        psi, psi_pl, lam, tables, spec, solver, sign_ip, scale,
        has_axis, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN, x_pts,
    )


def apply_map_frozen(psi_pl, lam, psi_ext, tables, spec, solver, sign_ip,
                     R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts, scale: str = "ff",
                     lim_ok=None, spec_fn=None, cand=None, frac=False):
    """Same map with the separatrix held fixed, so the residual stays smooth.

    The current domain is the mask from the outer geometry iteration. ψ_A and
    ψ_B are recomputed from the current field so the plasma-current constraint
    still sees u_b = -σ ψ_B. Differentiating the flood-fill itself is useless:
    a one-cell change in the mask, divided by Δt in the circuit equation, is
    large enough to make a full Newton step leave the linear region. The
    axis is read from the grid node nearest the frozen axis for the same
    reason, and so is the set of limiter samples visible from the axis
    (``lim_ok``, when given).
    """
    psi = psi_pl + psi_ext
    _has, _R, _Z, _pA, x_pts, valid_x, _x_ij = find_critical(
        psi, tables.R, tables.Z, tables.inside_limiter, sign_ip,
        x_search_region=tables.x_search_region,
    )
    has_axis, R_A, Z_A, psi_A = axis_at_node(psi, tables.R, tables.Z, R_A, Z_A, sign_ip)
    psi_B, diverted, _mask_live, _psiN = lcfs_and_mask(
        psi, tables.R, tables.Z, tables.inside_limiter, tables.limiter_samples,
        has_axis, R_A, Z_A, psi_A, x_pts, valid_x, sign_ip, lim_ok=lim_ok,
    )
    den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
    psiN = jnp.clip((psi - psi_A) / den, 0.0, 1.0)
    psiN = jnp.where(mask, psiN, 1.0)
    # spec_fn, when given, rebuilds FF' from this iterate's ψ_B before the GS map.
    # None keeps the caller-supplied spec, which is the host and the explicit path.
    if spec_fn is not None:
        spec = spec_fn(psi_B)
    return _from_boundary(
        psi, psi_pl, lam, tables, spec, solver, sign_ip, scale,
        has_axis, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN, x_pts,
        cand=cand, frac=frac,
    )


def _scales(I_U_n):
    peak = jnp.maximum(jnp.max(jnp.abs(I_U_n)), 10.0)
    return jnp.maximum(jnp.maximum(jnp.abs(I_U_n), 0.05 * peak), 10.0)


def make_static_eval(tables, spec, solver, psi_ext, psi_s, sign_ip, nRi, nZi,
                     scale: str = "both"):
    n_psi = nRi * nZi
    Ip_t = spec.Ip_target
    w = jnp.sqrt(float(n_psi))

    def unpack(x):
        psi_int = (x[:n_psi] * psi_s).reshape((nRi, nZi))
        lam = 1.0 + x[n_psi]
        psi_pl = jnp.zeros((solver.nR, solver.nZ)).at[1:-1, 1:-1].set(psi_int)
        return psi_pl, lam

    def pack(psi_pl, lam):
        core = jnp.ravel(psi_pl[1:-1, 1:-1]) / psi_s
        return jnp.concatenate([core, jnp.array([lam - 1.0])])

    def eval_fn(x):
        psi_pl, lam = unpack(x)
        phi, extras = apply_map(
            psi_pl, lam, psi_ext, tables, spec, solver, sign_ip, scale,
        )
        F_psi = (psi_pl[1:-1, 1:-1] - phi[1:-1, 1:-1]) / psi_s
        F_ip = w * (extras["Ip"] - Ip_t) / jnp.where(jnp.abs(Ip_t) < 1.0, 1.0, Ip_t)
        F = jnp.concatenate([F_psi.ravel(), jnp.array([F_ip])])
        extras = dict(extras)
        extras["psi_ext"] = psi_ext
        return F, extras

    return eval_fn, pack


def make_coupled_eval(
    tables, spec, solver,
    k, u, M_ee, M_ey,
    I_e_prev, I_k_next, Iy_n, V_e, R_e,
    psi_s, dt, a0, a1, sign_ip,
    n_U, n_k, n_e, n_circ, n_y, nRi, nZi,
    R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts,
    vs=None, lim_ok=None, vs_hold=False, spec_fn=None, cand=None, frac=False,
):
    """Residual of (ψ, λ, I_U). Plasma current closes through a0 + a1 u_b.

    ``vs = (i_vs, turns, p)`` makes the voltage of conductor ``i_vs`` the VS
    law ``control.vs_pid.command(Z_A, p)`` of this iterate's axis, so the
    controller is implicit in the step instead of lagging the measurement.
    ``vs_hold`` replaces that conductor's circuit row with (Z_A − z_ref) / 1 mm.
    The voltage the circuit needs is reported and not limited.
    """
    if vs_hold and int(n_U) == 0:
        raise ValueError("vs_hold needs an unknown conductor")
    n_psi = nRi * nZi
    w = jnp.sqrt(float(n_psi))
    w_I = jnp.sqrt(float(n_psi) / float(max(n_U, 1)))
    if n_U:
        I_U_n = I_e_prev[u]
        I_s = _scales(I_U_n)
        A = M_ee[u[:, None], u[None, :]] / dt + jnp.diag(R_e[u])
        A = 0.5 * (A + A.T) + 1e-14 * jnp.eye(n_U)
        chol = jnp.linalg.cholesky(A)
    else:
        I_U_n = I_e_prev[:0]
        I_s = I_U_n
        chol = jnp.zeros((0, 0))
    I_K_n = I_e_prev[k] if n_k else I_e_prev[:0]

    def assemble(I_U):
        I_e = jnp.zeros(n_e, dtype=I_e_prev.dtype)
        if n_k:
            I_e = I_e.at[k].set(I_k_next)
        if n_U:
            I_e = I_e.at[u].set(I_U)
        return I_e

    def rhs_of(Iy):
        Iy = Iy.ravel()[:n_y]
        dIy = (Iy - Iy_n[:n_y]) / dt
        rhs = (M_ee[u[:, None], u[None, :]] @ I_U_n) / dt
        if n_k:
            rhs = rhs - M_ee[u[:, None], k[None, :]] @ ((I_k_next - I_K_n) / dt)
        return rhs - M_ey[u][:, :n_y] @ dIy

    def I_star(Iy, V_e):
        if n_U == 0:
            return I_U_n
        return jla.cho_solve((chol, True), rhs_of(Iy) + V_e[u])

    def unpack(x):
        psi_int = (x[:n_psi] * psi_s).reshape((nRi, nZi))
        lam = 1.0 + x[n_psi]
        I_U = I_U_n + I_s * x[n_psi + 1: n_psi + 1 + n_U] if n_U else I_U_n
        psi_pl = jnp.zeros((solver.nR, solver.nZ)).at[1:-1, 1:-1].set(psi_int)
        return psi_pl, lam, I_U

    def pack(psi_pl, lam, I_U):
        core = jnp.ravel(psi_pl[1:-1, 1:-1]) / psi_s
        parts = [core, jnp.array([lam - 1.0])]
        if n_U:
            parts.append((I_U - I_U_n) / I_s)
        return jnp.concatenate(parts)

    def eval_fn(x):
        psi_pl, lam, I_U = unpack(x)
        I_e = assemble(I_U)
        psi_ext = external_flux(tables, I_e[:n_circ], I_e[n_circ:])
        phi, extras = apply_map_frozen(
            psi_pl, lam, psi_ext, tables, spec, solver, sign_ip,
            R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts, lim_ok=lim_ok,
            spec_fn=spec_fn, cand=cand, frac=frac,
        )
        F_psi = (psi_pl[1:-1, 1:-1] - phi[1:-1, 1:-1]) / psi_s
        u_b = -sign_ip * extras["psi_B"]
        Ip_1d = sign_ip * (a0 + a1 * u_b)
        Ip_ref = jnp.where(jnp.abs(spec.Ip_target) < 1.0, 1.0, spec.Ip_target)
        F_ip = w * (extras["Ip"] - Ip_1d) / jnp.abs(Ip_ref)
        extras = dict(extras)
        V = V_e
        if vs is not None and vs_hold:
            # Z_A is a boundary value, as Ip is inside ip_bc. The VS voltage the
            # circuit needs is reported and not limited.
            p_vs = jnp.argmax(u == vs[0])
            v_need = (A @ I_U - rhs_of(extras["Iy"]))[p_vs]
            V = V_e.at[vs[0]].set(v_need)
            extras["v_vs"] = v_need * vs[1]
        elif vs is not None:
            extras["v_vs"] = command(extras["Z_A"], vs[2])
            V = V_e.at[vs[0]].set(extras["v_vs"] / vs[1])
        I_U_star = I_star(extras["Iy"], V)
        chunks = [F_psi.ravel(), jnp.array([F_ip])]
        if n_U:
            r_c = w_I * (I_U - I_U_star) / I_s
            if vs is not None and vs_hold:
                z_ref = vs[2][1]          # law vector, _P.index("z_ref") == 1
                r_c = r_c.at[p_vs].set(w_I * (extras["Z_A"] - z_ref) / 1.0e-3)
            chunks.append(r_c)
        extras["psi_ext"] = psi_ext
        extras["I_e"] = I_e
        extras["I_U"] = I_U
        extras["Ip_1d"] = Ip_1d
        return jnp.concatenate(chunks), extras

    def predict(Iy_star):
        """Implicit-Euler predictor of I_U for a guessed plasma current (seed voltages)."""
        return I_star(Iy_star, V_e)

    return eval_fn, pack, predict


def _quadratic(c, rp, rm, zp, zm, cpp, cpm, cmp_, cmm, dR, dZ):
    """One Newton step of the local quadratic. Same stencil as ``axis_at_node``."""
    pR = (rp - rm) / (2.0 * dR)
    pZ = (zp - zm) / (2.0 * dZ)
    pRR = (rp - 2.0 * c + rm) / dR ** 2
    pZZ = (zp - 2.0 * c + zm) / dZ ** 2
    pRZ = (cpp - cpm - cmp_ + cmm) / (4.0 * dR * dZ)
    det = pRR * pZZ - pRZ ** 2
    det_safe = jnp.where(jnp.abs(det) < 1e-8, 1e-8, det)
    d_r = (pRZ * pZ - pZZ * pR) / det_safe
    d_z = (pRZ * pR - pRR * pZ) / det_safe
    psi_s = c + 0.5 * (pR * d_r + pZ * d_z)
    return d_r, d_z, psi_s, det, pRR


def _stamp_box(grid, i0, j0, ok):
    off = jnp.array([-1, 0, 1], dtype=jnp.int32)
    ii, jj = jnp.meshgrid(i0 + off, j0 + off, indexing="ij")
    ii = jnp.clip(ii, 0, grid.shape[0] - 1).ravel()
    jj = jnp.clip(jj, 0, grid.shape[1] - 1).ravel()
    keep = jnp.where(ok, True, grid[ii, jj])
    return grid.at[ii, jj].set(keep)


def frozen_topology(
    psi_pl, I_e, tables, R_A, Z_A, x_pts, x_cand, x_ok, lim_ok, mask, inside,
    sign_ip, n_c: int = 2048, n_u: int = 4096, k_lim: int = 192, mask_mode: str = "hard",
):
    """One outer iteration's discrete choices, gathered so Newton does not repeat them.

    ``k_lim`` is 192 because these limiter polylines put 120–150 samples inside
    70τ of the maximum. 64 samples leave that neighbourhood, so the posterior
    miss counter fires even though the dropped tail is below 1e-15 in ψ_lim.
    192 covers the neighbourhood and the stencil union still fits in ``n_u``.

    ``over`` is true when the candidate set or the stencil union does not fit
    the fixed buffers. The caller then uses the full-grid residual.
    """
    psi_ext = external_flux(tables, I_e[:13], I_e[13:])
    psi = psi_pl + psi_ext
    nR, nZ = int(psi.shape[0]), int(psi.shape[1])
    nZi = nZ - 2
    n_int = (nR - 2) * nZi
    dR = tables.R[1] - tables.R[0]
    dZ = tables.Z[1] - tables.Z[0]
    mode = str(mask_mode)
    if mode == "frac":
        half = plasma_halfplanes(tables.R, tables.Z, x_pts, x_ok, R_A, Z_A)
        cand = _dilate(mask, 1) & (jnp.asarray(inside) > 0.5) & half
    else:
        cand = mask
    iA = jnp.clip(jnp.round((R_A - tables.R[0]) / dR).astype(jnp.int32), 1, nR - 2)
    jA = jnp.clip(jnp.round((Z_A - tables.Z[0]) / dZ).astype(jnp.int32), 1, nZ - 2)
    _h, _r, _z, _p, _xp, _valid, x_ij = find_critical_nodes(
        psi, tables.R, tables.Z, tables.inside_limiter, sign_ip,
        x_search_region=tables.x_search_region,
    )
    samples = jnp.asarray(tables.limiter_samples)
    signed = sign_ip * sample_psi_at(psi, tables, samples[:, 0], samples[:, 1])
    score = jnp.where(lim_ok, signed, -1e30)
    order_lim = jnp.argsort(-score)
    lim_k = order_lim[:k_lim]
    lim_keep = score[lim_k] > -1e29
    iR, wR, _dwR = _axis_weights(samples[lim_k, 0], tables.R[0], dR, nR)
    iZ, wZ, _dwZ = _axis_weights(samples[lim_k, 1], tables.Z[0], dZ, nZ)
    lim_w = (wR[:, :, None] * wZ[:, None, :]).reshape((k_lim, 16))
    stencil = (iR[:, :, None] * nZ + iZ[:, None, :]).reshape((k_lim, 16))
    U = cand
    p = jnp.pad(cand, 1)
    U = U | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    U = _stamp_box(U, iA, jA, True)
    for kx in range(int(x_ij.shape[0])):
        U = _stamp_box(U, x_ij[kx, 0], x_ij[kx, 1], x_cand[kx])
    si = stencil // nZ
    sj = stencil % nZ
    U = U.at[si.ravel(), sj.ravel()].set(jnp.where(jnp.repeat(lim_keep, 16), True, U[si.ravel(), sj.ravel()]))
    flat = U.ravel()
    count_u = jnp.sum(flat)
    idx_u = jnp.nonzero(flat, size=n_u, fill_value=0)[0]
    count_c = jnp.sum(cand)
    idx_f = jnp.nonzero(cand.ravel(), size=n_c, fill_value=0)[0]
    over = (count_c > n_c) | (count_u > n_u)
    rank = jnp.cumsum(flat) - 1
    ii = idx_f // nZ
    jj = idx_f % nZ
    interior = (ii > 0) & (ii < nR - 1) & (jj > 0) & (jj < nZ - 1)
    ic = jnp.clip((ii - 1) * nZi + (jj - 1), 0, n_int - 1)
    ok_c = jnp.arange(n_c) < count_c
    Gc = jnp.asarray(tables.G_circ).reshape((int(tables.G_circ.shape[0]), -1))
    Gp = jnp.asarray(tables.G_pass).reshape((int(tables.G_pass.shape[0]), -1))
    return {
        "idx_u": idx_u, "rank": rank, "idx_f": idx_f, "ok_c": ok_c, "interior": interior,
        "ic": ic, "over": over, "cand": cand, "axis_i": iA, "axis_j": jA,
        "x_ij": x_ij, "x_use": jnp.asarray(x_cand), "x_ok": jnp.asarray(x_ok),
        "lim_k": lim_k, "lim_keep": lim_keep, "lim_w": lim_w, "stencil": stencil,
        "Gb_c": jnp.asarray(tables.G_bnd)[:, ic],
        "Gc_u": Gc[:, idx_u], "Gp_u": Gp[:, idx_u],
        "nR": nR, "nZ": nZ, "n_c": n_c, "n_u": n_u, "k_lim": k_lim,
        "frac": mode == "frac", "mask": mask, "dR": dR, "dZ": dZ,
    }


def sample_psi_at(psi, tables, rq, zq):
    from cedes.equilibrium.interp import sample_psi
    return sample_psi(psi, tables.R, tables.Z, rq, zq)


def limiter_excluded_close(psi, tables, lim_ok, lim_k, lim_keep, psi_lim, sign_ip, tau: float = 1.0e-4):
    """True when a dropped limiter sample is within 70 τ of the soft maximum."""
    samples = jnp.asarray(tables.limiter_samples)
    signed = sign_ip * sample_psi_at(psi, tables, samples[:, 0], samples[:, 1])
    kept = jnp.zeros((samples.shape[0],), dtype=bool).at[lim_k].set(lim_keep)
    excluded = jnp.asarray(lim_ok) & ~kept
    worst = jnp.max(jnp.where(excluded, signed, -1.0e30))
    return worst > sign_ip * psi_lim - 70.0 * tau


def make_coupled_eval_compact(
    tables, spec, solver,
    k, u, M_ee, M_ey,
    I_e_prev, I_k_next, Iy_n, V_e, R_e,
    psi_s, dt, a0, a1, sign_ip,
    n_U, n_k, n_e, n_circ, n_y, nRi, nZi,
    R_A0, Z_A0, psi_A0, psi_B0, mask, diverted, x_pts,
    vs=None, lim_ok=None, vs_hold=False, spec_fn=None, topo=None,
):
    """Same residual as ``make_coupled_eval``, reading ψ only on the frozen stencil."""
    del R_A0, Z_A0, psi_A0, psi_B0, diverted, x_pts
    if vs_hold and int(n_U) == 0:
        raise ValueError("vs_hold needs an unknown conductor")
    n_psi = nRi * nZi
    w = jnp.sqrt(float(n_psi))
    w_I = jnp.sqrt(float(n_psi) / float(max(n_U, 1)))
    if n_U:
        I_U_n = I_e_prev[u]
        I_s = _scales(I_U_n)
        A = M_ee[u[:, None], u[None, :]] / dt + jnp.diag(R_e[u])
        A = 0.5 * (A + A.T) + 1e-14 * jnp.eye(n_U)
        chol = jnp.linalg.cholesky(A)
    else:
        I_U_n = I_e_prev[:0]
        I_s = I_U_n
        chol = jnp.zeros((0, 0))
    I_K_n = I_e_prev[k] if n_k else I_e_prev[:0]
    nR, nZ = int(topo["nR"]), int(topo["nZ"])
    dA = tables.dR * tables.dZ
    tau = 1.0e-4
    dR, dZ = topo["dR"], topo["dZ"]

    def assemble(I_U):
        I_e = jnp.zeros(n_e, dtype=I_e_prev.dtype)
        if n_k:
            I_e = I_e.at[k].set(I_k_next)
        if n_U:
            I_e = I_e.at[u].set(I_U)
        return I_e

    def rhs_of(Iy):
        Iy = Iy.ravel()[:n_y]
        dIy = (Iy - Iy_n[:n_y]) / dt
        rhs = (M_ee[u[:, None], u[None, :]] @ I_U_n) / dt
        if n_k:
            rhs = rhs - M_ee[u[:, None], k[None, :]] @ ((I_k_next - I_K_n) / dt)
        return rhs - M_ey[u][:, :n_y] @ dIy

    def I_star(Iy, V_e):
        if n_U == 0:
            return I_U_n
        return jla.cho_solve((chol, True), rhs_of(Iy) + V_e[u])

    def unpack(x):
        psi_int = (x[:n_psi] * psi_s).reshape((nRi, nZi))
        lam = 1.0 + x[n_psi]
        I_U = I_U_n + I_s * x[n_psi + 1: n_psi + 1 + n_U] if n_U else I_U_n
        psi_pl = jnp.zeros((solver.nR, solver.nZ)).at[1:-1, 1:-1].set(psi_int)
        return psi_pl, lam, I_U

    def pack(psi_pl, lam, I_U):
        core = jnp.ravel(psi_pl[1:-1, 1:-1]) / psi_s
        parts = [core, jnp.array([lam - 1.0])]
        if n_U:
            parts.append((I_U - I_U_n) / I_s)
        return jnp.concatenate(parts)

    rank = topo["rank"]
    idx_u = topo["idx_u"]
    idx_f = topo["idx_f"]
    ok_c = topo["ok_c"]
    interior = topo["interior"]
    ic = topo["ic"]
    use_frac = bool(topo["frac"])
    n_u = int(topo["n_u"])

    def _slot(i, j):
        flat = jnp.clip(i, 0, nR - 1) * nZ + jnp.clip(j, 0, nZ - 1)
        return jnp.clip(rank[flat], 0, n_u - 1)

    def at(psi_u, i, j):
        return psi_u[_slot(i, j)]

    def at_vec(psi_u, i, j):
        return psi_u[_slot(i, j)]

    def eval_fn(x):
        psi_pl, lam, I_U = unpack(x)
        I_e = assemble(I_U)
        n_pass = int(topo["Gp_u"].shape[0])
        ext_u = I_e[:n_circ] @ topo["Gc_u"]
        n_take = min(n_pass, int(I_e.shape[0]) - n_circ)
        if n_take > 0:
            ext_u = ext_u + I_e[n_circ:n_circ + n_take] @ topo["Gp_u"][:n_take]
        psi_u = psi_pl.ravel()[idx_u] + ext_u

        def quad(i, j):
            return _quadratic(
                at(psi_u, i, j), at(psi_u, i + 1, j), at(psi_u, i - 1, j),
                at(psi_u, i, j + 1), at(psi_u, i, j - 1),
                at(psi_u, i + 1, j + 1), at(psi_u, i + 1, j - 1),
                at(psi_u, i - 1, j + 1), at(psi_u, i - 1, j - 1),
                dR, dZ,
            )

        d_r, d_z, psi_A, det, pRR = quad(topo["axis_i"], topo["axis_j"])
        R_A = tables.R[topo["axis_i"]] + d_r
        Z_A = tables.Z[topo["axis_j"]] + d_z
        has_axis = (det > 0.0) & (sign_ip * pRR < 0.0)
        x_ij = topo["x_ij"]

        def one_x(kx):
            dr, dz, ps, _det, _pr = quad(x_ij[kx, 0], x_ij[kx, 1])
            return jnp.array([
                tables.R[x_ij[kx, 0]] + dr, tables.Z[x_ij[kx, 1]] + dz, ps,
            ])

        x_now = jax.vmap(one_x)(jnp.arange(x_ij.shape[0]))
        held = jnp.sum(
            topo["lim_w"] * psi_u[jnp.clip(rank[topo["stencil"]], 0, n_u - 1)], axis=1,
        )
        scored = jnp.where(topo["lim_keep"], sign_ip * held, -1.0e30)
        any_lim = jnp.max(scored) > -1e29
        psi_lim = jnp.where(
            any_lim, sign_ip * tau * logsumexp(scored / tau), sign_ip * jnp.max(sign_ip * held),
        )
        x_scores = jnp.where(topo["x_use"], sign_ip * x_now[:, 2] / tau, -1.0e30)
        any_x = jnp.max(x_scores) > -1e29
        soft = sign_ip * tau * logsumexp(jnp.concatenate([jnp.array([sign_ip * psi_lim / tau]), x_scores]))
        psi_B = jnp.where(any_x, soft, psi_lim)
        psi_x = jnp.where(topo["x_ok"], sign_ip * x_now[:, 2], -1.0e30)
        use_x = jnp.max(psi_x) > -1e29
        psi_x_best = sign_ip * jnp.max(psi_x)
        diverted_now = use_x & (sign_ip * (psi_x_best - psi_lim) > 0.0)
        spec_now = spec if spec_fn is None else spec_fn(psi_B)
        den = jnp.where(jnp.abs(psi_B - psi_A) < 1e-30, 1e-30, psi_B - psi_A)
        ii = idx_f // nZ
        jj = idx_f % nZ
        psi_c = psi_u[rank[idx_f]]
        raw = (psi_c - psi_A) / den
        R_c = tables.RR[ii, jj]
        if use_frac:
            dpr = jnp.abs(at_vec(psi_u, ii + 1, jj) - at_vec(psi_u, ii - 1, jj))
            dpz = jnp.abs(at_vec(psi_u, ii, jj + 1) - at_vec(psi_u, ii, jj - 1))
            chi = coverage_chi(raw, dpr, dpz, psi_B - psi_A)
            j_c = profile_current(R_c, raw, spec_now, lam) * chi
        else:
            j_c = profile_current(R_c, jnp.clip(raw, 0.0, 1.0), spec_now, lam)
        j_c = jnp.where(ok_c, j_c, 0.0)
        Iy_c = jnp.where(ok_c & interior, j_c * dA, 0.0)
        psi_b = topo["Gb_c"] @ Iy_c
        j_int = jnp.zeros((nRi * nZi,)).at[ic].add(jnp.where(ok_c & interior, j_c, 0.0))
        j_int = j_int.reshape((nRi, nZi))
        edges = jnp.zeros((nR, nZ)).at[tables.bnd_iR, tables.bnd_iZ].set(psi_b)
        psi_int = solver.solve_dirichlet(solver.rhs_from_current(j_int), edges)
        phi = solver.assemble(psi_int, edges)
        j_phi = jnp.zeros((nR * nZ,)).at[idx_f].add(j_c).reshape((nR, nZ))
        Ip = jnp.sum(j_phi) * dA
        psiN = jnp.ones((nR, nZ))
        psiN = psiN.ravel().at[idx_f].set(jnp.where(ok_c, jnp.clip(raw, 0.0, 1.0), 1.0)).reshape((nR, nZ))
        extras = {
            "has_axis": has_axis,
            "R_A": R_A, "Z_A": Z_A, "psi_A": psi_A, "psi_B": psi_B,
            "diverted": diverted_now, "mask": mask, "psiN": psiN,
            "j_phi": j_phi, "Iy": j_int.ravel() * dA, "Ip": Ip, "lam": lam,
            "psi_pl": phi, "x_points": x_now,
        }
        F_psi = (psi_pl[1:-1, 1:-1] - phi[1:-1, 1:-1]) / psi_s
        u_b = -sign_ip * extras["psi_B"]
        Ip_1d = sign_ip * (a0 + a1 * u_b)
        Ip_ref = jnp.where(jnp.abs(spec.Ip_target) < 1.0, 1.0, spec.Ip_target)
        F_ip = w * (extras["Ip"] - Ip_1d) / jnp.abs(Ip_ref)
        extras = dict(extras)
        V = V_e
        if vs is not None and vs_hold:
            p_vs = jnp.argmax(u == vs[0])
            v_need = (A @ I_U - rhs_of(extras["Iy"]))[p_vs]
            V = V_e.at[vs[0]].set(v_need)
            extras["v_vs"] = v_need * vs[1]
        elif vs is not None:
            extras["v_vs"] = command(extras["Z_A"], vs[2])
            V = V_e.at[vs[0]].set(extras["v_vs"] / vs[1])
        I_U_star = I_star(extras["Iy"], V)
        chunks = [F_psi.ravel(), jnp.array([F_ip])]
        if n_U:
            r_c = w_I * (I_U - I_U_star) / I_s
            if vs is not None and vs_hold:
                z_ref = vs[2][1]
                r_c = r_c.at[p_vs].set(w_I * (extras["Z_A"] - z_ref) / 1.0e-3)
            chunks.append(r_c)
        psi_ext = jnp.zeros((nR, nZ)).ravel().at[idx_u].set(ext_u).reshape((nR, nZ))
        extras["psi_ext"] = psi_ext
        extras["I_e"] = I_e
        extras["I_U"] = I_U
        extras["Ip_1d"] = Ip_1d
        return jnp.concatenate(chunks), extras

    def predict(Iy_star):
        return I_star(Iy_star, V_e)

    return eval_fn, pack, predict
