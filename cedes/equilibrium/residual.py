"""Free-boundary map and the Newton residual of the coupled system."""

from __future__ import annotations

import jax.numpy as jnp
import jax.scipy.linalg as jla

from cedes.constants import MU0
from cedes.control.vs_pid import command
from cedes.equilibrium.boundary import lcfs_and_mask
from cedes.equilibrium.critical import axis_at_node, find_critical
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


def _from_boundary(psi, psi_pl, lam, tables, spec, solver, sign_ip, scale,
                   has_axis, R_A, Z_A, psi_A, psi_B, diverted, mask, psiN, x_pts):
    dA = tables.dR * tables.dZ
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
    has_axis, R_A, Z_A, psi_A, x_pts, valid_x = find_critical(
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
                     lim_ok=None, spec_fn=None):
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
    _has, _R, _Z, _pA, x_pts, valid_x = find_critical(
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
    vs=None, lim_ok=None, vs_hold=False, spec_fn=None,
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
            spec_fn=spec_fn,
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
