"""Static and conductor-coupled free-boundary solves."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cedes.constants import MU0, TWOPI
from cedes.equilibrium.newton import newton_krylov
from cedes.equilibrium.poisson import PoissonSolver
from cedes.equilibrium.profiles import ProfileSpec
from cedes.equilibrium.residual import external_flux, make_coupled_eval, make_static_eval

_SOLVERS: dict[tuple, PoissonSolver] = {}


@dataclass
class EqResult:
    psi: np.ndarray
    psi_pl: np.ndarray
    psi_ext: np.ndarray
    j_phi: np.ndarray
    Iy: np.ndarray
    R_A: float
    Z_A: float
    psi_A: float
    psi_B: float
    diverted: bool
    mask: np.ndarray
    psiN: np.ndarray
    lam: float
    Ip: float
    Ip_1d: float
    has_axis: bool
    resid: float
    n_newton: int
    converged: bool
    n_gmres: int = 0
    I_e: np.ndarray | None = None
    x_points: np.ndarray | None = None


def solver_for(tables) -> PoissonSolver:
    R = np.asarray(tables.R)
    Z = np.asarray(tables.Z)
    key = (int(R.size), int(Z.size), float(R[0]), float(R[-1]), float(Z[0]), float(Z[-1]))
    sol = _SOLVERS.get(key)
    if sol is None:
        sol = PoissonSolver.build(R, Z)
        _SOLVERS[key] = sol
    return sol


def flux_scale(Ip: float, R_ref: float) -> float:
    return max(MU0 * abs(float(Ip)) * max(float(R_ref), 0.3) / TWOPI, 1e-4)


def _result_from(extras, nrm, n_newton, converged, psi_ext_fallback=None) -> EqResult:
    psi_pl = np.asarray(extras["psi_pl"], dtype=np.float64)
    psi_ext = np.asarray(extras.get("psi_ext", psi_ext_fallback), dtype=np.float64)
    Ip = float(extras["Ip"])
    return EqResult(
        psi=psi_pl + psi_ext,
        psi_pl=psi_pl,
        psi_ext=psi_ext,
        j_phi=np.asarray(extras["j_phi"], dtype=np.float64),
        Iy=np.asarray(extras["Iy"], dtype=np.float64),
        R_A=float(extras["R_A"]),
        Z_A=float(extras["Z_A"]),
        psi_A=float(extras["psi_A"]),
        psi_B=float(extras["psi_B"]),
        diverted=bool(extras["diverted"]),
        mask=np.asarray(extras["mask"]),
        psiN=np.asarray(extras["psiN"], dtype=np.float64),
        lam=float(extras["lam"]),
        Ip=Ip,
        Ip_1d=float(extras["Ip_1d"]) if "Ip_1d" in extras else Ip,
        has_axis=bool(extras["has_axis"]),
        resid=float(nrm),
        n_newton=int(n_newton),
        converged=bool(converged),
        n_gmres=int(extras["n_gmres"]) if isinstance(extras, dict) and "n_gmres" in extras else int(getattr(extras, "n_gmres", 0) or 0),
        I_e=None if "I_e" not in extras else np.asarray(extras["I_e"], dtype=np.float64),
        x_points=np.asarray(extras["x_points"], dtype=np.float64),
    )


@partial(jax.jit, static_argnames=("max_iter", "restart", "nRi", "nZi"))
def _jit_static(tables, spec, solver, psi_pl, lam, psi_ext, sign_ip, psi_s, tol,
                max_iter, restart, nRi, nZi):
    eval_fn, pack = make_static_eval(tables, spec, solver, psi_ext, psi_s, sign_ip, nRi, nZi)
    x0 = pack(psi_pl, lam)
    _x, _F, extras, nrm, k, ng, done, _rh = newton_krylov(
        eval_fn, x0, nRi * nZi, max_iter, tol, restart=restart,
    )
    return extras, nrm, k, ng, done


def solve_static(
    tables, spec: ProfileSpec, I_circ, I_pass, psi_pl,
    *, sign_ip: float = 1.0, lam: float = 1.0, max_iter: int = 30,
    tol: float = 1e-10, restart: int = 40, R_ref: float = 0.8,
    solver: PoissonSolver | None = None,
) -> EqResult:
    """Fixed conductor currents. λ is chosen so the plasma current matches the target."""
    solver = solver or solver_for(tables)
    I_circ = jnp.asarray(I_circ)
    I_pass = jnp.asarray(I_pass)
    psi_ext = external_flux(tables, I_circ, I_pass)
    psi_s = flux_scale(spec.Ip_target, R_ref)
    nRi, nZi = int(solver.nR) - 2, int(solver.nZ) - 2
    extras, nrm, k, ng, done = _jit_static(
        tables, spec, solver, jnp.asarray(psi_pl), float(lam), psi_ext,
        float(sign_ip), float(psi_s), float(tol), int(max_iter), int(restart), nRi, nZi,
    )
    extras, nrm, k, ng, done = jax.device_get((extras, nrm, k, ng, done))
    out = _result_from(extras, nrm, k, done, np.asarray(psi_ext))
    out.n_gmres = int(ng)
    return out


def _guess_unknown(M_ee, R_e, M_ey, I_e, I_k_next, V_e, Iy_star, Iy_n, idx_k, idx_u, dt):
    """Implicit-Euler predictor for the unknown conductor currents."""
    M = np.asarray(M_ee, dtype=np.float64)
    R = np.asarray(R_e, dtype=np.float64).ravel()
    I = np.asarray(I_e, dtype=np.float64).ravel()
    k = np.asarray(idx_k, dtype=np.int32).ravel()
    u = np.asarray(idx_u, dtype=np.int32).ravel()
    I_next = I.copy()
    if k.size:
        I_next[k] = np.asarray(I_k_next, dtype=np.float64).ravel()[: k.size]
    if u.size == 0:
        return I_next
    n_y = M_ey.shape[1]
    Iy_s = np.pad(np.asarray(Iy_star, dtype=np.float64).ravel(), (0, max(0, n_y)))[:n_y]
    Iy_p = np.pad(np.asarray(Iy_n, dtype=np.float64).ravel(), (0, max(0, n_y)))[:n_y]
    A = M[np.ix_(u, u)] / dt + np.diag(R[u])
    A = 0.5 * (A + A.T) + 1e-14 * np.eye(u.size)
    rhs = M[np.ix_(u, u)] @ I[u] / dt + np.asarray(V_e, dtype=np.float64).ravel()[u]
    if k.size:
        rhs = rhs - M[np.ix_(u, k)] @ ((I_next[k] - I[k]) / dt)
    rhs = rhs - np.asarray(M_ey, dtype=np.float64)[u] @ ((Iy_s - Iy_p) / dt)
    I_next[u] = np.linalg.solve(A, rhs)
    return I_next


@partial(
    jax.jit,
    static_argnames=("max_iter", "restart", "nRi", "nZi", "n_U", "n_k", "n_e", "n_circ", "n_y"),
)
def _jit_coupled(
    tables, spec, solver, k, u, M_ee, M_ey,
    I_e_prev, I_k_next, Iy_n, V_e, R_e,
    psi_pl, lam, I_U0, psi_s, dt, a0, a1, sign_ip, tol,
    R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts,
    max_iter, restart, nRi, nZi, n_U, n_k, n_e, n_circ, n_y,
):
    eval_fn, pack = make_coupled_eval(
        tables, spec, solver, k, u, M_ee, M_ey,
        I_e_prev, I_k_next, Iy_n, V_e, R_e,
        psi_s, dt, a0, a1, sign_ip,
        n_U, n_k, n_e, n_circ, n_y, nRi, nZi,
        R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts,
    )
    x0 = pack(psi_pl, lam, I_U0)
    _x, _F, extras, nrm, n_it, ng, done, _rh = newton_krylov(
        eval_fn, x0, nRi * nZi, max_iter, tol, restart=restart,
    )
    return extras, nrm, n_it, ng, done


def solve_coupled(
    tables, spec: ProfileSpec, *,
    psi_pl, psi_pl_prev, lam, I_e, I_known_next, V_e, R_e,
    Iy, Iy_prev, idx_known, idx_unknown, dt, a0, a1, sign_ip,
    n_circ: int, boundary, max_iter: int = 8, tol: float = 1e-8, restart: int = 40,
    R_ref: float = 0.8, solver: PoissonSolver | None = None,
) -> EqResult:
    """One implicit step of the free-boundary equilibrium plus the circuits.

    ``a0`` and ``a1`` are the current-diffusion response, frozen for this
    solve: the plasma current implied by the boundary value u_b = -σ ψ_B is
    σ (a0 + a1 u_b). Conductor voltages and resistances are already reduced
    to the single-turn normalisation used by the inductance matrix.
    """
    solver = solver or solver_for(tables)
    k = np.asarray(idx_known, dtype=np.int32).ravel()
    u = np.asarray(idx_unknown, dtype=np.int32).ravel()
    I_e = np.asarray(I_e, dtype=np.float64).ravel()
    Iy = np.asarray(Iy, dtype=np.float64).ravel()
    if Iy_prev is None:
        Iy_star = Iy
    else:
        Iy_star = 2.0 * Iy - np.asarray(Iy_prev, dtype=np.float64).ravel()
    if psi_pl_prev is None:
        psi0 = np.asarray(psi_pl, dtype=np.float64)
    else:
        psi0 = 2.0 * np.asarray(psi_pl) - np.asarray(psi_pl_prev)
    I_guess = _guess_unknown(
        tables.M_ee, R_e, tables.M_ey, I_e, I_known_next, V_e,
        Iy_star, Iy, k, u, dt,
    )
    psi_s = flux_scale(spec.Ip_target, R_ref)
    nRi, nZi = int(solver.nR) - 2, int(solver.nZ) - 2
    n_y = int(np.asarray(tables.M_ey).shape[1])
    Iy_n = np.zeros(n_y, dtype=np.float64)
    Iy_n[: min(n_y, Iy.size)] = Iy[:n_y]
    I_k = np.asarray(I_known_next, dtype=np.float64).ravel()
    if I_k.size < k.size:
        I_k = np.pad(I_k, (0, k.size - I_k.size))
    extras, nrm, n_it, ng, done = _jit_coupled(
        tables, spec, solver,
        jnp.asarray(k), jnp.asarray(u),
        jnp.asarray(tables.M_ee), jnp.asarray(tables.M_ey),
        jnp.asarray(I_e), jnp.asarray(I_k[: k.size] if k.size else np.zeros(0)),
        jnp.asarray(Iy_n), jnp.asarray(V_e), jnp.asarray(R_e),
        jnp.asarray(psi0), float(lam), jnp.asarray(I_guess[u] if u.size else np.zeros(0)),
        float(psi_s), float(dt), float(a0), float(a1), float(sign_ip), float(tol),
        float(boundary["R_A"]), float(boundary["Z_A"]),
        float(boundary["psi_A"]), float(boundary["psi_B"]),
        jnp.asarray(boundary["mask"]), jnp.asarray(boundary["diverted"]),
        jnp.asarray(boundary["x_pts"]),
        int(max_iter), int(restart), nRi, nZi,
        int(u.size), int(k.size), int(I_e.size), int(n_circ), n_y,
    )
    extras, nrm, n_it, ng, done = jax.device_get((extras, nrm, n_it, ng, done))
    out = _result_from(extras, nrm, n_it, done)
    out.n_gmres = int(ng)
    return out
