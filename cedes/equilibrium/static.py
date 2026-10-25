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
    n_eval: int = 0
    I_e: np.ndarray | None = None
    x_points: np.ndarray | None = None
    v_vs: float | None = None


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
        v_vs=float(extras["v_vs"]) if "v_vs" in extras else None,
    )


@partial(jax.jit, static_argnames=("max_iter", "restart", "nRi", "nZi"))
def _jit_static(tables, spec, solver, psi_pl, lam, psi_ext, sign_ip, psi_s, tol,
                max_iter, restart, nRi, nZi):
    eval_fn, pack = make_static_eval(tables, spec, solver, psi_ext, psi_s, sign_ip, nRi, nZi)
    x0 = pack(psi_pl, lam)
    _x, _F, extras, nrm, k, ng, done, _rh, n_ev = newton_krylov(
        eval_fn, x0, nRi * nZi, max_iter, tol, restart=restart,
    )
    return extras, nrm, k, ng, done, n_ev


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
    extras, nrm, k, ng, done, n_ev = _jit_static(
        tables, spec, solver, jnp.asarray(psi_pl), float(lam), psi_ext,
        float(sign_ip), float(psi_s), float(tol), int(max_iter), int(restart), nRi, nZi,
    )
    extras, nrm, k, ng, done, n_ev = jax.device_get((extras, nrm, k, ng, done, n_ev))
    out = _result_from(extras, nrm, k, done, np.asarray(psi_ext))
    out.n_gmres = int(ng)
    out.n_eval = int(n_ev)
    return out


@partial(
    jax.jit,
    static_argnames=("max_iter", "restart", "nRi", "nZi", "n_U", "n_k", "n_e", "n_circ", "n_y", "vs_idx", "vs_hold"),
)
def _jit_coupled(
    tables, spec, solver, k, u, M_ee, M_ey,
    I_e_prev, I_k_next, Iy_n, V_e, R_e,
    psi_pl, lam, Iy_star, psi_s, dt, a0, a1, sign_ip, tol,
    R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts, vs_turns, vs_p, lim_ok,
    max_iter, restart, nRi, nZi, n_U, n_k, n_e, n_circ, n_y, vs_idx, vs_hold,
):
    eval_fn, pack, predict = make_coupled_eval(
        tables, spec, solver, k, u, M_ee, M_ey,
        I_e_prev, I_k_next, Iy_n, V_e, R_e,
        psi_s, dt, a0, a1, sign_ip,
        n_U, n_k, n_e, n_circ, n_y, nRi, nZi,
        R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts,
        vs=None if vs_idx < 0 else (vs_idx, vs_turns, vs_p), lim_ok=lim_ok,
        vs_hold=vs_hold,
    )
    x0 = pack(psi_pl, lam, predict(Iy_star))
    _x, _F, extras, nrm, n_it, ng, done, _rh, n_ev = newton_krylov(
        eval_fn, x0, nRi * nZi, max_iter, tol, restart=restart,
    )
    return extras, nrm, n_it, ng, done, n_ev


@partial(
    jax.jit,
    static_argnames=("max_iter", "restart", "nRi", "nZi", "n_U", "n_k", "n_e", "n_circ", "n_y", "vs_idx", "vs_hold"),
)
def _jit_coupled_frac(
    tables, spec, solver, k, u, M_ee, M_ey,
    I_e_prev, I_k_next, Iy_n, V_e, R_e,
    psi_pl, lam, Iy_star, psi_s, dt, a0, a1, sign_ip, tol,
    R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts, vs_turns, vs_p, lim_ok, cand,
    max_iter, restart, nRi, nZi, n_U, n_k, n_e, n_circ, n_y, vs_idx, vs_hold,
):
    """Fractional-coverage residual. The hard ``_jit_coupled`` body is left untouched."""
    eval_fn, pack, predict = make_coupled_eval(
        tables, spec, solver, k, u, M_ee, M_ey,
        I_e_prev, I_k_next, Iy_n, V_e, R_e,
        psi_s, dt, a0, a1, sign_ip,
        n_U, n_k, n_e, n_circ, n_y, nRi, nZi,
        R_A, Z_A, psi_A, psi_B, mask, diverted, x_pts,
        vs=None if vs_idx < 0 else (vs_idx, vs_turns, vs_p), lim_ok=lim_ok,
        vs_hold=vs_hold, cand=cand, frac=True,
    )
    x0 = pack(psi_pl, lam, predict(Iy_star))
    _x, _F, extras, nrm, n_it, ng, done, _rh, n_ev = newton_krylov(
        eval_fn, x0, nRi * nZi, max_iter, tol, restart=restart,
    )
    return extras, nrm, n_it, ng, done, n_ev


def solve_coupled(
    tables, spec: ProfileSpec, *,
    psi_pl, psi_pl_prev, lam, I_e, I_known_next, V_e, R_e,
    Iy, Iy_prev, idx_known, idx_unknown, dt, a0, a1, sign_ip,
    n_circ: int, boundary, max_iter: int = 8, tol: float = 1e-8, restart: int = 40,
    R_ref: float = 0.8, solver: PoissonSolver | None = None, vs=None,
    vs_hold: bool = False,
) -> EqResult:
    """One implicit step of the free-boundary equilibrium plus the circuits.

    ``a0`` and ``a1`` are the current-diffusion response, frozen for this
    solve: the plasma current implied by the boundary value u_b = -σ ψ_B is
    σ (a0 + a1 u_b). Conductor voltages and resistances are already reduced
    to the single-turn normalisation used by the inductance matrix.
    ``vs = (conductor index, turns, law vector)`` solves the VS voltage with
    the step (see ``make_coupled_eval``); ``V_e`` then only seeds the guess.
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
    psi_s = flux_scale(spec.Ip_target, R_ref)
    nRi, nZi = int(solver.nR) - 2, int(solver.nZ) - 2
    n_y = int(np.asarray(tables.M_ey).shape[1])
    Iy_n = np.zeros(n_y, dtype=np.float64)
    Iy_n[: min(n_y, Iy.size)] = Iy[:n_y]
    Iy_s = np.zeros(n_y, dtype=np.float64)
    Iy_s[: min(n_y, Iy_star.size)] = Iy_star[:n_y]
    I_k = np.asarray(I_known_next, dtype=np.float64).ravel()
    if I_k.size < k.size:
        I_k = np.pad(I_k, (0, k.size - I_k.size))
    frac = bool(boundary.get("frac", False)) and boundary.get("cand") is not None
    coupled = _jit_coupled_frac if frac else _jit_coupled
    common = (
        tables, spec, solver,
        jnp.asarray(k), jnp.asarray(u),
        jnp.asarray(tables.M_ee), jnp.asarray(tables.M_ey),
        jnp.asarray(I_e), jnp.asarray(I_k[: k.size] if k.size else np.zeros(0)),
        jnp.asarray(Iy_n), jnp.asarray(V_e), jnp.asarray(R_e),
        jnp.asarray(psi0), float(lam), jnp.asarray(Iy_s),
        float(psi_s), float(dt), float(a0), float(a1), float(sign_ip), float(tol),
        float(boundary["R_A"]), float(boundary["Z_A"]),
        float(boundary["psi_A"]), float(boundary["psi_B"]),
        jnp.asarray(boundary["mask"]), jnp.asarray(boundary["diverted"]),
        jnp.asarray(boundary["x_pts"]),
        1.0 if vs is None else float(vs[1]),
        jnp.zeros(0) if vs is None else jnp.asarray(vs[2]),
        None if boundary.get("lim_ok") is None else jnp.asarray(boundary["lim_ok"]),
    )
    tail = (
        int(max_iter), int(restart), nRi, nZi,
        int(u.size), int(k.size), int(I_e.size), int(n_circ), n_y,
        -1 if vs is None else int(vs[0]),
        bool(vs_hold and vs is not None),
    )
    if frac:
        extras, nrm, n_it, ng, done, n_ev = coupled(*common, jnp.asarray(boundary["cand"]), *tail)
    else:
        extras, nrm, n_it, ng, done, n_ev = coupled(*common, *tail)
    extras, nrm, n_it, ng, done, n_ev = jax.device_get((extras, nrm, n_it, ng, done, n_ev))
    out = _result_from(extras, nrm, n_it, done)
    out.n_gmres = int(ng)
    out.n_eval = int(n_ev)
    return out
