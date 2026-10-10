"""Phase A: coil charging with no plasma, and the vacuum field it produces.

Circuit equation (single-turn normalisation, same as the flat-top step)::

    M_uu dI_u/dt + R_u I_u = V_u - M_uk dI_k/dt - M_uy dI_y/dt

``k`` are conductors with measured currents (circuits 1–11 and the VS coil,
circuit 12), ``u`` the unknown ones (circuit 13, shorted, and the passive
conductors, V = 0). Implicit Euler with a fixed step; the matrix
M_uu + Δt R_u is factorised once and the step is a ``lax.scan``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve
from scipy.interpolate import RegularGridInterpolator

from cedes.circuits import reduced_resistance
from cedes.constants import MU0, TWOPI

N_CIRC = 13
KNOWN = tuple(range(12))


@dataclass
class PhaseAResult:
    t_ms: np.ndarray
    I_e: np.ndarray
    n_circ: int = N_CIRC
    meta: dict = field(default_factory=dict)

    @property
    def I_circ(self) -> np.ndarray:
        return self.I_e[:, : self.n_circ]

    @property
    def I_pass(self) -> np.ndarray:
        return self.I_e[:, self.n_circ:]

    @property
    def passive_sum(self) -> np.ndarray:
        return self.I_pass.sum(axis=1)

    def at(self, t_ms: float) -> np.ndarray:
        i = int(np.argmin(np.abs(self.t_ms - float(t_ms))))
        return self.I_e[i]


def unknown_index(n_e: int, known=KNOWN) -> np.ndarray:
    k = set(int(i) for i in known)
    return np.array([i for i in range(n_e) if i not in k], dtype=np.int32)


def conductor_resistance(R_phys, turns, n_circ: int = N_CIRC, r_scale=None) -> np.ndarray:
    """Single-turn resistances; ``r_scale`` multiplies the passive part (scalar or per conductor)."""
    R = reduced_resistance(R_phys, turns)
    if r_scale is not None:
        R[n_circ:] = R[n_circ:] * np.asarray(r_scale, dtype=np.float64)
    return R


@jax.jit
def _scan(lu, piv, M_uu, M_uk, dI_k, drive, I_u0):
    def body(I_u, xs):
        dIk, d = xs
        rhs = M_uu @ I_u - M_uk @ dIk + d
        I_new = lu_solve((lu, piv), rhs)
        return I_new, I_new
    _, out = jax.lax.scan(body, I_u0, (dI_k, drive))
    return out


def integrate(M_ee, R_e, I_known, dt_s: float, known=KNOWN, I_u0=None, drive=None) -> np.ndarray:
    """Implicit Euler for the unknown conductors.

    ``I_known`` has shape (n_t, len(known)). ``drive`` (n_t - 1, n_u) is an
    extra right-hand side per step in V·s (Δt V_u - M_uy ΔI_y); zero for
    phase A. Returns all conductor currents, shape (n_t, n_e); the unknown
    currents at the first sample are ``I_u0`` (default 0).
    """
    M = np.asarray(M_ee, dtype=np.float64)
    R = np.asarray(R_e, dtype=np.float64)
    n_e = M.shape[0]
    k = np.asarray(known, dtype=np.int32)
    u = unknown_index(n_e, known)
    I_known = np.asarray(I_known, dtype=np.float64)
    n_t = I_known.shape[0]
    M_uu = M[np.ix_(u, u)]
    M_uk = M[np.ix_(u, k)]
    A = M_uu + float(dt_s) * np.diag(R[u])
    lu, piv = lu_factor(jnp.asarray(A))
    I_u0 = np.zeros(u.size) if I_u0 is None else np.asarray(I_u0, dtype=np.float64)
    dI_k = np.diff(I_known, axis=0)
    drive = np.zeros((n_t - 1, u.size)) if drive is None else np.asarray(drive, dtype=np.float64)
    out = np.asarray(_scan(lu, piv, jnp.asarray(M_uu), jnp.asarray(M_uk),
                           jnp.asarray(dI_k), jnp.asarray(drive), jnp.asarray(I_u0)))
    I_e = np.zeros((n_t, n_e))
    I_e[:, k] = I_known
    I_e[0, u] = I_u0
    I_e[1:, u] = out
    return I_e


def run_phase_a(tables, experiment, R_phys, t0_ms: float = 0.0, t1_ms: float = 520.0,
                dt_ms: float = 1.0, r_scale=None) -> PhaseAResult:
    """Phase A from ``t0_ms`` (CEDES clock) with zero passive currents at the start."""
    n = int(round((t1_ms - t0_ms) / dt_ms)) + 1
    t = t0_ms + dt_ms * np.arange(n)
    series = experiment.coils_series(include_vs=True)
    I_known = np.column_stack([np.interp(t, experiment.t_ms, series[:, j]) for j in range(series.shape[1])])
    R_e = conductor_resistance(R_phys, experiment.turns, N_CIRC, r_scale)
    I_e = integrate(tables.M_ee, R_e, I_known, dt_ms * 1e-3, KNOWN)
    return PhaseAResult(t_ms=t, I_e=I_e, meta={"dt_ms": float(dt_ms), "r_scale": r_scale})


def slowest_time_constant(M_ee, R_e, known=KNOWN) -> float:
    """Longest L/R time of the unknown conductors [s]."""
    M = np.asarray(M_ee)
    u = unknown_index(M.shape[0], known)
    ev = np.linalg.eigvals(np.linalg.solve(np.diag(np.asarray(R_e)[u]), M[np.ix_(u, u)]))
    return float(np.max(ev.real))


def parallel_resistance(R_pass) -> float:
    return float(1.0 / np.sum(1.0 / np.asarray(R_pass, dtype=np.float64)))


# ----------------------------------------------------------------------------
# Vacuum field


def vacuum_psi(tables, I_e, n_circ: int = N_CIRC) -> np.ndarray:
    """ψ = R A_φ [Wb/rad] of all conductors on the grid."""
    I_e = np.asarray(I_e, dtype=np.float64)
    G_c = np.asarray(tables.G_circ)
    G_p = np.asarray(tables.G_pass)
    return np.tensordot(I_e[:n_circ], G_c, axes=1) + np.tensordot(I_e[n_circ:n_circ + G_p.shape[0]], G_p, axes=1)


def poloidal_field(tables, psi):
    """(B_R, B_Z) from ψ: B_R = -∂ψ/∂Z / R, B_Z = ∂ψ/∂R / R."""
    dpR, dpZ = np.gradient(np.asarray(psi), float(tables.dR), float(tables.dZ))
    RR = np.asarray(tables.RR)
    return -dpZ / RR, dpR / RR


def toroidal_flux_function(tf_current_a: float, n_tf: int = 24) -> float:
    """F = R B_φ = μ0 N I / 2π [T m]."""
    return MU0 * float(n_tf) * float(tf_current_a) / TWOPI


def ec_resonance_R(F: float, freq_ghz: float, harmonic: int = 1) -> float:
    """Major radius where n ω_ce = ω for B ≈ F/R (poloidal field neglected)."""
    m_e, e = 9.1093837015e-31, 1.602176634e-19
    B_res = TWOPI * float(freq_ghz) * 1e9 * m_e / (float(harmonic) * e)
    return float(F) / B_res


def connection_length(tables, psi, F: float, R_start, Z_start=0.0, step_m: float = 5e-3,
                      max_pol_m: float = 30.0) -> np.ndarray:
    """Field-line length from each start point to the limiter, both directions summed.

    Traces in poloidal arc length with RK4 on bilinear (B_R, B_Z); the length
    along the field line is ∫ |B|/|B_p| ds_p with B_φ = F/R. Lines that do not
    reach the limiter within ``max_pol_m`` of poloidal path return that bound
    converted to field-line length (a lower bound).
    """
    from matplotlib.path import Path as MplPath
    R = np.asarray(tables.R)
    Z = np.asarray(tables.Z)
    BR, BZ = poloidal_field(tables, psi)
    fR = RegularGridInterpolator((R, Z), BR, bounds_error=False, fill_value=0.0)
    fZ = RegularGridInterpolator((R, Z), BZ, bounds_error=False, fill_value=0.0)
    lim = MplPath(np.column_stack([np.asarray(tables.limiter_R), np.asarray(tables.limiter_Z)]))
    R_start = np.atleast_1d(np.asarray(R_start, dtype=np.float64))
    Z_start = np.broadcast_to(np.asarray(Z_start, dtype=np.float64), R_start.shape)
    total = np.zeros(R_start.size)

    def unit(x):
        br, bz = fR(x), fZ(x)
        bp = np.maximum(np.hypot(br, bz), 1e-12)
        return np.column_stack([br / bp, bz / bp]), bp

    n_steps = int(max_pol_m / step_m)
    for sgn in (1.0, -1.0):
        x = np.column_stack([R_start, Z_start])
        alive = lim.contains_points(x)
        L = np.zeros(R_start.size)
        for _ in range(n_steps):
            if not np.any(alive):
                break
            xa = x[alive]
            k1, bp = unit(xa)
            k2, _ = unit(xa + 0.5 * sgn * step_m * k1)
            k3, _ = unit(xa + 0.5 * sgn * step_m * k2)
            k4, _ = unit(xa + sgn * step_m * k3)
            x_new = xa + sgn * step_m * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            bt = F / np.maximum(xa[:, 0], 1e-3)
            L[alive] += step_m * np.hypot(bp, bt) / bp
            x[alive] = x_new
            inside = lim.contains_points(x_new)
            idx = np.nonzero(alive)[0]
            alive[idx[~inside]] = False
        total += L
    return total


@dataclass
class VacuumDiagnostics:
    t_ms: float
    Bp_min: float
    Bp_min_R: float
    Bp_min_Z: float
    Bp_median: float
    Bp_mean: float
    Bz_mid: float
    decay_index: float
    V_loop: float
    E_phi: float
    Bt: float
    Bp_probe: float
    E_Bt_over_Bp: float
    L_c: float
    R_probe: float


def vacuum_diagnostics(tables, result: PhaseAResult, t_ms: float, F: float, R_probe: float = 0.6,
                       dt_v_ms: float = 2.0, with_lc: bool = True) -> VacuumDiagnostics:
    """Field quantities inside the limiter at ``t_ms``; V_loop, E_φ and L_c at (R_probe, 0)."""
    i = int(np.argmin(np.abs(result.t_ms - t_ms)))
    psi = vacuum_psi(tables, result.I_e[i])
    BR, BZ = poloidal_field(tables, psi)
    Bp = np.hypot(BR, BZ)
    inside = np.asarray(tables.inside_limiter) > 0.5
    R = np.asarray(tables.R)
    Z = np.asarray(tables.Z)
    masked = np.where(inside, Bp, np.inf)
    iR, iZ = np.unravel_index(int(np.argmin(masked)), Bp.shape)
    j0 = int(np.argmin(np.abs(Z)))
    ip_ = int(np.argmin(np.abs(R - R_probe)))
    bz_line = BZ[:, j0]
    dbz = np.gradient(bz_line, float(tables.dR))
    bz0 = float(bz_line[ip_])
    n_idx = float(-R[ip_] / bz0 * dbz[ip_]) if abs(bz0) > 1e-9 else float("nan")
    ia = max(int(np.argmin(np.abs(result.t_ms - (t_ms - dt_v_ms)))), 0)
    ib = min(int(np.argmin(np.abs(result.t_ms - (t_ms + dt_v_ms)))), result.t_ms.size - 1)
    if ib > ia:
        pa = vacuum_psi(tables, result.I_e[ia])[ip_, j0]
        pb = vacuum_psi(tables, result.I_e[ib])[ip_, j0]
        V = float(-TWOPI * (pb - pa) / (1e-3 * (result.t_ms[ib] - result.t_ms[ia])))
    else:
        V = 0.0
    E = V / (TWOPI * R[ip_])
    Bt = F / R[ip_]
    bp_probe = float(Bp[ip_, j0])
    Lc = float(connection_length(tables, psi, F, [R[ip_]], [0.0])[0]) if with_lc else float("nan")
    return VacuumDiagnostics(
        t_ms=float(result.t_ms[i]), Bp_min=float(Bp[iR, iZ]), Bp_min_R=float(R[iR]), Bp_min_Z=float(Z[iZ]),
        Bp_median=float(np.median(Bp[inside])), Bp_mean=float(np.mean(Bp[inside])),
        Bz_mid=bz0, decay_index=n_idx, V_loop=V, E_phi=float(E), Bt=float(Bt), Bp_probe=bp_probe,
        E_Bt_over_Bp=float(abs(E) * Bt / max(bp_probe, 1e-9)), L_c=Lc, R_probe=float(R[ip_]),
    )
