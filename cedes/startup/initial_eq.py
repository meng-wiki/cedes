"""C0: the first free-boundary equilibrium, built from the seed current by Ip continuation.

Profiles (s = √ψ_N): p' = c_p (1 − s²) and FF' = c_f (1 − ψ_N^α)^γ (α = 2, γ = 1 by default). ``solve_static``
scales both by λ so that the plasma current equals the target, so only the
ratio c_p / c_f matters; c_p is set afterwards so that the axis pressure
equals ``p0`` (from the 0D or Thomson T_e, n_e). γ is the current peaking:
larger γ concentrates the current and pulls the boundary in.

Continuation (M4). A static solution starting from the vacuum flux plus the
seed's own flux exists only above a critical current: below it the external
vertical field is too weak to close flux surfaces around the seed. The
solution is therefore first found at ``Ip_start`` (40 kA, or ``2 I_crit``)
and then followed in geometric steps to the target, each step starting from
the previous ψ_pl and λ.

Position (M2). In interpretive mode the measured RP (a current-centre
estimate; at 800 ms within 1 cm of the EFIT midpoint) is matched by the
current centroid of the static solution: γ is chosen by a bounded secant
search. At 510–515 ms the boundary midpoint lies 3–5 cm outside the centroid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cedes.equilibrium.profiles import N_S, make_profile
from cedes.equilibrium.static import solve_static
from cedes.startup.seed_current import SeedShape, plasma_flux, seed_current
from cedes.transport.prescribed import pressure_from_pprime

S_NODES = np.linspace(0.0, 1.0, N_S)


@dataclass
class C0Params:
    sigma: float = 0.12
    Ip_start: float = 40.0e3
    ratio: float = 1.12
    gamma: float = 1.0
    alpha: float = 2.0
    gamma_bounds: tuple = (0.5, 3.0)
    p0: float = 50.0
    lam_bounds: tuple = (0.2, 5.0)
    max_newton: int = 30
    tol: float = 1e-9
    accept_rms: float = 2.5e-5
    # Seed of the first free-boundary solve: "gauss" (σ above) or "disk" (uniform j, radius disk_radius).
    shape: str = "gauss"
    disk_radius: float = 0.25

    @classmethod
    def from_cfg(cls, block: dict | None) -> "C0Params":
        b = dict(block or {})
        kw = {}
        for k, v in b.items():
            if k in cls.__dataclass_fields__:
                if isinstance(v, str):
                    kw[k] = v
                else:
                    kw[k] = tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v)
        return cls(**kw)

    def seed(self, R0: float, Z0: float) -> SeedShape:
        return SeedShape(float(R0), float(Z0), self.sigma, self.shape, self.disk_radius)


IP_UNIT = 5.0e5


def profile(Ip: float, gamma: float, c_p: float, F_edge: float, alpha: float = 2.0, p_shape=None):
    """FF' is normalised to mean 1 on s and scaled with Ip/IP_UNIT, so λ stays O(1).

    p' = c_p · ``p_shape`` on ``S_NODES``; the default shape is 1 − s².
    """
    s = S_NODES
    f = np.maximum(1.0 - s ** (2.0 * alpha), 0.0) ** gamma
    f = f / max(float(np.mean(f)), 1e-12)
    shp = (1.0 - s ** 2) if p_shape is None else np.asarray(p_shape, dtype=np.float64)
    return make_profile(s, c_p * shp, abs(float(Ip)) / IP_UNIT * f, Ip, F_edge)


def initial_cp(Ip: float) -> float:
    """p' amplitude that gives β_p ~ 0.1 at the ramp-up currents; refined by ``set_pressure``."""
    return 1.0e3 * abs(float(Ip)) / IP_UNIT


@dataclass
class C0Result:
    eq: object
    spec: object
    gamma: float
    c_p: float
    Ip: float
    ok: bool
    rms: float
    area: float
    R_in: float
    R_out: float
    axis_clear_m: float
    n_newton: int
    R_cur: float = float("nan")
    meta: dict = field(default_factory=dict)
    p_shape: np.ndarray | None = None

    @property
    def R_mid(self) -> float:
        return 0.5 * (self.R_in + self.R_out)


def _rms(eq, tables) -> float:
    n = (np.asarray(tables.R).size - 2) * (np.asarray(tables.Z).size - 2) + 1
    return float(eq.resid) / np.sqrt(n)


def _extent(tables, eq) -> tuple[float, float, float]:
    """Area and R range of the plasma region on the grid (cell-centred, ± half a cell)."""
    m = np.asarray(eq.mask) > 0.5
    if not np.any(m):
        return 0.0, np.nan, np.nan
    RR = np.asarray(tables.RR)
    dR, dZ = float(tables.dR), float(tables.dZ)
    return float(m.sum() * dR * dZ), float(RR[m].min() - 0.5 * dR), float(RR[m].max() + 0.5 * dR)


def axis_clearance(tables, R_A: float, Z_A: float) -> float:
    """Distance from the magnetic axis to the nearest limiter sample [m]."""
    lim = np.asarray(tables.limiter_samples)
    return float(np.min(np.hypot(lim[:, 0] - R_A, lim[:, 1] - Z_A)))


def evaluate(tables, solver, I_e, Ip: float, gamma: float, c_p: float, F_edge: float,
             psi_pl, lam: float, par: C0Params, sign_ip: float = 1.0, R_ref: float = 0.7,
             p_shape=None) -> C0Result:
    spec = profile(Ip, gamma, c_p, F_edge, par.alpha, p_shape)
    n_act = int(np.asarray(tables.G_circ).shape[0])
    eq = solve_static(tables, spec, I_e[:n_act], I_e[n_act:], psi_pl, sign_ip=sign_ip, lam=lam,
                      R_ref=R_ref, max_iter=int(par.max_newton), tol=par.tol, solver=solver)
    rms = _rms(eq, tables)
    area, r_in, r_out = _extent(tables, eq)
    ok = bool(eq.has_axis and (eq.converged or rms <= par.accept_rms)
              and par.lam_bounds[0] <= abs(eq.lam) <= par.lam_bounds[1] and np.isfinite(eq.Ip))
    clear = axis_clearance(tables, eq.R_A, eq.Z_A) if eq.has_axis else 0.0
    return C0Result(eq, spec, gamma, c_p, Ip, ok, rms, area, r_in, r_out, clear, int(eq.n_newton),
                    current_centroid(tables, eq.Iy), p_shape=p_shape)


def current_centroid(tables, Iy) -> float:
    """Current-weighted major radius of the plasma current on the grid interior [m]."""
    Iy = np.asarray(Iy, dtype=np.float64).ravel()
    RR = np.asarray(tables.RR)[1:-1, 1:-1].ravel()
    s = float(np.sum(Iy))
    return float(np.sum(RR * Iy) / s) if s != 0.0 and RR.size == Iy.size else float("nan")


def seed_flux(tables, solver, R0: float, Z0: float, Ip: float, sigma: float, shape: SeedShape | None = None):
    """ψ_pl of the seed; ``shape`` (with its own centre) overrides the Gaussian of width ``sigma``."""
    shp = SeedShape(R0, Z0, sigma) if shape is None else shape
    return plasma_flux(tables, solver, seed_current(tables, shp, Ip))


def continuation(tables, solver, I_e, Ip_target: float, gamma: float, c_p: float, F_edge: float,
                 par: C0Params, start=None, R0: float = 0.6, Z0: float = 0.0, sign_ip: float = 1.0,
                 p_shape=None, direct: bool = False):
    """Follow the static solution from ``start`` (a C0Result) or from the seed at ``Ip_start``.

    Returns (last result, list of currents visited). The ladder stops at the
    first failure; the last good result is returned with ``ok`` false then.
    ``direct`` first tries the seed at the full target current and climbs only if that fails.
    """
    seed = par.seed(R0, Z0)
    if direct and (start is None or not start.ok):
        psi = seed_flux(tables, solver, R0, Z0, Ip_target, par.sigma, seed)
        r = evaluate(tables, solver, I_e, Ip_target, gamma, c_p, F_edge, psi, 1.0, par, sign_ip, p_shape=p_shape)
        if r.ok:
            r.meta["direct"] = True
            return r, [float(Ip_target)]
    if start is not None and start.ok:
        psi, lam, I0 = np.asarray(start.eq.psi_pl), float(start.eq.lam), float(start.Ip)
    else:
        I0 = min(float(par.Ip_start), abs(Ip_target)) * np.sign(Ip_target)
        psi, lam = seed_flux(tables, solver, R0, Z0, I0, par.sigma, seed), 1.0
    ladder = _ladder(I0, Ip_target, par.ratio)
    last, seen = None, []
    for Ip in ladder:
        r = evaluate(tables, solver, I_e, Ip, gamma, c_p, F_edge, psi, lam, par, sign_ip, p_shape=p_shape)
        seen.append(float(Ip))
        if not r.ok:
            if last is None:
                return r, seen
            last.ok = False
            last.meta["failed_at"] = float(Ip)
            return last, seen
        psi, lam, last = np.asarray(r.eq.psi_pl), float(r.eq.lam), r
    return last, seen


def _ladder(I0: float, I1: float, ratio: float) -> list[float]:
    I0, I1 = float(I0), float(I1)
    if abs(I1) <= abs(I0) * 1.0001:
        return [I1]
    out = [I0]
    while abs(out[-1]) * ratio < abs(I1):
        out.append(out[-1] * ratio)
    out.append(I1)
    return out


def axis_pressure(res: C0Result) -> float:
    eq = res.eq
    p = pressure_from_pprime(S_NODES, np.asarray(res.spec.pprime) * eq.lam, eq.psi_A, eq.psi_B)
    return float(p[0])


def set_pressure(tables, solver, I_e, res: C0Result, p0: float, F_edge: float, par: C0Params,
                 sign_ip: float = 1.0, n_pass: int = 12, max_ratio: float = 3.0) -> C0Result:
    """Rescale c_p so the axis pressure is ``p0``; each pass changes c_p by at most ``max_ratio``.

    The result carries ``meta["pressure_error"]`` (relative); a failed pass keeps the last good solution.
    """
    cur = res
    for _ in range(n_pass):
        p_now = axis_pressure(cur)
        if p_now <= 0.0 or not cur.ok:
            break
        ratio = float(np.clip(float(p0) / p_now, 1.0 / max_ratio, max_ratio))
        if abs(ratio - 1.0) < 0.02:
            break
        nxt = evaluate(tables, solver, I_e, cur.Ip, cur.gamma, cur.c_p * ratio, F_edge, cur.eq.psi_pl,
                       cur.eq.lam, par, sign_ip, p_shape=cur.p_shape)
        if not nxt.ok:
            cur.meta["pressure_failed"] = True
            break
        cur = nxt
    cur.meta["pressure_error"] = float(axis_pressure(cur) / float(p0) - 1.0) if p0 else 0.0
    return cur


def fit_position(tables, solver, I_e, res: C0Result, R_target: float, F_edge: float, par: C0Params,
                 sign_ip: float = 1.0, tol_m: float = 0.01, max_eval: int = 8, solve=None) -> C0Result:
    """M2: γ so that the current centroid matches ``R_target``; bounded secant from the current solution.

    ``solve`` replaces ``evaluate`` (the flux-conserving C0 uses the same secant on its own solve).
    """
    ev = evaluate if solve is None else solve
    lo, hi = par.gamma_bounds
    best = res
    pts = [(res.gamma, res.R_cur - R_target)]
    g = float(np.clip(res.gamma * (2.0 if pts[0][1] > 0 else 0.5), lo, hi))
    base = res
    for _ in range(max_eval):
        r = ev(tables, solver, I_e, res.Ip, g, res.c_p, F_edge, base.eq.psi_pl, base.eq.lam, par, sign_ip,
               p_shape=res.p_shape)
        if not r.ok:
            # step back halfway towards the last good γ
            g = 0.5 * (g + pts[-1][0])
            continue
        f = r.R_cur - R_target
        if abs(f) < abs(best.R_cur - R_target):
            best = r
        if abs(f) < tol_m:
            break
        pts.append((g, f))
        (g0, f0), (g1, f1) = pts[-2], pts[-1]
        if abs(f1 - f0) < 1e-6:
            break
        g_new = g1 - f1 * (g1 - g0) / (f1 - f0)
        g = float(np.clip(g_new, lo, hi))
        if abs(g - g1) < 1e-3:
            break
        base = r
    best.meta["position_error_m"] = float(best.R_cur - R_target)
    return best


def critical_current(tables, solver, I_e, R0: float, Z0: float, gamma: float, c_p: float, F_edge: float,
                     par: C0Params, ladder=(5e3, 7e3, 10e3, 14e3, 20e3, 28e3, 40e3, 56e3), sign_ip: float = 1.0,
                     min_area: float = 0.05) -> float:
    """Lowest current on ``ladder`` with a closed static solution started from the seed (``inf`` if none)."""
    for Ip in ladder:
        psi = seed_flux(tables, solver, R0, Z0, sign_ip * Ip, par.sigma, par.seed(R0, Z0))
        r = evaluate(tables, solver, I_e, sign_ip * Ip, gamma, c_p, F_edge, psi, 1.0, par, sign_ip)
        if r.ok and r.area >= min_area:
            return float(Ip)
    return float("inf")
