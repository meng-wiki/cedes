"""Print-only diagnostics on the --bnd-motion trajectory.

Nothing here feeds back into the solve. The boundary average follows upstream
pl_integ: equal weight in the poloidal angle about the magnetic axis, conductor
flux only (PF/CS plus vessel), the virtual field left out.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.interpolate import RectBivariateSpline

from cedes.constants import E_CHARGE, MU0, TWOPI
from cedes.dina.machine import EMModel, mutual_plasma, psi_conductors
from cedes.dina.transport import volume_average

R_REF = 5.88
Z_REF = 0.0
E_SEP = 5.0e-3
N_THETA = 128


def field_at(em: EMModel, psi: np.ndarray, r: float = R_REF, z: float = Z_REF) -> tuple[float, float]:
    """(B_Z, B_R) in tesla from ψ = R A_φ."""
    spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
    d_r = float(spl(r, z, dx=1)[0, 0])
    d_z = float(spl(r, z, dy=1)[0, 0])
    return d_r / r, -d_z / r


def surface_points(em: EMModel, psi: np.ndarray, level: float, Ra: float, Za: float,
                   n_theta: int = N_THETA) -> tuple[np.ndarray, int]:
    """First crossing of ψ = level on rays from (Ra, Za) at θ_j = 2πj/n, and how many rays stopped on the limiter."""
    spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
    wall = MplPath(np.column_stack([em.limiter_R, em.limiter_Z]))
    step = em.dR / 8.0
    r_far = float(np.hypot(em.R[-1] - em.R[0], em.Z[-1] - em.Z[0]))
    pts = np.empty((n_theta, 2), dtype=np.float64)
    n_wall = 0
    for k in range(n_theta):
        th = TWOPI * k / n_theta
        c, s = float(np.cos(th)), float(np.sin(th))

        def keep(rr: float) -> bool:
            R, Z = Ra + rr * c, Za + rr * s
            if not (em.R[0] <= R <= em.R[-1] and em.Z[0] <= Z <= em.Z[-1]):
                return False
            return bool(wall.contains_point((R, Z))) and float(spl(R, Z, grid=False)) >= level

        lo, hi = 0.0, step
        while hi < r_far and keep(hi):
            lo, hi = hi, hi + step
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if keep(mid):
                lo = mid
            else:
                hi = mid
        pts[k] = (Ra + lo * c, Za + lo * s)
        Rh, Zh = Ra + hi * c, Za + hi * s
        if em.R[0] <= Rh <= em.R[-1] and em.Z[0] <= Zh <= em.Z[-1] and float(spl(Rh, Zh, grid=False)) >= level:
            n_wall += 1
    return pts, n_wall


def theta_mean(em: EMModel, field: np.ndarray, pts: np.ndarray) -> float:
    spl = RectBivariateSpline(em.R, em.Z, field, kx=3, ky=3)
    return float(np.mean(spl(pts[:, 0], pts[:, 1], grid=False)))


def bd_line(em: EMModel, t: float, I: np.ndarray, I_start: np.ndarray, Ip: float,
            psi: np.ndarray, geo, vfield, eq_mode: str) -> str:
    I = np.asarray(I, dtype=np.float64)
    na = int(em.n_active)
    ves = float(np.sum(I[na:]))
    d_ves = ves - float(np.sum(np.asarray(I_start, dtype=np.float64)[na:]))
    I_act = np.zeros_like(I)
    I_act[:na] = I[:na]
    I_ves = np.zeros_like(I)
    I_ves[na:] = I[na:]
    bz_a, br_a = field_at(em, psi_conductors(em, I_act))
    bz_v, br_v = field_at(em, psi_conductors(em, I_ves))
    bz_f, br_f = (0.0, 0.0) if vfield is None else field_at(em, vfield.psi)
    f_J = float(mutual_plasma(em, geo.j, max(abs(float(Ip)), 1.0)) @ I)
    nan = float("nan")
    f_th = f_256 = f_in = r_lo = r_hi = nan
    n_wall = -1
    if eq_mode == "free":
        psi_c = psi_conductors(em, I)
        Ra, Za = float(geo.R_axis), float(geo.Z_axis)
        pts, n_wall = surface_points(em, psi, float(geo.psi_b), Ra, Za)
        f_th = TWOPI * theta_mean(em, psi_c, pts)
        f_256 = TWOPI * theta_mean(em, psi_c, surface_points(em, psi, float(geo.psi_b), Ra, Za, 2 * N_THETA)[0])
        level_in = float(geo.psi_b) + E_SEP * (float(geo.psi_a) - float(geo.psi_b))
        f_in = TWOPI * theta_mean(em, psi_c, surface_points(em, psi, level_in, Ra, Za)[0])
        r_lo, r_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
    return (
        f"bd t={t:.3f} mode={eq_mode} Ives={ves:.6e} dIves={d_ves:.6e} "
        f"Bz_act={bz_a:.6e} BR_act={br_a:.6e} Bz_ves={bz_v:.6e} BR_ves={br_v:.6e} "
        f"Bz_vf={bz_f:.6e} BR_vf={br_f:.6e} vf={int(vfield is not None)} "
        f"fth={f_th:.9e} fth256={f_256:.9e} fthin={f_in:.9e} fJ={f_J:.9e} D={f_th - f_J:.9e} "
        f"nwall={n_wall} Rlo={r_lo:.4f} Rhi={r_hi:.4f}"
    )


_GRAD_KEYS = ("BZ", "BR", "dBZdR", "dBZdZ", "dBRdR", "dBRdZ", "n", "curl", "div")


def field_grad_at(em, psi, r, z) -> dict[str, float]:
    """(B_Z, B_R) and first derivatives at one point. Reads ``psi`` and does not write it."""
    nan = float("nan")
    out = {key: nan for key in _GRAD_KEYS}
    try:
        rr = float(r)
        zz = float(z)
    except (TypeError, ValueError):
        return out
    if not (np.isfinite(rr) and np.isfinite(zz)):
        return out
    r0 = float(em.R[0])
    r1 = float(em.R[-1])
    z0 = float(em.Z[0])
    z1 = float(em.Z[-1])
    if rr < r0 or rr > r1 or zz < z0 or zz > z1:
        return out
    spl = RectBivariateSpline(em.R, em.Z, np.asarray(psi, dtype=np.float64), kx=3, ky=3)
    psi_r = float(spl(rr, zz, dx=1, dy=0)[0, 0])
    psi_z = float(spl(rr, zz, dx=0, dy=1)[0, 0])
    psi_rr = float(spl(rr, zz, dx=2, dy=0)[0, 0])
    psi_rz = float(spl(rr, zz, dx=1, dy=1)[0, 0])
    psi_zz = float(spl(rr, zz, dx=0, dy=2)[0, 0])
    bz = psi_r / rr
    br = -psi_z / rr
    dbzdr = psi_rr / rr - psi_r / rr ** 2
    dbzdz = psi_rz / rr
    dbrdr = -psi_rz / rr + psi_z / rr ** 2
    dbrdz = -psi_zz / rr
    decay = nan if bz == 0.0 else -(rr / bz) * dbzdr
    out.update({
        "BZ": bz,
        "BR": br,
        "dBZdR": dbzdr,
        "dBZdZ": dbzdz,
        "dBRdR": dbrdr,
        "dBRdZ": dbrdz,
        "n": decay,
        "curl": dbrdz - dbzdr,
        "div": dbrdr + br / rr + dbzdz,
    })
    return out


def ext_lines(em, t, I, geo, r_c, z_c) -> list[str]:
    """Four read-only lines: current centre, then tot/act/ves external field."""
    current = np.asarray(I, dtype=np.float64)
    na = int(em.n_active)
    active = np.zeros_like(current)
    active[:na] = current[:na]
    vessel = np.zeros_like(current)
    vessel[na:] = current[na:]
    stamp = f"{float(t):.3f}"
    lines = [
        (
            f"exc t={stamp} rc={float(r_c):.9e} zc={float(z_c):.9e} "
            f"rcur={float(geo.r_cur):.9e} zcur={float(geo.z_cur):.9e} "
            f"Raxis={float(geo.R_axis):.9e} Zaxis={float(geo.Z_axis):.9e} "
            f"Rgeo={float(geo.R_geo):.9e}"
        )
    ]
    for name, piece in (("tot", current), ("act", active), ("ves", vessel)):
        grad = field_grad_at(em, psi_conductors(em, piece), r_c, z_c)
        lines.append(
            f"ex t={stamp} part={name} "
            f"BZ={grad['BZ']:.9e} BR={grad['BR']:.9e} "
            f"dBZdR={grad['dBZdR']:.9e} dBZdZ={grad['dBZdZ']:.9e} "
            f"dBRdR={grad['dBRdR']:.9e} dBRdZ={grad['dBRdZ']:.9e} "
            f"n={grad['n']:.9e} curl={grad['curl']:.9e} div={grad['div']:.9e}"
        )
    return lines


def beta_parts(Ip, li, rho, ne, te, ni, ti, a, kappa) -> dict[str, float]:
    """Volume-averaged pressure and poloidal beta. Reads the arrays and does not write them."""
    rho = np.asarray(rho, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    te = np.asarray(te, dtype=np.float64)
    ni = np.asarray(ni, dtype=np.float64)
    ti = np.asarray(ti, dtype=np.float64)
    weight = np.diff(rho ** 2)
    pe_avg = E_CHARGE * volume_average(ne * te, weight)
    pi_avg = E_CHARGE * volume_average(ni * ti, weight)
    p_avg = pe_avg + pi_avg
    length = TWOPI * float(a) * float(np.sqrt((1.0 + float(kappa) ** 2) / 2.0))
    bp = MU0 * abs(float(Ip)) / length
    beta_p = 2.0 * MU0 * p_avg / (bp * bp)
    return {
        "li": float(li),
        "a": float(a),
        "kappa": float(kappa),
        "p_avg": float(p_avg),
        "L": float(length),
        "Bp": float(bp),
        "beta_p": float(beta_p),
        "pe_avg": float(pe_avg),
        "pi_avg": float(pi_avg),
        "Ip": float(Ip),
    }


def bp_line(t, Ip, li, rho, ne, te, ni, ti, a, kappa) -> str:
    """One read-only line: the solver's own beta_p and internal inductance."""
    part = beta_parts(Ip, li, rho, ne, te, ni, ti, a, kappa)
    return (
        f"bp t={float(t):.3f} Ip={part['Ip']:.9e} li={part['li']:.9e} "
        f"a={part['a']:.9e} kappa={part['kappa']:.9e} p_avg={part['p_avg']:.9e} "
        f"L={part['L']:.9e} Bp={part['Bp']:.9e} beta_p={part['beta_p']:.9e} "
        f"pe_avg={part['pe_avg']:.9e} pi_avg={part['pi_avg']:.9e}"
    )
