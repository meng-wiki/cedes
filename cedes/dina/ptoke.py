"""Free-boundary equilibrium, the ``ptoke1`` step.

The Grad–Shafranov operator is fixed on the grid and factored once. Each call
paints the 1-D current profile onto the previous flux surfaces, solves
Δ* ψ = -μ0 R j, and reads R_min, R_max from the midplane of the boundary.
The boundary is the limiter contact or the dominant X-point, whichever lies
closer to the magnetic axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.dina.machine import EMModel, plasma_boundary_psi, psi_conductors, solve_gs


@dataclass
class EqResult:
    psi: np.ndarray
    R_axis: float
    Z_axis: float
    Rmin: float
    Rmax: float
    a: float
    kappa: float
    R_geo: float
    diverted: bool
    psi_b: float
    psi_a: float
    confined: bool
    j: np.ndarray
    r_cur: float = float("nan")
    z_cur: float = float("nan")
    psi_x: float = float("nan")
    lim_R: float = float("nan")
    lim_Z: float = float("nan")
    z_lo: float = float("nan")
    z_hi: float = float("nan")
    x_low: bool = False
    x_r: float = float("nan")
    x_z: float = float("nan")
    topo_redo: int = 0
    # Saddle value used for the separatrix contour. Stays finite when the
    # plasma is still limited, unlike ``psi_x`` which is the boundary value.
    psi_sep: float = float("nan")
    sep_n: int = 0
    z_top: float = float("nan")


def _bilinear(em: EMModel, psi: np.ndarray, r, z):
    r = np.asarray(r, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    x = (r - em.R[0]) / em.dR
    y = (z - em.Z[0]) / em.dZ
    x = np.clip(x, 0.0, em.nR - 1.001)
    y = np.clip(y, 0.0, em.nZ - 1.001)
    i = np.minimum(x.astype(np.int32), em.nR - 2)
    j = np.minimum(y.astype(np.int32), em.nZ - 2)
    tx = x - i
    ty = y - j
    return (
        (1 - tx) * (1 - ty) * psi[i, j]
        + tx * (1 - ty) * psi[i + 1, j]
        + (1 - tx) * ty * psi[i, j + 1]
        + tx * ty * psi[i + 1, j + 1]
    )


def _limiter_samples(em: EMModel, psi: np.ndarray, n: int = 240):
    R = np.r_[em.limiter_R, em.limiter_R[0]]
    Z = np.r_[em.limiter_Z, em.limiter_Z[0]]
    seg = np.hypot(np.diff(R), np.diff(Z))
    s = np.r_[0.0, np.cumsum(seg)]
    su = np.linspace(0.0, s[-1], n, endpoint=False)
    rw = np.interp(su, s, R)
    zw = np.interp(su, s, Z)
    pw = _bilinear(em, psi, rw, zw)
    return rw, zw, pw


def _wall_psi(em: EMModel, psi: np.ndarray) -> tuple[float, np.ndarray]:
    _rw, _zw, pw = _limiter_samples(em, psi)
    return float(np.max(pw)), pw


def track_saddle(em: EMModel, psi: np.ndarray, r0: float, z0: float, span: float):
    """Newton search for ∇ψ = 0 on a bicubic spline, started from the previous X-point."""
    from scipy.interpolate import RectBivariateSpline
    spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
    r, z = float(r0), float(z0)
    step = float(np.hypot(em.dR, em.dZ))
    tol = 1.0e-6 * max(span, 1.0e-9) / max(step, 1.0e-6)

    def deriv(rr, zz, dx, dy):
        return float(np.asarray(spl(rr, zz, dx=dx, dy=dy, grid=True)).reshape(-1)[0])

    for _ in range(8):
        pr, pz = deriv(r, z, 1, 0), deriv(r, z, 0, 1)
        if np.hypot(pr, pz) <= tol:
            break
        prr, prz, pzz = deriv(r, z, 2, 0), deriv(r, z, 1, 1), deriv(r, z, 0, 2)
        det = prr * pzz - prz * prz
        if abs(det) < 1.0e-18:
            return None
        r = r + (-pzz * pr + prz * pz) / det
        z = z + (prz * pr - prr * pz) / det
        if r < em.R[0] or r > em.R[-1] or z < em.Z[0] or z > em.Z[-1]:
            return None
    prr, prz, pzz = deriv(r, z, 2, 0), deriv(r, z, 1, 1), deriv(r, z, 0, 2)
    if prr * pzz - prz * prz >= 0.0:
        return None
    if np.hypot(r - r0, z - z0) > 0.3:
        return None
    return float(r), float(z), deriv(r, z, 0, 0)


def _saddles(em: EMModel, psi: np.ndarray, psi_a: float, span: float) -> list[tuple[float, float, float]]:
    """Saddle points inside the vessel with ψ below the axis. The wall value is not a gate."""
    p = psi[2:-2, 2:-2]
    east, west = psi[3:-1, 2:-2], psi[1:-3, 2:-2]
    north, south = psi[2:-2, 3:-1], psi[2:-2, 1:-3]
    saddle = ((p >= east) & (p >= west) & (p <= north) & (p <= south)) | (
        (p <= east) & (p <= west) & (p >= north) & (p >= south)
    )
    flat = (np.abs(east - west) + np.abs(north - south)) <= 0.15 * max(span, 1.0e-6)
    ok = saddle & flat & em.inside[2:-2, 2:-2] & (p < psi_a)
    ii, jj = np.nonzero(ok)
    return [
        (float(em.R[i + 2]), float(em.Z[j + 2]), float(p[i, j]))
        for i, j in zip(ii, jj)
    ]


def _xpoints(em: EMModel, psi: np.ndarray, psi_axis: float, psi_wall: float) -> list[tuple[float, float, float]]:
    span = max(psi_axis - psi_wall, 1e-6)
    p = psi[2:-2, 2:-2]
    east, west = psi[3:-1, 2:-2], psi[1:-3, 2:-2]
    north, south = psi[2:-2, 3:-1], psi[2:-2, 1:-3]
    saddle = ((p >= east) & (p >= west) & (p <= north) & (p <= south)) | (
        (p <= east) & (p <= west) & (p >= north) & (p >= south)
    )
    flat = (np.abs(east - west) + np.abs(north - south)) <= 0.15 * span
    ok = saddle & flat & em.inside[2:-2, 2:-2] & (p > psi_wall) & (p < psi_axis)
    ii, jj = np.nonzero(ok)
    return [
        (float(em.R[i + 2]), float(em.Z[j + 2]), float(p[i, j]))
        for i, j in zip(ii, jj)
    ]


def magnetic_axis(em: EMModel, psi: np.ndarray) -> tuple[float, float, float]:
    """Sub-grid magnetic axis. A 3×3 quadratic fit, then one Newton step.

    The step is limited to one grid diagonal, the same bound ``spoint`` uses.
    Leaving the computational grid is an error.
    """
    masked = np.where(em.inside, psi, -1.0e30)
    k = int(np.argmax(masked))
    i, j = np.unravel_index(k, psi.shape)
    i, j = int(i), int(j)
    if i < 1 or j < 1 or i > em.nR - 2 or j > em.nZ - 2:
        raise RuntimeError("magnetic axis sits on the computational boundary")
    xs, ys, zs = [], [], []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            xs.append(di * em.dR)
            ys.append(dj * em.dZ)
            zs.append(float(psi[i + di, j + dj]))
    x = np.asarray(xs)
    y = np.asarray(ys)
    design = np.column_stack([np.ones(9), x, y, x * x, x * y, y * y])
    coef, *_ = np.linalg.lstsq(design, np.asarray(zs), rcond=None)
    _a, b, c, d, e, f = [float(v) for v in coef]
    hess = np.array([[2.0 * d, e], [e, 2.0 * f]], dtype=np.float64)
    try:
        sol = np.linalg.solve(hess, np.array([-b, -c]))
    except np.linalg.LinAlgError:
        sol = np.zeros(2)
    diag = float(np.hypot(em.dR, em.dZ))
    step = float(np.hypot(sol[0], sol[1]))
    if step > diag and step > 0.0:
        sol *= diag / step
    ra = float(em.R[i] + sol[0])
    za = float(em.Z[j] + sol[1])
    if ra < em.R[0] or ra > em.R[-1] or za < em.Z[0] or za > em.Z[-1]:
        raise RuntimeError("magnetic axis left the grid")
    psi_a = float(
        coef[0] + coef[1] * sol[0] + coef[2] * sol[1]
        + coef[3] * sol[0] ** 2 + coef[4] * sol[0] * sol[1] + coef[5] * sol[1] ** 2
    )
    return ra, za, max(psi_a, float(psi[i, j]))


def current_center(em: EMModel, j: np.ndarray) -> tuple[float, float]:
    """Current-weighted centre, DINA ``z_cur = Σ j Z / Σ j``."""
    w = np.asarray(j, dtype=np.float64) * (em.dR * em.dZ)
    total = float(np.sum(w))
    if total <= 0.0:
        return float("nan"), float("nan")
    return float(np.sum(w * em.RR) / total), float(np.sum(w * em.ZZ) / total)


def _contour_points(em: EMModel, psi: np.ndarray, level: float, mask: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Boundary of one plasma region. R extrema of that boundary are xleft, xright."""
    inside = em.inside & (psi >= level) if mask is None else np.asarray(mask, dtype=bool)
    pts_r = []
    pts_z = []

    def edge(a, b, left, cross, horizontal: bool):
        if not np.any(cross):
            return
        straddle = ((a - level) * (b - level) < 0.0) & (b != a)
        t = np.where(straddle, (level - a) / np.where(b != a, b - a, 1.0), np.where(left, 0.0, 1.0))
        ii, jj = np.nonzero(cross)
        tv = t[ii, jj]
        if horizontal:
            pts_r.append(em.R[ii] + tv * em.dR)
            pts_z.append(em.Z[jj])
        else:
            pts_r.append(em.R[ii])
            pts_z.append(em.Z[jj] + tv * em.dZ)

    edge(psi[:-1, :], psi[1:, :], inside[:-1, :], inside[:-1, :] != inside[1:, :], True)
    edge(psi[:, :-1], psi[:, 1:], inside[:, :-1], inside[:, :-1] != inside[:, 1:], False)
    if not pts_r:
        return []
    rr = np.concatenate(pts_r)
    zz = np.concatenate(pts_z)
    return list(zip(rr.tolist(), zz.tolist()))


def _crossings(coord, values, level) -> list[float]:
    d = values - level
    out = []
    for i in range(d.size - 1):
        if d[i] == 0.0:
            out.append(float(coord[i]))
            continue
        if d[i] * d[i + 1] < 0.0:
            t = d[i] / (d[i] - d[i + 1])
            out.append(float(coord[i] + t * (coord[i + 1] - coord[i])))
    return out


def core_mask(em: EMModel, psi: np.ndarray, psi_b: float, Ra: float, Za: float,
              z_lo: float, z_hi: float) -> np.ndarray | None:
    """Cells of the flux region that contains the magnetic axis, not the private flux."""
    from scipy.ndimage import label
    mask = em.inside & (psi >= psi_b)
    if np.isfinite(z_lo):
        mask = mask & (em.ZZ > z_lo)
    if np.isfinite(z_hi):
        mask = mask & (em.ZZ < z_hi)
    labels, nlab = label(mask)
    if nlab == 0:
        return None
    i0 = int(np.argmin(np.abs(em.R - Ra)))
    j0 = int(np.argmin(np.abs(em.Z - Za)))
    lab = int(labels[i0, j0])
    if lab == 0:
        return None
    return labels == lab


def boundary_geometry(em: EMModel, psi: np.ndarray, prev: EqResult | None = None,
                      freeze: dict | None = None) -> EqResult | None:
    try:
        Ra, Za, psi_a = magnetic_axis(em, psi)
    except RuntimeError:
        return None
    i0 = int(np.argmin(np.abs(em.R - Ra)))
    j0 = int(np.argmin(np.abs(em.Z - Za)))
    if not em.inside[i0, j0]:
        return None
    rw, zw, pw = _limiter_samples(em, psi)
    span = max(psi_a - float(np.min(pw)), 1.0e-6)
    tracked = None
    prev_r = getattr(prev, "x_r", float("nan")) if prev is not None else float("nan")
    prev_z = getattr(prev, "x_z", float("nan")) if prev is not None else float("nan")
    if prev is not None and getattr(prev, "x_low", False) and np.isfinite(prev_r) and np.isfinite(prev_z):
        tracked = track_saddle(em, psi, prev_r, prev_z, span)
    if tracked is None and freeze is not None and freeze.get("x") is not None:
        xr, xz = freeze["x"]
        if np.isfinite(xr) and np.isfinite(xz):
            tracked = track_saddle(em, psi, xr, xz, span)
    saddles = _saddles(em, psi, psi_a, span)
    lower = [s for s in saddles if s[1] < Za - 1.0]
    upper = [s for s in saddles if s[1] > Za + 1.0]
    x_lo = tracked if tracked is not None else (max(lower, key=lambda s: s[2]) if lower else None)
    x_up = max(upper, key=lambda s: s[2]) if upper else None
    z_lo = x_lo[1] if x_lo is not None else float("nan")
    z_hi = x_up[1] if x_up is not None else float("nan")
    keep = np.ones(pw.shape, dtype=bool)
    if np.isfinite(z_lo):
        keep &= zw > z_lo
    if np.isfinite(z_hi):
        keep &= zw < z_hi
    if not np.any(keep):
        keep[:] = True
    kmax = int(np.argmax(np.where(keep, pw, -1.0e30)))
    psi_wall = float(pw[kmax])
    lim_r, lim_z = float(rw[kmax]), float(zw[kmax])
    candidates = []
    if x_lo is not None and x_lo[2] >= psi_wall:
        candidates.append(x_lo)
    if x_up is not None and x_up[2] >= psi_wall:
        candidates.append(x_up)
    diverted = bool(candidates)
    if freeze is not None:
        diverted = bool(freeze["diverted"])
    if diverted and x_lo is not None:
        psi_b = float(x_lo[2])
        psi_x = psi_b
    elif diverted and candidates:
        chosen = max(candidates, key=lambda s: s[2])
        psi_b = float(chosen[2])
        psi_x = psi_b
    else:
        diverted = False if freeze is not None and not freeze["diverted"] else diverted and bool(candidates)
        psi_b = psi_wall
        psi_x = float("nan")
    if psi_a <= psi_b:
        return None
    region = core_mask(em, psi, psi_b, Ra, Za, z_lo, z_hi)
    if region is None:
        return None
    pts = _contour_points(em, psi, psi_b, region)
    if len(pts) < 4:
        return None
    rs = [p[0] for p in pts]
    zs = [p[1] for p in pts]
    rmin = float(min(rs))
    rmax = float(max(rs))
    zmin = float(min(zs))
    zmax = float(max(zs))
    a = 0.5 * (rmax - rmin)
    if a < 0.05:
        return None
    height = max(zmax - zmin, 1.0e-3)
    kappa = float(height / (2.0 * a))
    return EqResult(
        psi=psi, R_axis=Ra, Z_axis=Za, Rmin=rmin, Rmax=rmax, a=a, kappa=kappa,
        R_geo=0.5 * (rmin + rmax), diverted=diverted, psi_b=psi_b, psi_a=psi_a,
        confined=True, j=np.zeros_like(psi), r_cur=float("nan"), z_cur=float("nan"),
        psi_x=psi_x, lim_R=lim_r, lim_Z=lim_z, z_lo=z_lo, z_hi=z_hi, x_low=x_lo is not None,
        x_r=float(x_lo[0]) if x_lo is not None else float("nan"),
        x_z=float(x_lo[1]) if x_lo is not None else float("nan"),
        psi_sep=float(x_lo[2]) if x_lo is not None else float("nan"),
        z_top=zmax,
    )


def _area_fraction(em: EMModel, psi: np.ndarray, band: np.ndarray, psi_b: float,
                   z_lo: float, z_hi: float) -> np.ndarray:
    """Fraction of each boundary cell that lies inside the plasma."""
    frac = np.zeros(psi.shape, dtype=np.float64)
    ii, jj = np.nonzero(band)
    if ii.size == 0:
        return frac
    n = 8
    s = (np.arange(n) + 0.5) / n - 0.5
    rr = np.broadcast_to(em.R[ii] + s[:, None, None] * em.dR, (n, n, ii.size))
    zz = np.broadcast_to(em.Z[jj] + s[None, :, None] * em.dZ, (n, n, ii.size))
    val = _bilinear(em, psi, np.asarray(rr).ravel(), np.asarray(zz).ravel()).reshape(n, n, ii.size)
    ir = np.clip(np.rint((rr - em.R[0]) / em.dR).astype(np.int32), 0, em.nR - 1)
    iz = np.clip(np.rint((zz - em.Z[0]) / em.dZ).astype(np.int32), 0, em.nZ - 1)
    ok = (val >= psi_b) & em.inside[ir, iz]
    if np.isfinite(z_lo):
        ok = ok & (zz > z_lo)
    if np.isfinite(z_hi):
        ok = ok & (zz < z_hi)
    frac[ii, jj] = ok.mean(axis=(0, 1))
    return frac


def _paint(em: EMModel, psi: np.ndarray, geo: EqResult, j_of_rho, rho, frac: bool = False,
           p_of_rho=None):
    span = max(geo.psi_a - geo.psi_b, 1e-8)
    rho_g = np.sqrt(np.clip((geo.psi_a - psi) / span, 0.0, 1.0))
    inside = core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)
    if inside is None:
        inside = (psi >= geo.psi_b) & em.inside
    j_prof = np.interp(rho_g, rho, j_of_rho)
    if p_of_rho is not None:
        # j_φ = R p'(ψ) + FF'(ψ)/(μ0 R); FF'/μ0 is fixed so that j_φ = j_prof on R = R_axis.
        rho_a = np.asarray(rho, dtype=np.float64)
        dp = np.gradient(np.asarray(p_of_rho, dtype=np.float64), rho_a)
        pp = np.zeros_like(rho_a)
        pp[1:] = -dp[1:] / (2.0 * rho_a[1:] * span)
        pp[0] = pp[1]
        pp_g = np.interp(rho_g, rho_a, pp)
        ra = float(geo.R_axis)
        j_prof = j_prof * (ra / em.RR) + pp_g * (em.RR - ra * ra / em.RR)
    if not frac:
        j = np.where(inside, np.maximum(j_prof, 0.0), 0.0)
    else:
        from scipy.ndimage import binary_dilation
        kernel = np.ones((3, 3), dtype=bool)
        ring = binary_dilation(inside, structure=kernel) & ~inside
        touch = binary_dilation(ring, structure=kernel) & inside
        band = ring | touch
        weight = _area_fraction(em, psi, band, geo.psi_b, geo.z_lo, geo.z_hi)
        weight = np.where(inside & ~touch, 1.0, weight)
        j = weight * np.maximum(j_prof, 0.0)
    total = float(np.sum(j) * em.dR * em.dZ)
    return j, total


def _ellipse_psi_seed(em: EMModel, R0, Z0, a, kappa) -> np.ndarray:
    rho2 = ((em.RR - R0) / max(a, 0.2)) ** 2 + ((em.ZZ - Z0) / max(kappa * a, 0.2)) ** 2
    return np.where((rho2 <= 1.0) & em.inside, 1.0 - rho2, 0.0)


def ptoke1(em: EMModel, I_cond: np.ndarray, j_profile, rho, Ip: float,
           R0: float, Z0: float, a: float, kappa: float,
           psi_prev: np.ndarray | None = None, n_iter: int = 3, frac: bool = False) -> EqResult:
    """One free-boundary solve. ``j_profile`` is sampled on ``rho`` and scaled to ``Ip``."""
    psi_ext = psi_conductors(em, I_cond)
    j_raw = np.maximum(np.asarray(j_profile, dtype=np.float64), 0.0)
    j = _paint_ellipse(em, R0, Z0, max(a, 0.3), max(kappa, 1.0), j_raw, rho)
    total = float(np.sum(j) * em.dR * em.dZ)
    if total > 0.0:
        j *= abs(float(Ip)) / total
    psi = _solve_painted(em, psi_ext, j)
    geo = boundary_geometry(em, psi)
    if geo is None:
        geo = _fallback_geo(em, psi, R0, Z0, a, kappa)
    for _ in range(max(int(n_iter) - 1, 0)):
        painted, total = _paint(em, psi, geo, j_raw, rho, frac=frac)
        if total <= 0.0:
            painted = _paint_ellipse(em, geo.R_geo, geo.Z_axis, geo.a, geo.kappa, j_raw, rho)
            total = float(np.sum(painted) * em.dR * em.dZ)
        if total <= 0.0:
            break
        j = painted * (abs(float(Ip)) / total)
        psi = _solve_painted(em, psi_ext, j)
        new = boundary_geometry(em, psi)
        if new is None:
            break
        geo = new
    geo.j = j
    geo.psi = psi
    geo.r_cur, geo.z_cur = current_center(em, j)
    # A failed boundary stays unconfined. Do not promote the seed ellipse.
    if geo.confined:
        geo.confined = bool(geo.a > 0.1 and np.isfinite(geo.Rmin) and geo.Rmax > geo.Rmin)
    return geo


def _solve_painted(em: EMModel, psi_ext: np.ndarray, j: np.ndarray) -> np.ndarray:
    psi_bnd = np.array(psi_ext, copy=True)
    psi_bnd[em.bnd_i, em.bnd_j] = psi_ext[em.bnd_i, em.bnd_j] + plasma_boundary_psi(em, j)
    return solve_gs(em, j, psi_bnd)


def _fallback_geo(em, psi_ext, R0, Z0, a, kappa) -> EqResult:
    return EqResult(
        psi=psi_ext, R_axis=R0, Z_axis=Z0, Rmin=R0 - a, Rmax=R0 + a,
        a=a, kappa=kappa, R_geo=R0, diverted=False, psi_b=0.0, psi_a=1.0,
        confined=False, j=np.zeros_like(psi_ext),
    )


class VirtualField:
    """ψ term brad·(Z − z_ref) + bvert·R²/(2 r_ref); each update cancels ∇ψ at (r_ref, z_ref), four passes."""

    def __init__(self, em: EMModel, r_ref: float, z_ref: float):
        self.r_ref = float(r_ref)
        self.z_ref = float(z_ref)
        self.brad = 0.0
        self.bvert = 0.0
        self.psi = np.zeros_like(em.RR, dtype=np.float64)
        self.g0 = 0.0
        self.g4 = 0.0
        self.gb = 0.0

    def _grad(self, em: EMModel, psi: np.ndarray) -> tuple[float, float]:
        from scipy.interpolate import RectBivariateSpline
        spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
        d_r = float(spl(self.r_ref, self.z_ref, dx=1)[0, 0])
        d_z = float(spl(self.r_ref, self.z_ref, dy=1)[0, 0])
        return d_r, d_z

    def null_at_ref(self, em: EMModel, psi: np.ndarray) -> np.ndarray:
        self.gb = float(np.hypot(*self._grad(em, psi - self.psi)))
        dv = np.zeros_like(psi)
        for n in range(4):
            d_r, d_z = self._grad(em, psi + dv)
            if n == 0:
                self.g0 = float(np.hypot(d_r, d_z))
            self.brad -= d_z
            self.bvert -= d_r
            dv = dv - d_z * (em.ZZ - self.z_ref) - d_r * em.RR ** 2 / (2.0 * self.r_ref)
        self.g4 = float(np.hypot(*self._grad(em, psi + dv)))
        self.psi = self.psi + dv
        return dv


def picard_update(em: EMModel, I_cond: np.ndarray, j_of_rho, rho, Ip: float,
                  psi: np.ndarray, psi_pl: np.ndarray, geo: EqResult,
                  freeze: dict | None = None, frac: bool = False,
                  vfield: VirtualField | None = None, p_of_rho=None):
    """One free-boundary update. Plasma flux is mixed 0.5, then the total flux is under-relaxed."""
    psi_cond = psi_conductors(em, I_cond)
    psi_ext = psi_cond if vfield is None else psi_cond + vfield.psi
    painted, total = _paint(em, psi, geo, j_of_rho, rho, frac=frac,
                            **({} if p_of_rho is None else {"p_of_rho": p_of_rho}))
    if total <= 0.0:
        raise RuntimeError("no plasma current on the previous surfaces")
    j = painted * (abs(float(Ip)) / total)
    psi_raw = _solve_painted(em, psi_cond, j)
    psi_pl_mix = 0.5 * (psi_raw - psi_cond) + 0.5 * psi_pl
    psi_next = (1.0 - 0.33) * psi + 0.33 * (psi_ext + psi_pl_mix)
    psi_pl_next = psi_next - psi_ext
    if vfield is not None:
        psi_next = psi_next + vfield.null_at_ref(em, psi_next)
    geo_next = boundary_geometry(em, psi_next, prev=geo, freeze=freeze)
    if geo_next is None or not geo_next.confined:
        raise RuntimeError("free-boundary equilibrium left the vessel")
    geo_next.j = j
    geo_next.r_cur, geo_next.z_cur = current_center(em, j)
    return psi_next, psi_pl_next, geo_next, j


def _as_gap_points(points) -> np.ndarray:
    """Gap coordinates in metres. The caller passes the scenario points."""
    if points is None:
        raise ValueError("gap points are required")
    return np.asarray(points, dtype=np.float64)


def _unsigned_gaps(em: EMModel, eq: EqResult, points: np.ndarray) -> np.ndarray:
    """g1–g2 as a plain distance, g4–g5 only toward the magnetic axis.

    g4 and g5 stay on this path. g1 and g2 use it only before the divertor channel.
    """
    level = float(eq.psi_x) if eq.x_low and np.isfinite(eq.psi_x) else float(eq.psi_b)
    gap_mask = em.inside & (eq.psi >= level) if eq.x_low and np.isfinite(eq.psi_x) else None
    pts = _contour_points(em, eq.psi, level, gap_mask)
    if len(pts) < 4:
        return np.full(points.shape[0], np.nan)
    xy = np.asarray(pts, dtype=np.float64)
    out = np.empty(points.shape[0], dtype=np.float64)
    for k, (rg, zg) in enumerate(np.asarray(points, dtype=np.float64)):
        dist = np.hypot(xy[:, 0] - rg, xy[:, 1] - zg)
        if k >= 2:
            scal = (xy[:, 0] - rg) * (eq.R_axis - rg) + (xy[:, 1] - zg) * (eq.Z_axis - zg)
            dist = np.where(scal >= 0.0, dist, np.inf)
        out[k] = float(np.min(dist))
    return out


def separatrix_polylines(em: EMModel, psi: np.ndarray, psi_x: float,
                         x_r: float, x_z: float) -> list[np.ndarray]:
    """Core loop and legs of ψ = ψ_x that pass through the X-point.

    Vertices outside the limiter are dropped, so a private-flux contour
    sitting on the target is not part of the line.
    """
    import contourpy
    from matplotlib.path import Path
    gen = contourpy.contour_generator(
        x=np.asarray(em.R, dtype=np.float64),
        y=np.asarray(em.Z, dtype=np.float64),
        z=np.asarray(psi, dtype=np.float64).T,
        line_type="Separate",
    )
    lines = gen.lines(float(psi_x))
    verts = np.column_stack([
        np.asarray(em.limiter_R, dtype=np.float64),
        np.asarray(em.limiter_Z, dtype=np.float64),
    ])
    if verts.shape[0] >= 3 and not np.allclose(verts[0], verts[-1]):
        verts = np.vstack([verts, verts[0]])
    wall = Path(verts)
    reach = 2.0 * float(np.hypot(em.dR, em.dZ))
    kept: list[np.ndarray] = []
    for line in lines:
        line = np.asarray(line, dtype=np.float64)
        if line.ndim != 2 or line.shape[0] < 2:
            continue
        # The whole contour is the separatrix when it passes the X-point.
        # Clipping at the wall then keeps every inside piece of that contour,
        # including a leg whose first inside vertex is more than two cells away.
        near = np.hypot(line[:, 0] - x_r, line[:, 1] - x_z)
        if float(np.min(near)) > reach:
            continue
        inside = wall.contains_points(line)
        start = 0
        for i, ok in enumerate(np.append(inside, False)):
            if ok:
                continue
            if i - start >= 2:
                kept.append(line[start:i])
            start = i + 1
    return kept


def _signed_div_gap(polys, rg, zg, r_axis, z_axis, k, delta0, first: int = 0) -> float:
    """Signed divertor gap, ``k`` starting at 1. Lengths are metres.

    This is ``g_gaps_rus.f:82-232`` for k = 1, 2. A segment longer than
    ``2·delta0`` or shorter than 1 mm is skipped, and a foot is accepted
    when ``|d12 − d1 − d2| < 1e-3`` m (0.1 cm upstream).

    Upstream leaves ``znak`` unset when no foot lands on a segment. Only
    that branch substitutes the nearest vertex into the same ``vecpro``.
    """
    rg, zg = float(rg), float(zg)
    r_axis, z_axis = float(r_axis), float(z_axis)
    best = 1.0e5
    best_uv = None
    for poly in polys:
        arr = np.asarray(poly, dtype=np.float64)
        for p in arr[int(first):]:
            dist = float(np.hypot(p[0] - rg, p[1] - zg))
            if dist <= best:
                best = dist
                best_uv = (float(p[0]), float(p[1]))
    if best_uv is None:
        return float("nan")
    gap = best
    znak = None
    for poly in polys:
        arr = np.asarray(poly, dtype=np.float64)
        for j in range(1, arr.shape[0]):
            x1, y1 = float(arr[j - 1, 0]), float(arr[j - 1, 1])
            x2, y2 = float(arr[j, 0]), float(arr[j, 1])
            dist = float(np.hypot(x2 - x1, y2 - y1))
            if dist > 2.0 * float(delta0) or dist < 1.0e-3:
                continue
            delta = -(dist * dist)
            f1 = rg * (x2 - x1) + zg * (y2 - y1)
            f2 = -y1 * (x2 - x1) + x1 * (y2 - y1)
            urr = (-f1 * (x2 - x1) - f2 * (y2 - y1)) / delta
            vrr = (f2 * (x2 - x1) - f1 * (y2 - y1)) / delta
            d1 = float(np.hypot(urr - x1, vrr - y1))
            d2 = float(np.hypot(urr - x2, vrr - y2))
            if abs(dist - d1 - d2) < 1.0e-3:
                dis_ga = float(np.hypot(urr - rg, vrr - zg))
                vecpro = (urr - r_axis) * (zg - z_axis) - (vrr - z_axis) * (rg - r_axis)
                s_vecpro = -1.0 if vecpro < 0.0 else 1.0
                if dis_ga <= gap:
                    gap = dis_ga
                    psign = float(k) - 1.5
                    znak = (psign / abs(psign)) * s_vecpro
    if znak is None:
        urr, vrr = best_uv
        vecpro = (urr - r_axis) * (zg - z_axis) - (vrr - z_axis) * (rg - r_axis)
        s_vecpro = -1.0 if vecpro < 0.0 else 1.0
        psign = float(k) - 1.5
        znak = (psign / abs(psign)) * s_vecpro
    return float(gap * znak)


def separatrix_points_upstream(em: EMModel, psi: np.ndarray, level: float, z_up: float) -> np.ndarray:
    """ψ = level on the whole grid, curves joined, points above z_up dropped.

    This is ``neq0_sep_lim_32.f`` ``separ_coor``: no limiter clip and no
    requirement that the line pass the X-point.
    """
    import contourpy
    gen = contourpy.contour_generator(
        x=np.asarray(em.R, dtype=np.float64),
        y=np.asarray(em.Z, dtype=np.float64),
        z=np.asarray(psi, dtype=np.float64).T,
        line_type="Separate",
    )
    cut = float(z_up) + 0.99 * float(em.dZ)
    parts = []
    for line in gen.lines(float(level)):
        line = np.asarray(line, dtype=np.float64)
        if line.ndim != 2 or line.shape[0] <= 2:
            continue
        keep = line[line[:, 1] <= cut]
        if keep.shape[0] == 0:
            continue
        parts.append(keep)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(parts)


def signed_div_pair(em: EMModel, eq: EqResult, points, mode: str):
    """Signed g1, g2 and a small info dict. Does not write ``eq.sep_n``."""
    points = _as_gap_points(points)
    nan = float("nan")
    info = {"n_pts": 0, "sp_out": (nan, nan), "sp_in": (nan, nan)}
    delta0 = float(np.hypot(em.dR, em.dZ))
    if mode == "clip":
        level = getattr(eq, "psi_sep", nan)
        if not (
            getattr(eq, "x_low", False) and np.isfinite(level)
            and np.isfinite(getattr(eq, "x_r", nan)) and np.isfinite(getattr(eq, "x_z", nan))
        ):
            return nan, nan, info
        polys = separatrix_polylines(em, eq.psi, float(level), float(eq.x_r), float(eq.x_z))
        info["n_pts"] = int(sum(np.asarray(p).shape[0] for p in polys))
        ends = []
        for poly in polys:
            arr = np.asarray(poly, dtype=np.float64)
            if arr.shape[0] == 0:
                continue
            for pt in (arr[0], arr[-1]):
                if float(pt[1]) < float(eq.x_z) - 0.05:
                    ends.append(pt)
        if ends:
            outer = max(ends, key=lambda p: float(p[0]))
            inner = min(ends, key=lambda p: float(p[0]))
            info["sp_out"] = (float(outer[0]), float(outer[1]))
            info["sp_in"] = (float(inner[0]), float(inner[1]))
        if not polys:
            return nan, nan, info
        g1 = _signed_div_gap(polys, points[0, 0], points[0, 1], eq.R_axis, eq.Z_axis, 1, delta0)
        g2 = _signed_div_gap(polys, points[1, 0], points[1, 1], eq.R_axis, eq.Z_axis, 2, delta0)
        return g1, g2, info
    if mode != "upstream":
        raise ValueError(mode)
    if (
        getattr(eq, "x_low", False) and np.isfinite(getattr(eq, "psi_sep", nan))
        and np.isfinite(getattr(eq, "x_z", nan))
    ):
        level = float(eq.psi_sep)
        z_top = float(getattr(eq, "z_top", nan))
        z_up = max(float(eq.x_z), z_top) if np.isfinite(z_top) else float(eq.x_z)
    else:
        level = float(getattr(eq, "psi_b", nan))
        z_up = float(getattr(eq, "z_top", nan))
    if not (np.isfinite(level) and np.isfinite(z_up)):
        return nan, nan, info
    arr = separatrix_points_upstream(em, eq.psi, level, z_up)
    info["n_pts"] = int(arr.shape[0])
    if arr.shape[0] < 2:
        return nan, nan, info
    g1 = _signed_div_gap([arr], points[0, 0], points[0, 1], eq.R_axis, eq.Z_axis, 1, delta0, first=1)
    g2 = _signed_div_gap([arr], points[1, 0], points[1, 1], eq.R_axis, eq.Z_axis, 2, delta0, first=1)
    return g1, g2, info


def gaps(em: EMModel, eq: EqResult, points: np.ndarray | None = None, signed: bool = True,
         mode: str = "clip", g5_sep: bool = False) -> np.ndarray:
    """Four gaps in metres. g1 and g2 are signed once the divertor channel is on.

    Points are ``codeparam_dina.xml`` gaps_r, gaps_z. g4 and g5 stay the
    unsigned distance toward the axis unless ``g5_sep`` is set.
    """
    points = _as_gap_points(points)
    out = _unsigned_gaps(em, eq, points)
    if signed:
        g1, g2, info = signed_div_pair(em, eq, points, mode)
        out[0] = g1
        out[1] = g2
        eq.sep_n = int(info["n_pts"])
    if g5_sep:
        out[3] = _g5_on_separatrix(em, eq, points[3])
    return out


def _g5_on_separatrix(em: EMModel, eq: EqResult, point) -> float:
    """g5 toward the axis, measured on the unclipped separatrix.

    ``g_gaps_rus.f:556-569`` keeps a vertex only when it lies toward the
    magnetic axis. The foot in ``:609-708`` uses the same test.
    """
    nan = float("nan")
    if (
        getattr(eq, "x_low", False) and np.isfinite(getattr(eq, "psi_sep", nan))
        and np.isfinite(getattr(eq, "x_z", nan))
    ):
        level = float(eq.psi_sep)
        z_top = float(getattr(eq, "z_top", nan))
        z_up = max(float(eq.x_z), z_top) if np.isfinite(z_top) else float(eq.x_z)
    else:
        level = float(getattr(eq, "psi_b", nan))
        z_up = float(getattr(eq, "z_top", nan))
    if not (np.isfinite(level) and np.isfinite(z_up)):
        return nan
    arr = separatrix_points_upstream(em, eq.psi, level, z_up)
    if arr.shape[0] < 2:
        return nan
    rg, zg = float(point[0]), float(point[1])
    ra, za = float(eq.R_axis), float(eq.Z_axis)
    best = 1.0e5
    # j starts at 2 in the Fortran loop.
    for p in arr[1:]:
        scal = (float(p[0]) - rg) * (ra - rg) + (float(p[1]) - zg) * (za - zg)
        if scal < 0.0:
            continue
        dist = float(np.hypot(float(p[0]) - rg, float(p[1]) - zg))
        if dist < best:
            best = dist
    delta0 = float(np.hypot(em.dR, em.dZ))
    gap = best
    for j in range(1, arr.shape[0]):
        x1, y1 = float(arr[j - 1, 0]), float(arr[j - 1, 1])
        x2, y2 = float(arr[j, 0]), float(arr[j, 1])
        dist = float(np.hypot(x2 - x1, y2 - y1))
        if dist > 2.0 * delta0 or dist < 1.0e-3:
            continue
        delta = -(dist * dist)
        f1 = rg * (x2 - x1) + zg * (y2 - y1)
        f2 = -y1 * (x2 - x1) + x1 * (y2 - y1)
        urr = (-f1 * (x2 - x1) - f2 * (y2 - y1)) / delta
        vrr = (f2 * (x2 - x1) - f1 * (y2 - y1)) / delta
        d1 = float(np.hypot(urr - x1, vrr - y1))
        d2 = float(np.hypot(urr - x2, vrr - y2))
        if abs(dist - d1 - d2) >= 1.0e-3:
            continue
        scal = (urr - rg) * (ra - rg) + (vrr - zg) * (za - zg)
        if scal < 0.0:
            continue
        dis = float(np.hypot(urr - rg, vrr - zg))
        if dis < gap:
            gap = dis
    if gap >= 1.0e5:
        return nan
    return float(gap)


def _paint_ellipse(em, R0, Z0, a, kappa, j_raw, rho) -> np.ndarray:
    rho_g = np.sqrt(
        ((em.RR - R0) / max(a, 0.2)) ** 2 + ((em.ZZ - Z0) / max(kappa * a, 0.2)) ** 2
    )
    inside = (rho_g <= 1.0) & em.inside
    return np.where(inside, np.interp(np.clip(rho_g, 0, 1), rho, j_raw), 0.0)


def wall_midplane(em: EMModel) -> tuple[float, float]:
    """Inboard and outboard limiter radius at Z = 0."""
    R = np.r_[em.limiter_R, em.limiter_R[0]]
    Z = np.r_[em.limiter_Z, em.limiter_Z[0]]
    hits = []
    for i in range(R.size - 1):
        z1, z2 = float(Z[i]), float(Z[i + 1])
        if (z1 - 0.0) * (z2 - 0.0) > 0.0 and z1 != 0.0:
            continue
        if z2 == z1:
            if abs(z1) < 1e-6:
                hits.extend((float(R[i]), float(R[i + 1])))
            continue
        t = (0.0 - z1) / (z2 - z1)
        if 0.0 <= t <= 1.0:
            hits.append(float(R[i] + t * (R[i + 1] - R[i])))
    if len(hits) < 2:
        return 4.05, 8.20
    return float(min(hits)), float(max(hits))


def limited_position(em: EMModel, I_cond: np.ndarray, Ip: float, li: float = 0.9,
                     beta_p: float = 0.2) -> tuple[float, float, float, float]:
    """Inboard- or outboard-limited (R, Z, a, kappa) from the Shafranov field.

    The breakdown and early ramp do not have a midplane null. The plasma sits
    where the coil B_Z balances the hoop force, and the limiter takes the rest.
    Z stays on the midplane until the free-boundary solve is in charge.
    """
    from cedes.constants import MU0
    from cedes.dina.machine import br_bz, psi_conductors

    rin, rout = wall_midplane(em)
    psi = psi_conductors(em, I_cond)
    _br, bz = br_bz(em, psi)
    j = int(np.argmin(np.abs(em.Z)))
    bz_row = bz[:, j]

    def bz_at(R: float) -> float:
        return float(np.interp(R, em.R, bz_row))

    def breq(R: float, a: float) -> float:
        ln = np.log(8.0 * R / max(a, 0.15)) + float(beta_p) + 0.5 * float(li) - 1.5
        return -(MU0 * max(float(Ip), 1.0)) / (4.0 * np.pi * R) * ln

    a_hi = max(0.45 * (rout - rin), 0.5)
    trials = []
    for a in np.linspace(0.35, a_hi, 36):
        for side, R in (("in", rin + a), ("out", rout - a)):
            if R - a < rin - 0.05 or R + a > rout + 0.05:
                continue
            gap = bz_at(R) - breq(R, a)
            trials.append((abs(gap), gap, side, float(R), float(a)))
    if not trials:
        return 0.5 * (rin + rout), 0.0, 1.0, 1.0
    # Prefer a true root (gap changes sign) on the inboard family.
    inboard = [t for t in trials if t[2] == "in"]
    chosen = None
    for u, v in zip(inboard, inboard[1:]):
        if u[1] == 0.0 or u[1] * v[1] < 0.0:
            w = abs(v[1]) / max(abs(u[1]) + abs(v[1]), 1e-12)
            a = w * u[4] + (1.0 - w) * v[4]
            R = rin + a
            chosen = (R, a)
            break
    if chosen is None:
        # No root: the vertical field is stronger than the hoop force on every
        # inboard circle, so the plasma rests on the inner limiter at minimum a,
        # unless every residual is outward, in which case it rests on the outer wall.
        if inboard and max(t[1] for t in inboard) < 0.0:
            a = 0.35
            chosen = (rin + a, a)
        elif inboard and min(t[1] for t in inboard) > 0.0:
            a = min(1.6, 0.45 * (rout - rin))
            chosen = (rout - a, a)
        else:
            _err, _gap, _side, R, a = min(trials, key=lambda t: t[0])
            chosen = (R, a)
    R, a = chosen
    return float(R), 0.0, float(np.clip(a, 0.3, 2.4)), 1.05


def field_null(em: EMModel, I_cond: np.ndarray) -> tuple[float, float, float]:
    """(R, Z, minor radius to the wall) at the poloidal-field null inside the wall."""
    from cedes.dina.machine import br_bz
    psi = psi_conductors(em, I_cond)
    br, bz = br_bz(em, psi)
    b2 = br ** 2 + bz ** 2
    region = em.inside & (em.RR > 4.2) & (em.RR < 8.2) & (np.abs(em.ZZ) < 3.5)
    if not np.any(region):
        region = em.inside
    b2 = np.where(region, b2, 1e30)
    k = int(np.argmin(b2))
    i, j = np.unravel_index(k, b2.shape)
    r0 = float(em.R[i])
    z0 = float(em.Z[j])
    a = _distance_to_wall(r0, z0, em.limiter_R, em.limiter_Z)
    return r0, z0, float(np.clip(a, 0.3, 2.5))


def _distance_to_wall(r0, z0, Rw, Zw) -> float:
    r = np.r_[Rw, Rw[0]]
    z = np.r_[Zw, Zw[0]]
    dmin = 1e9
    for i in range(r.size - 1):
        dr = r[i + 1] - r[i]
        dz = z[i + 1] - z[i]
        L2 = dr * dr + dz * dz
        if L2 <= 0.0:
            continue
        t = np.clip(((r0 - r[i]) * dr + (z0 - z[i]) * dz) / L2, 0.0, 1.0)
        dmin = min(dmin, float(np.hypot(r0 - (r[i] + t * dr), z0 - (z[i] + t * dz))))
    return dmin


def operator_check(em: EMModel) -> float:
    """Relative error of Δ* against the filament Green's function at the axis."""
    from cedes.constants import MU0
    R0, Z0, a = 6.2, 0.0, 1.2
    rho2 = ((em.RR - R0) / a) ** 2 + (em.ZZ / a) ** 2
    mask = (rho2 <= 1.0) & em.inside
    j = np.where(mask, 1.0, 0.0)
    total = float(np.sum(j) * em.dR * em.dZ)
    Ip = 1.0e6
    j *= Ip / max(total, 1.0)
    psi_ext = np.zeros_like(j)
    add = plasma_boundary_psi(em, j)
    psi_ext[em.bnd_i, em.bnd_j] = add
    psi = solve_gs(em, j, psi_ext)
    i = int(np.argmin(np.abs(em.R - R0)))
    j0 = int(np.argmin(np.abs(em.Z - Z0)))
    # Direct sum of cell Green's functions at the axis.
    dA = em.dR * em.dZ
    from cedes.machine.greens import greens_psi
    inside = np.argwhere(j > 0.0)
    step = 400
    acc = 0.0
    Rc = em.R[inside[:, 0]]
    Zc = em.Z[inside[:, 1]]
    Ic = j[inside[:, 0], inside[:, 1]] * dA
    for s in range(0, Rc.size, step):
        e = min(s + step, Rc.size)
        g = greens_psi(em.R[i], em.Z[j0], Rc[s:e], Zc[s:e])
        acc += float(np.sum(g * Ic[s:e]))
    gs = float(psi[i, j0])
    del MU0
    if abs(acc) < 1e-8:
        return 1.0
    return abs(gs - acc) / abs(acc)
