"""X-points, strike points, gaps and the distance to the first wall.

Gaps follow the distance the scenario code computes: the nearest point of the
last closed surface that lies on the magnetic-axis side of the wall point.
On a circular surface that distance is the geometric gap, which is also what
a ray along the inward normal would measure.
"""

from __future__ import annotations

import numpy as np

from cedes.equilibrium.interp import sample


def classify_x_points(x_pts, valid, z_axis: float):
    """Upper and lower X-points, each (R, Z, ψ) or None."""
    pts = []
    x_pts = np.asarray(x_pts, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    for k in range(x_pts.shape[0]):
        if valid[k]:
            pts.append(x_pts[k])
    upper = [p for p in pts if p[1] >= z_axis]
    lower = [p for p in pts if p[1] < z_axis]
    def pick(group, sign):
        if not group:
            return None
        return max(group, key=lambda p: sign * p[1])
    return {"upper": pick(upper, 1.0), "lower": pick(lower, -1.0), "all": pts}


def _bilinear_grad(psi, R, Z, rq, zq):
    val, dR, dZ = sample(np.asarray(psi), np.asarray(R), np.asarray(Z), np.asarray(rq), np.asarray(zq))
    return float(val), float(dR), float(dZ)


def trace_contour(psi, R, Z, R0, Z0, psi_c, step: float = 0.02, n_max: int = 4000):
    """One branch of the ψ = ψ_c curve, stepping perpendicular to ∇ψ."""
    rr, zz = float(R0), float(Z0)
    out = [(rr, zz)]
    # Two directions.
    for sign in (1.0, -1.0):
        r, z = float(R0), float(Z0)
        prev = None
        for _ in range(n_max // 2):
            val, gr, gz = _bilinear_grad(psi, R, Z, r, z)
            g = math_hypot(gr, gz)
            if g < 1e-8:
                break
            # tangent
            tx, ty = -gz / g, gr / g
            r2 = r + sign * step * tx
            z2 = z + sign * step * ty
            val2, _, _ = _bilinear_grad(psi, R, Z, r2, z2)
            # Newton correction along the gradient to stay on the contour.
            gr2, gz2 = _bilinear_grad(psi, R, Z, r2, z2)[1:]
            g2 = math_hypot(gr2, gz2)
            if g2 > 1e-8:
                r2 -= (val2 - psi_c) * gr2 / g2 ** 2
                z2 -= (val2 - psi_c) * gz2 / g2 ** 2
            if not (R[0] < r2 < R[-1] and Z[0] < z2 < Z[-1]):
                break
            if prev is not None and (r2 - prev[0]) ** 2 + (z2 - prev[1]) ** 2 < (0.2 * step) ** 2:
                break
            prev = (r, z)
            r, z = r2, z2
            if sign > 0:
                out.append((r, z))
            else:
                out.insert(0, (r, z))
    return np.asarray(out, dtype=np.float64)


def math_hypot(a, b) -> float:
    return float(np.hypot(a, b))


def wall_intersections(curve, wall_R, wall_Z):
    """Crossings of a polyline with the wall polyline. Each hit is (R, Z, segment)."""
    hits = []
    wR = np.asarray(wall_R, dtype=np.float64)
    wZ = np.asarray(wall_Z, dtype=np.float64)
    if curve.size == 0:
        return hits
    for i in range(curve.shape[0] - 1):
        for j in range(wR.size - 1):
            hit = _seg_intersect(curve[i], curve[i + 1], (wR[j], wZ[j]), (wR[j + 1], wZ[j + 1]))
            if hit is not None:
                hits.append((hit[0], hit[1], j))
    return hits


def _seg_intersect(a, b, c, d):
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    den = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx)
    if abs(den) < 1e-14:
        return None
    t = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / den
    u = ((cx - ax) * (by - ay) - (cy - ay) * (bx - ax)) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (ax + t * (bx - ax), ay + t * (by - ay))
    return None


def _bilinear_psi(psi, R, Z, rq, zq):
    """NumPy bilinear ψ. Queries outside the grid are NaN. ``psi`` is (nR, nZ)."""
    psi = np.asarray(psi, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    inside = (rq > R[0]) & (rq < R[-1]) & (zq > Z[0]) & (zq < Z[-1])
    fr = np.clip((np.asarray(rq) - R[0]) / dR, 0.0, R.size - 1.0000001)
    fz = np.clip((np.asarray(zq) - Z[0]) / dZ, 0.0, Z.size - 1.0000001)
    i = fr.astype(np.int32)
    j = fz.astype(np.int32)
    tr = fr - i
    tz = fz - j
    v = (
        psi[i, j] * (1.0 - tr) * (1.0 - tz)
        + psi[i + 1, j] * tr * (1.0 - tz)
        + psi[i, j + 1] * (1.0 - tr) * tz
        + psi[i + 1, j + 1] * tr * tz
    )
    return np.where(inside, v, np.nan)


def lcfs_numpy(psi, R, Z, R_A, Z_A, psi_B, n_angle: int = 120, n_ray: int = 160):
    """Closed ψ = ψ_B curve by one vectorised ray march. For diagnostics, not the Newton."""
    ang = np.linspace(0.0, 2.0 * np.pi, int(n_angle), endpoint=False)
    cr = np.cos(ang)
    sr = np.sin(ang)
    s = np.linspace(0.02, 4.0, int(n_ray))
    rq = float(R_A) + s[:, None] * cr[None, :]
    zq = float(Z_A) + s[:, None] * sr[None, :]
    val = _bilinear_psi(psi, R, Z, rq, zq)
    d = val - float(psi_B)
    cross = (d[:-1] * d[1:] <= 0.0) & np.isfinite(d[:-1]) & np.isfinite(d[1:])
    idx = np.argmax(cross, axis=0)
    found = cross[idx, np.arange(cross.shape[1])]
    if not np.any(found):
        return np.zeros((0, 2))
    cols = np.arange(cross.shape[1])
    v0 = d[idx, cols]
    v1 = d[idx + 1, cols]
    w = np.where(np.abs(v1 - v0) > 1e-14, (0.0 - v0) / (v1 - v0), 0.0)
    w = np.clip(w, 0.0, 1.0)
    ss = s[idx] + w * (s[idx + 1] - s[idx])
    pts = np.column_stack([float(R_A) + ss * cr, float(Z_A) + ss * sr])
    return pts[found]


def lcfs_polyline(psi, R, Z, R_A, Z_A, psi_B, n_angle: int = 360):
    """Closed ψ = ψ_B curve by shooting rays from the axis."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_angle, endpoint=False)
    pts = []
    for ang in angles:
        # march outward until ψ crosses ψ_B
        direction = np.array([np.cos(ang), np.sin(ang)])
        r, z = float(R_A), float(Z_A)
        prev = _bilinear_grad(psi, R, Z, r, z)[0]
        found = None
        for s in np.linspace(0.02, 4.0, 200):
            rq = float(R_A) + s * direction[0]
            zq = float(Z_A) + s * direction[1]
            if not (R[0] < rq < R[-1] and Z[0] < zq < Z[-1]):
                break
            val = _bilinear_grad(psi, R, Z, rq, zq)[0]
            if (val - psi_B) * (prev - psi_B) <= 0.0 and s > 0.02:
                w = (psi_B - prev) / (val - prev) if val != prev else 0.0
                s0 = s - 0.02
                # previous sample was s - ds; ds = 4/199 ≈ 0.0201. Use the stored previous point.
                found = (rq, zq) if w == 0 else (rq, zq)
                # refine by bisection along the ray
                lo, hi = s - 4.0 / 199.0, s
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    vm = _bilinear_grad(psi, R, Z, float(R_A) + mid * direction[0], float(Z_A) + mid * direction[1])[0]
                    if (vm - psi_B) * (prev - psi_B) <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                        prev = vm
                mid = 0.5 * (lo + hi)
                found = (float(R_A) + mid * direction[0], float(Z_A) + mid * direction[1])
                break
            prev = val
        if found is not None:
            pts.append(found)
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2))


def gap_distance(point, lcfs, R_A, Z_A) -> float:
    """Minimum distance from a wall point to the LCFS, on the axis side of the point."""
    if lcfs.size == 0:
        return float("nan")
    p = np.asarray(point, dtype=np.float64)
    d = lcfs - p
    dist = np.hypot(d[:, 0], d[:, 1])
    scal = d[:, 0] * (float(R_A) - p[0]) + d[:, 1] * (float(Z_A) - p[1])
    ok = scal >= 0.0
    if not np.any(ok):
        return float(np.min(dist))
    return float(np.min(dist[ok]))


def gaps_at(points, lcfs, R_A, Z_A) -> np.ndarray:
    return np.array([gap_distance(p, lcfs, R_A, Z_A) for p in np.asarray(points, dtype=np.float64)])


def min_wall_distance(lcfs, wall_R, wall_Z) -> tuple[float, int]:
    """Shortest distance from the LCFS samples to the wall polyline, and the segment index."""
    wR = np.asarray(wall_R, dtype=np.float64)
    wZ = np.asarray(wall_Z, dtype=np.float64)
    if lcfs.size == 0 or wR.size < 2:
        return float("nan"), -1
    best = 1.0e30
    seg = -1
    for j in range(wR.size - 1):
        d = _point_segment_distance(lcfs, wR[j], wZ[j], wR[j + 1], wZ[j + 1])
        m = float(np.min(d))
        if m < best:
            best = m
            seg = j
    return best, seg


def _point_segment_distance(pts, x1, y1, x2, y2):
    vx, vy = x2 - x1, y2 - y1
    L2 = vx * vx + vy * vy
    if L2 <= 0.0:
        return np.hypot(pts[:, 0] - x1, pts[:, 1] - y1)
    t = np.clip(((pts[:, 0] - x1) * vx + (pts[:, 1] - y1) * vy) / L2, 0.0, 1.0)
    return np.hypot(pts[:, 0] - (x1 + t * vx), pts[:, 1] - (y1 + t * vy))


def polygon_centroid(points) -> tuple[float, float]:
    """Area centroid of a closed polygon. Vertices are taken in the given order.

    A vanishing area (a repeated point, or a line) falls back to the vertex mean.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 3 or p.shape[1] < 2:
        raise ValueError("a polygon centroid needs at least three (R, Z) vertices")
    x = p[:, 0]
    y = p[:, 1]
    x2 = np.concatenate([x, x[:1]])
    y2 = np.concatenate([y, y[:1]])
    cross = x2[:-1] * y2[1:] - x2[1:] * y2[:-1]
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-12:
        return float(np.mean(x)), float(np.mean(y))
    cx = float(np.sum((x2[:-1] + x2[1:]) * cross) / (6.0 * area))
    cy = float(np.sum((y2[:-1] + y2[1:]) * cross) / (6.0 * area))
    return cx, cy


def current_centre(R, Z, j_phi, mask) -> tuple[float, float]:
    m = np.asarray(mask, dtype=bool)
    w = np.where(m, np.asarray(j_phi, dtype=np.float64), 0.0)
    total = float(np.sum(w))
    if abs(total) < 1e-12:
        return float("nan"), float("nan")
    RR = np.asarray(R, dtype=np.float64)
    ZZ = np.asarray(Z, dtype=np.float64)
    if RR.ndim == 1:
        RR, ZZ = np.meshgrid(RR, ZZ, indexing="ij")
    return float(np.sum(RR * w) / total), float(np.sum(ZZ * w) / total)


def inward_normal_gap(point, normal, psi, R, Z, psi_B, step: float = 0.005, length: float = 2.0) -> float:
    """Distance along ``normal`` from the wall point to the first ψ = ψ_B crossing."""
    p = np.asarray(point, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.hypot(n[0], n[1])), 1e-12)
    prev = _bilinear_grad(psi, R, Z, p[0], p[1])[0]
    s = 0.0
    while s < length:
        s += step
        val = _bilinear_grad(psi, R, Z, p[0] + s * n[0], p[1] + s * n[1])[0]
        if (val - psi_B) * (prev - psi_B) <= 0.0:
            w = 0.0 if val == prev else (psi_B - prev) / (val - prev)
            return float(s - step * (1.0 - w))
        prev = val
    return float("nan")
