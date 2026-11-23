"""Grid geometry primitives used by ``ptoke1`` and the boundary search.

Each function follows the Fortran routine named in its docstring: same
inputs, same outputs, same branch order. Point loops that DINA runs one at a
time are vectorized where the result does not depend on the order.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from cedes.dmod import _nb
except ImportError:  # pragma: no cover
    _nb = None

ERRT = 1.0e-14


def _cell(psi, r, z, dr, dz, xx, zz):
    xx_a = np.asarray(xx)
    if _nb is not None and xx_a.ndim == 1:
        zz_a = np.ascontiguousarray(np.broadcast_to(np.asarray(zz), xx_a.shape), dtype=np.float64)
        xx_c = np.ascontiguousarray(xx_a, dtype=np.float64)
        i0 = np.empty(xx_c.shape[0], dtype=np.int64)
        j0 = np.empty(xx_c.shape[0], dtype=np.int64)
        st = _nb.cell_ij(float(r[0]), float(z[0]), float(dr), float(dz), xx_c, zz_a,
                         int(psi.shape[0]), int(psi.shape[1]), i0, j0)
        if st == _nb.NAN:
            raise ValueError("cannot convert float NaN to integer")
        if st == _nb.OUT_OF_GRID:
            raise FloatingPointError("boxd: point out of grid")
        return i0, j0
    ival = np.floor((1.0 + ERRT) * (1.0 + (xx - r[0]) / dr)).astype(int)
    jval = np.floor((1.0 + ERRT) * (1.0 + (zz - z[0]) / dz)).astype(int)
    nr, nz = psi.shape
    if np.any((ival < 1) | (ival >= nr) | (jval < 1) | (jval >= nz)):
        raise FloatingPointError("boxd: point out of grid")
    return ival - 1, jval - 1


def boxd(psi, r, z, dr, dz, xx, zz):
    """``boxd`` (bispl.f): bicubic Hermite with central-difference slopes.

    ``psi[i, j]`` is ``psi(i+1, j+1)``. Returns ``pdd[6, ...]``: value,
    d/dr, d/dz, d2/drdz, d2/dr2, d2/dz2.
    """
    xx = np.asarray(xx, dtype=float)
    zz = np.asarray(zz, dtype=float)
    if _boxd_nb is not None and xx.ndim == 1 and xx.size > 1:
        i0, j0 = _cell(psi, r, z, dr, dz, xx, zz)
        return _boxd_nb(np.asarray(psi, dtype=np.float64), np.asarray(r, dtype=np.float64), np.asarray(z, dtype=np.float64),
                        float(dr), float(dz), xx, np.broadcast_to(zz, xx.shape).astype(np.float64), i0, j0)
    return boxd_py(psi, r, z, dr, dz, xx, zz)


def boxd_psi_many(psi, r, z, dr, dz, xx, zz):
    """``boxd1(...)[0]`` at each point of the 1-D arrays ``xx``, ``zz`` (bitwise the same values)."""
    xx = np.ascontiguousarray(xx, dtype=np.float64)
    zz = np.ascontiguousarray(np.broadcast_to(zz, xx.shape), dtype=np.float64)
    if _boxd_nb is None:
        return np.array([boxd1(psi, r, z, dr, dz, float(a), float(b))[0] for a, b in zip(xx, zz)])
    i0, j0 = _cell(psi, r, z, dr, dz, xx, zz)
    return _boxd_nb(np.asarray(psi, dtype=np.float64), np.asarray(r, dtype=np.float64),
                    np.asarray(z, dtype=np.float64), float(dr), float(dz), xx, zz, i0, j0)[0]


def boxd_py(psi, r, z, dr, dz, xx, zz):
    xx = np.asarray(xx, dtype=float)
    zz = np.asarray(zz, dtype=float)
    scalar = xx.ndim == 0
    xx = np.atleast_1d(xx)
    zz = np.atleast_1d(zz)
    i0, j0 = _cell(psi, r, z, dr, dz, xx, zz)
    xp = (xx - r[i0]) / dr
    zp = (zz - z[j0]) / dz
    sp = psi[i0, j0]
    vat = np.empty((4, 4) + xx.shape)
    for ii, (di, dj) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        i = i0 + di
        j = j0 + dj
        vat[0, ii] = psi[i, j] - sp
        vat[1, ii] = 0.5 * (psi[i + 1, j] - psi[i - 1, j])
        vat[2, ii] = 0.5 * (psi[i, j + 1] - psi[i, j - 1])
        vat[3, ii] = 0.25 * (psi[i + 1, j + 1] - psi[i - 1, j + 1] - psi[i + 1, j - 1] + psi[i - 1, j - 1])
    f = np.zeros((4, 4) + xx.shape)
    f[1, 0] = vat[1, 0]
    f[0, 1] = vat[2, 0]
    f[1, 1] = vat[3, 0]
    f[0, 2] = 3.0 * vat[0, 1] - 2.0 * f[0, 1] - vat[2, 1]
    f[0, 3] = vat[2, 1] + f[0, 1] - 2.0 * vat[0, 1]
    f[1, 2] = 3.0 * vat[1, 1] - 3.0 * f[1, 0] - vat[3, 1] - 2.0 * f[1, 1]
    f[1, 3] = vat[3, 1] + 2.0 * f[1, 0] - 2.0 * vat[1, 1] + f[1, 1]
    f[2, 0] = 3.0 * vat[0, 2] - 2.0 * f[1, 0] - vat[1, 2]
    f[3, 0] = vat[1, 2] + f[1, 0] - 2.0 * vat[0, 2]
    f[2, 1] = 3.0 * vat[2, 2] - 3.0 * f[0, 1] - vat[3, 2] - 2.0 * f[1, 1]
    f[3, 1] = vat[3, 2] + 2.0 * f[0, 1] - 2.0 * vat[2, 2] + f[1, 1]
    r1 = vat[0, 3] - vat[0, 2] - vat[2, 2] - (f[0, 2] + f[1, 2] + f[0, 3] + f[1, 3])
    r2 = vat[1, 3] - vat[1, 2] - vat[3, 2] - (f[1, 2] + f[1, 3])
    r3 = vat[2, 3] - vat[2, 2] - 2.0 * (f[0, 2] + f[1, 2]) - 3.0 * (f[0, 3] + f[1, 3])
    r4 = vat[3, 3] - vat[3, 2] - 2.0 * f[1, 2] - 3.0 * f[1, 3]
    f[2, 2] = 9.0 * r1 - 3.0 * r2 - 3.0 * r3 + r4
    f[3, 2] = -6.0 * r1 + 3.0 * r2 + 2.0 * r3 - r4
    f[2, 3] = -6.0 * r1 + 2.0 * r2 + 3.0 * r3 - r4
    f[3, 3] = 4.0 * r1 - 2.0 * r2 - 2.0 * r3 + r4
    px = np.stack([np.ones_like(xp), xp, xp * xp, xp ** 3])
    pz = np.stack([np.ones_like(zp), zp, zp * zp, zp ** 3])
    poly = px[:, None] * pz[None, :]
    k = np.arange(4.0)[:, None, None]
    pdd = np.zeros((6,) + xx.shape)
    pdd[0] = np.sum(poly * f, axis=(0, 1)) + sp
    pdd[1] = np.sum(poly[:3] * (k[1:4] * f[1:4]), axis=(0, 1)) / dr
    pdd[4] = np.sum(poly[:2] * (k[1:3] * (k[1:3] + 1.0) * f[2:4]), axis=(0, 1)) / dr / dr
    lz = np.arange(4.0)[None, :, None]
    pdd[2] = np.sum(poly[:, :3] * (lz[:, 1:4] * f[:, 1:4]), axis=(0, 1)) / dz
    pdd[5] = np.sum(poly[:, :2] * (lz[:, 1:3] * (lz[:, 1:3] + 1.0) * f[:, 2:4]), axis=(0, 1)) / dz / dz
    pdd[3] = np.sum(poly[:3, :3] * (k[1:4] * lz[:, 1:4] * f[1:4, 1:4]), axis=(0, 1)) / dr / dz
    return pdd[:, 0] if scalar else pdd


def _raise(status):
    if status == _nb.OUT_OF_GRID:
        raise FloatingPointError("boxd: point out of grid")
    if status == _nb.ZERO_DET:
        raise FloatingPointError("spoint: zero determinant")
    if status == _nb.NAN:
        raise ValueError("cannot convert float NaN to integer")
    if status == _nb.RAY:
        raise RuntimeError("separatrix1: ray ended without a decision")
    raise IndexError("boxd: stencil outside psi")


def boxd1(psi, r, z, dr, dz, xx, zz):
    """Scalar ``boxd`` in plain floats (same arithmetic as :func:`boxd`)."""
    if _nb is not None:
        out = _nb.boxd1(psi, r, z, float(dr), float(dz), float(xx), float(zz))
        if out[0]:
            _raise(out[0])
        return out[1:]
    return boxd1_py(psi, r, z, dr, dz, xx, zz)


def boxd1_py(psi, r, z, dr, dz, xx, zz):
    ival = int((1.0 + ERRT) * (1.0 + (xx - float(r[0])) / dr))
    jval = int((1.0 + ERRT) * (1.0 + (zz - float(z[0])) / dz))
    nr, nz = psi.shape
    if ival < 1 or ival >= nr or jval < 1 or jval >= nz:
        raise FloatingPointError("boxd: point out of grid")
    i0, j0 = ival - 1, jval - 1
    xp = (xx - float(r[i0])) / dr
    zp = (zz - float(z[j0])) / dz
    P = psi[i0 - 1:i0 + 3, j0 - 1:j0 + 3].tolist()
    sp = P[1][1]
    v = []
    for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
        a, b = 1 + di, 1 + dj
        v.append((P[a][b] - sp, 0.5 * (P[a + 1][b] - P[a - 1][b]), 0.5 * (P[a][b + 1] - P[a][b - 1]),
                  0.25 * (P[a + 1][b + 1] - P[a - 1][b + 1] - P[a + 1][b - 1] + P[a - 1][b - 1])))
    f10, f01, f11 = v[0][1], v[0][2], v[0][3]
    f02 = 3.0 * v[1][0] - 2.0 * f01 - v[1][2]
    f03 = v[1][2] + f01 - 2.0 * v[1][0]
    f12 = 3.0 * v[1][1] - 3.0 * f10 - v[1][3] - 2.0 * f11
    f13 = v[1][3] + 2.0 * f10 - 2.0 * v[1][1] + f11
    f20 = 3.0 * v[2][0] - 2.0 * f10 - v[2][1]
    f30 = v[2][1] + f10 - 2.0 * v[2][0]
    f21 = 3.0 * v[2][2] - 3.0 * f01 - v[2][3] - 2.0 * f11
    f31 = v[2][3] + 2.0 * f01 - 2.0 * v[2][2] + f11
    r1 = v[3][0] - v[2][0] - v[2][2] - (f02 + f12 + f03 + f13)
    r2 = v[3][1] - v[2][1] - v[2][3] - (f12 + f13)
    r3 = v[3][2] - v[2][2] - 2.0 * (f02 + f12) - 3.0 * (f03 + f13)
    r4 = v[3][3] - v[2][3] - 2.0 * f12 - 3.0 * f13
    f22 = 9.0 * r1 - 3.0 * r2 - 3.0 * r3 + r4
    f32 = -6.0 * r1 + 3.0 * r2 + 2.0 * r3 - r4
    f23 = -6.0 * r1 + 2.0 * r2 + 3.0 * r3 - r4
    f33 = 4.0 * r1 - 2.0 * r2 - 2.0 * r3 + r4
    F = ((0.0, f01, f02, f03), (f10, f11, f12, f13), (f20, f21, f22, f23), (f30, f31, f32, f33))
    px = (1.0, xp, xp * xp, xp ** 3)
    pz = (1.0, zp, zp * zp, zp ** 3)
    p0 = p1 = p2 = p3 = p4 = p5 = 0.0
    for k in range(4):
        for l in range(4):
            pkl = px[k] * pz[l]
            p0 += pkl * F[k][l]
            if k < 3:
                p1 += pkl * (k + 1) * F[k + 1][l]
            if k < 2:
                p4 += pkl * (k + 1) * (k + 2) * F[k + 2][l]
            if l < 3:
                p2 += pkl * (l + 1) * F[k][l + 1]
            if l < 2:
                p5 += pkl * (l + 1) * (l + 2) * F[k][l + 2]
            if k < 3 and l < 3:
                p3 += pkl * (k + 1) * (l + 1) * F[k + 1][l + 1]
    return (p0 + sp, p1 / dr, p2 / dz, p3 / dr / dz, p4 / dr / dr, p5 / dz / dz)


def boxdl_many(psi, r, z, dr, dz, urr, vrr):
    ri = (urr - r[0]) / dr
    zj = (vrr - z[0]) / dz
    ii = np.trunc(ri).astype(int)
    jj = np.trunc(zj).astype(int)
    tt = ri - ii
    uu = zj - jj
    return ((1.0 - tt) * (1.0 - uu) * psi[ii, jj] + tt * (1.0 - uu) * psi[ii + 1, jj]
            + (1.0 - tt) * uu * psi[ii, jj + 1] + tt * uu * psi[ii + 1, jj + 1])


def boxdl(psi, r, z, dr, dz, urr, vrr):
    """``boxdl`` (ndop_4.f): bilinear value."""
    ri = (urr - r[0]) / dr
    zj = (vrr - z[0]) / dz
    ii = int(ri)
    jj = int(zj)
    tt = ri - ii
    uu = zj - jj
    return ((1.0 - tt) * (1.0 - uu) * psi[ii, jj] + tt * (1.0 - uu) * psi[ii + 1, jj]
            + (1.0 - tt) * uu * psi[ii, jj + 1] + tt * uu * psi[ii + 1, jj + 1])


def spoint(psi, r, z, dr, dz, rw, zw):
    """``spoint`` (oosep_4.f): damped Newton on grad psi = 0.

    Returns ``(r, z, psi, ok)``; ``ok`` is False when the walk leaves the grid
    (DINA then returns ``psi = -1e12``).
    """
    if _nb is not None:
        s, rw, zw, p, ok = _nb.spoint(psi, r, z, float(dr), float(dz), float(rw), float(zw))
        if s:
            _raise(s)
        return rw, zw, p, ok
    return spoint_py(psi, r, z, dr, dz, rw, zw)


def spoint_py(psi, r, z, dr, dz, rw, zw):
    dxy = math.sqrt(dr * dr + dz * dz)
    xe0 = ye0 = 0.0
    nr, nz = psi.shape
    pds = None
    for _ in range(100):
        if rw <= r[1] or rw >= r[nr - 2] or zw <= z[1] or zw >= z[nz - 2]:
            return rw, zw, -1.0e12, False
        pds = boxd1(psi, r, z, dr, dz, rw, zw)
        det = pds[4] * pds[5] - pds[3] * pds[3]
        if abs(det) < 1.0e-15:
            raise FloatingPointError("spoint: zero determinant")
        xe = (-pds[1] * pds[5] + pds[3] * pds[2]) / det
        ye = (-pds[4] * pds[2] + pds[1] * pds[3]) / det
        de = math.sqrt(xe * xe + ye * ye)
        if abs(de) > dxy:
            a = dxy / de
            xe *= a
            ye *= a
        rw = rw + 0.5 * (xe + xe0)
        zw = zw + 0.5 * (ye + ye0)
        xe0, ye0 = xe, ye
        if de < 1.0e-7 * dxy:
            break
    return rw, zw, float(pds[0]), True


def fit(k, x1, x2, x3, x4, y1, y2, y3, y4, x, y):
    """``fit`` (fit.f). ``k=1``: cubic value at ``x``; ``k=2``: root of ``f(x)=y``.

    Returns ``(x, y)``. Compiled with numba when available (:func:`fit_py` is
    the same code in Python).
    """
    if _fit_nb is not None:
        return _fit_nb(int(k), float(x1), float(x2), float(x3), float(x4),
                       float(y1), float(y2), float(y3), float(y4), float(x), float(y))
    return fit_py(k, x1, x2, x3, x4, y1, y2, y3, y4, x, y)


def fit_py(k, x1, x2, x3, x4, y1, y2, y3, y4, x, y):
    c1 = y1 / ((x1 - x2) * (x1 - x3) * (x1 - x4))
    c2 = y2 / ((x2 - x1) * (x2 - x3) * (x2 - x4))
    c3 = y3 / ((x3 - x1) * (x3 - x2) * (x3 - x4))
    c4 = y4 / ((x4 - x1) * (x4 - x2) * (x4 - x3))

    def ev(x):
        d1, d2, d3, d4 = x - x1, x - x2, x - x3, x - x4
        d12, d13, d14, d23, d24, d34 = d1 * d2, d1 * d3, d1 * d4, d2 * d3, d2 * d4, d3 * d4
        f = (c1 * d23 + c2 * d13 + c3 * d12) * d4 + c4 * d12 * d3
        yp = c1 * (d23 + d24 + d34) + c2 * (d13 + d14 + d34) + c3 * (d12 + d14 + d24) + c4 * (d12 + d13 + d23)
        return f, yp

    if k == 1:
        return x, ev(x)[0]
    if not (min(y1, y2, y3, y4) <= y <= max(y1, y2, y3, y4)):
        return 0.0, y
    crit = (abs(y1) + abs(y2) + abs(y3) + abs(y4)) * 1.0e-05
    i = 0
    iturn = 0
    xa = xb = ya = yb = 0.0
    bracket = None
    for xa_, xb_, ya_, yb_ in ((x1, x2, y1, y2), (x2, x3, y2, y3), (x3, x4, y3, y4)):
        if (x - xa_) * (x - xb_) < 0.0:
            bracket = (xa_, xb_, ya_, yb_)
            break
    if bracket is not None and (y - bracket[2]) * (y - bracket[3]) < 0.0:
        xa, xb, ya, yb = bracket
    else:
        for xa_, xb_, ya_, yb_ in ((x2, x3, y2, y3), (x1, x2, y1, y2), (x3, x4, y3, y4)):
            xa, xb, ya, yb = xa_, xb_, ya_, yb_
            x = 0.5 * (xa + xb)
            if (y - ya) * (y - yb) < 0.0:
                break
        else:
            for xv, yv in ((x1, y1), (x2, y2), (x3, y3), (x4, y4)):
                if y == yv:
                    x = xv
                    break
            else:
                return 0.0, y
    for _ in range(100000):
        f, yp = ev(x)
        if abs(f - y) < crit:
            iturn = 1
        if i != 1:
            dydx = (yb - ya) / (xb - xa)
            if not abs(yp - dydx) < 0.2 * abs(yp):
                if (f - y) * (ya - y) < 0.0:
                    xb, yb = x, f
                else:
                    xa, ya = x, f
                x = 0.5 * (xa + xb)
                i = 1
                continue
        if (f - y) * (ya - y) < 0.0:
            xb, yb = x, f
        else:
            xa, ya = x, f
        dydx = (yb - ya) / (xb - xa)
        if abs(yp - dydx) < 0.2 * abs(yp):
            dydx = yp
        if abs(dydx) < 1.0e-8:
            return x, y
        x = x - (f - y) / dydx
        if iturn == 1:
            return x, y
        i = 0
    return x, y


def feeti(psi, x, xp, aval=0.0):
    """``feeti`` (ndop1_new2_400.f): 4-point cubic value at ``xp``; ``aval`` is kept when no interval holds ``xp``."""
    if _feeti_nb is not None:
        return _feeti_nb(np.ascontiguousarray(psi, dtype=np.float64), np.ascontiguousarray(x, dtype=np.float64),
                         float(xp), float(aval))
    return feeti_py(psi, x, xp, aval)


def feeti_py(psi, x, xp, aval=0.0):
    n = len(x)
    n1 = n - 1
    for i in range(1, n1 + 1):
        if (xp - x[i]) * (xp - x[i - 1]) > 0.0:
            continue
        if 1 < i < n1:
            return fit(1, x[i - 2], x[i - 1], x[i], x[i + 1], psi[i - 2], psi[i - 1], psi[i], psi[i + 1], xp, 0.0)[1]
        if i == 1:
            return fit(1, x[0], x[1], x[2], x[3], psi[0], psi[1], psi[2], psi[3], xp, 0.0)[1]
        if i == n1:
            aval = fit(1, x[i - 3], x[i - 2], x[i - 1], x[i], psi[i - 3], psi[i - 2], psi[i - 1], psi[i], xp, 0.0)[1]
    return aval


def linear_many(psi, x, xp):
    """``linear`` (ndop1_new2_400.f) at many points; the last interval holding ``xp`` wins."""
    if _linear_nb is not None:
        xp = np.asarray(xp, float)
        return _linear_nb(np.ascontiguousarray(psi, dtype=np.float64), np.ascontiguousarray(x, dtype=np.float64),
                          np.ascontiguousarray(xp.ravel())).reshape(xp.shape)
    return linear_many_py(psi, x, xp)


def linear_many_py(psi, x, xp):
    psi = np.asarray(psi, float)
    x = np.asarray(x, float)
    xp = np.asarray(xp, float)
    out = np.zeros_like(xp)
    for i in range(len(x) - 1):
        m = ~((xp - x[i + 1]) * (xp - x[i]) > 0.0)
        out = np.where(m, psi[i] + (xp - x[i]) * (psi[i + 1] - psi[i]) / (x[i + 1] - x[i]), out)
    return out


def _test_pr(pts, k_new):
    p = pts[k_new]
    cnt = 0
    for q in pts[:k_new]:
        if math.sqrt((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2) <= 0.01:
            cnt += 1
    return cnt


def fluxcont_points(psi, x, y, aval, dacur):
    """Contour crossings of ``fluxcont`` (ndop_4.f), in DINA's order, before ``sort``."""
    if _fluxcont_nb is not None:
        buf = np.empty((4000, 2))
        k = _fluxcont_nb(np.asarray(psi, dtype=np.float64), np.ascontiguousarray(x, dtype=np.float64),
                         np.ascontiguousarray(y, dtype=np.float64), float(aval), float(dacur), buf)
        if k < 0:
            raise FloatingPointError("fluxcont: more than 4000 points")
        return buf[:k].copy()
    return fluxcont_points_py(psi, x, y, aval, dacur)


def fluxcont_points_py(psi, x, y, aval, dacur):
    n, m = psi.shape
    n1, m1 = n - 1, m - 1
    buf = np.empty((4000, 2))
    cnt_ = [0]
    pts = []

    def add(px, py):
        k = cnt_[0]
        if k:
            d = np.sqrt((buf[:k, 0] - px) ** 2 + (buf[:k, 1] - py) ** 2)
            dup = int(np.count_nonzero(d <= 0.01))
        else:
            dup = 0
        buf[k] = (px, py)
        cnt_[0] = k + 1 - dup

    for j, i in zip(*np.nonzero((psi == aval).T)):
        add(x[i], y[j])
    s = aval - psi
    hz = (s[1:, :] * s[:-1, :] < 0.0)
    for j, i in zip(*np.nonzero(hz.T)):
        i1 = i + 1
        if abs(psi[i, j] - aval) <= dacur * abs(aval):
            add(x[i], y[j])
            continue
        if abs(psi[i + 1, j] - aval) <= dacur * abs(aval):
            add(x[i + 1], y[j])
            continue
        if 1 < i1 < n1:
            xr, _ = fit(2, x[i - 1], x[i], x[i + 1], x[i + 2], psi[i - 1, j], psi[i, j], psi[i + 1, j], psi[i + 2, j], x[i], aval)
            add(xr, y[j])
        if i1 == 1:
            xr, _ = fit(2, x[i], x[i + 1], x[i + 2], x[i + 3], psi[i, j], psi[i + 1, j], psi[i + 2, j], psi[i + 3, j], x[i], aval)
            add(xr, y[j])
        if i1 == n1:
            xr, _ = fit(2, x[i - 2], x[i - 1], x[i], x[i + 1], psi[i - 2, j], psi[i - 1, j], psi[i, j], psi[i + 1, j], x[i], aval)
            add(xr, y[j])
    vt = (s[:, 1:] * s[:, :-1] < 0.0)
    for i, j in zip(*np.nonzero(vt)):
        j1 = j + 1
        if abs(psi[i, j] - aval) <= dacur * abs(aval):
            add(x[i], y[j])
            continue
        if abs(psi[i, j + 1] - aval) <= dacur * abs(aval):
            add(x[i], y[j + 1])
            continue
        if 1 < j1 < m1:
            yr, _ = fit(2, y[j - 1], y[j], y[j + 1], y[j + 2], psi[i, j - 1], psi[i, j], psi[i, j + 1], psi[i, j + 2], y[j], aval)
            add(x[i], yr)
        if j1 == 1:
            yr, _ = fit(2, y[j], y[j + 1], y[j + 2], y[j + 3], psi[i, j], psi[i, j + 1], psi[i, j + 2], psi[i, j + 3], y[j], aval)
            add(x[i], yr)
        if j1 == m1:
            yr, _ = fit(2, y[j - 2], y[j - 1], y[j], y[j + 1], psi[i, j - 2], psi[i, j - 1], psi[i, j], psi[i, j + 1], y[j], aval)
            add(x[i], yr)
    del pts
    return buf[:cnt_[0]].copy()


def _last_argmin(d):
    return len(d) - 1 - int(np.argmin(d[::-1]))


def sort_first_curve(pts, r0, z0, delta0):
    """First curve of ``sort`` (ndop_4.f), closed when its ends are within ``delta0``."""
    if _sort_nb is not None and len(pts):
        out = np.empty((len(pts) + 1, 2))
        k = _sort_nb(np.ascontiguousarray(pts, dtype=np.float64), float(r0), float(z0), float(delta0), out)
        return out[:k].copy()
    return sort_first_curve_py(pts, r0, z0, delta0)


def sort_first_curve_py(pts, r0, z0, delta0):
    k = len(pts)
    used = np.zeros(k, bool)
    d = np.hypot(pts[:, 0] - r0, pts[:, 1] - z0)
    kj = _last_argmin(d)
    cur = []
    while True:
        cur.append(pts[kj].copy())
        used[kj] = True
        if used.all():
            break
        d = np.hypot(pts[:, 0] - cur[-1][0], pts[:, 1] - cur[-1][1])
        d[used] = np.inf
        kj = _last_argmin(d)
        if not d[kj] <= delta0:
            break
    while not used.all():
        d = np.hypot(pts[:, 0] - cur[0][0], pts[:, 1] - cur[0][1])
        d[used] = np.inf
        kj = _last_argmin(d)
        if not d[kj] <= delta0:
            break
        cur.insert(0, pts[kj].copy())
        used[kj] = True
    c = np.array(cur)
    for i in range(1, len(c) - 1):
        v0 = c[i] - c[i - 1]
        v1 = c[i + 1] - c[i]
        if v1[0] * v0[0] + v1[1] * v0[1] < 0.0:
            c[[i - 1, i]] = c[[i, i - 1]]
    if math.hypot(*(c[0] - c[-1])) <= delta0:
        c = np.vstack([c, c[:1]])
    return c


def pomin_pet_r(tetpol, rm, zm, rxb, zxb, ro0_prev):
    """``pomin_pet_r``: ray length to the closed curve at angles ``tetpol``.

    Returns ``(ro0, rxb, zxb)``; the curve comes back in the orientation DINA
    leaves it in.
    """
    pi = math.pi
    vecpro = (rxb[0] - rm) * (zxb[1] - zm) - (zxb[0] - zm) * (rxb[1] - rm)
    if not vecpro > 0:
        rxb = rxb[::-1].copy()
        zxb = zxb[::-1].copy()
    nxb = len(rxb)
    drx = rxb - rm
    dzx = zxb - zm
    with np.errstate(divide="ignore", invalid="ignore"):
        tet = np.arctan(dzx / drx)
    tet = np.where(drx < 0.0, tet + pi, tet)
    roxb = np.sqrt(drx ** 2 + dzx ** 2)
    ntet = len(tetpol)
    ro0 = np.array(ro0_prev, float).copy()
    if _pet_nb is not None:
        _pet_nb(np.ascontiguousarray(tet, dtype=np.float64), roxb, np.ascontiguousarray(tetpol, dtype=np.float64), ro0)
        return ro0, rxb, zxb
    tetxb = np.empty(nxb)
    tetxb[0] = tet[0]
    for ig in range(1, nxb):
        t = tet[ig]
        if t - tetxb[ig - 1] < 0.0:
            t += 2.0 * pi
        tetxb[ig] = t
    cwk = 0.0
    for j in range(1, ntet - 1):
        tp = tetpol[j]
        if tp < tetxb[0]:
            tp += 2.0 * pi
        if tp > tetxb[-1]:
            tp -= 2.0 * pi
        cwk = feeti(roxb, tetxb, tp, cwk)
        ro0[j] = cwk
    ro0[0] = ro0[ntet - 2]
    ro0[ntet - 1] = ro0[1]
    return ro0, rxb, zxb


def sec(x1, x2, y1, y2, u1, u2, v1, v2):
    """``SEC`` (ndop_4.f): intersection of line (x1,y1)-(x2,y2) with (u1,v1)-(u2,v2)."""
    kv = ky = ku = kx = 1
    a1 = b1 = c1 = a2 = b2 = c2 = 0.0
    if abs(v2 - v1) < 1.0e-13:
        a1, b1, c1, kv = 0.0, 1.0, v1, 0
    if abs(u2 - u1) < 1.0e-13:
        a1, b1, c1, ku = 1.0, 0.0, u1, 0
    if abs(y2 - y1) < 1.0e-13:
        a2, b2, c2, ky = 0.0, 1.0, y1, 0
    if abs(x2 - x1) < 1.0e-13:
        a2, b2, c2, kx = 1.0, 0.0, x1, 0
    if ku == 1 and kv == 1:
        a1 = 1.0 / (u2 - u1)
        b1 = -1.0 / (v2 - v1)
        c1 = a1 * u1 + b1 * v1
    if kx == 1 and ky == 1:
        a2 = 1.0 / (x2 - x1)
        b2 = -1.0 / (y2 - y1)
        c2 = a2 * x1 + b2 * y1
    if ku == 0 and kx == 0:
        return 1000.0, 1000.0
    if kv == 0 and ky == 0:
        return 1000.0, 1000.0
    de = a1 * b2 - a2 * b1
    return (c1 * b2 - b1 * c2) / de, (a1 * c2 - c1 * a2) / de


def pomin_m(tet, um, vm, xu, yu, eu):
    """``pomin_m`` (uuu.f): ray length from the axis to the limiter polygon.

    Returns ``(pom, tet)``; DINA overwrites ``tet(1) = tet(2) - tet(3)``.
    """
    tet = np.array(tet, float).copy()
    m = len(tet)
    m1 = m - 1
    tet[0] = tet[1] - tet[2]
    pom = np.full(m, 2.0e5)
    eu_r = 0.1 * eu
    xu = np.asarray(xu, float)
    yu = np.asarray(yu, float)
    ii = np.arange(1, m1)
    if _nb is not None:
        _nb.pomin_m_rows(np.cos(tet[ii]), np.sin(tet[ii]), float(um), float(vm), eu_r,
                         np.ascontiguousarray(xu), np.ascontiguousarray(yu), pom, 1)
        pom[0] = pom[m1 - 1]
        pom[m - 1] = pom[1]
        return pom, tet
    rt = (um + eu_r * np.cos(tet[ii]))[:, None]
    zt = (vm + eu_r * np.sin(tet[ii]))[:, None]
    x1, x2 = xu[1:][None, :], xu[:-1][None, :]
    y1, y2 = yu[1:][None, :], yu[:-1][None, :]
    rr, zz = sec_many(x1, x2, y1, y2, rt, um, zt, vm)
    d1 = np.sqrt((x1 - rr) ** 2 + (y1 - zz) ** 2)
    d2 = np.sqrt((x2 - rr) ** 2 + (y2 - zz) ** 2)
    d3 = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    ok = (rr > 0.0) & (np.abs(d3 - (d1 + d2)) < 0.01)
    e1 = np.sqrt((rt - um) ** 2 + (zt - vm) ** 2)
    e2 = np.sqrt((rr - rt) ** 2 + (zz - zt) ** 2)
    e3 = np.sqrt((rr - um) ** 2 + (zz - vm) ** 2)
    ok &= np.abs(e3 - (e1 + e2)) < 0.01
    ok &= (rr - um) * (rt - um) + (zz - vm) * (zt - vm) > 0.0
    dist = np.where(ok, np.sqrt((rr - um) ** 2 + (zz - vm) ** 2), np.inf)
    pom[ii] = np.minimum(2.0e5, dist.min(axis=1))
    pom[0] = pom[m1 - 1]
    pom[m - 1] = pom[1]
    return pom, tet


def sec_many(x1, x2, y1, y2, u1, u2, v1, v2):
    """:func:`sec` broadcast over arrays."""
    x1, x2, y1, y2, u1, u2, v1, v2 = np.broadcast_arrays(*(np.asarray(a, float) for a in (x1, x2, y1, y2, u1, u2, v1, v2)))
    kv = ~(np.abs(v2 - v1) < 1.0e-13)
    ku = ~(np.abs(u2 - u1) < 1.0e-13)
    ky = ~(np.abs(y2 - y1) < 1.0e-13)
    kx = ~(np.abs(x2 - x1) < 1.0e-13)
    with np.errstate(divide="ignore", invalid="ignore"):
        a1 = np.where(~ku, 1.0, np.where(~kv, 0.0, 1.0 / (u2 - u1)))
        b1 = np.where(~ku, 0.0, np.where(~kv, 1.0, -1.0 / (v2 - v1)))
        c1 = np.where(~ku, u1, np.where(~kv, v1, a1 * u1 + b1 * v1))
        a2 = np.where(~kx, 1.0, np.where(~ky, 0.0, 1.0 / (x2 - x1)))
        b2 = np.where(~kx, 0.0, np.where(~ky, 1.0, -1.0 / (y2 - y1)))
        c2 = np.where(~kx, x1, np.where(~ky, y1, a2 * x1 + b2 * y1))
        de = a1 * b2 - a2 * b1
        x = (c1 * b2 - b1 * c2) / de
        y = (a1 * c2 - c1 * a2) / de
    bad = (~ku & ~kx) | (~kv & ~ky)
    return np.where(bad, 1000.0, x), np.where(bad, 1000.0, y)


def separatrix1(psi, r, z, dr, dz, i1, i2, i3, m, uk, vk, um, vm, pom, sinus, cosin, pocoef, psep):
    """``separatrix1`` (ndop_4.f) with ``boxdl``. Indices are Fortran 1-based.

    Returns ``(psep, rsep, zsep, isep, ksep)``; ``None`` entries mean DINA
    leaves the caller's value untouched.
    """
    if _nb is not None:
        s, found, psep, rsep, zsep, isep, ksep = _nb.separatrix1(
            psi, np.asarray(r, dtype=np.float64), np.asarray(z, dtype=np.float64), float(dr), float(dz),
            int(i1), int(i2), int(i3), np.asarray(uk, dtype=np.float64), np.asarray(vk, dtype=np.float64),
            float(um), float(vm), np.asarray(pom, dtype=np.float64), np.asarray(sinus, dtype=np.float64),
            np.asarray(cosin, dtype=np.float64), float(pocoef), float(psep))
        if s:
            _raise(s)
        if not found:
            return psep, None, None, None, None
        return psep, rsep, zsep, int(isep), int(ksep)
    return separatrix1_py(psi, r, z, dr, dz, i1, i2, i3, m, uk, vk, um, vm, pom, sinus, cosin, pocoef, psep)


def separatrix1_py(psi, r, z, dr, dz, i1, i2, i3, m, uk, vk, um, vm, pom, sinus, cosin, pocoef, psep):
    # Each ray's DINA walk stops at its first psi rise (candidate = the point
    # before it, ksep=1) or at the limiter (candidate = last point, ksep=-1);
    # an earlier psi < p_min only happens if the candidate is < p_min too, so
    # the walk reduces to "accept the candidate if >= p_min", in ray order.
    rays = []
    for i0 in range(i1, i2 + 1):
        i = i0 + i3 - i1
        if i > i2:
            i = i - i2 + 1
        c = i - 1
        po = math.sqrt((uk[c] - um) ** 2 + (vk[c] - vm) ** 2)
        dpo = pocoef
        poi = 0.9 * po
        cs, sn, pm = float(cosin[c]), float(sinus[c]), float(pom[c])
        nstep = max(int((pm - poi) / dpo) + 3, 2)
        seq = np.cumsum(np.concatenate([[poi - dpo], np.full(nstep, dpo)]))[1:]
        hit = np.nonzero(seq >= pm)[0]
        if hit.size:
            seq = seq[:hit[0] + 1]
            seq[-1] = pm
        rays.append((i, um + seq * cs, vm + seq * sn, bool(hit.size)))
    res_all = np.concatenate([a[1] for a in rays])
    zes_all = np.concatenate([a[2] for a in rays])
    ps_all = boxdl_many(psi, r, z, dr, dz, res_all, zes_all)
    p_min = psep
    rsep = zsep = isep = ksep = None
    o = 0
    for i, res, zes, at_lim in rays:
        n = res.size
        pss = ps_all[o:o + n]
        o += n
        stop = pss[1:] >= pss[:-1]
        if at_lim and n > 1:
            stop[-1] = pss[-1] > pss[-2]
        rise = np.nonzero(stop)[0]
        if rise.size:
            k = int(rise[0]) + 1
            v, re0, ze0, ks = float(pss[k - 1]), float(res[k - 1]), float(zes[k - 1]), 1
        elif at_lim:
            v, re0, ze0, ks = float(pss[-1]), float(res[-1]), float(zes[-1]), -1
        else:
            if float(pss[-1]) >= p_min:
                raise RuntimeError("separatrix1: ray ended without a decision")
            continue
        if v >= p_min:
            p_min, rsep, zsep, isep, ksep, psep = v, re0, ze0, i, ks, v
    return psep, rsep, zsep, isep, ksep


# ---------------------------------------------------------------- numba kernels
def _fit_kernel(k, x1, x2, x3, x4, y1, y2, y3, y4, x, y):
    c1 = y1 / ((x1 - x2) * (x1 - x3) * (x1 - x4))
    c2 = y2 / ((x2 - x1) * (x2 - x3) * (x2 - x4))
    c3 = y3 / ((x3 - x1) * (x3 - x2) * (x3 - x4))
    c4 = y4 / ((x4 - x1) * (x4 - x2) * (x4 - x3))
    if k == 1:
        d1, d2, d3, d4 = x - x1, x - x2, x - x3, x - x4
        d12, d13, d23 = d1 * d2, d1 * d3, d2 * d3
        return x, (c1 * d23 + c2 * d13 + c3 * d12) * d4 + c4 * d12 * d3
    ymin = min(min(y1, y2), min(y3, y4))
    ymax = max(max(y1, y2), max(y3, y4))
    if not (ymin <= y <= ymax):
        return 0.0, y
    crit = (abs(y1) + abs(y2) + abs(y3) + abs(y4)) * 1.0e-05
    i = 0
    iturn = 0
    xa = xb = ya = yb = 0.0
    found = False
    if (x - x1) * (x - x2) < 0.0:
        xa, xb, ya, yb, found = x1, x2, y1, y2, True
    elif (x - x2) * (x - x3) < 0.0:
        xa, xb, ya, yb, found = x2, x3, y2, y3, True
    elif (x - x3) * (x - x4) < 0.0:
        xa, xb, ya, yb, found = x3, x4, y3, y4, True
    if not (found and (y - ya) * (y - yb) < 0.0):
        ok = False
        for q in range(3):
            if q == 0:
                xa, xb, ya, yb = x2, x3, y2, y3
            elif q == 1:
                xa, xb, ya, yb = x1, x2, y1, y2
            else:
                xa, xb, ya, yb = x3, x4, y3, y4
            x = 0.5 * (xa + xb)
            if (y - ya) * (y - yb) < 0.0:
                ok = True
                break
        if not ok:
            if y == y1:
                x = x1
            elif y == y2:
                x = x2
            elif y == y3:
                x = x3
            elif y == y4:
                x = x4
            else:
                return 0.0, y
    for _ in range(100000):
        d1, d2, d3, d4 = x - x1, x - x2, x - x3, x - x4
        d12, d13, d14, d23, d24, d34 = d1 * d2, d1 * d3, d1 * d4, d2 * d3, d2 * d4, d3 * d4
        f = (c1 * d23 + c2 * d13 + c3 * d12) * d4 + c4 * d12 * d3
        yp = c1 * (d23 + d24 + d34) + c2 * (d13 + d14 + d34) + c3 * (d12 + d14 + d24) + c4 * (d12 + d13 + d23)
        if abs(f - y) < crit:
            iturn = 1
        if i != 1:
            dydx = (yb - ya) / (xb - xa)
            if not abs(yp - dydx) < 0.2 * abs(yp):
                if (f - y) * (ya - y) < 0.0:
                    xb, yb = x, f
                else:
                    xa, ya = x, f
                x = 0.5 * (xa + xb)
                i = 1
                continue
        if (f - y) * (ya - y) < 0.0:
            xb, yb = x, f
        else:
            xa, ya = x, f
        dydx = (yb - ya) / (xb - xa)
        if abs(yp - dydx) < 0.2 * abs(yp):
            dydx = yp
        if abs(dydx) < 1.0e-8:
            return x, y
        x = x - (f - y) / dydx
        if iturn == 1:
            return x, y
        i = 0
    return x, y


def _feeti_kernel(psi, x, xp, aval):
    n = x.shape[0]
    n1 = n - 1
    for i in range(1, n1 + 1):
        if (xp - x[i]) * (xp - x[i - 1]) > 0.0:
            continue
        if 1 < i < n1:
            return _fit_nb(1, x[i - 2], x[i - 1], x[i], x[i + 1], psi[i - 2], psi[i - 1], psi[i], psi[i + 1], xp, 0.0)[1]
        if i == 1:
            return _fit_nb(1, x[0], x[1], x[2], x[3], psi[0], psi[1], psi[2], psi[3], xp, 0.0)[1]
        if i == n1:
            aval = _fit_nb(1, x[i - 3], x[i - 2], x[i - 1], x[i], psi[i - 3], psi[i - 2], psi[i - 1], psi[i], xp, 0.0)[1]
    return aval


def _boxd_kernel(psi, r, z, dr, dz, xx, zz, i0a, j0a):
    npt = xx.shape[0]
    pdd = np.zeros((6, npt))
    vat = np.empty((4, 4))
    f = np.zeros((4, 4))
    px = np.empty(4)
    pz = np.empty(4)
    for n in range(npt):
        i0 = i0a[n]
        j0 = j0a[n]
        xp = (xx[n] - r[i0]) / dr
        zp = (zz[n] - z[j0]) / dz
        sp = psi[i0, j0]
        for ii in range(4):
            i = i0 + ii // 2
            j = j0 + ii % 2
            vat[0, ii] = psi[i, j] - sp
            vat[1, ii] = 0.5 * (psi[i + 1, j] - psi[i - 1, j])
            vat[2, ii] = 0.5 * (psi[i, j + 1] - psi[i, j - 1])
            vat[3, ii] = 0.25 * (psi[i + 1, j + 1] - psi[i - 1, j + 1] - psi[i + 1, j - 1] + psi[i - 1, j - 1])
        f[0, 0] = 0.0
        f[1, 0] = vat[1, 0]
        f[0, 1] = vat[2, 0]
        f[1, 1] = vat[3, 0]
        f[0, 2] = 3.0 * vat[0, 1] - 2.0 * f[0, 1] - vat[2, 1]
        f[0, 3] = vat[2, 1] + f[0, 1] - 2.0 * vat[0, 1]
        f[1, 2] = 3.0 * vat[1, 1] - 3.0 * f[1, 0] - vat[3, 1] - 2.0 * f[1, 1]
        f[1, 3] = vat[3, 1] + 2.0 * f[1, 0] - 2.0 * vat[1, 1] + f[1, 1]
        f[2, 0] = 3.0 * vat[0, 2] - 2.0 * f[1, 0] - vat[1, 2]
        f[3, 0] = vat[1, 2] + f[1, 0] - 2.0 * vat[0, 2]
        f[2, 1] = 3.0 * vat[2, 2] - 3.0 * f[0, 1] - vat[3, 2] - 2.0 * f[1, 1]
        f[3, 1] = vat[3, 2] + 2.0 * f[0, 1] - 2.0 * vat[2, 2] + f[1, 1]
        r1 = vat[0, 3] - vat[0, 2] - vat[2, 2] - (f[0, 2] + f[1, 2] + f[0, 3] + f[1, 3])
        r2 = vat[1, 3] - vat[1, 2] - vat[3, 2] - (f[1, 2] + f[1, 3])
        r3 = vat[2, 3] - vat[2, 2] - 2.0 * (f[0, 2] + f[1, 2]) - 3.0 * (f[0, 3] + f[1, 3])
        r4 = vat[3, 3] - vat[3, 2] - 2.0 * f[1, 2] - 3.0 * f[1, 3]
        f[2, 2] = 9.0 * r1 - 3.0 * r2 - 3.0 * r3 + r4
        f[3, 2] = -6.0 * r1 + 3.0 * r2 + 2.0 * r3 - r4
        f[2, 3] = -6.0 * r1 + 2.0 * r2 + 3.0 * r3 - r4
        f[3, 3] = 4.0 * r1 - 2.0 * r2 - 2.0 * r3 + r4
        px[0] = 1.0
        px[1] = xp
        px[2] = xp * xp
        px[3] = math.pow(xp, 3.0)
        pz[0] = 1.0
        pz[1] = zp
        pz[2] = zp * zp
        pz[3] = math.pow(zp, 3.0)
        a0 = px[0] * pz[0] * f[0, 0]
        first = True
        for k in range(4):
            for l in range(4):
                if first:
                    first = False
                    continue
                a0 += (px[k] * pz[l]) * f[k, l]
        a1 = (px[0] * pz[0]) * (1.0 * f[1, 0])
        first = True
        for k in range(3):
            for l in range(4):
                if first:
                    first = False
                    continue
                a1 += (px[k] * pz[l]) * ((k + 1.0) * f[k + 1, l])
        a4 = (px[0] * pz[0]) * (2.0 * f[2, 0])
        first = True
        for k in range(2):
            ck = (k + 1.0) * (k + 2.0)
            for l in range(4):
                if first:
                    first = False
                    continue
                a4 += (px[k] * pz[l]) * (ck * f[k + 2, l])
        a2 = (px[0] * pz[0]) * (1.0 * f[0, 1])
        first = True
        for k in range(4):
            for l in range(3):
                if first:
                    first = False
                    continue
                a2 += (px[k] * pz[l]) * ((l + 1.0) * f[k, l + 1])
        a5 = (px[0] * pz[0]) * (2.0 * f[0, 2])
        first = True
        for k in range(4):
            for l in range(2):
                if first:
                    first = False
                    continue
                a5 += (px[k] * pz[l]) * (((l + 1.0) * (l + 2.0)) * f[k, l + 2])
        a3 = (px[0] * pz[0]) * (1.0 * f[1, 1])
        first = True
        for k in range(3):
            for l in range(3):
                if first:
                    first = False
                    continue
                a3 += (px[k] * pz[l]) * (((k + 1.0) * (l + 1.0)) * f[k + 1, l + 1])
        pdd[0, n] = a0 + sp
        pdd[1, n] = a1 / dr
        pdd[4, n] = a4 / dr / dr
        pdd[2, n] = a2 / dz
        pdd[5, n] = a5 / dz / dz
        pdd[3, n] = a3 / dr / dz
    return pdd


def _linear_kernel(psi, x, xp):
    out = np.zeros(xp.shape[0])
    for k in range(xp.shape[0]):
        v = xp[k]
        for i in range(x.shape[0] - 1):
            if not ((v - x[i + 1]) * (v - x[i]) > 0.0):
                out[k] = psi[i] + (v - x[i]) * (psi[i + 1] - psi[i]) / (x[i + 1] - x[i])
    return out


def _fc_add(buf, cnt, px, py):
    dup = 0
    for q in range(cnt):
        if math.sqrt((buf[q, 0] - px) ** 2 + (buf[q, 1] - py) ** 2) <= 0.01:
            dup += 1
    buf[cnt, 0] = px
    buf[cnt, 1] = py
    return cnt + 1 - dup


def _fluxcont_kernel(psi, x, y, aval, dacur, buf):
    n, m = psi.shape
    n1, m1 = n - 1, m - 1
    cap = buf.shape[0] - 1
    cnt = 0
    # Duplicate test is unchanged (``sqrt((dx)**2+(dy)**2) <= 0.01``).
    # A point within 0.01 of the new one sits in the 3x3 of buckets of width
    # 0.01. Dropped slots (the prefix shrinks when ``dup > 0``) stay out
    # because their index is no longer ``< cnt``, and a later overwrite bumps
    # ``ver`` so the stale node does not match.
    H = 0.01
    span = buf.shape[0]
    ver = np.zeros(span, np.int32)
    node_slot = np.empty(span, np.int32)
    node_ver = np.empty(span, np.int32)
    node_next = np.empty(span, np.int64)
    nnode = np.zeros(1, np.int64)
    head = numba.typed.Dict.empty(key_type=numba.types.int64, value_type=numba.types.int64)

    def add(cnt, px, py):
        dup = 0
        finite = px == px and py == py
        ix = 0
        iy = 0
        if finite:
            ix = int(math.floor(px / H))
            iy = int(math.floor(py / H))
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    kk = np.int64(ix + dx) * np.int64(1000003) + np.int64(iy + dy)
                    if kk not in head:
                        continue
                    node = head[kk]
                    while node != np.int64(-1):
                        sl = node_slot[node]
                        if node_ver[node] == ver[sl] and sl < cnt:
                            if math.sqrt((buf[sl, 0] - px) ** 2 + (buf[sl, 1] - py) ** 2) <= 0.01:
                                dup += 1
                        node = node_next[node]
        else:
            for q in range(cnt):
                if math.sqrt((buf[q, 0] - px) ** 2 + (buf[q, 1] - py) ** 2) <= 0.01:
                    dup += 1
        buf[cnt, 0] = px
        buf[cnt, 1] = py
        ver[cnt] = ver[cnt] + 1
        if dup == 0 and finite:
            node = nnode[0]
            nnode[0] = node + 1
            node_slot[node] = cnt
            node_ver[node] = ver[cnt]
            kk = np.int64(ix) * np.int64(1000003) + np.int64(iy)
            if kk in head:
                node_next[node] = head[kk]
            else:
                node_next[node] = np.int64(-1)
            head[kk] = node
        return cnt + 1 - dup

    for j in range(m):
        for i in range(n):
            if psi[i, j] == aval:
                if cnt >= cap:
                    return -1
                cnt = add(cnt, x[i], y[j])
    tol = dacur * abs(aval)
    for j in range(m):
        for i in range(n - 1):
            if not ((aval - psi[i + 1, j]) * (aval - psi[i, j]) < 0.0):
                continue
            if cnt >= cap:
                return -1
            i1 = i + 1
            if abs(psi[i, j] - aval) <= tol:
                cnt = add(cnt, x[i], y[j])
                continue
            if abs(psi[i + 1, j] - aval) <= tol:
                cnt = add(cnt, x[i + 1], y[j])
                continue
            if 1 < i1 < n1:
                xr = _fit_nb(2, x[i - 1], x[i], x[i + 1], x[i + 2], psi[i - 1, j], psi[i, j], psi[i + 1, j], psi[i + 2, j], x[i], aval)[0]
                cnt = add(cnt, xr, y[j])
            if i1 == 1:
                xr = _fit_nb(2, x[i], x[i + 1], x[i + 2], x[i + 3], psi[i, j], psi[i + 1, j], psi[i + 2, j], psi[i + 3, j], x[i], aval)[0]
                cnt = add(cnt, xr, y[j])
            if i1 == n1:
                xr = _fit_nb(2, x[i - 2], x[i - 1], x[i], x[i + 1], psi[i - 2, j], psi[i - 1, j], psi[i, j], psi[i + 1, j], x[i], aval)[0]
                cnt = add(cnt, xr, y[j])
    for i in range(n):
        for j in range(m - 1):
            if not ((aval - psi[i, j + 1]) * (aval - psi[i, j]) < 0.0):
                continue
            if cnt >= cap:
                return -1
            j1 = j + 1
            if abs(psi[i, j] - aval) <= tol:
                cnt = add(cnt, x[i], y[j])
                continue
            if abs(psi[i, j + 1] - aval) <= tol:
                cnt = add(cnt, x[i], y[j + 1])
                continue
            if 1 < j1 < m1:
                yr = _fit_nb(2, y[j - 1], y[j], y[j + 1], y[j + 2], psi[i, j - 1], psi[i, j], psi[i, j + 1], psi[i, j + 2], y[j], aval)[0]
                cnt = add(cnt, x[i], yr)
            if j1 == 1:
                yr = _fit_nb(2, y[j], y[j + 1], y[j + 2], y[j + 3], psi[i, j], psi[i, j + 1], psi[i, j + 2], psi[i, j + 3], y[j], aval)[0]
                cnt = add(cnt, x[i], yr)
            if j1 == m1:
                yr = _fit_nb(2, y[j - 2], y[j - 1], y[j], y[j + 1], psi[i, j - 2], psi[i, j - 1], psi[i, j], psi[i, j + 1], y[j], aval)[0]
                cnt = add(cnt, x[i], yr)
    return cnt


def _nearest_last(pts, used, px, py):
    best = np.inf
    kb = -1
    for q in range(pts.shape[0]):
        if used[q]:
            dq = np.inf
        else:
            dq = math.hypot(pts[q, 0] - px, pts[q, 1] - py)
        if dq <= best:
            best = dq
            kb = q
    return kb, best


def _sort_kernel(pts, r0, z0, delta0, out):
    k = pts.shape[0]
    used = np.zeros(k, np.bool_)
    best = np.inf
    kj = 0
    for q in range(k):
        dq = math.hypot(pts[q, 0] - r0, pts[q, 1] - z0)
        if dq <= best:
            best = dq
            kj = q
    cur = np.empty((k, 2))
    head = k
    tail = k
    buf = np.empty((2 * k + 1, 2))
    buf[tail, 0] = pts[kj, 0]
    buf[tail, 1] = pts[kj, 1]
    tail += 1
    used[kj] = True
    nused = 1
    # The next point is the global nearest unused point, and it is kept only
    # when that distance is <= delta0, so it lies in the 3x3 of buckets of
    # width delta0. Equal distances keep the greater index, matching a
    # forward scan that updates on ``<=``. NaN or a non-positive delta0
    # falls back to that scan.
    h = delta0
    finite = h > 0.0
    minx = np.inf
    maxx = -np.inf
    miny = np.inf
    maxy = -np.inf
    if finite:
        for q in range(k):
            x = pts[q, 0]
            y = pts[q, 1]
            if not (x == x and y == y):
                finite = False
                break
            if x < minx:
                minx = x
            if x > maxx:
                maxx = x
            if y < miny:
                miny = y
            if y > maxy:
                maxy = y
    nx = 0
    ny = 0
    offs = np.zeros(1, np.int32)
    slots = np.zeros(1, np.int32)
    bof = np.zeros(k, np.int32)
    if finite:
        nx = int(math.floor((maxx - minx) / h)) + 1
        ny = int(math.floor((maxy - miny) / h)) + 1
        if nx > 4000 or ny > 4000 or nx * ny > 2000000:
            finite = False
    if finite:
        nb = nx * ny
        counts = np.zeros(nb, np.int32)
        for q in range(k):
            if q == kj:
                bof[q] = -1
                continue
            ix = int(math.floor((pts[q, 0] - minx) / h))
            iy = int(math.floor((pts[q, 1] - miny) / h))
            if ix < 0:
                ix = 0
            if iy < 0:
                iy = 0
            if ix >= nx:
                ix = nx - 1
            if iy >= ny:
                iy = ny - 1
            b = ix + iy * nx
            bof[q] = b
            counts[b] += 1
        offs = np.empty(nb + 1, np.int32)
        offs[0] = 0
        for b in range(nb):
            offs[b + 1] = offs[b] + counts[b]
        slots = np.empty(offs[nb], np.int32)
        fill = offs.copy()
        for q in range(k):
            if q == kj:
                continue
            b = bof[q]
            p = fill[b]
            slots[p] = q
            fill[b] = p + 1

    def _take(px, py):
        best = np.inf
        kb = -1
        if finite:
            ix = int(math.floor((px - minx) / h))
            iy = int(math.floor((py - miny) / h))
            for dx in range(-1, 2):
                i2 = ix + dx
                if i2 < 0 or i2 >= nx:
                    continue
                for dy in range(-1, 2):
                    j2 = iy + dy
                    if j2 < 0 or j2 >= ny:
                        continue
                    b = i2 + j2 * nx
                    for t in range(offs[b], offs[b + 1]):
                        q = slots[t]
                        if q < 0:
                            continue
                        dq = math.hypot(pts[q, 0] - px, pts[q, 1] - py)
                        if dq < best or (dq == best and q > kb):
                            best = dq
                            kb = q
            return kb, best
        for q in range(k):
            if used[q]:
                dq = np.inf
            else:
                dq = math.hypot(pts[q, 0] - px, pts[q, 1] - py)
            if dq <= best:
                best = dq
                kb = q
        return kb, best

    def _drop(q):
        if not finite:
            return
        b = bof[q]
        if b < 0:
            return
        for t in range(offs[b], offs[b + 1]):
            if slots[t] == q:
                slots[t] = -1
                return

    while nused < k:
        kj, dmin = _take(buf[tail - 1, 0], buf[tail - 1, 1])
        if not dmin <= delta0:
            break
        buf[tail, 0] = pts[kj, 0]
        buf[tail, 1] = pts[kj, 1]
        tail += 1
        used[kj] = True
        _drop(kj)
        nused += 1
    while nused < k:
        kj, dmin = _take(buf[head, 0], buf[head, 1])
        if not dmin <= delta0:
            break
        head -= 1
        buf[head, 0] = pts[kj, 0]
        buf[head, 1] = pts[kj, 1]
        used[kj] = True
        _drop(kj)
        nused += 1
    nc = tail - head
    for q in range(nc):
        cur[q, 0] = buf[head + q, 0]
        cur[q, 1] = buf[head + q, 1]
    for i in range(1, nc - 1):
        v00 = cur[i, 0] - cur[i - 1, 0]
        v01 = cur[i, 1] - cur[i - 1, 1]
        v10 = cur[i + 1, 0] - cur[i, 0]
        v11 = cur[i + 1, 1] - cur[i, 1]
        if v10 * v00 + v11 * v01 < 0.0:
            a0, a1 = cur[i - 1, 0], cur[i - 1, 1]
            cur[i - 1, 0], cur[i - 1, 1] = cur[i, 0], cur[i, 1]
            cur[i, 0], cur[i, 1] = a0, a1
    for q in range(nc):
        out[q, 0] = cur[q, 0]
        out[q, 1] = cur[q, 1]
    if math.hypot(cur[0, 0] - cur[nc - 1, 0], cur[0, 1] - cur[nc - 1, 1]) <= delta0:
        out[nc, 0] = cur[0, 0]
        out[nc, 1] = cur[0, 1]
        nc += 1
    return nc


try:
    import numba

    _fit_nb = numba.njit(cache=True)(_fit_kernel)
    _feeti_nb = numba.njit(cache=True)(_feeti_kernel)
    _linear_nb = numba.njit(cache=True)(_linear_kernel)
    _boxd_nb = numba.njit(cache=True)(_boxd_kernel)
    _fc_add = numba.njit(cache=True)(_fc_add)
    _fluxcont_nb = numba.njit(cache=True)(_fluxcont_kernel)
    _nearest_last = numba.njit(cache=True)(_nearest_last)
    _sort_nb = numba.njit(cache=True)(_sort_kernel)

    @numba.njit(cache=True)
    def _pet_nb(tet, roxb, tetpol, ro0):
        pi = math.pi
        nxb = tet.size
        tetxb = np.empty(nxb)
        tetxb[0] = tet[0]
        for ig in range(1, nxb):
            t = tet[ig]
            if t - tetxb[ig - 1] < 0.0:
                t += 2.0 * pi
            tetxb[ig] = t
        ntet = tetpol.size
        cwk = 0.0
        for j in range(1, ntet - 1):
            tp = tetpol[j]
            if tp < tetxb[0]:
                tp += 2.0 * pi
            if tp > tetxb[nxb - 1]:
                tp -= 2.0 * pi
            cwk = _feeti_nb(roxb, tetxb, tp, cwk)
            ro0[j] = cwk
        ro0[0] = ro0[ntet - 2]
        ro0[ntet - 1] = ro0[1]
except ImportError:  # pragma: no cover
    _fit_nb = _feeti_nb = _linear_nb = _fluxcont_nb = _sort_nb = _boxd_nb = _pet_nb = None
