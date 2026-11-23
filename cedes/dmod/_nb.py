"""numba kernels for dmod hot loops.

Each kernel keeps the floating-point operations of the numpy/Python code it
replaces in the same order (no ``fastmath``). A Python-scalar ``x ** p``
is C ``pow`` and is called here through ``_cpow`` (libm through ctypes, which
LLVM cannot rewrite); a numpy ``a ** 2`` is ``a * a``. numpy transcendental
ufuncs (``np.cos``, ``np.arctan``, ...) stay outside the kernels: their
results can differ from libm's.

Kernels return a status code instead of raising; the Python wrappers raise
the original exception.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math

import numba as nb
import numpy as np

_libm = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
_cpow = _libm.pow
_cpow.argtypes = [ctypes.c_double, ctypes.c_double]
_cpow.restype = ctypes.c_double
_clog10 = _libm.log10
_clog10.argtypes = [ctypes.c_double]
_clog10.restype = ctypes.c_double

ERRT = 1.0e-14
OK, OUT_OF_GRID, ZERO_DET, INDEX, NAN, RAY = 0, 1, 2, 3, 4, 5


@nb.njit(cache=True)
def _argmin_dist_full(rb, zb, rl, zl):
    """Full scan: first strict minimum of the flattened distance, NaN returned where it is met."""
    best = math.inf
    kbest = 0
    nl = rl.size
    for i in range(rb.size):
        for j in range(nl):
            dr = rb[i] - rl[j]
            dz = zb[i] - zl[j]
            d = math.sqrt(dr * dr + dz * dz)
            if d < best:
                best = d
                kbest = i * nl + j
            elif d != d:
                return i * nl + j, d
    if rb.size * nl == 0:
        return 0, np.nan
    return kbest, best


@nb.njit(cache=True)
def argmin_dist(rb, zb, rl, zl):
    """``np.argmin`` of the point-to-limiter distance.

    Limiter points are blocked by 32. The distance to a block's bounding box is a
    strict lower bound, so a block whose bound is already >= the current minimum
    cannot contain a new strict minimum and is skipped. The scan order and the
    first-minimum rule are unchanged. NaN inputs take the full scan.
    """
    nb_b = rb.size
    nl = rl.size
    if nb_b * nl == 0:
        return 0, np.nan
    for i in range(nb_b):
        if rb[i] != rb[i] or zb[i] != zb[i]:
            return _argmin_dist_full(rb, zb, rl, zl)
    for j in range(nl):
        if rl[j] != rl[j] or zl[j] != zl[j]:
            return _argmin_dist_full(rb, zb, rl, zl)
    bs = 32
    nblk = (nl + bs - 1) // bs
    r0 = np.empty(nblk)
    r1 = np.empty(nblk)
    z0 = np.empty(nblk)
    z1 = np.empty(nblk)
    for b in range(nblk):
        j0 = b * bs
        j1 = j0 + bs
        if j1 > nl:
            j1 = nl
        lo_r = rl[j0]
        hi_r = rl[j0]
        lo_z = zl[j0]
        hi_z = zl[j0]
        for j in range(j0 + 1, j1):
            v = rl[j]
            if v < lo_r:
                lo_r = v
            if v > hi_r:
                hi_r = v
            v = zl[j]
            if v < lo_z:
                lo_z = v
            if v > hi_z:
                hi_z = v
        r0[b] = lo_r
        r1[b] = hi_r
        z0[b] = lo_z
        z1[b] = hi_z
    best = math.inf
    kbest = 0
    for i in range(nb_b):
        ri = rb[i]
        zi = zb[i]
        for b in range(nblk):
            er = r0[b] - ri
            if er < 0.0:
                er = 0.0
            tmp = ri - r1[b]
            if tmp > er:
                er = tmp
            ez = z0[b] - zi
            if ez < 0.0:
                ez = 0.0
            tmp = zi - z1[b]
            if tmp > ez:
                ez = tmp
            ell = math.sqrt(er * er + ez * ez)
            if not ell < best:
                continue
            j0 = b * bs
            j1 = j0 + bs
            if j1 > nl:
                j1 = nl
            for j in range(j0, j1):
                dr = ri - rl[j]
                dz = zi - zl[j]
                d = math.sqrt(dr * dr + dz * dz)
                if d < best:
                    best = d
                    kbest = i * nl + j
                elif d != d:
                    return i * nl + j, d
    return kbest, best


@nb.njit(cache=True)
def _bicoef(psi, i0, j0, F):
    """4x4 bicubic coefficients of ``boxd1`` at cell ``(i0, j0)``. Returns ``psi[i0, j0]``."""
    sp = psi[i0, j0]
    v = np.empty((4, 4))
    for q in range(4):
        a = i0 + q // 2
        b = j0 + q % 2
        v[q, 0] = psi[a, b] - sp
        v[q, 1] = 0.5 * (psi[a + 1, b] - psi[a - 1, b])
        v[q, 2] = 0.5 * (psi[a, b + 1] - psi[a, b - 1])
        v[q, 3] = 0.25 * (psi[a + 1, b + 1] - psi[a - 1, b + 1] - psi[a + 1, b - 1] + psi[a - 1, b - 1])
    f10, f01, f11 = v[0, 1], v[0, 2], v[0, 3]
    f02 = 3.0 * v[1, 0] - 2.0 * f01 - v[1, 2]
    f03 = v[1, 2] + f01 - 2.0 * v[1, 0]
    f12 = 3.0 * v[1, 1] - 3.0 * f10 - v[1, 3] - 2.0 * f11
    f13 = v[1, 3] + 2.0 * f10 - 2.0 * v[1, 1] + f11
    f20 = 3.0 * v[2, 0] - 2.0 * f10 - v[2, 1]
    f30 = v[2, 1] + f10 - 2.0 * v[2, 0]
    f21 = 3.0 * v[2, 2] - 3.0 * f01 - v[2, 3] - 2.0 * f11
    f31 = v[2, 3] + 2.0 * f01 - 2.0 * v[2, 2] + f11
    r1 = v[3, 0] - v[2, 0] - v[2, 2] - (f02 + f12 + f03 + f13)
    r2 = v[3, 1] - v[2, 1] - v[2, 3] - (f12 + f13)
    r3 = v[3, 2] - v[2, 2] - 2.0 * (f02 + f12) - 3.0 * (f03 + f13)
    r4 = v[3, 3] - v[2, 3] - 2.0 * f12 - 3.0 * f13
    F[0, 0] = 0.0
    F[0, 1] = f01
    F[0, 2] = f02
    F[0, 3] = f03
    F[1, 0] = f10
    F[1, 1] = f11
    F[1, 2] = f12
    F[1, 3] = f13
    F[2, 0] = f20
    F[2, 1] = f21
    F[2, 2] = 9.0 * r1 - 3.0 * r2 - 3.0 * r3 + r4
    F[2, 3] = -6.0 * r1 + 2.0 * r2 + 3.0 * r3 - r4
    F[3, 0] = f30
    F[3, 1] = f31
    F[3, 2] = -6.0 * r1 + 3.0 * r2 + 2.0 * r3 - r4
    F[3, 3] = 4.0 * r1 - 2.0 * r2 - 2.0 * r3 + r4
    return sp


@nb.njit(cache=True)
def boxd1(psi, r, z, dr, dz, xx, zz):
    """``geom.boxd1``: returns ``(status, p0, ..., p5)``."""
    a_i = (1.0 + ERRT) * (1.0 + (xx - r[0]) / dr)
    a_j = (1.0 + ERRT) * (1.0 + (zz - z[0]) / dz)
    nr, nz = psi.shape
    if a_i != a_i or a_j != a_j:
        return NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if not (abs(a_i) < 9.0e18 and abs(a_j) < 9.0e18):
        return OUT_OF_GRID, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ival = int(a_i)
    jval = int(a_j)
    if ival < 1 or ival >= nr or jval < 1 or jval >= nz:
        return OUT_OF_GRID, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    i0, j0 = ival - 1, jval - 1
    if i0 < 1 or j0 < 1 or i0 + 2 >= nr or j0 + 2 >= nz:
        return INDEX, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    xp = (xx - r[i0]) / dr
    zp = (zz - z[j0]) / dz
    F = np.empty((4, 4))
    sp = _bicoef(psi, i0, j0, F)
    px = np.empty(4)
    pz = np.empty(4)
    px[0] = 1.0
    px[1] = xp
    px[2] = xp * xp
    px[3] = _cpow(xp, 3.0)
    pz[0] = 1.0
    pz[1] = zp
    pz[2] = zp * zp
    pz[3] = _cpow(zp, 3.0)
    p0 = p1 = p2 = p3 = p4 = p5 = 0.0
    for k in range(4):
        for l in range(4):
            pkl = px[k] * pz[l]
            p0 += pkl * F[k, l]
            if k < 3:
                p1 += pkl * float(k + 1) * F[k + 1, l]
            if k < 2:
                p4 += pkl * float(k + 1) * float(k + 2) * F[k + 2, l]
            if l < 3:
                p2 += pkl * float(l + 1) * F[k, l + 1]
            if l < 2:
                p5 += pkl * float(l + 1) * float(l + 2) * F[k, l + 2]
            if k < 3 and l < 3:
                p3 += pkl * float(k + 1) * float(l + 1) * F[k + 1, l + 1]
    return OK, p0 + sp, p1 / dr, p2 / dz, p3 / dr / dz, p4 / dr / dr, p5 / dz / dz


@nb.njit(cache=True)
def spoint(psi, r, z, dr, dz, rw, zw):
    """``geom.spoint``: returns ``(status, r, z, psi, ok)``."""
    dxy = math.sqrt(dr * dr + dz * dz)
    xe0 = ye0 = 0.0
    nr, nz = psi.shape
    p0 = 0.0
    for _ in range(100):
        if rw <= r[1] or rw >= r[nr - 2] or zw <= z[1] or zw >= z[nz - 2]:
            return OK, rw, zw, -1.0e12, False
        s, p0, p1, p2, p3, p4, p5 = boxd1(psi, r, z, dr, dz, rw, zw)
        if s != OK:
            return s, rw, zw, 0.0, False
        det = p4 * p5 - p3 * p3
        if abs(det) < 1.0e-15:
            return ZERO_DET, rw, zw, 0.0, False
        xe = (-p1 * p5 + p3 * p2) / det
        ye = (-p4 * p2 + p1 * p3) / det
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
    return OK, rw, zw, p0, True


@nb.njit(cache=True)
def pomin_m_rows(cos_t, sin_t, um, vm, eu_r, xu, yu, pom, lo):
    """Rows ``lo..`` of ``geom.pomin_m``: ``pom[lo+q] = min(2e5, min_j dist)`` (``sec_many`` per segment)."""
    ns = xu.size - 1
    for q in range(cos_t.size):
        rt = um + eu_r * cos_t[q]
        zt = vm + eu_r * sin_t[q]
        best = math.inf
        for j in range(ns):
            x1, x2, y1, y2 = xu[j + 1], xu[j], yu[j + 1], yu[j]
            u1, u2, v1, v2 = rt, um, zt, vm
            kv = not (abs(v2 - v1) < 1.0e-13)
            ku = not (abs(u2 - u1) < 1.0e-13)
            ky = not (abs(y2 - y1) < 1.0e-13)
            kx = not (abs(x2 - x1) < 1.0e-13)
            if (not ku and not kx) or (not kv and not ky):
                rr = zz = 1000.0
            else:
                if not ku:
                    a1, b1, c1 = 1.0, 0.0, u1
                elif not kv:
                    a1, b1, c1 = 0.0, 1.0, v1
                else:
                    a1 = 1.0 / (u2 - u1)
                    b1 = -1.0 / (v2 - v1)
                    c1 = a1 * u1 + b1 * v1
                if not kx:
                    a2, b2, c2 = 1.0, 0.0, x1
                elif not ky:
                    a2, b2, c2 = 0.0, 1.0, y1
                else:
                    a2 = 1.0 / (x2 - x1)
                    b2 = -1.0 / (y2 - y1)
                    c2 = a2 * x1 + b2 * y1
                de = a1 * b2 - a2 * b1
                rr = (c1 * b2 - b1 * c2) / de
                zz = (a1 * c2 - c1 * a2) / de
            d1 = math.sqrt((x1 - rr) * (x1 - rr) + (y1 - zz) * (y1 - zz))
            d2 = math.sqrt((x2 - rr) * (x2 - rr) + (y2 - zz) * (y2 - zz))
            d3 = math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
            ok = (rr > 0.0) and (abs(d3 - (d1 + d2)) < 0.01)
            e1 = math.sqrt((rt - um) * (rt - um) + (zt - vm) * (zt - vm))
            e2 = math.sqrt((rr - rt) * (rr - rt) + (zz - zt) * (zz - zt))
            e3 = math.sqrt((rr - um) * (rr - um) + (zz - vm) * (zz - vm))
            ok = ok and (abs(e3 - (e1 + e2)) < 0.01)
            ok = ok and ((rr - um) * (rt - um) + (zz - vm) * (zt - vm) > 0.0)
            if ok:
                d = math.sqrt((rr - um) * (rr - um) + (zz - vm) * (zz - vm))
                if d < best:
                    best = d
        pom[lo + q] = min(2.0e5, best)


@nb.njit(cache=True)
def separatrix1(psi, r, z, dr, dz, i1, i2, i3, uk, vk, um, vm, pom, sinus, cosin, pocoef, psep):
    """``geom.separatrix1``: returns ``(status, found, psep, rsep, zsep, isep, ksep)``."""
    nr, nz = psi.shape
    p_min = psep
    found = False
    rsep = zsep = 0.0
    isep = ksep = 0
    r0, z0 = r[0], z[0]
    for i0 in range(i1, i2 + 1):
        i = i0 + i3 - i1
        if i > i2:
            i = i - i2 + 1
        c = i - 1
        po = math.sqrt(_cpow(uk[c] - um, 2.0) + _cpow(vk[c] - vm, 2.0))
        dpo = pocoef
        poi = 0.9 * po
        cs, sn, pm = cosin[c], sinus[c], pom[c]
        nstep = max(int((pm - poi) / dpo) + 3, 2)
        seq = np.empty(nstep)
        s = poi - dpo
        n = nstep
        at_lim = False
        for k in range(nstep):
            s = s + dpo
            seq[k] = s
            if s >= pm:
                seq[k] = pm
                n = k + 1
                at_lim = True
                break
        pss = np.empty(n)
        res = np.empty(n)
        zes = np.empty(n)
        for k in range(n):
            res[k] = um + seq[k] * cs
            zes[k] = vm + seq[k] * sn
            ri = (res[k] - r0) / dr
            zj = (zes[k] - z0) / dz
            ii = int(ri)
            jj = int(zj)
            if ii < -nr or jj < -nz or ii + 1 >= nr or jj + 1 >= nz:
                return INDEX, False, psep, 0.0, 0.0, 0, 0
            tt = ri - ii
            uu = zj - jj
            pss[k] = ((1.0 - tt) * (1.0 - uu) * psi[ii, jj] + tt * (1.0 - uu) * psi[ii + 1, jj]
                      + (1.0 - tt) * uu * psi[ii, jj + 1] + tt * uu * psi[ii + 1, jj + 1])
        kr = -1
        for k in range(n - 1):
            if at_lim and k == n - 2:
                st = pss[k + 1] > pss[k]
            else:
                st = pss[k + 1] >= pss[k]
            if st:
                kr = k
                break
        if kr >= 0:
            kk = kr + 1
            v, re0, ze0, ks = pss[kk - 1], res[kk - 1], zes[kk - 1], 1
        elif at_lim:
            v, re0, ze0, ks = pss[n - 1], res[n - 1], zes[n - 1], -1
        else:
            if pss[n - 1] >= p_min:
                return RAY, False, psep, 0.0, 0.0, 0, 0
            continue
        if v >= p_min:
            p_min, rsep, zsep, isep, ksep, psep = v, re0, ze0, i, ks, v
            found = True
    return OK, found, psep, rsep, zsep, isep, ksep


@nb.njit(cache=True)
def z_cur_sums(n, m, rs0, coef, pp, pff, xpl, ypl):
    """Double loop of ``m10_equil2.z_cur_calc``; returns ``(z_cur, tok)``."""
    tok = z_cur = 0.0
    for i in range(1, n):
        ppi, pffi = pp[i], pff[i]
        for j in range(1, m - 1):
            u1, v1 = xpl[i, j], ypl[i, j]
            u2, v2 = xpl[i - 1, j], ypl[i - 1, j]
            u3, v3 = xpl[i - 1, j - 1], ypl[i - 1, j - 1]
            u4, v4 = xpl[i, j - 1], ypl[i, j - 1]
            ua = u1 - u2 + u4 - u3
            ut = u1 - u4 + u2 - u3
            va = v1 - v2 + v4 - v3
            vt = v1 - v4 + v2 - v3
            ds = 0.25 * (ua * vt - va * ut)
            uc = 0.25 * (u1 + u2 + u3 + u4)
            vc = 0.25 * (v1 + v2 + v3 + v4)
            if i != n - 1:
                tok1 = -(ppi * uc / rs0 + 0.5 * pffi * rs0 / uc) * ds * coef
            else:
                tok1 = -(ppi * uc / rs0 + 0.5 * pffi * rs0 / uc) * ds * coef * 0.5
            z_cur = z_cur + tok1 * vc
            tok = tok + tok1
    return z_cur, tok


@nb.njit(cache=True)
def _s_inter3_at(x, xx, y, dy, k):
    """Charge state ``k`` of ``m7_zerod._s_inter3``."""
    n = xx.size
    if x < xx[0]:
        i = j = 1
    elif x >= xx[n - 1]:
        i = j = n
    else:
        i = 0
        while i < n and xx[i] <= x:
            i += 1
        j = i + 1
    yi, yj, dyi, dyj = y[i - 1, k], y[j - 1, k], dy[i - 1, k], dy[j - 1, k]
    if i == j:
        return yi
    dx = x - xx[i - 1]
    if dx == 0.0:
        return yi
    dxo = xx[j - 1] - xx[i - 1]
    if dxo == 0.0:
        return 0.5 * (yj + yi)
    if dxo == dx:
        return yj
    odx = 1.0 / dxo
    u = odx * dx - 0.5
    a = 0.5 * (yj + yi)
    b = yj - yi
    c = 0.5 * (dyj - dyi) * dxo
    d = dxo * (dyj + dyi) - b - b
    a = a - c * 0.25
    b = b - 0.25 * d
    if u == 0.0:
        return a
    return a + u * (b + u * (c + u * d))


@nb.njit(cache=True)
def areffm(nz, te, tem, sp):
    """``m10_equil2._areffm`` on the ``_spread`` tables: ``(Z1, Z2, Rad)``."""
    iy = nz + 1
    t10 = _clog10(1000. * te)
    sif = np.empty(iy)
    srf = np.empty(iy)
    radf = np.empty(iy)
    for k in range(iy):
        srf[k] = _s_inter3_at(t10, tem, sp[:, 2, :], sp[:, 3, :], k)
        sif[k] = _s_inter3_at(t10, tem, sp[:, 0, :], sp[:, 1, :], k)
        radf[k] = _s_inter3_at(t10, tem, sp[:, 4, :], sp[:, 5, :], k)
    for i in range(nz):
        sif[i] = _cpow(10.0, sif[i])
        srf[i + 1] = _cpow(10.0, srf[i + 1])
    yy = np.empty(iy)
    c = 1.0
    yy[0] = c
    for i in range(1, iy):
        yy[i] = yy[i - 1] * sif[i - 1] / srf[i]
        c = c + yy[i]
    for i in range(iy):
        yy[i] = yy[i] / c
    y = z1 = z2 = rad = 0.0
    i1 = 0
    for i in range(iy):
        y = y + yy[i]
        z1 = z1 + yy[i] * float(i1)
        z2 = z2 + yy[i] * float(i1) * float(i1)
        rad = rad + yy[i] * _cpow(10.0, radf[i])
        i1 = i + 1
    return z1 / y, z2 / y, rad / y


@nb.njit(cache=True)
def feet_p_rows(qz, poa, a, ro, n, mp):
    """``ro[i-1, :mp] = feet_p(qz, poa, a[i-1], ro[i-1, :mp])`` for ``i = 2..n-1`` (``m5_profiles``)."""
    n1 = poa.size - 1
    for i in range(2, n):
        xp = a[i - 1]
        ii = -1
        for k in range(1, n1 + 1):
            if (xp - poa[k]) * (xp - poa[k - 1]) > 0.0:
                continue
            ii = k if k != 1 else 2
            break
        if ii < 0:
            continue
        a0, a1, a2 = poa[ii - 2], poa[ii - 1], poa[ii]
        delt = (_cpow(a2, 2.0) * a1 + _cpow(a1, 2.0) * a0 + _cpow(a0, 2.0) * a2
                - _cpow(a0, 2.0) * a1 - _cpow(a1, 2.0) * a2 - _cpow(a2, 2.0) * a0)
        if abs(delt) < 1.0e-14:
            for c in range(mp):
                out = ro[i - 1, c]
                for k in range(poa.size - 1):
                    if (xp - poa[k + 1]) * (xp - poa[k]) > 0.0:
                        continue
                    out = qz[k, c] + (xp - poa[k]) * (qz[k + 1, c] - qz[k, c]) / (poa[k + 1] - poa[k])
                ro[i - 1, c] = out
            continue
        a0s, a1s, a2s = _cpow(a0, 2.0), _cpow(a1, 2.0), _cpow(a2, 2.0)
        for c in range(mp):
            f0, f1, f2 = qz[ii - 2, c], qz[ii - 1, c], qz[ii, c]
            aak = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
            bbk = (a2s * f1 + a1s * f0 + a0s * f2 - a0s * f1 - a1s * f2 - a2s * f0) / delt
            cck = f1 - aak * a1s - bbk * a1
            ro[i - 1, c] = aak * xp * xp + bbk * xp + cck


@nb.njit(cache=True)
def map_rays(psi, x, y, dx, dy, um, vm, cosin, sinus, a_map, pbound, ps_map, index):
    """Ray march of ``m5_profiles.map_kav``.

    Only ``p0`` is stored. The 4x4 bicubic coefficients depend on the cell, so
    they are recomputed only when the cell changes; each step then accumulates
    ``p0`` in the same k-outer, l-inner order as ``boxd1``. The out-of-grid,
    NaN and stencil checks stay in ``boxd1``'s order.
    """
    nr, nz = psi.shape
    n_map = a_map.size
    F = np.empty((4, 4))
    px = np.empty(4)
    pz = np.empty(4)
    for c in range(cosin.size):
        done = False
        prev_i = -1
        prev_j = -1
        sp = 0.0
        cc = cosin[c]
        ss = sinus[c]
        for k in range(1, n_map):
            re = um + a_map[k] * cc
            ze = vm + a_map[k] * ss
            a_i = (1.0 + ERRT) * (1.0 + (re - x[0]) / dx)
            a_j = (1.0 + ERRT) * (1.0 + (ze - y[0]) / dy)
            iv = math.floor(a_i)
            jv = math.floor(a_j)
            if not ((iv >= 1) and (iv < nr) and (jv >= 1) and (jv < nz)):
                return OUT_OF_GRID
            if a_i != a_i or a_j != a_j:
                return NAN
            if not (abs(a_i) < 9.0e18 and abs(a_j) < 9.0e18):
                return OUT_OF_GRID
            ival = int(a_i)
            jval = int(a_j)
            if ival < 1 or ival >= nr or jval < 1 or jval >= nz:
                return OUT_OF_GRID
            i0 = ival - 1
            j0 = jval - 1
            if i0 < 1 or j0 < 1 or i0 + 2 >= nr or j0 + 2 >= nz:
                return INDEX
            if i0 != prev_i or j0 != prev_j:
                sp = _bicoef(psi, i0, j0, F)
                prev_i = i0
                prev_j = j0
            xp = (re - x[i0]) / dx
            zp = (ze - y[j0]) / dy
            px[0] = 1.0
            px[1] = xp
            px[2] = xp * xp
            px[3] = _cpow(xp, 3.0)
            pz[0] = 1.0
            pz[1] = zp
            pz[2] = zp * zp
            pz[3] = _cpow(zp, 3.0)
            p0 = 0.0
            for kk in range(4):
                for ll in range(4):
                    pkl = px[kk] * pz[ll]
                    p0 += pkl * F[kk, ll]
            p0 = p0 + sp
            ps_map[k, c] = p0
            if p0 <= pbound:
                index[c] = k + 1
                done = True
                break
        if not done:
            return RAY
    return OK


@nb.njit(cache=True)
def gaps_from_points(xs, ys, ks, rmag, zmag, xg, yg, delta0, gaps, znak, use_znak):
    """Loops of ``m9_gaps._gaps_from_points`` (scalar ``** 2`` is C ``pow``)."""
    n_sep = xs.size
    for q in range(ks.size):
        gaps[ks[q] - 1] = 1.0e5
    for q in range(ks.size):
        k = ks[q]
        xk, yk = xg[k - 1], yg[k - 1]
        d_min = 1.0e5
        for j in range(1, n_sep):
            dist = math.sqrt(_cpow(xs[j] - xk, 2.0) + _cpow(ys[j] - yk, 2.0))
            if dist <= d_min:
                scal = (xs[j] - xk) * (rmag - xk) + (ys[j] - yk) * (zmag - yk)
                if scal >= 0.0 or k <= 2:
                    d_min = dist
        if d_min < gaps[k - 1]:
            gaps[k - 1] = d_min
    for j in range(1, n_sep):
        x1, x2, y1, y2 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        delta = -((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1))
        dist = math.sqrt(_cpow(x2 - x1, 2.0) + _cpow(y2 - y1, 2.0))
        if abs(dist) > 2.0 * delta0 or abs(dist) < 0.1:
            continue
        for q in range(ks.size):
            k = ks[q]
            xk, yk = xg[k - 1], yg[k - 1]
            f1 = xk * (x2 - x1) + yk * (y2 - y1)
            f2 = -y1 * (x2 - x1) + x1 * (y2 - y1)
            urr = (-f1 * (x2 - x1) - f2 * (y2 - y1)) / delta
            vrr = (f2 * (x2 - x1) - f1 * (y2 - y1)) / delta
            d1 = math.sqrt(_cpow(urr - x1, 2.0) + _cpow(vrr - y1, 2.0))
            d2 = math.sqrt(_cpow(urr - x2, 2.0) + _cpow(vrr - y2, 2.0))
            d12 = math.sqrt(_cpow(x1 - x2, 2.0) + _cpow(y1 - y2, 2.0))
            if not abs(d12 - d1 - d2) < 1.0e-1:
                continue
            scal = (urr - xk) * (rmag - xk) + (vrr - yk) * (zmag - yk)
            if scal >= 0.0 and k > 2:
                g = math.sqrt(_cpow(urr - xk, 2.0) + _cpow(vrr - yk, 2.0))
                if g < gaps[k - 1]:
                    gaps[k - 1] = g
            if k <= 2:
                dis_ga = math.sqrt(_cpow(urr - xk, 2.0) + _cpow(vrr - yk, 2.0))
                vecpro = (urr - rmag) * (yk - zmag) - (vrr - zmag) * (xk - rmag)
                s_vecpro = -1.0 if vecpro < 0.0 else 1.0
                if dis_ga <= gaps[k - 1]:
                    gaps[k - 1] = dis_ga
                    p = k - 1.5
                    if use_znak:
                        znak[k - 1] = p / abs(p) * s_vecpro


@nb.njit(cache=True)
def _nearest_unused(px, py, used, x0, y0):
    """``m9_gaps._nearest``: last minimum of the distance over unused points; ``(-1, 1e10)`` if none <= 1e10."""
    n = px.size
    d = np.empty(n)
    anyok = False
    for j in range(n):
        dx = px[j] - x0
        dy = py[j] - y0
        v = math.sqrt(dx * dx + dy * dy)
        if used[j]:
            v = math.inf
        d[j] = v
        if v <= 1.0e10:
            anyok = True
    if not anyok:
        return -1, 1.0e10
    best = math.inf
    jb = -1
    for j in range(n - 1, -1, -1):
        v = d[j]
        if v != v:
            return j, v
        if jb < 0 or v < best:
            best = v
            jb = j
    return jb, d[jb]


@nb.njit(cache=True)
def sort_curves(px, py, r0, z0, delta0, xp1, yp1, ind1, mu1):
    """``m9_gaps._sort`` for ``k > 0`` points; returns ``(status, n_curves, kj)``."""
    k = px.size
    used = np.zeros(k, np.bool_)
    kj, _d = _nearest_unused(px, py, used, r0, z0)
    bx = np.empty(2 * k + 2)
    by = np.empty(2 * k + 2)
    ncur = 0
    while True:
        head = k + 1
        tail = head
        while True:
            bx[tail] = px[kj]
            by[tail] = py[kj]
            tail += 1
            used[kj] = True
            j, dm = _nearest_unused(px, py, used, bx[tail - 1], by[tail - 1])
            if j >= 0:
                kj = j
            if not dm <= delta0:
                break
        while True:
            j, dm = _nearest_unused(px, py, used, bx[head], by[head])
            if j >= 0:
                kj = j
            if not dm <= delta0:
                break
            head -= 1
            bx[head] = px[kj]
            by[head] = py[kj]
            used[kj] = True
        nc = tail - head
        for i in range(1, nc - 1):
            a, b, c = head + i - 1, head + i, head + i + 1
            v0x, v0y = bx[b] - bx[a], by[b] - by[a]
            v1x, v1y = bx[c] - bx[b], by[c] - by[b]
            if v1x * v0x + v1y * v0y < 0.0:
                tx, ty = bx[a], by[a]
                bx[a], by[a] = bx[b], by[b]
                bx[b], by[b] = tx, ty
        if ncur >= 50 or nc >= mu1:
            return 1, ncur, kj
        for i in range(nc):
            xp1[ncur, i] = bx[head + i]
            yp1[ncur, i] = by[head + i]
        ind1[ncur] = nc
        ncur += 1
        nxt = -1
        for j in range(k):
            if not used[j]:
                nxt = j
                break
        if nxt < 0:
            break
        kj = nxt
    for i in range(ncur):
        n = ind1[i]
        if math.sqrt(_cpow(xp1[i, 0] - xp1[i, n - 1], 2.0) + _cpow(yp1[i, 0] - yp1[i, n - 1], 2.0)) <= delta0:
            xp1[i, n] = xp1[i, 0]
            yp1[i, n] = yp1[i, 0]
            ind1[i] = n + 1
    return 0, ncur, kj


@nb.njit(cache=True)
def caet2(um, vm, rt, zt, xu, yu, out):
    """``m3_ptoke1.caet2_many``: ``out[p] = 1`` where the segment axis -> point p crosses the polygon an even number of times."""
    ns = xu.size - 1
    r = np.empty(ns)
    z = np.empty(ns)
    ok = np.empty(ns, np.bool_)
    for p in range(rt.size):
        u1, u2, v1, v2 = rt[p], um, zt[p], vm
        for s in range(ns):
            x1, x2, y1, y2 = xu[s + 1], xu[s], yu[s + 1], yu[s]
            kv = not (abs(v2 - v1) < 1.0e-13)
            ku = not (abs(u2 - u1) < 1.0e-13)
            ky = not (abs(y2 - y1) < 1.0e-13)
            kx = not (abs(x2 - x1) < 1.0e-13)
            if (not ku and not kx) or (not kv and not ky):
                rr = zz = 1000.0
            else:
                if not ku:
                    a1, b1, c1 = 1.0, 0.0, u1
                elif not kv:
                    a1, b1, c1 = 0.0, 1.0, v1
                else:
                    a1 = 1.0 / (u2 - u1)
                    b1 = -1.0 / (v2 - v1)
                    c1 = a1 * u1 + b1 * v1
                if not kx:
                    a2, b2, c2 = 1.0, 0.0, x1
                elif not ky:
                    a2, b2, c2 = 0.0, 1.0, y1
                else:
                    a2 = 1.0 / (x2 - x1)
                    b2 = -1.0 / (y2 - y1)
                    c2 = a2 * x1 + b2 * y1
                de = a1 * b2 - a2 * b1
                rr = (c1 * b2 - b1 * c2) / de
                zz = (a1 * c2 - c1 * a2) / de
            r[s] = rr
            z[s] = zz
            d1 = math.sqrt((x1 - rr) * (x1 - rr) + (y1 - zz) * (y1 - zz))
            d2 = math.sqrt((x2 - rr) * (x2 - rr) + (y2 - zz) * (y2 - zz))
            d3 = math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
            o = (rr > 0.0) and (abs(d3 - (d1 + d2)) < 0.01)
            e1 = math.sqrt((rr - um) * (rr - um) + (zz - vm) * (zz - vm))
            e2 = math.sqrt((rr - u1) * (rr - u1) + (zz - v1) * (zz - v1))
            e3 = math.sqrt((u1 - um) * (u1 - um) + (v1 - vm) * (v1 - vm))
            ok[s] = o and (abs(e3 - (e1 + e2)) < 0.01)
        k = 0
        for s in range(ns):
            if ok[s]:
                k += 1
        for a in range(ns):
            for b in range(ns):
                if a != b and ok[a] and ok[b]:
                    dr = r[a] - r[b]
                    dz = z[a] - z[b]
                    if math.sqrt(dr * dr + dz * dz) <= 0.01:
                        k -= 1
        out[p] = 1 if k % 2 == 0 else 0


@nb.njit(cache=True)
def cell_ij(r0, z0, dr, dz, xx, zz, nr, nz, i0, j0):
    """``np.floor((1+ERRT)*(1+(x-x0)/h)).astype(int) - 1`` per point.

    NaN is reported before the out-of-grid check, matching ``astype`` failing
    on the whole array before the bounds test. Returns a status code.
    """
    n = xx.shape[0]
    for p in range(n):
        ai = (1.0 + ERRT) * (1.0 + (xx[p] - r0) / dr)
        aj = (1.0 + ERRT) * (1.0 + (zz[p] - z0) / dz)
        if ai != ai or aj != aj:
            return NAN
    for p in range(n):
        ai = (1.0 + ERRT) * (1.0 + (xx[p] - r0) / dr)
        aj = (1.0 + ERRT) * (1.0 + (zz[p] - z0) / dz)
        ival = int(math.floor(ai))
        jval = int(math.floor(aj))
        if ival < 1 or ival >= nr or jval < 1 or jval >= nz:
            return OUT_OF_GRID
        i0[p] = ival - 1
        j0[p] = jval - 1
    return OK


@nb.njit(cache=True)
def cur_inside(psi, X, Y, zmin, zmax, xleft, xright, dx, dy, psep, pbound, pmag,
               ppm, pffm, rs0, f00, xi, yi, unor, f):
    """Inside-point current samples in C order. ``np.sum`` stays in Python on ``f00[:n]``."""
    nr, nz = psi.shape
    n = 0
    half_dy = 0.5 * dy
    half_dx = 0.5 * dx
    z0 = zmin - half_dy
    z1 = zmax + half_dy
    r0 = xleft - half_dx
    r1 = xright + half_dx
    for i in range(nr):
        for j in range(nz):
            edge = i == 0 or i == nr - 1 or j == 0 or j == nz - 1
            yv = Y[i, j]
            xv = X[i, j]
            pv = psi[i, j]
            out_z = (yv - z0) * (yv - z1) > 0.0
            out_r = (xv - r0) * (xv - r1) > 0.0
            skip = (pv > psep) and (out_z or out_r)
            inside = (not edge) and (not skip) and ((pv - pbound) * (pv - pmag) <= 0.0)
            if not inside:
                unor[i, j] = 0.0
                f[i, j] = 0.0
                continue
            u = (pv - pmag) / (pbound - pmag)
            unor[i, j] = u
            yy = 1.0 + math.sqrt(u) * 500.0
            ie = int(yy)
            pprime = (yy - ie) * (ppm[ie] - ppm[ie - 1]) + ppm[ie - 1]
            fprime = (yy - ie) * (pffm[ie] - pffm[ie - 1]) + pffm[ie - 1]
            val = -pprime * xv / rs0 + (-0.5 * fprime * rs0 / xv)
            f[i, j] = val
            f00[n] = val
            xi[n] = xv
            yi[n] = yv
            n += 1
    return n


@nb.njit(cache=True)
def seq_accumulate(y, g, c):
    """``y[i] += sum_j g[i, j] * c[j]`` with j outer and i inner, multiply then add.

    Same order as the Python ``y = y + g[:, j] * c[j]`` loop. ``fastmath`` is off,
    so this is not contracted into an FMA.
    """
    nrow = y.shape[0]
    ncol = g.shape[1]
    for j in range(ncol):
        cj = c[j]
        for i in range(nrow):
            y[i] = y[i] + g[i, j] * cj
    return y


_COL_KEEP = {}


def cols(a, k):
    """C-contiguous ``a[:, :k]``, cached by ``(id(a), k)``.

    Green matrices are built once and then only read. OpenBLAS gemv's blocking
    depends on the shape, not on ``lda``, so the product matches the strided slice.
    The cache holds ``a`` so a recycled ``id`` cannot hit a stale copy.
    """
    k = int(k)
    key = (id(a), k)
    hit = _COL_KEEP.get(key)
    if hit is not None and hit[0] is a:
        return hit[2]
    c = np.ascontiguousarray(a[:, :k])
    _COL_KEEP[key] = (a, k, c)
    return c
