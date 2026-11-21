"""M9b: separatrix points and plasma-wall gaps, called by ``dina2`` after the
equilibrium when ``tt > t_end + tay`` (a_dina.f 438-443).

* ``separ_coor``  neq0_sep_lim_32.f 6069-6155 -> fluxc1, sep_points
* ``separ_coor2`` neq0_sep_lim_32.f 6157-6245 -> fluxc1, sep_points2, c_ramp2
* ``get_gaps``    g_gaps_rus.f 1-1085          -> cont20.gaps(1 .. n_ga+1)

``st.memo`` keeps the Fortran ``save`` locals these routines read before
writing them:
* ``"fluxcont"``: ``(pts, kj)`` = crossing points of the last ``fluxcont``
  (its static ``xp, yp``) and the last ``kj`` of ``sort``. With no crossing
  (``k = 0``, the case of ``separ_coor2`` at ``psep2 = 0`` while psi > 0)
  ``sort`` stores the stale ``xp(kj), yp(kj)`` as curve 1 of length 2.
  No initial value: that case raises before the first ``fluxcont`` with k > 0.
* ``"znak_s"``: ``znak(1:2)`` of ``get_gaps_s_c``, initial 0 (bss).
"""
from __future__ import annotations

import math

import numpy as np

from cedes.dmod import geom

MU1 = 1500
NCURVE_SCAN = 20


def _dist(x, y, x0, y0):
    return np.sqrt((x - x0) ** 2 + (y - y0) ** 2)


def _nearest(pts, used, x0, y0):
    """``deltamin=1.e10`` / ``delta.le.deltamin`` scan of ``sort``: last minimum wins."""
    d = _dist(pts[:, 0], pts[:, 1], x0, y0)
    d[used] = np.inf
    ok = d <= 1.0e10
    if not ok.any():
        return None, 1.0e10
    j = len(d) - 1 - int(np.argmin(d[::-1]))
    return j, float(d[j])


def _sort(pts, r0, z0, delta0, xp1, yp1, memo):
    """``sort`` (ndop_4.f 338-462) writing curves into ``xp1, yp1``; returns ``ind1`` (list)."""
    k = len(pts)
    if k:
        kj, _ = _nearest(pts, np.zeros(k, bool), r0, z0)
        src = pts
    else:
        if "fluxcont" not in memo:
            raise NotImplementedError("sort with k=0 before any fluxcont: stale xp(kj) unknown")
        src, kj = memo["fluxcont"]
    used = np.zeros(k, bool)
    ind1 = []
    while True:
        cur = []
        while True:
            cur.append(src[kj].copy())
            if k:
                used[kj] = True
            j, dm = _nearest(pts, used, cur[-1][0], cur[-1][1]) if k else (None, 1.0e10)
            if j is not None:
                kj = j
            if not dm <= delta0:
                break
        while True:
            j, dm = _nearest(pts, used, cur[0][0], cur[0][1]) if k else (None, 1.0e10)
            if j is not None:
                kj = j
            if not dm <= delta0:
                break
            cur.insert(0, pts[kj].copy())
            used[kj] = True
        c = np.array(cur)
        for i in range(1, len(c) - 1):
            v0 = c[i] - c[i - 1]
            v1 = c[i + 1] - c[i]
            if v1[0] * v0[0] + v1[1] * v0[1] < 0.0:
                c[[i - 1, i]] = c[[i, i - 1]]
        num = len(ind1)
        if num >= 50 or len(c) >= MU1:
            raise NotImplementedError("sort: more than 50 curves or curve longer than mu1")
        xp1[num, :len(c)] = c[:, 0]
        yp1[num, :len(c)] = c[:, 1]
        ind1.append(len(c))
        free = np.nonzero(~used)[0]
        if not len(free):
            break
        kj = int(free[0])
    for i, n in enumerate(ind1):
        if math.sqrt((xp1[i, 0] - xp1[i, n - 1]) ** 2 + (yp1[i, 0] - yp1[i, n - 1]) ** 2) <= delta0:
            xp1[i, n] = xp1[i, 0]
            yp1[i, n] = yp1[i, 0]
            ind1[i] = n + 1
    memo["fluxcont"] = (src if k else memo["fluxcont"][0], kj)
    return ind1


def fluxcont(S, st, aval, dcur, delta0):
    """``fluxcont`` (ndop_4.f 94-236) + ``sort`` into COMMON fluxc1; returns ``ind1[0:20]``."""
    e = S.eq1
    pts = geom.fluxcont_points(e.psi, e.x, e.y, aval, dcur)
    if len(pts) > 2000:
        raise NotImplementedError("fluxcont: k > mu1 (DINA stops)")
    ind1 = _sort(pts, float(S.point1.r0), float(S.point1.z0), delta0, S.fluxc1.xp1, S.fluxc1.yp1, st.memo)
    out = np.zeros(NCURVE_SCAN, int)
    n = min(len(ind1), NCURVE_SCAN)
    out[:n] = ind1[:n]
    return out


def _delta0(S):
    return math.sqrt(float(S.eq1.dx) ** 2 + float(S.eq1.dy) ** 2)


def separ_coor(S, st):
    """``separ_coor`` (neq0_sep_lim_32.f 6069): points of the psi = psep contour below zsepup + 0.99 dy."""
    aval = float(S.fluxc6.psep)
    ind1 = fluxcont(S, st, aval, 1.0e-11 * (abs(aval) + 1.0), _delta0(S))
    zlim = float(S.eq15.zsepup) + 0.99 * float(S.eq1.dy)
    xs, ys = [], []
    for i, m_sep in enumerate(ind1):
        if m_sep > 2:
            xr = S.fluxc1.xp1[i, :m_sep]
            yr = S.fluxc1.yp1[i, :m_sep]
            keep = yr <= zlim
            xs.append(xr[keep])
            ys.append(yr[keep])
    xs = np.concatenate(xs) if xs else np.zeros(0)
    ys = np.concatenate(ys) if ys else np.zeros(0)
    if len(xs) > MU1:
        raise NotImplementedError("separ_coor: n_sep > mu1")
    sp = S.sep_points
    sp.x_sep[:len(xs)] = xs
    sp.y_sep[:len(ys)] = ys
    sp.n_sep = len(xs)


def separ_coor2(S, st):
    """``separ_coor2`` / ``separ_coor2_c`` (neq0_sep_lim_32.f 6157-6245) on psi = psep2 (COMMON c_ramp2)."""
    c2 = S.c_ramp2
    sp = S.sep_points2
    aval = float(c2.psep2)
    if abs(aval) > 5.0e11:
        c2.rsep2 = 0.0
        c2.zsep2 = 0.0
        sp.n_sep2 = 0
    ind1 = fluxcont(S, st, aval, 1.0e-11 * (abs(aval) + 1.0), _delta0(S))
    k = 0
    for i, m_sep in enumerate(ind1):
        if m_sep > 5:
            if k + m_sep > MU1:
                raise NotImplementedError("separ_coor2: n_sep2 > mu1")
            sp.x_sep2[k:k + m_sep] = S.fluxc1.xp1[i, :m_sep]
            sp.y_sep2[k:k + m_sep] = S.fluxc1.yp1[i, :m_sep]
            k += m_sep
    sp.n_sep2 = k


def _gaps_from_points(xs, ys, ks, S, gaps, znak=None):
    """Common body of ``get_gaps_s_c``, ``get_gaps_b_c`` and ``get_gaps_45_c`` for gap indices ``ks`` (1-based).

    ``znak`` (2,) is updated for k <= 2 (``get_gaps_s_c`` only).
    """
    rmag = float(S.cont13e.rmag)
    zmag = float(S.cont13.zmag)
    xg = S.cont20.x_gaps
    yg = S.cont20.y_gaps
    n_sep = len(xs)
    if n_sep >= MU1:
        raise NotImplementedError("get_gaps: n_sep >= mu1 (DINA stops)")
    delta0 = _delta0(S)
    for k in ks:
        gaps[k - 1] = 1.0e5
    for k in ks:
        xk, yk = xg[k - 1], yg[k - 1]
        d_min = 1.0e5
        for j in range(1, n_sep):
            dist = math.sqrt((xs[j] - xk) ** 2 + (ys[j] - yk) ** 2)
            if dist <= d_min:
                scal = (xs[j] - xk) * (rmag - xk) + (ys[j] - yk) * (zmag - yk)
                if scal >= 0.0 or k <= 2:
                    d_min = dist
        gaps[k - 1] = min(gaps[k - 1], d_min)
    for j in range(1, n_sep):
        x1, x2, y1, y2 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        delta = -((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1))
        dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if abs(dist) > 2.0 * delta0 or abs(dist) < 0.1:
            continue
        for k in ks:
            xk, yk = xg[k - 1], yg[k - 1]
            f1 = xk * (x2 - x1) + yk * (y2 - y1)
            f2 = -y1 * (x2 - x1) + x1 * (y2 - y1)
            urr = (-f1 * (x2 - x1) - f2 * (y2 - y1)) / delta
            vrr = (f2 * (x2 - x1) - f1 * (y2 - y1)) / delta
            d1 = math.sqrt((urr - x1) ** 2 + (vrr - y1) ** 2)
            d2 = math.sqrt((urr - x2) ** 2 + (vrr - y2) ** 2)
            d12 = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            if not abs(d12 - d1 - d2) < 1.0e-1:
                continue
            scal = (urr - xk) * (rmag - xk) + (vrr - yk) * (zmag - yk)
            if scal >= 0.0 and k > 2:
                gaps[k - 1] = min(gaps[k - 1], math.sqrt((urr - xk) ** 2 + (vrr - yk) ** 2))
            if k <= 2:
                dis_ga = math.sqrt((urr - xk) ** 2 + (vrr - yk) ** 2)
                vecpro = (urr - rmag) * (yk - zmag) - (vrr - zmag) * (xk - rmag)
                s_vecpro = -1.0 if vecpro < 0.0 else 1.0
                if dis_ga <= gaps[k - 1]:
                    gaps[k - 1] = dis_ga
                    p = k - 1.5
                    znak[k - 1] = p / abs(p) * s_vecpro


def get_gaps_2x(S, st):
    """``get_gaps_2x_c`` (g_gaps_rus.f 982-1072): secondary-separatrix gap into ``gaps(n_ga+1)``."""
    gaps = S.cont20.gaps
    n_ga = int(S.cont21.n_ga)
    n_sep2 = int(S.sep_points2.n_sep2)
    if n_sep2 == 0:
        gaps[n_ga] = 0.0
        return
    rmag = float(S.cont13e.rmag)
    zmag = float(S.cont13.zmag)
    sp = S.sep_points
    n_sep = int(sp.n_sep)
    d_min = 1.0e5
    urr = vrr = None
    for j in range(n_sep):
        dist = math.sqrt((sp.y_sep[j] - zmag) ** 2)
        if dist <= d_min and sp.x_sep[j] > rmag:
            d_min, urr, vrr = dist, sp.x_sep[j], sp.y_sep[j]
    if urr is None:
        raise NotImplementedError("get_gaps_2x: no x_sep > rmag (DINA reads stale urr, vrr)")
    x2, y2 = S.sep_points2.x_sep2[:n_sep2], S.sep_points2.y_sep2[:n_sep2]
    d_min2 = 1.0e5
    for j in range(n_sep2):
        dist = math.sqrt((x2[j] - urr) ** 2 + (y2[j] - vrr) ** 2)
        if dist <= d_min2:
            d_min2 = dist
    if float(S.eq15.zsep) > 0.0:
        d_min2 = -d_min2
    if int(S.c_ge5.ksepa) != 1:
        d_min2 = 0.0
    gaps[n_ga] = d_min2


def get_gaps(S, st):
    """``get_gaps`` (g_gaps_rus.f 1-11): ``get_gaps_s``, ``get_gaps_b``, ``get_gaps_45``, ``get_gaps_2x``.

    Gaps 1-2 (signed) and 4-5 use the separatrix points (sep_points), gaps 3..n_ga
    the plasma boundary ``uk, vk(1:m)`` (pol4), gap n_ga+1 the second separatrix.
    Gap positions x_gaps, y_gaps (cont20) come from the state.
    """
    gaps = S.cont20.gaps
    n_ga = int(S.cont21.n_ga)
    sp = S.sep_points
    n_sep = int(sp.n_sep)
    xs, ys = sp.x_sep[:n_sep].copy(), sp.y_sep[:n_sep].copy()
    znak = st.memo.setdefault("znak_s", np.zeros(2))
    _gaps_from_points(xs, ys, (1, 2), S, gaps, znak)
    gaps[0] *= znak[0]
    gaps[1] *= znak[1]
    m = int(S.n_m.m)
    if m > 300:
        raise NotImplementedError("get_gaps_b: m > 300 overflows DINA's local x_sep(300)")
    _gaps_from_points(S.pol4.uk[:m].copy(), S.pol4.vk[:m].copy(), tuple(range(3, n_ga + 1)), S, gaps)
    _gaps_from_points(xs, ys, (4, 5), S, gaps)
    get_gaps_2x(S, st)
