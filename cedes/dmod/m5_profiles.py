"""M5: flux-surface mapping, profiles and averaged geometry.

Every public function reads and writes the DINA COMMON blocks in ``S`` the
way the Fortran routine of the same name does. Indices in comments are
Fortran (1-based); arrays are 0-based (``S.eq4.xpl[i-1, j-1] == xpl(i,j)``).

Algorithm changes against DINA, all with the same inputs and outputs:
* ray marching of ``map_kav`` runs all rays together, one ``boxd`` per step;
* surface loops of ``midc`` / ``bta`` are vectorized; running sums use
  ``np.cumsum`` so that they keep DINA's left-to-right order;
* ``feet_p`` / ``fit_p`` are evaluated for all columns of ``ro`` at once.

Hidden Fortran ``save`` locals live in ``memo`` (``Static().memo``):
``ppx_pffx_save`` buffers (start as zeros), ``q_calc`` ``f8_i`` (start 0)
and ``map_kav`` ``xp`` (start 0).
"""
from __future__ import annotations

import math

import numpy as np

from cedes.dmod import _nb
from cedes.dmod import geom

NPO = 310


def _ssum(a, axis=-1):
    """Sum in DINA's sequential order."""
    return np.cumsum(a, axis=axis).take(-1, axis=axis)


def _grid(S):
    e = S.eq1
    return e.x, e.y, float(e.dx), float(e.dy)


def _memo(memo):
    return {} if memo is None else memo


# ---------------------------------------------------------------- 1-D interpolation helpers
def fit_p_many(f, ai, i, x, y):
    """``fit_p`` (ndop1_new2_400.f:3961) for ``f[:, k]`` columns; ``i`` 1-based.

    Quadratic through ``ai(i-1..i+1)``; ``linear`` when the 3 nodes are degenerate.
    """
    a0, a1, a2 = float(ai[i - 2]), float(ai[i - 1]), float(ai[i])
    delt = a2 ** 2 * a1 + a1 ** 2 * a0 + a0 ** 2 * a2 - a0 ** 2 * a1 - a1 ** 2 * a2 - a2 ** 2 * a0
    if abs(delt) < 1.0e-14:
        return linear_cols(f, ai, x, y)
    f0, f1, f2 = f[i - 2], f[i - 1], f[i]
    aak = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
    bbk = (a2 ** 2 * f1 + a1 ** 2 * f0 + a0 ** 2 * f2 - a0 ** 2 * f1 - a1 ** 2 * f2 - a2 ** 2 * f0) / delt
    cck = f1 - aak * a1 ** 2 - bbk * a1
    return aak * x * x + bbk * x + cck


def linear_cols(f, x, xp, aval):
    """``linear`` (ndop1_new2_400.f:3996): the last interval holding ``xp`` wins."""
    out = np.array(aval, dtype=float, copy=True)
    for i in range(len(x) - 1):
        if (xp - x[i + 1]) * (xp - x[i]) > 0.0:
            continue
        out = f[i] + (xp - x[i]) * (f[i + 1] - f[i]) / (x[i + 1] - x[i])
    return out


def _feet_p_interval(x, xp):
    """1-based interval used by ``feet_p`` (ndop1_new2_400.f:3936), ``None`` if none holds ``xp``."""
    n1 = len(x) - 1
    for i in range(1, n1 + 1):
        if (xp - x[i]) * (xp - x[i - 1]) > 0.0:
            continue
        return i if i != 1 else 2
    return None


def feet_p(f, x, xp, aval):
    """``feet_p``: value of ``f`` (rows = nodes ``x``, any trailing columns) at ``xp``."""
    i = _feet_p_interval(x, xp)
    if i is None:
        return aval
    return fit_p_many(f, x, i, xp, aval)


def interp(f, ai, n):
    """``interp`` (diter_1.f:476): local quadratic coefficients ``aak, bbk, cck``."""
    aak, bbk, cck = np.zeros(n), np.zeros(n), np.zeros(n)
    a0, a1, a2 = ai[0:n - 2], ai[1:n - 1], ai[2:n]
    f0, f1, f2 = f[0:n - 2], f[1:n - 1], f[2:n]
    delt = a2 ** 2 * a1 + a1 ** 2 * a0 + a0 ** 2 * a2 - a0 ** 2 * a1 - a1 ** 2 * a2 - a2 ** 2 * a0
    aak[1:n - 1] = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
    bbk[1:n - 1] = (a2 ** 2 * f1 + a1 ** 2 * f0 + a0 ** 2 * f2 - a0 ** 2 * f1 - a1 ** 2 * f2 - a2 ** 2 * f0) / delt
    cck[1:n - 1] = f1 - aak[1:n - 1] * a1 ** 2 - bbk[1:n - 1] * a1
    aak[n - 1], bbk[n - 1], cck[n - 1] = aak[n - 2], bbk[n - 2], cck[n - 2]
    return aak, bbk, cck


def feet_lin(psi, x, aval, xp):
    """``feet_lin`` (map.f:1064): linear root, the last sign change wins."""
    u1 = psi[:-1] - aval
    u2 = psi[1:] - aval
    hit = np.nonzero(u2 * u1 <= 0.0)[0]
    if hit.size == 0:
        return xp
    i = hit[-1]
    return (x[i + 1] * u1[i] - x[i] * u2[i]) / (u1[i] - u2[i] + 1.0e-15)


def feet_in(psi, x, aval, xp):
    """``feet_in`` (map.f:980): cubic root of ``psi(x) = aval``, ``xp`` in/out."""
    n = len(psi)
    n1 = n - 1
    near = np.abs(psi[:n1] - aval) <= 1.0e-5 * abs(aval)
    if near.any():
        return feet_lin(psi, x, aval, xp)
    br = np.nonzero(~((aval - psi[1:]) * (aval - psi[:-1]) >= 0.0))[0] + 1
    if br.size > 1:
        return feet_lin(psi, x, aval, xp)
    if br.size == 0:
        return xp
    i = int(br[0])
    if 1 < i < n1:
        k = i - 2
    elif i == 1:
        k = 0
    else:
        k = i - 3
    return geom.fit(2, *x[k:k + 4], *psi[k:k + 4], x[i - 1], aval)[0]


def feet_in_many(psi, x, avals, xp):
    """:func:`feet_in` for successive ``avals``; a call that finds nothing keeps the previous ``xp``."""
    if _feet_many_nb is not None:
        return _feet_many_nb(np.ascontiguousarray(psi, dtype=np.float64), np.ascontiguousarray(x, dtype=np.float64),
                             np.ascontiguousarray(avals, dtype=np.float64), float(xp))
    return feet_in_many_py(psi, x, avals, xp)


def _feet_many_kernel(psi, x, avals, xp):
    n = psi.shape[0]
    n1 = n - 1
    out = np.empty(avals.shape[0])
    bs = 32
    has_nan = False
    for i in range(n):
        if psi[i] != psi[i]:
            has_nan = True
            break
    nblk = (n1 + bs - 1) // bs
    if nblk < 1:
        nblk = 1
    blo = np.empty(nblk)
    bhi = np.empty(nblk)
    for b in range(nblk):
        s0 = b * bs
        s1 = s0 + bs
        if s1 > n1:
            s1 = n1
        lo = psi[s0]
        hi = lo
        for i in range(s0 + 1, s1 + 1):
            v = psi[i]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        blo[b] = lo
        bhi[b] = hi
    for k in range(avals.shape[0]):
        av = avals[k]
        near = False
        nbr = 0
        ib = -1
        il = n1 - 1
        has_lin = False
        tol = 1.0e-5 * abs(av)
        full = has_nan or abs(av) < 1.0e-100
        if full:
            for i in range(n1):
                if abs(psi[i] - av) <= 1.0e-5 * abs(av):
                    near = True
            for i in range(n1):
                if not ((av - psi[i + 1]) * (av - psi[i]) >= 0.0):
                    nbr += 1
                    if ib < 0:
                        ib = i
                if (psi[i + 1] - av) * (psi[i] - av) <= 0.0:
                    has_lin = True
                    il = i
        else:
            for b in range(nblk):
                s0 = b * bs
                s1 = s0 + bs
                if s1 > n1:
                    s1 = n1
                lo = blo[b]
                hi = bhi[b]
                outside = (av < lo) or (av > hi)
                near_no = ((hi - av) < -tol) or ((lo - av) > tol)
                if outside and near_no:
                    continue
                for i in range(s0, s1):
                    if abs(psi[i] - av) <= 1.0e-5 * abs(av):
                        near = True
                    if not ((av - psi[i + 1]) * (av - psi[i]) >= 0.0):
                        nbr += 1
                        if ib < 0:
                            ib = i
                    if (psi[i + 1] - av) * (psi[i] - av) <= 0.0:
                        has_lin = True
                        il = i
        if near or nbr > 1:
            if has_lin:
                u1 = psi[il] - av
                u2 = psi[il + 1] - av
                xp = (x[il + 1] * u1 - x[il] * u2) / (u1 - u2 + 1.0e-15)
        elif nbr == 1:
            i = ib + 1
            if 1 < i < n1:
                j = i - 2
            elif i == 1:
                j = 0
            else:
                j = i - 3
            xp = geom._fit_nb(2, x[j], x[j + 1], x[j + 2], x[j + 3], psi[j], psi[j + 1], psi[j + 2], psi[j + 3], x[i - 1], av)[0]
        out[k] = xp
    return out


try:
    import numba

    _feet_many_nb = numba.njit(cache=True)(_feet_many_kernel) if geom._fit_nb is not None else None

    def _map_feet_impl(ps_map, a_map, index, avals, xp, cosin, sinus, um, vm, xm, ym):
        """All rays of ``map_kav``: ``xp`` passes from one ray to the next, unchanged."""
        ns = avals.shape[0]
        for i in range(cosin.shape[0]):
            ix = index[i]
            psi = np.empty(ix)
            xx = np.empty(ix)
            for t in range(ix):
                psi[t] = ps_map[t, i]
                xx[t] = a_map[t]
            xps = _feet_many_nb(psi, xx, avals, xp)
            xp = xps[ns - 1]
            c = cosin[i]
            s = sinus[i]
            xm[0, i] = um
            ym[0, i] = vm
            for t in range(ns):
                xm[t + 1, i] = um + xps[t] * c
                ym[t + 1, i] = vm + xps[t] * s
        return xp

    _map_feet_nb = numba.njit(cache=True)(_map_feet_impl) if _feet_many_nb is not None else None
except ImportError:  # pragma: no cover
    _feet_many_nb = None
    _map_feet_nb = None


def feet_in_many_py(psi, x, avals, xp):
    n = len(psi)
    n1 = n - 1
    av = avals[:, None]
    near = (np.abs(psi[None, :n1] - av) <= 1.0e-5 * np.abs(av)).any(axis=1)
    br = ~((av - psi[None, 1:]) * (av - psi[None, :-1]) >= 0.0)
    nbr = br.sum(axis=1)
    u1 = psi[None, :-1] - av
    u2 = psi[None, 1:] - av
    sc = u2 * u1 <= 0.0
    has_lin = sc.any(axis=1)
    il = n1 - 1 - np.argmax(sc[:, ::-1], axis=1)
    rows = np.arange(len(avals))
    lin = (x[il + 1] * u1[rows, il] - x[il] * u2[rows, il]) / (u1[rows, il] - u2[rows, il] + 1.0e-15)
    out = np.empty(len(avals))
    for k, aval in enumerate(avals):
        if near[k] or nbr[k] > 1:
            if has_lin[k]:
                xp = lin[k]
        elif nbr[k] == 1:
            i = int(np.argmax(br[k])) + 1
            j = i - 2 if 1 < i < n1 else (0 if i == 1 else i - 3)
            xp = geom.fit(2, *x[j:j + 4], *psi[j:j + 4], x[i - 1], float(aval))[0]
        out[k] = xp
    return out


# ---------------------------------------------------------------- map_ps
def map_kav(S, memo=None):
    """``map_kav`` (map.f:1097): rays from the axis, ``x_map``/``y_map`` on the ``psval`` surfaces.

    ``k_map`` is 0 on entry (``map_ps`` sets it), so the ray table is always rebuilt.
    """
    memo = _memo(memo)
    x, y, dx, dy = _grid(S)
    psi = S.eq1.psi
    m, n = int(S.n_m.m), int(S.n_m.n)
    sinus, cosin = S.eq6.sinus[:m], S.eq6.cosin[:m]
    pbound = float(S.fluxc6.pbound)
    um, vm = float(S.cont13e.rmag), float(S.cont13.zmag)
    delta0 = float(S.fluxc2.delta0)
    psval = S.eq11.psval
    pocoef = 0.1 * delta0
    n_map = 1200
    poi_list = [0.0]
    poi = 0.0
    while len(poi_list) < n_map:
        dpo = 0.1 * pocoef if poi <= 2.0 * delta0 else pocoef
        poi = poi + dpo
        poi_list.append(poi)
    a_map = np.array(poi_list)
    ps_map = np.full((n_map, m), np.nan)
    ps_map[0] = psval[0]
    index = np.ones(m, int)
    st_ = _nb.map_rays(psi, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), dx, dy, um, vm,
                       np.ascontiguousarray(cosin, dtype=np.float64), np.ascontiguousarray(sinus, dtype=np.float64),
                       a_map, pbound, ps_map, index)
    if st_ == _nb.OUT_OF_GRID:
        raise FloatingPointError("map_kav: ray left the grid before pbound (boxd stop)")
    if st_ == _nb.RAY:
        raise RuntimeError("map_kav: ix GT n_map")
    if st_:
        geom._raise(st_)
    xm, ym = S.c_map1.x_map, S.c_map1.y_map
    xp = float(memo.get("map_kav.xp", 0.0))
    avals = np.asarray(psval[1:n], dtype=np.float64)
    if _map_feet_nb is not None:
        xp = float(_map_feet_nb(
            np.ascontiguousarray(ps_map, dtype=np.float64),
            np.ascontiguousarray(a_map, dtype=np.float64),
            np.ascontiguousarray(index, dtype=np.int64),
            avals, xp,
            np.ascontiguousarray(cosin, dtype=np.float64),
            np.ascontiguousarray(sinus, dtype=np.float64),
            um, vm, xm, ym))
    else:
        for i in range(m):
            ix = index[i]
            xm[0, i] = um
            ym[0, i] = vm
            xps = feet_in_many(ps_map[:ix, i], a_map[:ix], avals, xp)
            xp = float(xps[-1])
            xm[1:n, i] = um + xps * cosin[i]
            ym[1:n, i] = vm + xps * sinus[i]
    memo["map_kav.xp"] = xp


def eq_res_ps(S):
    """``eq_res_ps`` (ndop_4.f:876): copy the map to ``xpl/ypl``, rebuild ``ro`` and straighten ``ypl``."""
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    xm, ym = S.c_map1.x_map[:n, :mp], S.c_map1.y_map[:n, :mp]
    uk, vk = S.pol4.uk, S.pol4.vk
    uk[:mp] = xm[n - 1]
    vk[:mp] = ym[n - 1]
    xpl, ypl = S.eq4.xpl, S.eq4.ypl
    xpl[:n, :mp] = xm
    ypl[:n, :mp] = ym
    um, vm = float(xpl[0, 0]), float(ypl[0, 0])
    S.cont13e.rmag = um
    S.cont13.zmag = vm
    rox = (xpl[:n, :mp] - um) ** 2 + (ypl[:n, :mp] - vm) ** 2
    roy = (uk[:mp] - um) ** 2 + (vk[:mp] - vm) ** 2
    ro = np.sqrt(rox / roy[None, :])
    S.pol1.ro[:n, :mp] = ro
    ypl[:n, :mp] = vm + ro * (vk[:mp] - vm)[None, :]


def fit_pp_pff(S, x):
    """``fit_pp_pff`` (neq0_sep_lim_32.f:5692): linear lookup in ``c_pp_pff`` at ``x = sqrt(psi_n)``."""
    ppm, pffm = S.c_pp_pff.ppm, S.c_pp_pff.pffm
    yv = 1.0 + x * 500
    ie = int(yv)
    return ((yv - ie) * (ppm[ie] - ppm[ie - 1]) + ppm[ie - 1],
            (yv - ie) * (pffm[ie] - pffm[ie - 1]) + pffm[ie - 1])


def map_ps(S, memo=None):
    """``map_ps`` (ndop_4.f:806): ``map_kav`` then ``eq_res_ps``.

    DINA overwrites ``ppx/pffx`` with ``fit_pp_pff`` values and restores them
    before returning; nothing reads them in between, so that step is omitted.
    """
    S.c_map3.k_map = 0
    map_kav(S, memo)
    eq_res_ps(S)


# ---------------------------------------------------------------- surface averages
def _cells(S, n, m):
    """Cell quantities of the ``xpl/ypl`` mesh for rings i=2..n, j=2..m-1 (shape (n-1, m-2))."""
    X = S.eq4.xpl[:n, :m]
    Y = S.eq4.ypl[:n, :m]
    m1 = m - 1
    u1, v1 = X[1:n, 1:m1], Y[1:n, 1:m1]
    u2, v2 = X[0:n - 1, 1:m1], Y[0:n - 1, 1:m1]
    u3, v3 = X[0:n - 1, 0:m1 - 1], Y[0:n - 1, 0:m1 - 1]
    u4, v4 = X[1:n, 0:m1 - 1], Y[1:n, 0:m1 - 1]
    ua = u1 - u2 + u4 - u3
    ut = u1 - u4 + u2 - u3
    va = v1 - v2 + v4 - v3
    vt = v1 - v4 + v2 - v3
    ds = 0.25 * (ua * vt - va * ut)
    uc = 0.25 * (u1 + u2 + u3 + u4)
    g22 = 0.25 * (ut * ut + vt * vt)
    return u1, ds, uc, g22


def midc(S, n, m, rs0):
    """``MIDC`` (diter_1.f:191): metric coefficients of the ``xpl/ypl`` surfaces.

    The boundary-flux estimate ``pll_e`` (``fpl_p``) is a local DINA does not
    store, so it is not computed.
    """
    pi = float(S.ge1.pi)
    ha = S.ge3.ha[:n]
    psi = S.dfm2.psi8[:n]
    f = S.dfm4.f[:n]
    rs = float(S.ge7.rout)
    b0 = float(f[1]) * rs0 / float(S.pol4.um)
    u1, ds, uc, g22 = _cells(S, n, m)
    hi, psii, fi = ha[1:, None], psi[1:, None], f[1:, None]
    gg = uc * ds
    sg = np.sqrt(g22)
    bp = sg / (2.0 * pi * gg)
    bp = -bp * psii * hi
    bt2 = (fi * rs0 / uc) ** 2
    s = _ssum(ds)
    vi = _ssum(uc * ds)
    bsq = _ssum(b0 ** 2 / (bp ** 2 + bt2) * ds * uc)
    bsqi = _ssum((bp ** 2 + bt2) / b0 ** 2 * ds * uc)
    bav = _ssum(np.sqrt(bp ** 2 + bt2) * ds)
    dl_b = _ssum(sg)
    s_surf = _ssum(2.0 * pi * sg * uc)
    bpb = _ssum(bp * sg * uc / rs)
    c1 = _ssum(sg)
    c2 = _ssum(g22 / (uc * ds))
    c3 = _ssum(ds / uc)
    gra2 = _ssum(uc / ds * g22)
    gra1 = _ssum(uc * sg)
    d1j = _ssum(ds / uc)
    xmin = np.minimum(1.0e5, u1.min(axis=1))
    xmax = np.maximum(-1.0e5, u1.max(axis=1))
    bsq = bsq / vi
    bsqi = 1.0 / (bsqi / vi)
    a_m = 0.5 * (xmax - xmin)
    r_m = 0.5 * (xmax + xmin)
    epi = a_m / r_m
    sl = slice(1, n)
    S.mid7.bsq[sl] = bsq
    S.mid7.bsqi[sl] = bsqi
    S.mid7.fasp[sl] = 0.5 / np.sqrt(epi) * (bsq - bsqi)
    S.mid6.a_m[sl] = a_m
    S.mid6.r_m[sl] = r_m
    S.mid6.bp_0[sl] = bpb / dl_b
    S.mid4.ba[sl] = bav / s
    S.maksim_04.s_surf[sl] = s_surf
    S.mid5.d1 = float(_ssum(np.concatenate([[0.0], d1j])))
    S.mid5.d2 = float(_ssum(np.concatenate([[0.0], d1j * f[1:] * rs0])))
    h = ha[1:]
    s = s / h
    vi = vi / h
    S.mid2.spo[sl] = s
    S.mid2.vi[sl] = vi
    S.mid1.c1[sl] = c1
    S.mid1.c2[sl] = c2 * h / (2.0 * pi)
    S.mid3.gra2[sl] = gra2 * h / vi
    S.mid3.gra1[sl] = gra1 / vi
    S.mid1.c3[sl] = c3 / (h * 2.0 * pi)
    S.maksim_05.s_bound = float(s_surf[-1])
    S.mid4.ba[0] = S.mid4.ba[1]
    S.mid6.r_m[0] = S.eq4.xpl[0, 0]


def _xpl_from_ro(S, n, mp):
    um, vm = float(S.pol4.um), float(S.pol4.vm)
    ro = S.pol1.ro[:n, :mp]
    S.eq4.xpl[:n, :mp] = um + ro * (S.pol4.uk[:mp] - um)[None, :]
    S.eq4.ypl[:n, :mp] = vm + ro * (S.pol4.vk[:mp] - vm)[None, :]


def transf_b_tor(S):
    """``transf_b_tor`` (ndop1_new2_400.f:4125): re-grid ``ro`` to toroidal-flux radius ``a``.

    Up to 10 passes of (``xpl`` from ``ro``, ``MIDC``, toroidal flux ``dfmaxc``,
    ``ro`` at ``a`` by ``feet_p`` on ``sqrt(dfmaxc/dfmaxc(n))``), until both
    relative changes are <= 1e-5. Then ``dfmax`` and ``q``.
    """
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    pi, rs0 = float(S.ge1.pi), float(S.ge1e.rs0)
    ha, a = S.ge3.ha[:n], S.ge3.a[:n]
    f, fx, pfi = S.dfm4.f, S.pol2.fx, S.dfm2.pfi
    dfmaxc = S.dfm3e.dfmaxc
    ro = S.pol1.ro
    it_int = 0
    while True:
        it_int += 1
        _xpl_from_ro(S, n, mp)
        midc(S, n, mp, rs0)
        S.dfm3.dfmax[0] = 0.0
        fx[1:n] = f[1:n]
        help_ = dfmaxc[1:n].copy()
        pfi[1:n] = 2.0 * pi * rs0 * S.mid1.c3[1:n] * fx[1:n]
        dfmaxc[0] = 0.0
        dfmaxc[1:n] = np.cumsum(pfi[1:n] * ha[1:n])
        fmax = float(dfmaxc[n - 1])
        poa = np.zeros(n)
        poa[1:] = np.sqrt(dfmaxc[1:n] / fmax)
        qz = ro[:n, :mp].copy()
        _nb.feet_p_rows(qz, poa, np.ascontiguousarray(a, dtype=np.float64), ro, n, mp)
        err = float(np.max(np.abs(poa[1:] - a[1:]) / a[1:]))
        errp = float(np.max(np.abs(help_ - dfmaxc[1:n]) / dfmaxc[1:n]))
        if errp > 1.0e-5 and it_int < 10:
            continue
        if err > 1.0e-5 and it_int < 10:
            continue
        break
    S.dfm3.dfmax[0] = 0.0
    S.dfm3.dfmax[1:n] = dfmaxc[1:n]
    S.dfm4.q[1:n] = -pfi[1:n] / S.dfm2.psi8[1:n]
    return it_int


def dfmax_calc(S):
    """``dfmax_calc`` (add.f:822): one pass of ``transf_b_tor`` without re-gridding ``ro``; sets ``psi`` from ``dm0``."""
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    pi, rs0 = float(S.ge1.pi), float(S.ge1e.rs0)
    ha = S.ge3.ha[:n]
    f, fx, pfi = S.dfm4.f, S.pol2.fx, S.dfm2.pfi
    dm0 = S.dfm2.dm0
    _xpl_from_ro(S, n, mp)
    midc(S, n, mp, rs0)
    fx[1:n] = f[1:n]
    pfi[1:n] = 2.0 * pi * rs0 * S.mid1.c3[1:n] * fx[1:n]
    S.dfm2.psi8[1:n] = (dm0[1:n] - dm0[0:n - 1]) / ha[1:n]
    dfmaxc = S.dfm3e.dfmaxc
    dfmaxc[0] = 0.0
    dfmaxc[1:n] = np.cumsum(pfi[1:n] * ha[1:n])
    S.dfm3.dfmax[0] = 0.0
    S.dfm3.dfmax[1:n] = dfmaxc[1:n]
    S.dfm4.q[1:n] = -pfi[1:n] / S.dfm2.psi8[1:n]


# ---------------------------------------------------------------- p', ff'
def pp_calc(S):
    """``pp_calc`` (ndop1_new2_400.f:2005): ``p`` from ``te0, tq0, pne`` and ``pp = -dp/dpsi``."""
    n = int(S.n_m.n)
    pi, rs0 = float(S.ge1.pi), float(S.ge1e.rs0)
    p, pp = S.dfm4.p, S.dfm4.pp
    p[:n] = (S.en2.te0[:n] + S.en2.tq0[:n]) * S.en1.pne[:n] * 200.0 * 1.0e-6
    pp[1:n] = -(p[1:n] - p[0:n - 1]) / (S.ge3.ha[1:n] * S.dfm2.psi8[1:n]) * 2.0 * pi * rs0
    pp[0] = pp[1]


def tokk(S, n, rs0):
    """``TOKK`` (diter_1.f:387): ``tok1`` from ``c2*psi``, then ``pff``, ``pt02``, ``qdg``."""
    pi = float(S.ge1.pi)
    c2, c3 = S.mid1.c2, S.mid1.c3
    vi, s = S.mid2.vi, S.mid2.spo
    ai, ha = S.ge3.ai, S.ge3.ha
    psi = S.dfm2.psi8
    c20, tok1 = S.dfm11.c20, S.dfm11.tok1
    dkof = 10.0 / (4.0 * pi)
    c20[0] = 0.0
    c20[1:n] = -c2[1:n] * psi[1:n]
    aak, bbk, _ = interp(c20[:n], ai[:n], n)
    tok1[1:n] = dkof * (2.0 * aak[1:] * ai[1:n] + bbk[1:]) / s[1:n]
    tok1[0] = tok1[1]
    tok = float(_ssum(np.concatenate([[0.0], tok1[1:n] * s[1:n] * ha[1:n]])))
    tok = tok - 0.5 * tok1[n - 1] * s[n - 1] * ha[n - 1]
    S.dfm5.pt02 = tok
    pp = S.dfm4.pp
    S.dfm4.pff[1:n] = -(2.0 * s[1:n] / (c3[1:n] * 2.0 * pi * rs0)
                        * (tok1[1:n] / dkof + pp[1:n] * vi[1:n] / (rs0 * s[1:n])))
    pnor = 6.25e8
    qdg = (1.0e-6 * pnor) * (tok1[1:n] * 1.0e3) * np.abs(S.en9e.volt[1:n]) * s[1:n] / (2.0 * pi * vi[1:n])
    S.en9.qdg[1:n] = np.abs(qdg)


def pff_calc(S):
    """``pff_calc`` (ndop1_new2_400.f:2070): ``TOKK`` then ``f`` from ``ff'`` inward from ``f(n) = bt0``, cell-centred."""
    n = int(S.n_m.n)
    pi, rs0 = float(S.ge1.pi), float(S.ge1e.rs0)
    tokk(S, n, rs0)
    f, pff, psi, ha = S.dfm4.f, S.dfm4.pff, S.dfm2.psi8, S.ge3.ha
    f[n - 1] = S.dfm7.bt0
    fsqrt0 = float(f[n - 1]) ** 2
    for i in range(n, 1, -1):
        fprime = -float(pff[i - 1])
        fhelp = fprime * (float(psi[i - 1]) / (2.0 * pi * rs0))
        fsqrt0 = fsqrt0 - fhelp * float(ha[i - 1])
        f[i - 2] = math.sqrt(fsqrt0)
    fx = S.pol2.fx
    fx[1:n] = 0.5 * (f[1:n] + f[0:n - 1])
    fx[0] = fx[1]
    f[:n] = fx[:n]


def ppx_pffx(S):
    """``ppx_pffx`` (ndop1_new2_400.f:1901): ``pp, pff`` (cells, ``dm0`` grid) to ``ppx, pffx`` on ``a``.

    The ``inter_h0`` calls have no effect on COMMON (their value is discarded).
    """
    n = int(S.n_m.n)
    dm0, ai, a = S.dfm2.dm0, S.ge3.ai, S.ge3.a
    if int(S.ge2.ntay) > 0:
        S.pol5.psend = (dm0[n - 1] - dm0[0]) * 2.0 * ai[n - 1]
    poa = np.zeros(n)
    poa[1:] = np.sqrt((dm0[1:n] - dm0[0]) / (dm0[n - 1] - dm0[0]))
    aiz = np.zeros(n + 1)
    aiz[1:n] = 0.5 * (poa[1:] + poa[:-1])
    pp, pff = S.dfm4.pp, S.dfm4.pff
    pp[0] = pp[1]
    pff[0] = pff[1]
    pp[n] = 0.0
    pff[n] = 0.0
    aiz[n] = 1.0
    ppx, pffx = S.pol6.ppx, S.pol6.pffx
    for i in range(2, n):
        ppx[i - 1] = feet_p(pp[:n + 1], aiz, float(a[i - 1]), ppx[i - 1])
        pffx[i - 1] = feet_p(pff[:n + 1], aiz, float(a[i - 1]), pffx[i - 1])
    ppx[0] = ppx[1]
    pffx[0] = pffx[1]
    ppx[n - 1] = 0.0
    pffx[n - 1] = 0.0
    S.pol6d.ppxd[:n] = ppx[:n]
    S.pol6d.pffxd[:n] = pffx[:n]


def ppx_pffx_corr2(S):
    """``ppx_pffx_corr2`` (ndop1_new2_400.f:4461): flatten the outer 20 % of ``ppx, pffx`` and ramp them to 0 at the edge."""
    n = int(S.n_m.n)
    n_pol = int(0.8 * n)
    for arr in (S.pol6.ppx, S.pol6.pffx):
        av = float(_ssum(arr[n_pol:n])) / float(n - n_pol)
        i_max = int(0.5 * (n_pol + n))
        v1 = float(arr[n_pol - 1])
        for i in range(n_pol, i_max + 1):
            arr[i - 1] = v1 + (av - v1) * float(i - n_pol) / float(i_max - n_pol)
        vmax = float(arr[i_max - 1])
        for i in range(i_max, n + 1):
            arr[i - 1] = vmax * (1.0 - float(i - i_max) / float(n - i_max))


def ppx_pffx_save(S, k_save, memo):
    """``ppx_pffx_save`` (write_eqdsk_scen_tok.f:318): ``k_save=1`` stores ``ppx, pffx, psval``; otherwise restores them.

    The store is DINA's ``save`` arrays, kept in ``memo['ppx_pffx_save']`` (zeros before the first store).
    """
    n = int(S.n_m.n)
    buf = memo.setdefault("ppx_pffx_save", (np.zeros(NPO), np.zeros(NPO), np.zeros(NPO)))
    arrs = (S.pol6.ppx, S.pol6.pffx, S.eq11.psval)
    if int(k_save) == 1:
        for b, a in zip(buf, arrs):
            b[:n] = a[:n]
    else:
        for b, a in zip(buf, arrs):
            a[:n] = b[:n]


# ---------------------------------------------------------------- shape, index, beta, q
def spline(x, y, yp1=1.1e30, ypn=1.1e30):
    """``spline`` (spline.f:265), Numerical Recipes."""
    n = len(x)
    y2 = np.zeros(n)
    u = np.zeros(n)
    if yp1 > 0.99e30:
        y2[0] = u[0] = 0.0
    else:
        y2[0] = -0.5
        u[0] = (3.0 / (x[1] - x[0])) * ((y[1] - y[0]) / (x[1] - x[0]) - yp1)
    for i in range(1, n - 1):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
                / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
    if ypn > 0.99e30:
        qn = un = 0.0
    else:
        qn = 0.5
        un = (3.0 / (x[n - 1] - x[n - 2])) * (ypn - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]))
    y2[n - 1] = (un - qn * u[n - 2]) / (qn * y2[n - 2] + 1.0)
    for k in range(n - 2, -1, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
    return y2


def splint(xa, ya, y2a, x):
    """``splint`` (spline.f:302): bisection as in DINA (assumes increasing ``xa``)."""
    n = len(xa)
    klo, khi = 1, n
    while khi - klo > 1:
        k = (khi + klo) // 2
        if xa[k - 1] > x:
            khi = k
        else:
            klo = k
    h = xa[khi - 1] - xa[klo - 1]
    if h == 0.0:
        return float(ya[n // 2])
    a = (xa[khi - 1] - x) / h
    b = (x - xa[klo - 1]) / h
    return float(a * ya[klo - 1] + b * ya[khi - 1] + ((a ** 3 - a) * y2a[klo - 1] + (b ** 3 - b) * y2a[khi - 1]) * (h ** 2) / 6.0)


def golden2(x, y, y2, ax, bx, cx):
    """``golden2`` (spline.f): golden-section minimum of the spline, ``tol = 1e-3``."""
    r = 0.61803399
    c = 1.0 - r
    tol = 1.0e-3
    x0, x3 = ax, cx
    if abs(cx - bx) > abs(bx - ax):
        x1 = bx
        x2 = bx + c * (cx - bx)
    else:
        x2 = bx
        x1 = bx - c * (bx - ax)
    f1 = splint(x, y, y2, x1)
    f2 = splint(x, y, y2, x2)
    while abs(x3 - x0) > tol * (abs(x1) + abs(x2)):
        if f2 < f1:
            x0, x1 = x1, x2
            x2 = r * x1 + c * x3
            f1 = f2
            f2 = splint(x, y, y2, x2)
        else:
            x3, x2 = x2, x1
            x1 = r * x2 + c * x0
            f2 = f1
            f1 = splint(x, y, y2, x1)
    return (x1, f1) if f1 < f2 else (x2, f2)


def triang(x, y):
    """``triang`` (spline.f:1): minimum of the natural spline ``y(x)`` through 5 points."""
    n = len(x)
    y2 = spline(x, y)
    return golden2(x, y, y2, x[0], x[n // 2], x[n - 1])


def trian(S):
    """``trian`` (add.f:635): triangularity and elongations of the boundary surface ``i = n``."""
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    xb = S.eq4.xpl[n - 1, :mp]
    yb = S.eq4.ypl[n - 1, :mp]
    zmag = float(S.eq4.ypl[0, 0])
    zmax, zmin = -1.0e5, 1.0e5
    j_zmax = j_zmin = 0
    for j in range(2, mp):
        if yb[j - 1] >= zmax:
            zmax = float(yb[j - 1])
            j_zmax = j
        if yb[j - 1] <= zmin:
            zmin = float(yb[j - 1])
            j_zmin = j
    xleft = min(1.0e8, float(xb[1:mp - 1].min()))
    xright = max(-1.0e8, float(xb[1:mp - 1].max()))
    nk = 2
    sl = slice(j_zmin - nk - 1, j_zmin + nk)
    rmin, zmin = triang(xb[sl].copy(), yb[sl].copy())
    sl = slice(j_zmax - nk - 1, j_zmax + nk)
    x_g2, y_g2 = triang(-xb[sl], -yb[sl])
    rmax, zmax = -x_g2, -y_g2
    eu = 0.5 * (xright - xleft)
    rout = 0.5 * (xleft + xright)
    g = S.graf1
    g.el_up = (zmax - zmag) / eu
    g.el_dw = (zmag - zmin) / eu
    g.tri_up = (rout - rmax) / eu
    g.tri_dw = (rout - rmin) / eu
    g.tri = 0.5 * (float(g.tri_up) + float(g.tri_dw))


def index_calc(S):
    """``index_calc`` (neq0_sep_lim_32.f:1188): decay index of the external field and ``bz_pl`` at the axis.

    ``fluxc8.work`` is scratch that DINA leaves holding ``psext`` in (r, z)
    Fortran order. The four probe evaluations at axis +-5 cm only print.
    """
    x, y, dx, dy = _grid(S)
    nr, nz = x.size, y.size
    pext = S.eq1e.psext.reshape(nr, nz)
    ppl = S.eq1.pspl.reshape(nr, nz)
    urr, vrr = float(S.cont13e.rmag), float(S.cont13.zmag)
    pdd = geom.boxd1(pext, x, y, dx, dy, urr, vrr)
    bz_ext = pdd[1] / urr
    if abs(bz_ext) < 1.0e-8:
        bz_ext = -1.0e-8 if bz_ext < 0 else 1.0e-8
    S.fluxc17.f_index = -urr / bz_ext * (pdd[4] / urr - pdd[1] / urr ** 2)
    pdd = geom.boxd1(ppl, x, y, dx, dy, urr, vrr)
    S.c_smal_1.bz_pl = pdd[1] / urr
    S.fluxc8.work[:nr * nz] = pext.ravel(order="F")


def bta(S, n=None, m=None, rs0=None):
    """``BTA(n, m, rs0)`` (diter_1.f:1): beta values, internal inductance, poloidal/toroidal energy, S and V.

    DINA calls it as ``BTA(n, mp, RS0)``; those are the defaults.
    """
    n = int(S.n_m.n) if n is None else int(n)
    m = int(S.n_m.mp) if m is None else int(m)
    rs0 = float(S.ge1e.rs0) if rs0 is None else float(rs0)
    pi = float(S.ge1.pi)
    tpl = float(S.ge1e.tpl)
    bt0 = float(S.dfm7.bt0)
    psi, ha = S.dfm2.psi8[:n], S.ge3.ha[:n]
    p, f, pp, pff = S.dfm4.p[:n], S.dfm4.f[:n], S.dfm4.pp[:n], S.dfm4.pff[:n]
    pcoef = 1.0e6 / (4.0 * pi)
    _, ds, uc, g22 = _cells(S, n, m)
    psii, hi, fi = psi[1:, None], ha[1:, None], f[1:, None]
    sg = np.sqrt(g22)
    gg = uc * ds
    bpj = sg / (2.0 * pi * gg)
    bpol = -bpj * psii * hi * 1.0e3
    dl_b = _ssum(sg)
    bpb = _ssum(bpol * sg)
    epol = float(_ssum((bpol ** 2 * ds * uc / (8.0 * pi)).ravel()))
    dlint = float(_ssum((bpol ** 2 * ds * uc).ravel()))
    si = _ssum(ds)
    vi = _ssum(ds * uc)
    dbsi = _ssum(ds / uc ** 2)
    dbvi = _ssum(ds / uc)
    s = float(_ssum(si))
    v = float(_ssum(vi))
    pc = 0.5 * (p[1:] + p[:-1])
    fc = (f[1:] * rs0 * 1.0e3) ** 2
    ppc = -pp[1:] / rs0
    pffc = -pff[1:] * 0.5 * rs0
    p0c = float(_ssum(pc * vi))
    f0c = float(_ssum(fc * dbvi))
    p1c = float(_ssum(pc * si))
    f1c = float(_ssum(fc * dbsi))
    p2c = p1c
    tkp = float(_ssum(ppc * vi))
    tkf = float(_ssum(pffc * dbvi))
    bp_0 = bpb / dl_b
    S.mid6.bp_0[1:n] = bp_0
    bpbound1 = float(bp_0[-1])
    bpbound = bpbound1 * 1.0e-3
    S.eq13.bpbound = bpbound
    tkp = tkp * 10.0 / (4.0 * pi)
    tkf = tkf * 10 / (4.0 * pi)
    tk = tkp + tkf
    p1c = p1c / s
    f1c = f1c / s
    p0c = p0c / v
    f0c = f0c / v
    dlint = dlint / v
    d = S.dfm12
    d.bet2 = pcoef * (8.0 * pi) * p0c / f0c
    d.betpc = tkp / tk
    r_avr = v / s
    bt = bt0 * rs0 / r_avr
    d.bett = pcoef * (8.0 * pi) * p0c / (bt * 1.0e3) ** 2
    d.betj = pcoef * (8.0 * pi) * p0c / bpbound1 ** 2
    S.dfm15.uli = 2.0 * epol * 100.0 / (tpl * 1.0e3) ** 2 / float(S.mid6.r_m[n - 1])
    d.dlint = dlint / (bpbound * 1.0e3) ** 2
    d.tk, d.tkp, d.tkf = tk, tkp, tkf
    S.v_surface.volume = v * 2.0 * pi * 1.0e-6
    S.v_surface.surface = s * 1.0e-4
    S.v_epol.epol = 2.0 * pi * epol * 1.0e-7 * 1.0e-6
    del p2c


def q_calc(S, memo=None):
    """``q_calc`` (neq0_sep_lim_32.f:672, the one linked; ``dina_add.f`` is not built): ``q_95``, ``q_99``.

    ``f`` from ``pffx`` on the ``psval`` grid, then ``q = rs0 f(psi) * contour
    integral dl / (2 pi R |grad psi|)`` on the 95 % and 99 % flux contours.
    Leaves the 99 % contour in ``x11/y11`` (and its first curve in ``xp1/yp1``
    when ``fluxc1`` is in the state). ``f8(1)`` is a never-set local (0).
    """
    memo = _memo(memo)
    x, y, dx, dy = _grid(S)
    psi = S.eq1.psi
    n = int(S.n_m.n)
    pi, rs0 = float(S.ge1.pi), float(S.ge1e.rs0)
    psval, pffx = S.eq11.psval[:n], S.pol6.pffx
    f8 = np.zeros(n)
    f8[n - 1] = S.dfm7.bt0
    fsqrt0 = float(f8[n - 1]) ** 2
    ps_1 = 0.5 * (psval[n - 1] + psval[n - 2])
    for i in range(n - 1, 1, -1):
        fprime = -float(pffx[i - 1])
        ps_0 = ps_1
        ps_1 = 0.5 * (psval[i - 1] + psval[i - 2])
        psi_i = ps_0 - ps_1
        fsqrt0 = fsqrt0 - fprime * psi_i / rs0
        f8[i - 1] = math.sqrt(fsqrt0)
    f8_i = float(memo.get("q_calc.f8_i", 0.0))
    r0, z0 = float(S.point1.r0), float(S.point1.z0)
    delta0 = float(S.fluxc2.delta0)
    for ii, frac in ((1, 0.95), (2, 0.99)):
        aval = psval[0] - frac * (psval[0] - psval[n - 1])
        f8_i = float(feet_p(f8, psval, aval, f8_i))
        dcur = 1.0e-11 * (abs(aval) + 1.0)
        pts = geom.fluxcont_points(psi, x, y, aval, dcur)
        c = geom.sort_first_curve(pts, r0, z0, delta0)
        mc = len(c)
        S.fluxc4.mcurve = mc
        S.fluxc4.x11[:mc] = c[:, 0]
        S.fluxc4.y11[:mc] = c[:, 1]
        if "fluxc1" in S.blocks:
            S.fluxc1.xp1[0, :mc] = c[:, 0]
            S.fluxc1.yp1[0, :mc] = c[:, 1]
        dhal = np.sqrt((c[1:, 0] - c[:-1, 0]) ** 2 + (c[1:, 1] - c[:-1, 1]) ** 2)
        pdd = geom.boxd(psi, x, y, dx, dy, c[:, 0], c[:, 1])
        gradpsi = np.sqrt(pdd[1] ** 2 + pdd[2] ** 2)
        dint2 = 1.0 / (2.0 * pi * c[:, 0]) / gradpsi
        c3_i = float(_ssum(np.concatenate([[0.0], 0.5 * (dint2[1:] + dint2[:-1]) * dhal])))
        q_i = rs0 * c3_i * f8_i
        if ii == 1:
            S.halo5.q_95 = q_i
        else:
            S.graf2.q_99 = q_i
    memo["q_calc.f8_i"] = f8_i
