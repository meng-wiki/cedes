"""M3b: one ``ptoke1`` call (neq0_sep_lim_32.f 10-245) and its subroutines.

Every function reads and writes the DINA COMMON blocks in ``S`` the way the
Fortran routine of the same name does. ``st`` is ``cedes.dmod.static.Static``
(start-up Green's matrices and DINA's ``save`` counters).

Algorithm changes against DINA, all with the same inputs and outputs:
* ``buneto`` (Buneman cyclic reduction) is a DST-I-in-Z, tridiagonal-in-R
  solve of the same five-point system (``CEDES_DMOD_POISSON=superlu`` selects
  the pre-factored sparse LU of ``cedes-iter-v1``);
* point loops of ``boxd``, ``pl_integ``, ``psi_plb``, ``cur_dens``,
  ``pl_out`` and the Green's sums are vectorized.
"""
from __future__ import annotations

import math
import os

import numpy as np

from cedes.dmod import _nb
from cedes.dmod import c1_accel
from cedes.dmod import geom
from cedes.equilibrium.dina_picard import fp

if os.environ.get("CEDES_DMOD_POISSON", "dst") == "superlu":
    from cedes.equilibrium.dina_picard import solve_dirichlet
else:
    from cedes.dmod._poisson import solve_dirichlet

PI = math.pi

# Label 2005 defer box. ``pl_integ`` has no ``st`` argument, so the flag lives here
# as well as in ``st.memo["_lp_defer"]`` (removed before the step returns).
_LP = None
_CUR_XY = {}
_CUR_BUF = {}


def _grid(S):
    e = S.eq1
    return e.x, e.y, float(e.dx), float(e.dy)


def _pspl2(S):
    return S.eq1.pspl.reshape(S.eq1.x.size, S.eq1.y.size)


def _boxd_psi(S, xx, zz):
    x, y, dx, dy = _grid(S)
    if np.ndim(xx) == 0:
        return geom.boxd1(S.eq1.psi, x, y, dx, dy, float(xx), float(zz))
    return geom.boxd(S.eq1.psi, x, y, dx, dy, xx, zz)


def _spoint(S, rw, zw):
    x, y, dx, dy = _grid(S)
    return geom.spoint(S.eq1.psi, x, y, dx, dy, rw, zw)


# ---------------------------------------------------------------- psi_tot
def br_bz_rus_kav(S):
    """Pin the magnetic axis at ``(rref, zref)`` with four ``brad``/``bvert`` corrections."""
    x, y, dx, dy = _grid(S)
    c13, c13e, con1, con2, c9 = S.cont13, S.cont13e, S.con1, S.con2, S.cont9
    r, z, p, _ = _spoint(S, c13e.rmag, c13.zmag)
    c13e.rmag, c13.zmag, S.fluxc6.pmag = r, z, p
    c13e.zmag0 = c13.zmag
    c13e.rmag0 = c13e.rmag
    rref, zref = float(con2.rref), float(con1.zref)
    xx2 = (x * x / (2.0 * rref))[:, None]
    yz = (y - zref)[None, :]
    for _ in range(4):
        pdd = _boxd_psi(S, rref, zref)
        brad_p = -pdd[2]
        bvert_p = -pdd[1]
        c9.brad = c9.brad + brad_p
        con2.bvert = con2.bvert + bvert_p
        S.eq1.psi[...] = S.eq1.psi + brad_p * yz + bvert_p * xx2
        r, z, p, _ = _spoint(S, rref, zref)
        c13e.rmag, c13.zmag, S.fluxc6.pmag = r, z, p
    S.pol4.um = c13e.rmag
    S.pol4.vm = c13.zmag


def psi_tot(S, st):
    x, y, dx, dy = _grid(S)
    nr, nz = S.eq1.psi.shape
    npf = int(S.pf1.npf)
    ncam = int(S.ves2.ncam)
    api = float(S.fluxc7.api)
    coef = float(S.fluxc7.coef)
    fl = _nb.cols(st["eq3"].fluxarr, npf)
    ves = _nb.cols(st["eq10"].vesarr, ncam)
    from cedes.dmod.jax_kernels import at

    ps_pf = at(fl, S.pf1.pf[:npf])
    ps0 = ps_pf + at(ves, S.ves1.tcam[:ncam])
    psext = ps0 * api
    S.eq1e.psext[:] = psext
    fj = S.v_jp.f_jp
    tok_test = float(np.sum(fj)) * coef * dx * dy
    den = tok_test + 1.0e-8
    S.vic_003.psi_pf = float(np.sum(ps_pf * fj)) * coef * dx * dy * 1.0e-5 / den
    S.vic_psi_av.psipl_av = float(np.sum(S.eq1.pspl * fj / api)) * coef * dx * dy * 1.0e-5 / den
    S.vic_psi_av.psiext_av = float(np.sum(psext * fj / api)) * coef * dx * dy * 1.0e-5 / den
    S.ves9.tokc = float(np.sum(S.ves1.tcam[:ncam]))
    om = float(S.eq12.omega)
    psi0 = (S.eq1.pspl + psext).reshape(nr, nz)
    S.eq1.psi[...] = om * psi0 + (1.0 - om) * S.eq1g.psi_g
    S.cont13e.rmag = S.pol4.um
    S.cont13.zmag = S.pol4.vm
    r, z, p, _ = _spoint(S, S.cont13e.rmag, S.cont13.zmag)
    S.cont13e.rmag, S.cont13.zmag, S.fluxc6.pmag = r, z, p
    dist = math.hypot(r - S.pol4.um, z - S.pol4.vm)
    if dist > float(S.ge7.eu):
        raise NotImplementedError("mag_ax: axis jumped further than eu")
    S.pol4.um = S.cont13e.rmag
    S.pol4.vm = S.cont13.zmag
    kz, kr = int(S.con1.kzref), int(S.con2.krref)
    if kz == 1 and kr == 1:
        rref, zref = float(S.con2.rref), float(S.con1.zref)
        S.eq1.psi[...] = (S.eq1.psi + S.cont9.brad * (y - zref)[None, :]
                          + S.con2.bvert * (x * x / (2.0 * rref))[:, None])
        br_bz_rus_kav(S)
        return
    raise NotImplementedError(f"psi_tot branch kzref={kz} krref={kr}")


# ---------------------------------------------------------------- limiter / separatrix
def pom_lim(S):
    x, y = S.eq1.x, S.eq1.y
    nr, nz = x.size, y.size
    e = S.eq2e
    e.xue[:5] = [x[nr - 3], x[2], x[2], x[nr - 3], x[nr - 3]]
    e.yue[:5] = [y[nz - 3], y[nz - 3], y[2], y[2], y[nz - 3]]
    e.kex = 5
    m = int(S.n_m.m)
    ke = int(S.eq2.ke)
    pom, tet = geom.pomin_m(S.eq7.tetq[:m], S.pol4.um, S.pol4.vm, S.eq2.xu[:ke], S.eq2.yu[:ke], float(S.ge7.eu))
    S.fluxc2.pom[:m] = pom
    S.eq7.tetq[:m] = tet
    if int(S.keys7.i_c) == 1:
        raise NotImplementedError("pom_lim with i_c=1")


def psi_b(S):
    """Separatrix / limiter flux. Writes ``psep``, ``rsep``, ``zsep``, ``ksepa``."""
    x, y, dx, dy = _grid(S)
    psi = S.eq1.psi
    m = int(S.n_m.m)
    um, vm = float(S.pol4.um), float(S.pol4.vm)
    eu, elong = float(S.ge7.eu), float(S.ge7.elong)
    sinus, cosin = S.eq6.sinus[:m], S.eq6.cosin[:m]
    pom = S.fluxc2.pom[:m]
    abeg = 0.5 * eu
    ukref = um + abeg * cosin
    vkref = vm + elong * abeg * sinus
    i3 = 2
    pom_m = pom[1]
    for i in range(3, m):
        if pom[i - 1] < pom_m:
            i3 = i
    pocoef = 0.1 * float(S.fluxc2.delta0)
    psepa, rsepa, zsepa, _isep, _ks = geom.separatrix1(
        psi, x, y, dx, dy, 2, m - 1, i3, m, ukref, vkref, um, vm, pom, sinus, cosin, pocoef, -1.0e14)
    if rsepa is None:
        raise FloatingPointError("separatrix1 found nothing")
    posepa = math.hypot(rsepa - um, zsepa - vm)
    ksepa = 1
    for i in range(2, m):
        if abs(posepa - pom[i - 1]) < 1.0e-4:
            ksepa = 0
            S.eq14e.rsep_pf = rsepa
            S.eq14e.zsep_pf = zsepa
            psepa = float(_boxd_psi(S, rsepa, zsepa)[0])
    psep = -1.0e12
    rsep = zsep = 0.0
    if ksepa != 0:
        rs, zs, ps, ok = _spoint(S, rsepa, zsepa)
        rsep, zsep, psep = rs, zs, ps
        if ok and math.hypot(rsep, zsep) <= 1.25 * math.hypot(dx, dy):
            psep = -1.0e12
    if psepa > psep and ksepa == 0:
        psep, rsep, zsep = psepa, rsepa, zsepa
    if abs(psep) > 1.0e10:
        psep, rsep, zsep = psepa, rsepa, zsepa
    if ksepa == 0:
        ke = int(S.eq2.ke)
        xu, yu = S.eq2.xu[:ke], S.eq2.yu[:ke]
        d = np.hypot(xu - rsep, yu - zsep)
        i_min = ke - int(np.argmin(d[::-1]))
        i1 = max(i_min - 1, 2)
        i2 = min(i_min + 1, ke)
        ok = True
        for i in range(i1 - 1, i2 + 1):
            xx, zz = xu[i - 1], yu[i - 1]
            jv = int((1.0 + geom.ERRT) * (1.0 + (zz - y[0]) / dy))
            iv = int((1.0 + geom.ERRT) * (1.0 + (xx - x[0]) / dx))
            if iv < 1 or iv >= x.size or jv < 1 or jv >= y.size:
                ok = False
                break
        if ok:
            n_div = 500
            us, vs = [], []
            for i in range(i1, i2 + 1):
                dxx = (xu[i - 1] - xu[i - 2]) / n_div
                dyy = (yu[i - 1] - yu[i - 2]) / n_div
                jj = np.arange(1, n_div + 1, dtype=float)
                us.append(xu[i - 2] + dxx * jj)
                vs.append(yu[i - 2] + dyy * jj)
            us = np.concatenate(us)
            vs = np.concatenate(vs)
            pl = _boxd_psi(S, us, vs)[0]
            k = int(np.argmax(pl))
            if pl[k] > psep:
                psep, rsep, zsep = float(pl[k]), float(us[k]), float(vs[k])
        else:
            S.fluxc6.psep, S.eq15.rsep, S.eq15.zsep, S.c_ge5.ksepa = psep, rsep, zsep, ksepa
            return
    S.fluxc6.psep = psep
    S.eq15.rsep = rsep
    S.eq15.zsep = zsep
    S.c_ge5.ksepa = ksepa


def caet2_many(um, vm, rt, zt, xu, yu):
    """``caet2`` (ndop_4.f) for many points ``(rt, zt)``: 1 where the segment from
    ``(um, vm)`` crosses the polygon ``(xu, yu)`` an even number of times."""
    out = np.empty(np.size(rt), dtype=int)
    _nb.caet2(float(um), float(vm), np.ascontiguousarray(rt, dtype=np.float64), np.ascontiguousarray(zt, dtype=np.float64),
              np.ascontiguousarray(xu, dtype=np.float64), np.ascontiguousarray(yu, dtype=np.float64), out)
    return out


def caet2_many_py(um, vm, rt, zt, xu, yu):
    rt = np.asarray(rt, float)[:, None]
    zt = np.asarray(zt, float)[:, None]
    x1, x2 = xu[1:][None, :], xu[:-1][None, :]
    y1, y2 = yu[1:][None, :], yu[:-1][None, :]
    r, z = geom.sec_many(x1, x2, y1, y2, rt, um, zt, vm)
    d1 = np.sqrt((x1 - r) * (x1 - r) + (y1 - z) * (y1 - z))
    d2 = np.sqrt((x2 - r) * (x2 - r) + (y2 - z) * (y2 - z))
    d3 = np.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
    ok = (r > 0.0) & (np.abs(d3 - (d1 + d2)) < 0.01)
    e1 = np.sqrt((r - um) * (r - um) + (z - vm) * (z - vm))
    e2 = np.sqrt((r - rt) * (r - rt) + (z - zt) * (z - zt))
    e3 = np.sqrt((rt - um) * (rt - um) + (zt - vm) * (zt - vm))
    ok &= np.abs(e3 - (e1 + e2)) < 0.01
    k = ok.sum(axis=1)
    dr = r[:, :, None] - r[:, None, :]
    dz = z[:, :, None] - z[:, None, :]
    same = np.sqrt(dr * dr + dz * dz) <= 0.01
    n = r.shape[1]
    same &= ok[:, :, None] & ok[:, None, :] & ~np.eye(n, dtype=bool)[None]
    k = k - same.sum(axis=(1, 2))
    return (k % 2 == 0).astype(int)


def separ_coor2_lim(S, memo, snap):
    """``separ_coor2_lim_c`` (neq0_sep_lim_32.f): crossings of ``psep2`` on the limiter above ``zsep2``.

    ``snap`` holds the inputs ``second_sep`` passes (axis, ``psep2``, ``rsep2``,
    ``zsep2``, ``ksepa``, the ``eq2e`` polygon and ``psi``).
    """
    v8, cl = S.vic_008, S.c_separ2_lim
    if "sep2_lim_xu" not in memo:
        ke1 = int(S.eq2.ke)
        xu1, yu1 = S.eq2.xu[:ke1], S.eq2.yu[:ke1]
        xs, ys = [xu1[0]], [yu1[0]]
        for i in range(1, ke1):
            for k in range(1, 11):
                xs.append(xu1[i - 1] + float(k) / 10.0 * (xu1[i] - xu1[i - 1]))
                ys.append(yu1[i - 1] + float(k) / 10.0 * (yu1[i] - yu1[i - 1]))
        if len(xs) > 1999:
            raise RuntimeError("separ_coor2_lim: ke > 1999 (DINA stops)")
        memo["sep2_lim_xu"] = np.array(xs)
        memo["sep2_lim_yu"] = np.array(ys)
    xu, yu = memo["sep2_lim_xu"], memo["sep2_lim_yu"]
    rmag, zmag, pmag = snap["rmag"], snap["zmag"], snap["pmag"]
    psep2, rsep2, zsep2 = snap["psep2"], snap["rsep2"], snap["zsep2"]
    psi = snap["psi"]
    x, y, dx, dy = _grid(S)
    inside = caet2_many(rmag, zmag, xu, yu, snap["xue"], snap["yue"]) == 1
    psi_lim = np.full(xu.size, 1.0e12)
    idx = np.nonzero(inside)[0]
    psi_lim[idx] = geom.boxd_psi_many(psi, x, y, dx, dy, xu[idx], yu[idx])
    r_lim, z_lim = [], []
    p1a = psi_lim[:-1]
    p2a = psi_lim[1:]
    # Same two filters as the scalar loop. NaN comparisons are false, so a NaN
    # segment is not dropped here and still runs the original test below.
    drop = (np.abs(p1a) > 5.0e11) | (np.abs(p2a) > 5.0e11) | ((p1a - psep2) * (p2a - psep2) > 0.0)
    for i in np.nonzero(~drop)[0] + 1:
        p1, p2 = float(psi_lim[i - 1]), float(psi_lim[i])
        if abs(p1) > 5.0e11 or abs(p2) > 5.0e11:
            continue
        if (p1 - psep2) * (p2 - psep2) > 0.0:
            continue
        ps_1, ps_2 = p1, p2
        xu_1, yu_1, xu_2, yu_2 = float(xu[i - 1]), float(yu[i - 1]), float(xu[i]), float(yu[i])
        i_int = 0
        while True:
            urr = xu_1 + (psep2 - ps_1) / (ps_2 - ps_1) * (xu_2 - xu_1)
            vrr = yu_1 + (psep2 - ps_1) / (ps_2 - ps_1) * (yu_2 - yu_1)
            psep_2 = float(geom.boxd1(psi, x, y, dx, dy, urr, vrr)[0])
            if (ps_1 - psep2) * (psep_2 - psep2) <= 0.0:
                ps_2, xu_2, yu_2 = psep_2, urr, vrr
            else:
                ps_1, xu_1, yu_1 = psep_2, urr, vrr
            i_int += 1
            if not (abs(psep_2 - psep2) > 1.0e-5 * pmag and i_int <= 5):
                break
        if vrr > zsep2:
            r_lim.append(urr)
            z_lim.append(vrr)
    n_lim = len(r_lim)
    if n_lim > cl.r_lim.size:
        raise RuntimeError("separ_coor2_lim: more than 100 crossings")
    cl.r_lim[:n_lim] = r_lim
    cl.z_lim[:n_lim] = z_lim
    cl.n_lim = n_lim
    v8.rsep2_gr = v8.zsep2_gr = v8.rsep2_l = v8.zsep2_l = v8.rsep2_r = v8.zsep2_r = 0.0
    if snap["ksepa"] == 1:
        v8.rsep2_gr, v8.zsep2_gr = rsep2, zsep2
        for r, z in zip(r_lim, z_lim):
            if r <= rsep2 and z >= zsep2:
                v8.rsep2_l, v8.zsep2_l = r, z
        for r, z in zip(r_lim, z_lim):
            if r >= rsep2 and z >= zsep2:
                v8.rsep2_r, v8.zsep2_r = r, z


def second_sep(S, st):
    """``second_sep_c``: the upper (second) X-point, mirrored from the lower one through the axis."""
    if _LP is not None and _LP.get("on"):
        kex = int(S.eq2e.kex)
        _LP["ss"] = {
            "psi": np.array(S.eq1.psi, copy=True),
            "ksepa": int(S.c_ge5.ksepa),
            "zmag": float(S.cont13.zmag), "rmag": float(S.cont13e.rmag),
            "zsep": float(S.eq15.zsep), "rsep": float(S.eq15.rsep),
            "pmag": float(S.fluxc6.pmag), "kex": kex,
            "xue": np.array(S.eq2e.xue[:kex], copy=True),
            "yue": np.array(S.eq2e.yue[:kex], copy=True),
        }
        if _LP["ss"]["ksepa"] != 0:
            _LP["ss_full"] = _LP["ss"]
        return
    _second_sep_now(S, st)


def _second_sep_now(S, st):
    c2, v8 = S.c_ramp2, S.vic_008
    v8.rsep2_r = v8.zsep2_r = 0.0
    if int(S.c_ge5.ksepa) == 0:
        c2.zsep2 = c2.rsep2 = 0.0
        return
    zs = 2.0 * float(S.cont13.zmag) - float(S.eq15.zsep)
    rs = float(S.eq15.rsep)
    rs, zs, ps, _ok = _spoint(S, rs, zs)
    c2.rsep2, c2.zsep2, c2.psep2 = rs, zs, ps
    if abs(ps) > 5.0e11:
        c2.rsep2 = c2.zsep2 = 0.0
    else:
        kex = int(S.eq2e.kex)
        separ_coor2_lim(S, st.memo, {
            "psi": S.eq1.psi, "rmag": float(S.cont13e.rmag), "zmag": float(S.cont13.zmag),
            "pmag": float(S.fluxc6.pmag), "psep2": float(ps), "rsep2": float(rs), "zsep2": float(zs),
            "xue": S.eq2e.xue[:kex], "yue": S.eq2e.yue[:kex], "ksepa": int(S.c_ge5.ksepa)})


def flush_ptoke1(S, memo):
    """Write the ``pl_out`` outputs that ``ptoke1`` defers to the end of the iterations."""
    pend = memo.pop("pl_out_pending", None)
    if pend:
        _pl_out_tail(S, pend)


# ---------------------------------------------------------------- boundary
def bound_coor(S):
    x, y, dx, dy = _grid(S)
    psi = S.eq1.psi
    f6 = S.fluxc6
    delta0 = float(S.fluxc2.delta0)
    aval = float(f6.pbound)
    m = int(S.n_m.m)
    mp = int(S.n_m.mp)
    um, vm = float(S.pol4.um), float(S.pol4.vm)
    cur = None
    for inte in range(1, 12):
        if inte > 10:
            break
        dcur = 1.0e-11 * (abs(aval) + 1.0)
        pts = geom.fluxcont_points(psi, x, y, aval, dcur)
        cur = geom.sort_first_curve(pts, float(S.point1.r0), float(S.point1.z0), delta0)
        if math.hypot(*(cur[0] - cur[-1])) > delta0:
            aval = aval + 1.0e-2 * float(f6.delaval)
            continue
        break
    pom, rxb, zxb = geom.pomin_pet_r(S.eq7.tetq[:m], um, vm, cur[:, 0], cur[:, 1], S.fluxc2.pom[:m])
    mc = len(rxb)
    S.fluxc4.mcurve = mc
    S.fluxc4.x11[:mc] = rxb
    S.fluxc4.y11[:mc] = zxb
    S.fluxc2.pom[:m] = pom
    e8 = S.eq8
    j = np.arange(1, m - 1)
    e8.xbound[j] = um + S.eq6.cosin[j] * pom[j]
    e8.ybound[j] = vm + S.eq6.sinus[j] * pom[j]
    jb = m - 1
    e8.jbound = jb
    e8.xbound[0] = e8.xbound[jb - 1]
    e8.ybound[0] = e8.ybound[jb - 1]
    jj = np.arange(1, mp - 1)
    S.pol4.uk[jj] = e8.xbound[jj]
    S.pol4.vk[jj] = e8.ybound[jj]
    S.pol4.uk[mp - 1] = S.pol4.uk[1]
    S.pol4.vk[mp - 1] = S.pol4.vk[1]
    S.pol4.uk[0] = S.pol4.uk[mp - 2]
    S.pol4.vk[0] = S.pol4.vk[mp - 2]


def pl_integ(S):
    if _LP is not None and _LP.get("on"):
        _LP["pli"] = _snap_bounds(S)
        return
    _pl_integ_now(S)


def _pl_integ_now(S):
    x, y, dx, dy = _grid(S)
    nr, nz = x.size, y.size
    jb = int(S.eq8.jbound)
    xb = S.eq8.xbound[1:jb]
    yb = S.eq8.ybound[1:jb]
    k = jb - 1
    pspl2 = _pspl2(S)
    fpl = float(np.sum(geom.boxd(pspl2, x, y, dx, dy, xb, yb)[0])) / k
    pdd = _boxd_psi(S, xb, yb)
    grad = np.sqrt(pdd[1] ** 2 + pdd[2] ** 2)
    S.fluxc6.dr_h = float(np.sum(grad)) / k
    bpol = np.empty(jb)
    bpol[1:] = grad / xb
    bpol[0] = bpol[jb - 1]
    dl = np.hypot(np.diff(S.eq8.xbound[:jb]), np.diff(S.eq8.ybound[:jb]))
    tok_p = float(np.sum(0.5 * (bpol[1:] + bpol[:-1]) * dl))
    S.eq13.bpbound = tok_p / float(np.sum(dl))
    tok_p *= float(S.fluxc7.coef)
    S.dfm5.pt01 = tok_p
    S.eq15.pll = fpl * 2.0 * PI / float(S.ge1e.tpl)
    psext2 = S.eq1e.psext.reshape(nr, nz)
    S.fluxc3.work[:] = psext2.ravel(order="F")
    fpl = float(np.sum(geom.boxd(psext2, x, y, dx, dy, xb, yb)[0])) / k
    S.fluxc9.fdd = 2.0 * PI * fpl


def psi_plb(S):
    if _LP is not None and _LP.get("on"):
        _LP["plb"] = _snap_bounds(S)
        return
    _psi_plb_now(S)


def _psi_plb_now(S):
    jb = int(S.eq8.jbound)
    xb = S.eq8.xbound[:jb]
    yb = S.eq8.ybound[:jb]
    pdd = _boxd_psi(S, xb[1:], yb[1:])
    bpol = np.empty(jb)
    bpol[1:] = np.sqrt(pdd[1] ** 2 + pdd[2] ** 2) / xb[1:]
    bpol[0] = bpol[jb - 1]
    dlb = np.hypot(np.diff(xb), np.diff(yb))
    tokb = 0.5 * (bpol[1:] + bpol[:-1]) * dlb * float(S.fluxc7.coef)
    um_ = 0.5 * (xb[1:] + xb[:-1])
    vm_ = 0.5 * (yb[1:] + yb[:-1])
    g = fp(xb[1:, None], um_[None, :], yb[1:, None], vm_[None, :])
    fpl = float(np.sum(g @ tokb)) / (jb - 1)
    S.c_dave1.ps_plb = fpl * 1.0e-5


def bunem_coef(S):
    b = S.bunemn
    b.m = S.eq1.x.size - 1
    b.n = S.eq1.y.size - 1
    b.shift = S.eq1.x[0]
    b.dr = S.eq1.dx
    b.dz = S.eq1.dy
    b.s = (float(S.eq1.dx) / float(S.eq1.dy)) ** 2


# ---------------------------------------------------------------- current
def pp_pff_mat(S):
    n = int(S.n_m.n)
    psix = (np.arange(1, 503, dtype=float) - 1.0) / 500.0
    poa = S.ge3.a[:n]
    S.c_pp_pff.ppm[:] = geom.linear_many(S.pol6.ppx[:n], poa, psix)
    S.c_pp_pff.pffm[:] = geom.linear_many(S.pol6.pffx[:n], poa, psix)


def cur_dens(S):
    """Returns ``(al1, f)``; ``f`` is written into ``v_jp.f_jp`` as the caller passes it."""
    x, y, dx, dy = _grid(S)
    nr, nz = x.size, y.size
    mc = int(S.fluxc4.mcurve)
    xp, yp = S.fluxc4.x11[:mc], S.fluxc4.y11[:mc]
    jb = int(S.eq8.jbound)
    xb, yb = S.eq8.xbound[:jb], S.eq8.ybound[:jb]
    zmax = -1.0e8
    zmin = 1.0e8
    rmax = rmin = 0.0
    for j in range(jb):
        if yb[j] >= zmax:
            zmax, rmax = yb[j], xb[j]
        if yb[j] <= zmin:
            zmin, rmin = yb[j], xb[j]
    xleft = float(np.min(xp))
    xright = float(np.max(xp))
    S.eq23.xleft = xleft
    S.eq23.xright = xright
    eu = 0.5 * (xright - xleft)
    bheight = 0.5 * (zmax - zmin)
    g7 = S.ge7
    g7.eu = eu
    g7.zout = 0.5 * (zmax + zmin)
    g7.rout = 0.5 * (xleft + xright)
    g7.elong = bheight / eu
    zmag = float(S.cont13.zmag)
    gr = S.graf1
    gr.el_up = (zmax - zmag) / eu
    gr.el_dw = (zmag - zmin) / eu
    gr.tri_up = (g7.rout - rmax) / eu
    gr.tri_dw = (g7.rout - rmin) / eu
    gr.tri = 0.5 * (gr.tri_up + gr.tri_dw)
    e15 = S.eq15
    if int(S.c_ge5.ksepa) == 1:
        S.vic_elong.elong_sep = 0.5 * (zmax - e15.zsep) / eu
    e15.zsepdw = e15.zsep
    if zmin <= e15.zsepdw:
        e15.zsepdw = zmin
        e15.rsepdw = rmin
    e15.zsepup = e15.zsep
    if zmax >= e15.zsepup:
        e15.zsepup = zmax
        e15.rsepup = rmax
    pp_pff_mat(S)
    f6 = S.fluxc6
    pmag, pbound, psep = float(f6.pmag), float(f6.pbound), float(f6.psep)
    psi = S.eq1.psi
    key = (x.tobytes(), y.tobytes())
    xy = _CUR_XY.get(key)
    if xy is None:
        X, Y = np.meshgrid(x, y, indexing="ij")
        _CUR_XY.clear()
        _CUR_XY[key] = (X, Y)
        X, Y = _CUR_XY[key]
    else:
        X, Y = xy
    buf = _CUR_BUF.get((nr, nz))
    if buf is None:
        buf = (np.empty(nr * nz), np.empty(nr * nz), np.empty(nr * nz),
               np.empty((nr, nz)), np.empty((nr, nz)))
        _CUR_BUF[(nr, nz)] = buf
    f00, xi, yi, unor, f = buf
    n = _nb.cur_inside(np.ascontiguousarray(psi), X, Y, zmin, zmax, xleft, xright, dx, dy,
                       psep, pbound, pmag, S.c_pp_pff.ppm, S.c_pp_pff.pffm, float(S.ge1e.rs0),
                       f00, xi, yi, unor, f)
    S.c_grib1.u_nor[1:-1, 1:-1] = unor[1:-1, 1:-1]
    f00v = f00[:n]
    tok = float(np.sum(f00v))
    S.vic_rz_cur.r_cur = float(np.sum(f00v * xi[:n])) / tok
    S.vic_rz_cur.z_cur = float(np.sum(f00v * yi[:n])) / tok
    tok = tok * float(S.fluxc7.coef) * dx * dy
    al1 = float(S.ge1e.tpl) / tok
    S.eq8.xbound[jb] = S.eq8.xbound[1]
    S.eq8.ybound[jb] = S.eq8.ybound[1]
    fj = S.v_jp.f_jp.reshape(nr, nz)
    fj[1:-1, 1:-1] = f[1:-1, 1:-1]
    return al1, S.v_jp.f_jp


def pl_out(S, st, f):
    x, y, dx, dy = _grid(S)
    nr, nz = x.size, y.size
    coef1 = float(S.fluxc7.coef1)
    coef = float(S.fluxc7.coef)
    f2 = f.reshape(nr, nz)
    fi = np.zeros_like(f2)
    fi[1:-1, 1:-1] = f2[1:-1, 1:-1]
    fv = fi.ravel()
    d = st.memo.get("_lp_defer")
    defer = d is not None and d.get("on")
    if not defer:
        _pl_diag(S, st, fv, coef1)
    from cedes.dmod.jax_kernels import at

    npf = int(S.pf1.npf)
    S.pf7.plasma[:npf] = at(fv, _nb.cols(st["eq3"].fluxarr, npf)) * coef1
    ncam = int(S.ves2.ncam)
    S.ves1.psp[:ncam] = at(fv, _nb.cols(st["eq10"].vesarr, ncam)) * coef1
    if defer:
        d["seq"] += 1
        fv_c = np.array(fv, dtype=np.float64, copy=True)
        d["fv"] = fv_c
        d["coef1"] = coef1
        d["pl"] = {"fv": fv_c, "coef1": coef1, "seq": d["seq"]}
    st.memo.setdefault("pl_out_pending", []).append((f.copy(), coef, coef1))


def _pl_diag(S, st, fv, coef1):
    """Loop and probe Green's products of ``pl_out`` (the two wide slices)."""
    from cedes.dmod.jax_kernels import at

    kl = int(S.loop1.kloop)
    if kl > 0:
        S.loop6.psloopp[:kl] = at(fv, _nb.cols(st["loop5"].pslgreen, kl)) * coef1
    kp = int(S.probe1.kprobe)
    if kp > 0:
        S.probe5.bprobep[:kp] = at(fv, _nb.cols(st["probe4"].bprgreen, kp)) * coef1


def lp_defer_begin(st):
    """Start deferring diagnostics that label 2005 does not read.

    ``loopflux`` / ``probefield`` (and the loop/probe part of ``pl_out``), plus
    ``pl_integ``, ``psi_plb`` and ``second_sep``. Crossing and ``ptoke0`` do not
    call this. The box is replayed by :func:`lp_defer_end` when the loop exits.
    """
    global _LP
    box = {"on": True, "seq": 0, "pl": None, "lp": None, "fv": None, "coef1": None,
           "pli": None, "plb": None, "ss": None, "ss_full": None}
    st.memo["_lp_defer"] = box
    _LP = box


def _snap_bounds(S):
    return {
        "jb": int(S.eq8.jbound),
        "xb": np.array(S.eq8.xbound, copy=True),
        "yb": np.array(S.eq8.ybound, copy=True),
        "psi": np.array(S.eq1.psi, copy=True),
        "pspl": np.array(S.eq1.pspl, copy=True),
        "psext": np.array(S.eq1e.psext, copy=True),
        "coef": float(S.fluxc7.coef),
        "tpl": float(S.ge1e.tpl),
    }


def _put_bounds(S, s):
    S.eq8.jbound = s["jb"]
    S.eq8.xbound[:] = s["xb"]
    S.eq8.ybound[:] = s["yb"]
    S.eq1.psi[...] = s["psi"]
    S.eq1.pspl[:] = s["pspl"]
    S.eq1e.psext[:] = s["psext"]
    S.fluxc7.coef = s["coef"]
    S.ge1e.tpl = s["tpl"]


def _replay_bounds(S, snap, fn):
    cur = _snap_bounds(S)
    _put_bounds(S, snap)
    fn(S)
    _put_bounds(S, cur)


def _replay_ss(S, st, snap):
    cur_psi = np.array(S.eq1.psi, copy=True)
    cur = (
        int(S.c_ge5.ksepa), float(S.cont13.zmag), float(S.cont13e.rmag),
        float(S.eq15.zsep), float(S.eq15.rsep), float(S.fluxc6.pmag), int(S.eq2e.kex),
        np.array(S.eq2e.xue[:snap["kex"]], copy=True),
        np.array(S.eq2e.yue[:snap["kex"]], copy=True),
    )
    S.eq1.psi[...] = snap["psi"]
    S.c_ge5.ksepa = snap["ksepa"]
    S.cont13.zmag = snap["zmag"]
    S.cont13e.rmag = snap["rmag"]
    S.eq15.zsep = snap["zsep"]
    S.eq15.rsep = snap["rsep"]
    S.fluxc6.pmag = snap["pmag"]
    S.eq2e.kex = snap["kex"]
    S.eq2e.xue[:snap["kex"]] = snap["xue"]
    S.eq2e.yue[:snap["kex"]] = snap["yue"]
    _second_sep_now(S, st)
    S.eq1.psi[...] = cur_psi
    S.c_ge5.ksepa = cur[0]
    S.cont13.zmag = cur[1]
    S.cont13e.rmag = cur[2]
    S.eq15.zsep = cur[3]
    S.eq15.rsep = cur[4]
    S.fluxc6.pmag = cur[5]
    S.eq2e.kex = cur[6]
    S.eq2e.xue[:snap["kex"]] = cur[7]
    S.eq2e.yue[:snap["kex"]] = cur[8]


def lp_defer_end(S, st, force=False):
    """Replay the last deferred call. ``force`` ignores the step-end trap switch.

    ``CEDES_DMOD_LP_DEFER=late`` keeps the record until ``dina2`` asks with
    ``force=True`` (after ``time_step``). That is the bug the 1.202 s regression
    checks: ``loop3`` then differs, because ``time_step`` has already copied
    ``psf1a`` into ``psf1a0``.
    """
    global _LP
    if not force and os.environ.get("CEDES_DMOD_LP_DEFER") == "late":
        return
    d = st.memo.pop("_lp_defer", None)
    _LP = None
    if not d or not d.get("on"):
        return
    if d.get("pli") is not None:
        _replay_bounds(S, d["pli"], _pl_integ_now)
    if d.get("plb") is not None:
        _replay_bounds(S, d["plb"], _psi_plb_now)
    if d.get("ss_full") is not None:
        _replay_ss(S, st, d["ss_full"])
    ss = d.get("ss")
    if ss is not None and ss["ksepa"] == 0:
        S.c_ramp2.rsep2 = 0.0
        S.c_ramp2.zsep2 = 0.0
        S.vic_008.rsep2_r = 0.0
        S.vic_008.zsep2_r = 0.0
    from cedes.dmod import m0_init as m0

    lp = d.get("lp")
    pl = d.get("pl")
    if lp is not None:
        if lp.get("fv") is not None:
            _pl_diag(S, st, lp["fv"], lp["coef1"])
        m0.loopflux_at(S, lp["tcam"], lp["pf"], lp["tay"], lp["psf1a0"])
        m0.probefield_at(S, lp["tcam"], lp["pf"])
    if pl is not None and (lp is None or pl["seq"] > lp["seq"]):
        _pl_diag(S, st, pl["fv"], pl["coef1"])


_PL_OUT_XY = {}


def _pl_out_tail(S, calls):
    """``curr_d`` and ``fluxc11`` as the ``pl_out`` calls of ``calls`` (in order) leave them.

    Each call rewrites ``[:npl]`` only, so an entry keeps the value of the last
    call whose ``npl`` covers it. Nothing reads these blocks before the step ends.
    """
    x, y = S.eq1.x, S.eq1.y
    f, coef, coef1 = calls[-1]
    S.c_imas_curr_d.curr_d[...] = f.reshape(x.size, y.size) * coef
    key = (x.tobytes(), y.tobytes())
    if key not in _PL_OUT_XY:
        X, Y = np.meshgrid(x, y, indexing="ij")
        _PL_OUT_XY.clear()
        _PL_OUT_XY[key] = (X.ravel().copy(), Y.ravel().copy())
    X, Y = _PL_OUT_XY[key]
    fc = S.fluxc11
    w = 0
    for i, (f, coef, coef1) in enumerate(reversed(calls)):
        m = np.abs(f) > 1.0e-5
        npl = int(np.count_nonzero(m))
        if i == 0:
            fc.npl = npl
        if npl > w:
            fc.pl_cur[w:npl] = (f[m] * coef1)[w:]
            fc.x_cur[w:npl] = X[m][w:]
            fc.y_cur[w:npl] = Y[m][w:]
            w = npl


# ---------------------------------------------------------------- free-boundary Poisson
def _buneto(S, sib2):
    """Interior of ``buneto``: solve the five-point system with the edge of ``sib2`` as ``-psi``."""
    x, y = S.eq1.x, S.eq1.y
    bnd = -sib2
    sol = solve_dirichlet(x, y, sib2, bnd)
    out = sib2.copy()
    out[1:-1, 1:-1] = -sol[1:-1, 1:-1]
    return out


def g_calc(S, al1, f):
    x = S.eq1.x
    nr, nz = x.size, S.eq1.y.size
    dz = float(S.bunemn.dz)
    work = (-f.reshape(nr, nz) * al1 * x[:, None])
    sib = np.zeros((nr, nz))
    sib[1:-1, 1:-1] = 0.5 * work[1:-1, 1:-1] * dz ** 2
    out = _buneto(S, sib)
    S.fluxc3.sib[:] = out.ravel()
    S.c_bound3.g[...] = -out


def _bnd_points(x, y):
    """Boundary nodes of ``bndmat_c``: counter-clockwise from (r1, z1), closed (2ni+2nj-3 points)."""
    ni, nj = x.size, y.size
    xk = np.concatenate([x[:ni], np.full(nj - 1, x[-1]), x[ni - 2::-1], np.full(nj - 1, x[0])])
    yk = np.concatenate([np.full(ni, y[0]), y[1:], np.full(ni - 1, y[-1]), y[nj - 2::-1]])
    return xk, yk


def _bint(X, Y, R0, Z0, R1, Z1):
    """``bint`` (pet.f) with I=1, for field points never within H/4 of a segment midpoint."""
    def d(x1, y1, x2, y2):
        return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    H = d(R0, Z0, R1, Z1)
    eps = 1.0e-8 * H

    def tint(T, pscal, pvec):
        return (T - pscal) * (0.5 * np.log(pvec ** 2 + (T - pscal) ** 2 + eps ** 2) - 1.0) + pvec * np.arctan((T - pscal) / (pvec + eps))

    RM = 0.5 * (R0 + R1)
    ZM = 0.5 * (Z0 + Z1)
    DTM = d(X, Y, RM, ZM)
    DFM = d(-X, Y, RM, ZM)
    if np.any(DTM < 0.25 * H):
        raise NotImplementedError("bint near-midpoint branch")
    pscal = ((-X - R0) * (R1 - R0) + (Y - Z0) * (Z1 - Z0)) / H
    pvec = ((-X - R0) * (Z1 - Z0) - (Y - Z0) * (R1 - R0)) / H
    W = tint(H, pscal, pvec) - tint(0.0, pscal, pvec)
    pscal = ((X - R0) * (R1 - R0) + (Y - Z0) * (Z1 - Z0)) / H
    pvec = ((X - R0) * (Z1 - Z0) - (Y - Z0) * (R1 - R0)) / H
    W = W - (tint(H, pscal, pvec) - tint(0.0, pscal, pvec))
    W = (W - H * np.log(DFM / DTM)) * DFM
    E = fp(X, RM, Y, ZM) / (4.0 * 3.14159265358 / 5.0)
    F = E * H + 0.25 * W
    return F / 3.14159265358


def bndmat(S, st):
    """``bndmat_c``: boundary nodes into ``c_bound1`` and ``green_b(ibc, ib)`` (kept in ``st.memo``)."""
    x, y = S.eq1.x, S.eq1.y
    xk, yk = _bnd_points(x, y)
    nb = xk.size
    S.c_bound1.x_bb[:nb] = xk
    S.c_bound1.y_bb[:nb] = yk
    nbnd = nb - 1
    X = xk[None, :nbnd]
    Y = yk[None, :nbnd]
    st.memo["green_b"] = _bint(X, Y, xk[:nbnd, None], yk[:nbnd, None], xk[1:, None], yk[1:, None]).reshape(nbnd, nbnd)
    return st.memo["green_b"]


def green_b(S, st):
    gb = st.memo.get("green_b")
    if gb is None:
        xk, yk = _bnd_points(S.eq1.x, S.eq1.y)
        nbnd = xk.size - 1
        gb = _bint(xk[None, :nbnd], yk[None, :nbnd], xk[:nbnd, None], yk[:nbnd, None], xk[1:, None], yk[1:, None]).reshape(nbnd, nbnd)
        st.memo["green_b"] = gb
    return gb


def bound_pet(S, st):
    x = S.eq1.x
    dr, dz = float(S.eq1.dx), float(S.eq1.dy)
    g = S.c_bound3.g
    ni, nj = g.shape
    gb = green_b(S, st)
    nbnd = gb.shape[0]
    d = np.zeros(nbnd + 1)
    d[0] = 0.0
    g[0, 0] = 0.0
    # Four edges. Reads are interior nodes, writes are the boundary, so the
    # per-element ``g / (dz * x)`` (or ``dr * r12``) does not depend on order.
    nbot = ni - 2
    d[1:1 + nbot] = g[1:ni - 1, 1] / (dz * x[1:ni - 1])
    g[1:ni - 1, 0] = 0.0
    p = 1 + nbot
    d[p] = 0.0
    g[ni - 1, 0] = 0.0
    p += 1
    r12 = 0.5 * (x[ni - 1] + x[ni - 2])
    nright = nj - 2
    d[p:p + nright] = g[ni - 2, 1:nj - 1] / (dr * r12)
    g[ni - 1, 1:nj - 1] = 0.0
    p += nright
    d[p] = 0.0
    g[ni - 1, nj - 1] = 0.0
    p += 1
    itop = np.arange(ni - 2, 0, -1)
    d[p:p + itop.size] = g[itop, nj - 2] / (dz * x[itop])
    g[itop, nj - 1] = 0.0
    p += itop.size
    d[p] = 0.0
    g[0, nj - 1] = 0.0
    p += 1
    r12 = 0.5 * (x[0] + x[1])
    jleft = np.arange(nj - 2, 0, -1)
    d[p:p + jleft.size] = g[1, jleft] / (dr * r12)
    g[0, jleft] = 0.0
    p += jleft.size
    d[p] = 0.0
    ib = p
    S.c_bound3.dgdn[:ib + 1] = d[:ib + 1]
    dg = (d[:nbnd] + d[1:nbnd + 1]) * 0.5
    S.c_bound3.dgdn[:nbnd] = dg
    from cedes.dmod.jax_kernels import at

    psib = at(dg, gb)
    S.c_bound3.psi_bound[:nbnd] = psib
    ui = S.c_pet2.ui
    k = 0
    ui[:, 0] = psib[k:k + ni]
    k += ni
    ui[ni - 1, 1:] = psib[k:k + nj - 1]
    k += nj - 1
    ui[ni - 2::-1, nj - 1] = psib[k:k + ni - 1]
    k += ni - 1
    ui[0, nj - 2:0:-1] = psib[k:k + nj - 2]


def b_temp(S):
    nr, nz = S.eq1.x.size, S.eq1.y.size
    p2 = _pspl2(S)
    ui = S.c_pet2.ui
    p2[:, 0] = ui[:, 0]
    p2[:, nz - 1] = ui[:, nz - 1]
    p2[0, :] = ui[0, :]
    p2[nr - 1, :] = ui[nr - 1, :]


def psi_pl(S, al1, f):
    x = S.eq1.x
    nr, nz = x.size, S.eq1.y.size
    dz = float(S.eq1.dy)
    p2 = _pspl2(S)
    work = -f.reshape(nr, nz) * al1 * x[:, None]
    sib = np.zeros((nr, nz))
    sib[:, 0] = -p2[:, 0]
    sib[:, -1] = -p2[:, -1]
    sib[0, :] = -p2[0, :]
    sib[-1, :] = -p2[-1, :]
    sib[1:-1, 1:-1] = 0.5 * work[1:-1, 1:-1] * dz ** 2
    out = _buneto(S, sib)
    u = -out
    S.fluxc3.sib[:] = out.ravel()
    S.fluxc3.u[:] = u.ravel()
    inner = (slice(1, -1), slice(1, -1))
    err = np.abs(u[inner] - p2[inner]) / (np.abs(p2[inner]) + 1.0e-3)
    errm = float(np.max(err))
    p2[inner] = u[inner]
    S.eq1.psi[inner] = p2[inner] + S.eq1e.psext.reshape(nr, nz)[inner]
    return errm


# ---------------------------------------------------------------- driver
def ptoke1(S, st, pptab, fptab):
    """One ``ptoke1_c`` call. ``pptab``/``fptab`` are the caller's arrays (scaled in place)."""
    x, y, dx, dy = _grid(S)
    S.fluxc2.delta0 = 1.2 * math.sqrt(dx * dx + dy * dy)
    S.fluxc7.coef = 10.0 / (4.0 * PI)
    S.fluxc7.api = 1.0 / (2.0 * PI)
    S.c_bound4.i_bound = int(S.c_bound4.i_bound) + 1
    pspl_temp = S.eq1.pspl.copy()
    psi_tot(S, st)
    S.eq1g.psi_g[...] = S.eq1.psi
    S.pol4.um = S.cont13e.rmag
    S.pol4.vm = S.cont13.zmag
    pom_lim(S)
    psi_b(S)
    second_sep(S, st)
    S.point1.r0 = S.pol4.um
    S.point1.z0 = S.pol4.vm
    f6 = S.fluxc6
    f6.delaval = f6.pmag - f6.psep
    f6.pbound = f6.psep + float(S.halo15.e_sep) * f6.delaval
    bound_coor(S)
    pl_integ(S)
    psi_plb(S)
    bunem_coef(S)
    n = int(S.n_m.n)
    poa = S.ge3.a[:n]
    S.eq11.psval[0] = f6.pmag
    S.eq11.psval[1:n] = f6.pmag + poa[1:n] ** 2 * (f6.pbound - f6.pmag)
    S.pol5.psend = (S.eq11.psval[n - 1] - S.eq11.psval[0]) * 2.0 * PI * 2.0 * S.ge3.ai[n - 1]
    S.eq11.psval[n] = f6.pbound
    al1, f = cur_dens(S)
    S.fluxc7.coef1 = al1 * dx * dy * float(S.fluxc7.coef)
    pl_out(S, st, f)
    if int(S.keys2.key_b) == 1:
        raise NotImplementedError("pspl_b1")
    if int(S.c_bound4.i_bound) == 1:
        bndmat(S, st)
    g_calc(S, al1, f)
    bound_pet(S, st)
    b_temp(S)
    errm = psi_pl(S, al1, f)
    S.efit5.it1 = 1 if errm > float(S.ge4.eps2) else 0
    S.eq8.alfa0 = S.eq8.alfa0 * al1
    S.pol6.ppx[:n] *= al1
    S.pol6.pffx[:n] *= al1
    pptab[:n] *= al1
    fptab[:n] *= al1
    S.eq1.pspl[:] = c1_accel.mix(st.memo, pspl_temp, S.eq1.pspl) if c1_accel.AA else 0.5 * (pspl_temp + S.eq1.pspl)
    S.eq1.psi[...] = S.eq1g.psi_g
    return errm, al1
