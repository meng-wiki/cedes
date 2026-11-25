"""M3a: fixed-disk equilibrium ``ptoke0`` (neqm.f 1-246) and the two
``equil_c`` phase drivers that use it (n_matlab_kav.f).

* ``ptoke0_step``: body of ``equil_c`` for ``key_equil = 2|3, i_en2 >= 1``
  (n_matlab_kav.f 428-705): ``dopp_in`` while ``tt <= tt_end``, the 0-D entry
  block, the ``tpl`` ramp with ``ptoke0`` and the 0-D transport, then the
  circuit/diagnostic tail and the crossing test of line 680.
* ``crossing_step``: label 1001 -> 1218, the first free-boundary step
  (tpl ramp end, two ``ptoke1`` loops, ``map_tor``, ``pp_calc`` ..., circuit).
* ``equil_c_step``: entry bookkeeping (lines 231-260) plus the two above.

Routines ported by other modules are called through the registry ``R`` with
their Fortran name, always as ``R[name](S, st)``; ``default_registry(st)``
wraps the modules already in ``cedes.dmod``. Routines ported here are used
directly and can be overridden through ``R`` too.

``equil_c`` save locals live in ``st.memo['equil_c']``: ``ksteps``,
``nsteps`` (set by the entry block at ``tt > tt_end``), ``tt1``, ``i_en3``.
Locals of ``equil()`` that are never assigned keep DINA's zero
initialisation: ``i_gen = i_pres = i_ktm = n_pas = 0``, ``i_c0 = 0``,
``psi_eav = 0``.

Routines that only write files, or return before touching COMMON, are no-ops
here: ``write_data_in_time_kav``, ``time_out_kav``, ``write_fc``,
``brz_vec_r``, ``kpl_out``, ``write_surf``, ``write_prof0``,
``dump_full_diagnostics``, ``ppx_pffx_save`` (its saved copy is only read by
``ppx_pffx_save(0)``, which this path never calls).
"""
from __future__ import annotations

import math
import os

import numpy as np

from cedes.dmod import geom
from cedes.dmod import m3_ptoke1 as m3
from cedes.equilibrium.dina_picard import fp

I_GEN = 0
I_PRES = 0
I_C0 = 0
PSI_EAV = 0.0


def _memo(st):
    return st.memo.setdefault("equil_c", {})


def _call(R, name, S, st):
    fn = R.get(name)
    if fn is None:
        raise KeyError(f"registry has no routine {name!r}")
    return fn(S, st)


# ---------------------------------------------------------------- ptoke0
def ptoke0(S, st):
    """``ptoke0`` (neqm.f 1-246): uniform-current disk at ``(r0, z0)``, radius ``eu``.

    ``fluxc3.work`` is ``buneto`` scratch.
    """
    x, y = S.eq1.x, S.eq1.y
    dx, dy = float(S.eq1.dx), float(S.eq1.dy)
    nr, nz = x.size, y.size
    pi = float(S.ge1.pi)
    b = S.bunemn
    b.m = nr - 1
    b.n = nz - 1
    b.shift = x[0]
    b.dr = dx
    b.dz = dy
    b.s = (dx / dy) ** 2
    tpl = float(S.ge1e.tpl)
    eu = float(S.ge7.eu)
    r0, z0 = float(S.point1.r0), float(S.point1.z0)
    curd = tpl / (pi * eu ** 2)
    S.fluxc7.coef = 10.0 / (4.0 * pi)
    S.fluxc7.api = 1.0 / (2.0 * pi)
    coef = float(S.fluxc7.coef)
    S.fluxc7.coef1 = dx * dy * coef
    X, Y = np.meshgrid(x, y, indexing="ij")
    dist = np.sqrt((X - r0) ** 2 + (Y - z0) ** 2)
    work = np.where(dist > eu, 0.0, curd)
    tok = float(np.sum(work)) * coef * dx * dy
    al1 = tpl / tok
    f = (work * al1).ravel()
    m3.pl_out(S, st, f)

    pspl2 = S.eq1.pspl.reshape(nr, nz)
    edge = np.zeros((nr, nz), bool)
    edge[:, 0] = edge[:, -1] = edge[0, :] = edge[-1, :] = True
    pspl2[edge] = tpl * fp(r0, X[edge], z0, Y[edge]) / (2.0 * pi)

    sib = np.zeros((nr, nz))
    sib[edge] = -pspl2[edge]
    w = -f.reshape(nr, nz) * x[:, None]
    sib[1:-1, 1:-1] = 0.5 * w[1:-1, 1:-1] * dy ** 2
    out = m3._buneto(S, sib)
    S.fluxc3.sib[:] = out.ravel()
    S.fluxc3.u[:] = -out.ravel()
    pspl2[1:-1, 1:-1] = -out[1:-1, 1:-1]

    npf, ncam = int(S.pf1.npf), int(S.ves2.ncam)
    from cedes.dmod.jax_kernels import at

    ps0 = at(st["eq3"].fluxarr[:, :npf], S.pf1.pf[:npf]) + at(st["eq10"].vesarr[:, :ncam], S.ves1.tcam[:ncam])
    S.eq1e.psext[:] = ps0 * float(S.fluxc7.api)
    psi = pspl2 + S.eq1e.psext.reshape(nr, nz)
    S.eq1.psi[...] = psi
    S.eq1g.psi_g[...] = psi
    S.eq12.pspl0[:] = psi.ravel()


# ---------------------------------------------------------------- 0-D bookkeeping
def _raw_view(S, sym, off, count, dtype):
    b = S.raw[sym]
    return b[off:off + count * np.dtype(dtype).itemsize].view(dtype)


NIMP = 100
NPO1 = 2


def imp_time_step(S, st=None):
    """``imp_time_step`` (break_new.f 2836): ``den0_imp = den_imp``, ``den0_imp_n = den_imp_n``."""
    if "c_div25" in S.blocks:
        from cedes.dmod import m7_zerod
        return m7_zerod.imp_time_step(S)
    n_rad = int(S.c_nrad.n_rad)
    n_imp_tot = int(_raw_view(S, "c_div34_", NIMP * 8, 1, "<i4")[0])
    sz = NIMP * NIMP * NPO1
    den = _raw_view(S, "c_div25_", 0, sz, "<f8").reshape((NIMP, NIMP, NPO1), order="F")
    den0 = _raw_view(S, "c_div25_", sz * 8, sz, "<f8").reshape((NIMP, NIMP, NPO1), order="F")
    n_imp = _raw_view(S, "c_div25_", 2 * sz * 8, NIMP, "<i4")
    for j in range(n_imp_tot):
        k = int(n_imp[j])
        den0[j, :k, :n_rad] = den[j, :k, :n_rad]
    szn = NIMP * NPO1
    dn = _raw_view(S, "c_div30_", 0, szn, "<f8").reshape((NIMP, NPO1), order="F")
    dn0 = _raw_view(S, "c_div30_", szn * 8, szn, "<f8").reshape((NIMP, NPO1), order="F")
    dn0[:n_imp_tot, :n_rad] = dn[:n_imp_tot, :n_rad]


def in_neut_0d(S, st=None):
    """``in_neut_0d`` (break_new.f 1790): ``n_rad = 1``, ``den_neut = n0``, ``den = 10 n_i``."""
    S.c_nrad.n_rad = 1
    S.c_div30.den_neut[0] = S.c_break1.n0_s
    S.c_div7.den[0] = S.c_break2.n_i_s * 10.0


def in_imp_0d(S, st=None):
    """``in_imp_0d`` (break_new.f 2109): two impurities, neutral densities from ``dens_imp_neut``."""
    S.c_div34.n_imp_tot = 2
    n_rad = int(S.c_nrad.n_rad)
    dn = S.c_imp_out1.dens_imp_neut
    v_v0 = float(S.c_break4.v_v0_s)
    nip = S.c_div34.z_imp.size
    for i in range(n_rad):
        for j in range(2):
            S.c_div30.den_imp_n[j, i] = dn[j]
            S.c_div35.den_imp_tot[j] = dn[j] * v_v0
            S.c_div34.z_imp[:nip] = np.arange(1, nip + 1, dtype=float)
            S.c_div25.den_imp[j, :nip, i] = 0.0


def neut_time_step(S, st=None):
    """``neut_time_step`` (break_new.f 2907): ``den0_neut = den_neut``."""
    if "c_div30" in S.blocks:
        from cedes.dmod import m7_zerod
        return m7_zerod.neut_time_step(S)
    n_rad = int(S.c_nrad.n_rad)
    szn = NIMP * NPO1
    npo = S.dfm2.psi8.size
    dneut = _raw_view(S, "c_div30_", 2 * szn * 8, npo, "<f8")
    dneut0 = _raw_view(S, "c_div30_", (2 * szn + npo) * 8, npo, "<f8")
    dneut0[:n_rad] = dneut[:n_rad]


def time_out(S, st=None):
    """``time_out`` (ndop1_new2_400.f 1564): appends ``igr`` rows to ``for042``, then ``igr = 0``."""
    S.igr.igr = 0


def _noop(S, st=None):
    return None


write_data_in_time_kav = time_out_kav = write_fc = brz_vec_r = kpl_out = _noop
write_surf = write_prof0 = dump_full_diagnostics = _noop


def dopp_in(S, st, R):
    """``DOPP_in`` (dop_pet.f 1) for every call after the first.

    The first call (``i_en = 1``, start-up only) is not ported. The output
    routine ``write_data_in_time`` (``maksim_03.wr``, ``vic_018``, ``tri``
    filter) is ``R['write_data_in_time']`` when present.
    """
    S.c_data_in_time2.i_c_data = 2
    S.vic_003.psi_pf = S.fluxc14.vs_pf
    S.vic_psi_av.psiext_av = S.c_ktm_2.vs_ext
    fn = R.get("write_data_in_time")
    if fn is not None:
        fn(S, st)


def bc_state_dump(S, st=None):
    """``bc_state_dump`` (add.f 2200): file dump; COMMON effect is ``efil_6`` min/max of ``pspl0``."""
    p = S.eq12.pspl0
    S.efil_6.psi_min = float(np.min(p))
    S.efil_6.psi_max = float(np.max(p))


# ---------------------------------------------------------------- crossing helpers
def ppx_pffx_tab(S, st=None):
    """``ppx_pffx_tab`` (add.f 547)."""
    n = int(S.n_m.n)
    S.c_tab2.nutab = n
    S.c_tab1.pstab[:n] = S.ge3.a[:n]
    S.c_tab1.pptab[:n] = S.pol6.ppx[:n]
    S.c_tab1.fptab[:n] = S.pol6.pffx[:n]


def lim_mesh(S, st=None):
    """``lim_mesh`` (add.f 601): rectangular quasi-limiter two cells inside the grid."""
    x, y = S.eq1.x, S.eq1.y
    nr, nz = x.size, y.size
    e = S.eq2e
    e.xue[:5] = [x[nr - 3], x[2], x[2], x[nr - 3], x[nr - 3]]
    e.yue[:5] = [y[nz - 3], y[nz - 3], y[2], y[2], y[nz - 3]]
    e.kex = 5


def caet2_many(um, vm, rt, zt, xu, yu):
    """``caet2`` (ndop_4.f 1) for many points: 1 where the point is inside the polygon."""
    rt = np.asarray(rt, float)[:, None]
    zt = np.asarray(zt, float)[:, None]
    x1, x2 = xu[1:][None, :], xu[:-1][None, :]
    y1, y2 = yu[1:][None, :], yu[:-1][None, :]
    r, z = geom.sec_many(x1, x2, y1, y2, rt, um, zt, vm)
    with np.errstate(invalid="ignore"):
        d1 = np.sqrt((x1 - r) ** 2 + (y1 - z) ** 2)
        d2 = np.sqrt((x2 - r) ** 2 + (y2 - z) ** 2)
        d3 = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        hit = (r > 0.0) & (np.abs(d3 - (d1 + d2)) < 0.01)
        e1 = np.sqrt((r - um) ** 2 + (z - vm) ** 2)
        e2 = np.sqrt((r - rt) ** 2 + (z - zt) ** 2)
        e3 = np.sqrt((rt - um) ** 2 + (zt - vm) ** 2)
        hit &= np.abs(e3 - (e1 + e2)) < 0.01
    k = hit.sum(axis=1)
    ita = np.zeros(rt.shape[0], int)
    for p in range(rt.shape[0]):
        kp = int(k[p])
        if kp > 1:
            rr, zz = r[p, hit[p]], z[p, hit[p]]
            d = np.sqrt((rr[:, None] - rr[None, :]) ** 2 + (zz[:, None] - zz[None, :]) ** 2)
            kp -= int(np.count_nonzero(d <= 0.01)) - kp
        ita[p] = 1 if kp % 2 == 0 else 0
    return ita


def ves_pind(S, st=None):
    """``ves_pind`` (neq0_sep_lim_32.f 4051): ``fluxt0 = dx dy sum 1/x`` over points inside the wall."""
    x, y = S.eq1.x, S.eq1.y
    X, Y = np.meshgrid(x, y, indexing="ij")
    ke = int(S.eq2.ke)
    ita = caet2_many(float(S.pol4.um), float(S.pol4.vm), X.ravel(), Y.ravel(), S.eq2.xu[:ke], S.eq2.yu[:ke])
    S.halo9.fluxt0 = float(np.sum(ita / X.ravel())) * float(S.eq1.dx) * float(S.eq1.dy)


def fit_pp_pff(S, x):
    """``fit_pp_pff`` (neq0_sep_lim_32.f 5692): linear read of the 502-point ``c_pp_pff`` table."""
    y = 1.0 + x * 500
    ie = int(y)
    ppm, pffm = S.c_pp_pff.ppm, S.c_pp_pff.pffm
    return ((y - ie) * (ppm[ie] - ppm[ie - 1]) + ppm[ie - 1],
            (y - ie) * (pffm[ie] - pffm[ie - 1]) + pffm[ie - 1])


def feet_lin(psi, x, aval, xp):
    """``feet_lin`` (map.f 1064): last interval holding ``aval``; ``xp`` is kept if none."""
    u = np.asarray(psi, float) - aval
    s = np.nonzero(u[1:] * u[:-1] <= 0.0)[0]
    if s.size:
        i = int(s[-1])
        u1, u2 = u[i], u[i + 1]
        xp = (x[i + 1] * u1 - x[i] * u2) / (u1 - u2 + 1.0e-15)
    return xp


def feet_in(psi, x, aval, xp):
    """``feet_in`` (map.f 980): cubic root in the interval holding ``aval``."""
    n = len(psi)
    n1 = n - 1
    k = 0
    close = np.abs(psi[:n1] - aval) <= 1.0e-5 * abs(aval)
    brk = ~((aval - psi[1:]) * (aval - psi[:n1]) >= 0.0)
    for i in np.nonzero(close | brk)[0]:
        i1 = int(i) + 1
        if close[i]:
            return feet_lin(psi, x, aval, xp)
        if 1 < i1 < n1:
            k += 1
            xp, _ = geom.fit(2, x[i1 - 2], x[i1 - 1], x[i1], x[i1 + 1],
                             psi[i1 - 2], psi[i1 - 1], psi[i1], psi[i1 + 1], x[i1 - 1], aval)
        if i1 == 1:
            k += 1
            xp, _ = geom.fit(2, x[0], x[1], x[2], x[3], psi[0], psi[1], psi[2], psi[3], x[0], aval)
        if i1 == n1:
            k += 1
            xp, _ = geom.fit(2, x[i1 - 3], x[i1 - 2], x[i1 - 1], x[i1],
                             psi[i1 - 3], psi[i1 - 2], psi[i1 - 1], psi[i1], x[i1 - 1], aval)
    if k > 1:
        xp = feet_lin(psi, x, aval, xp)
    return xp


def map_c(S, memo):
    """``map`` (map.f 382): ray maps ``x_map, y_map`` of the ``psval`` surfaces.

    With ``k_map = 1`` the rays of the previous call (``memo['map_c']``) are reused.
    """
    m, n = int(S.n_m.m), int(S.n_m.n)
    sinus, cosin = S.eq6.sinus[:m], S.eq6.cosin[:m]
    pbound = float(S.fluxc6.pbound)
    um, vm = float(S.cont13e.rmag), float(S.cont13.zmag)
    psval = S.eq11.psval[:n]
    x_map, y_map = S.c_map1.x_map, S.c_map1.y_map
    if int(S.c_map3.k_map) != 1:
        x, y, dx, dy = S.eq1.x, S.eq1.y, float(S.eq1.dx), float(S.eq1.dy)
        psi = S.eq1.psi
        pocoef = 0.5 * float(S.fluxc2.delta0)
        fint = geom.boxd1(psi, x, y, dx, dy, um, vm)[0]
        rays = [[fint] for _ in range(m)]
        dist = [[0.0] for _ in range(m)]
        x_map[0, :m] = um
        y_map[0, :m] = vm
        active = list(range(m))
        poi = 0.0
        while active:
            poi = poi + pocoef
            ia = np.array(active)
            ps = geom.boxd(psi, x, y, dx, dy, um + poi * cosin[ia], vm + poi * sinus[ia])[0]
            still = []
            for i, p in zip(active, ps.tolist()):
                rise = p > rays[i][-1]
                rays[i].append(pbound if rise else p)
                dist[i].append(poi)
                if not rise and p > pbound:
                    still.append(i)
            active = still
        memo["map_c"] = ([np.array(r) for r in rays], [np.array(d) for d in dist])
    rays, dist = memo["map_c"]
    if np.any(np.diff(psval) >= 0.0):
        raise FloatingPointError("map: psval not decreasing (DINA stops)")
    for i in range(m):
        ps_ma, a_ma = rays[i], dist[i]
        if np.any(np.diff(ps_ma) >= 0.0):
            raise FloatingPointError("map: ps_ma not decreasing (DINA stops)")
        xp = memo.get("map_xp", 0.0)
        for ii in range(1, n):
            xp = feet_in(ps_ma, a_ma, float(psval[ii]), xp)
            x_map[ii, i] = um + xp * cosin[i]
            y_map[ii, i] = vm + xp * sinus[i]
        memo["map_xp"] = xp


def midc(S):
    """``MIDC`` (diter_1.f 191): flux-surface averages over the ``xpl, ypl`` quadrilaterals.

    The local ``pll_e`` (boundary self-flux check) is not computed.
    """
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    pi = float(S.ge1.pi)
    rs0 = float(S.ge1e.rs0)
    rs = float(S.ge7.rout)
    ha = S.ge3.ha
    psi = S.dfm2.psi8
    f = S.dfm4.f
    xpl, ypl = S.eq4.xpl, S.eq4.ypl
    b0 = f[1] * rs0 / float(S.pol4.um)
    i = np.arange(1, n)
    j = np.arange(1, mp - 1)
    U1, V1 = xpl[i][:, j], ypl[i][:, j]
    U2, V2 = xpl[i - 1][:, j], ypl[i - 1][:, j]
    U3, V3 = xpl[i - 1][:, j - 1], ypl[i - 1][:, j - 1]
    U4, V4 = xpl[i][:, j - 1], ypl[i][:, j - 1]
    UA = U1 - U2 + U4 - U3
    UT = U1 - U4 + U2 - U3
    VA = V1 - V2 + V4 - V3
    VT = V1 - V4 + V2 - V3
    DS = 0.25 * (UA * VT - VA * UT)
    UC = 0.25 * (U1 + U2 + U3 + U4)
    GG = UC * DS
    G22 = 0.25 * (UT * UT + VT * VT)
    sg = np.sqrt(G22)
    BP = -(sg / (2.0 * pi * GG)) * (psi[i] * ha[i])[:, None]
    fi = f[i][:, None]
    bt2 = BP ** 2 + (fi * rs0 / UC) ** 2
    s = DS.sum(1)
    vi = (UC * DS).sum(1)
    bsq = (b0 ** 2 / bt2 * DS * UC).sum(1)
    bsqi = (bt2 / b0 ** 2 * DS * UC).sum(1)
    bav = (np.sqrt(bt2) * DS).sum(1)
    dl_b = sg.sum(1)
    S.maksim_04.s_surf[i] = (2.0 * pi * sg * UC).sum(1)
    bpb = (BP * sg * UC / rs).sum(1)
    c1 = sg.sum(1)
    c2 = (G22 / (UC * DS)).sum(1)
    c3 = (DS / UC).sum(1)
    gra2 = (UC / DS * G22).sum(1)
    gra1 = (UC * sg).sum(1)
    d1j = (DS / UC).sum(1)
    xmin = np.minimum(U1.min(1), 1.0e5)
    xmax = np.maximum(U1.max(1), -1.0e5)
    bsq = bsq / vi
    bsqi = 1.0 / (bsqi / vi)
    a_m = 0.5 * (xmax - xmin)
    r_m = 0.5 * (xmax + xmin)
    S.mid7.bsq[i] = bsq
    S.mid7.bsqi[i] = bsqi
    S.mid7.fasp[i] = 0.5 / np.sqrt(a_m / r_m) * (bsq - bsqi)
    S.mid6.a_m[i] = a_m
    S.mid6.r_m[i] = r_m
    S.mid6.bp_0[i] = bpb / dl_b
    S.mid4.ba[i] = bav / s
    S.mid5.d1 = float(np.sum(d1j))
    S.mid5.d2 = float(np.sum(d1j * f[i] * rs0))
    hai = ha[i]
    vi = vi / hai
    S.mid2.spo[i] = s / hai
    S.mid2.vi[i] = vi
    S.mid1.c1[i] = c1
    S.mid1.c2[i] = c2 * hai / (2.0 * pi)
    S.mid1.c3[i] = c3 / (hai * 2.0 * pi)
    S.mid3.gra2[i] = gra2 * hai / vi
    S.mid3.gra1[i] = gra1 / vi
    S.maksim_05.s_bound = S.maksim_04.s_surf[n - 1]
    S.mid4.ba[0] = S.mid4.ba[1]
    S.mid6.r_m[0] = xpl[0, 0]


def eq_res(S):
    """``eq_res`` (map.f 829): ``f, p, pp, pff`` from ``ppx, pffx``; ``xpl = x_map``; ``midc``; ``q, dfmaxc``."""
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    pi = float(S.ge1.pi)
    rs0 = float(S.ge1e.rs0)
    ha = S.ge3.ha
    psval = S.eq11.psval
    ppx, pffx = S.pol6.ppx, S.pol6.pffx
    d4 = S.dfm4
    psi = S.dfm2.psi8
    dh1_2 = 2.0 * ha[1] / (2.0 * ha[1] + ha[2])
    f = d4.f
    f[n - 1] = S.dfm7.bt0
    fsqrt0 = f[n - 1] ** 2
    psi[0] = 0.0
    for i in range(n - 1, 0, -1):
        fprime = -0.5 * (pffx[i] + pffx[i - 1])
        psi[i] = 2.0 * pi * (psval[i] - psval[i - 1]) / ha[i]
        if i == 1:
            psi[1] = 0.5 * dh1_2 * psi[2]
        fsqrt0 = fsqrt0 - fprime * (psi[i] / (2.0 * pi * rs0)) * ha[i]
        f[i - 1] = math.sqrt(fsqrt0)
    d4.pp[1:n] = 0.5 * (ppx[1:n] + ppx[:n - 1])
    d4.pff[1:n] = 0.5 * (pffx[1:n] + pffx[:n - 1])
    d4.pp[0] = ppx[0]
    d4.pff[0] = pffx[0]
    p = d4.p
    fsqrt0 = p[n - 1]
    for i in range(n - 1, 0, -1):
        fsqrt0 = fsqrt0 + d4.pp[i] * (psi[i] / (2.0 * pi * rs0)) * ha[i]
        p[i - 1] = fsqrt0
    S.eq4.xpl[:n, :mp] = S.c_map1.x_map[:n, :mp]
    S.eq4.ypl[:n, :mp] = S.c_map1.y_map[:n, :mp]
    midc(S)
    fx = S.pol2.fx
    fx[1:n] = 0.5 * (f[1:n] + f[:n - 1])
    fx[0] = fx[1]
    f[1:n] = fx[1:n]
    pfi = S.dfm2.pfi
    pfi[1:n] = 2.0 * pi * rs0 * S.mid1.c3[1:n] * f[1:n]
    d4.q[1:n] = -pfi[1:n] / psi[1:n]
    dfc = S.dfm3e.dfmaxc
    for i in range(1, n):
        dfc[i] = dfc[i - 1] + pfi[i] * ha[i]
    d4.q[0] = d4.q[1]
    S.dfm2.dm0[:n] = 2.0 * pi * psval[:n]


def map_tor(S, st):
    """``map_tor`` (map.f 596): re-grid ``psval`` to equal toroidal-flux steps, then ``map``/``eq_res``.

    ``ppx, pffx`` are restored on exit; ``psval``, ``dfmax`` and the ``eq_res``
    outputs change. Save locals ``pprime, fprime, psix`` live in ``memo``.
    """
    memo = st.memo.setdefault("map_tor", {})
    n = int(S.n_m.n)
    poa = S.ge3.a[:n]
    psval = S.eq11.psval
    ppx, pffx = S.pol6.ppx, S.pol6.pffx
    ppx_w = ppx[:n].copy()
    pffx_w = pffx[:n].copy()
    psi = np.zeros(n)
    pprime = memo.get("pprime", 0.0)
    fprime = memo.get("fprime", 0.0)
    psix = memo.get("psix", 0.0)
    for i in range(1, n):
        psi[i] = (psval[i] - psval[0]) / (psval[n - 1] - psval[0])
        psix = math.sqrt(psi[i])
        pprime = geom.feeti(ppx_w, poa, psix, pprime)
        fprime = geom.feeti(pffx_w, poa, psix, fprime)
        pffx[i] = fprime
        ppx[i] = pprime
    ppx[0] = ppx[1]
    pffx[0] = pffx[1]
    S.c_map3.k_map = 0
    map_c(S, memo)
    eq_res(S)
    dfc = S.dfm3e.dfmaxc
    it_int = 0
    while True:
        S.c_map3.k_map = 1
        fmax = dfc[n - 1]
        work = np.zeros(n)
        for i in range(1, n - 1):
            psix = feet_lin(dfc[:n], psi, poa[i] ** 2 * fmax, psix)
            work[i] = psix
        err = 0.0
        for i in range(1, n - 1):
            err = max(err, abs(psi[i] - work[i]))
            psi[i] = work[i]
            psval[i] = psval[0] + psi[i] * (psval[n - 1] - psval[0])
            psix = math.sqrt(psi[i])
            pprime, fprime = fit_pp_pff(S, psix)
            pffx[i] = fprime
            ppx[i] = pprime
        ppx[0] = ppx[1]
        pffx[0] = pffx[1]
        map_c(S, memo)
        eq_res(S)
        it_int += 1
        if not (err > 1.0e-5 and it_int <= 10):
            break
    for i in range(1, n):
        psi[i] = (psval[i] - psval[0]) / (psval[n - 1] - psval[0])
        psix = math.sqrt(psi[i])
        pprime, fprime = fit_pp_pff(S, psix)
        pffx[i] = fprime
        ppx[i] = pprime
    ppx[0] = ppx[1]
    pffx[0] = pffx[1]
    eq_res(S)
    S.dfm3.dfmax[:n] = dfc[:n]
    S.c_map3.k_map = 0
    ppx[:n] = ppx_w
    pffx[:n] = pffx_w
    memo.update(pprime=pprime, fprime=fprime, psix=psix)


def eq_res_ps(S, st=None):
    """``eq_res_ps`` (ndop_4.f 876): ``xpl = x_map``, axis and ``uk, vk`` from it, ``ro``, ``ypl`` on rays."""
    n, mp = int(S.n_m.n), int(S.n_m.mp)
    xm, ym = S.c_map1.x_map[:n, :mp], S.c_map1.y_map[:n, :mp]
    S.pol4.uk[:mp] = xm[n - 1]
    S.pol4.vk[:mp] = ym[n - 1]
    xpl, ypl = S.eq4.xpl, S.eq4.ypl
    xpl[:n, :mp] = xm
    ypl[:n, :mp] = ym
    um, vm = float(xpl[0, 0]), float(ypl[0, 0])
    S.cont13e.rmag = um
    S.cont13.zmag = vm
    uk, vk = S.pol4.uk[:mp], S.pol4.vk[:mp]
    rox = (xpl[:n, :mp] - um) ** 2 + (ypl[:n, :mp] - vm) ** 2
    roy = (uk - um) ** 2 + (vk - vm) ** 2
    ro = np.sqrt(rox / roy[None, :])
    S.pol1.ro[:n, :mp] = ro
    ypl[:n, :mp] = vm + ro * (vk - vm)[None, :]


def _sort_all(pts, r0, z0, delta0):
    """``sort`` (ndop_4.f 338): every curve, in DINA's order and orientation."""
    k = len(pts)
    used = np.zeros(k, bool)
    d = np.hypot(pts[:, 0] - r0, pts[:, 1] - z0)
    kj = geom._last_argmin(d)
    curves = []
    while True:
        cur = []
        while True:
            cur.append(pts[kj].copy())
            used[kj] = True
            d = np.hypot(pts[:, 0] - cur[-1][0], pts[:, 1] - cur[-1][1])
            d[used] = np.inf
            kj = geom._last_argmin(d)
            if not d[kj] <= delta0:
                break
        while True:
            d = np.hypot(pts[:, 0] - cur[0][0], pts[:, 1] - cur[0][1])
            d[used] = np.inf
            kj = geom._last_argmin(d)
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
        curves.append(c)
        free = np.nonzero(~used)[0]
        if free.size == 0:
            break
        kj = int(free[0])
    out = []
    for c in curves:
        if math.hypot(*(c[0] - c[-1])) <= delta0:
            c = np.vstack([c, c[:1]])
        out.append(c)
    return out


def separ_coor(S, st=None):
    """``separ_coor`` (neq0_sep_lim_32.f 6069): separatrix points below ``zsepup + 0.99 dy``.

    ``fluxc1`` (``xp1, yp1``, > 1 MB) is not kept in the state.
    """
    x, y, dx, dy = S.eq1.x, S.eq1.y, float(S.eq1.dx), float(S.eq1.dy)
    delta0 = math.sqrt(dx * dx + dy * dy)
    aval = float(S.fluxc6.psep)
    dcur = 1.0e-11 * (abs(aval) + 1.0)
    pts = geom.fluxcont_points(S.eq1.psi, x, y, aval, dcur)
    curves = _sort_all(pts, float(S.point1.r0), float(S.point1.z0), delta0)
    lim = float(S.eq15.zsepup) + 0.99 * dy
    sel = [c[c[:, 1] <= lim] for c in curves[:20] if len(c) > 2]
    sp = np.concatenate(sel) if sel else np.zeros((0, 2))
    k = len(sp)
    S.sep_points.n_sep = k
    S.sep_points.x_sep[:k] = sp[:, 0]
    S.sep_points.y_sep[:k] = sp[:, 1]


# ---------------------------------------------------------------- phase drivers
_ZERO_D = ("en_01", "en_01_min", "into_impu", "den_imp_bal", "den_imp_0d", "to_0d", "en_loss")
_READS = ("imp_neut_calc", "imp_neut_calc2", "ech_calc", "n_dd_read", "gamma_z_read",
          "gamma_z2_read", "anom_e_read")


def _own(R, name, fn):
    return R.get(name, fn)


def _zero_d_block(S, st, R, n_loop):
    for _ in range(n_loop):
        for r in _ZERO_D:
            _call(R, r, S, st)
    _call(R, "into_imp_kav", S, st)
    tr = S.c_tran2
    if int(tr.k_dens_ext) == 1:
        _call(R, "dens_corr", S, st)
    if int(tr.k_ajb_ext) == 1:
        _call(R, "ajb_corr", S, st)
    if int(tr.k_ener_ext) == 1:
        _call(R, "energy_corr", S, st)
    if int(tr.k_dens_ext) == 1:
        _call(R, "dens_corr", S, st)
    _call(R, "dopp_00", S, st)
    _own(R, "write_data_in_time_kav", write_data_in_time_kav)(S, st)
    _call(R, "dopp_kav", S, st)
    _call(R, "time_step_00", S, st)
    _own(R, "imp_time_step", imp_time_step)(S, st)
    _own(R, "neut_time_step", neut_time_step)(S, st)
    _own(R, "time_out", time_out)(S, st)
    _own(R, "time_out_kav", time_out_kav)(S, st)


def _gen(S, st, R):
    if I_GEN == 0:
        _call(R, "gen", S, st)
    else:
        _call(R, "gen_pf", S, st)


def ptoke0_step(S, st, R):
    """``equil_c`` lines 428-705 (``key_equil = 2|3``, ``i_en2 >= 1``).

    Returns True when the crossing test of line 680 fired; DINA then jumps to
    label 1001 in the same call (``crossing_step``).
    """
    mm = _memo(st)
    g2, blk, ph = S.ge2, S.c_eq_block1, S.c_eq_phasec_i
    tt, tay = float(g2.tt), float(g2.tay)
    tt_end = float(blk.tt_end)
    t_end = float(S.ge2e.t_end)
    if tt <= tt_end and int(ph.i_imp) == 0:
        _own(R, "dopp_in", lambda S_, st_: dopp_in(S_, st_, R))(S, st)
    if tt > tt_end and int(ph.i_imp) == 0:
        nsteps = int(float(blk.tt_br) / tay)
        mm["nsteps"] = nsteps
        S.halo3.d_tpl = (float(blk.tpl_imp) - float(blk.tpl_init)) / float(nsteps)
        S.ge1e.tpl = blk.tpl_init
        _own(R, "ptoke0", ptoke0)(S, st)
        mm["tt1"] = 0.0
        mm["ksteps"] = 1
        for r in _READS:
            _call(R, r, S, st)
        _call(R, "in_neut_0d", S, st)
        _call(R, "in_imp_0d", S, st)
        _zero_d_block(S, st, R, 1)
        blk.tpl_init1 = blk.tpl_init
    if tt > tt_end and tt < t_end + 0.5 * tay:
        ph.i_imp = int(ph.i_imp) + 1
        if mm["ksteps"] == mm["nsteps"]:
            ph.i_imp = 1
    if int(ph.i_imp) == 2:
        ph.i_imp = 1
        mm["ksteps"] += 1
        S.ge1e.tpl = float(blk.tpl_init) + float(S.halo3.d_tpl) * (mm["ksteps"] - 1)
        _own(R, "ptoke0", ptoke0)(S, st)
        for r in _READS:
            _call(R, r, S, st)
        _zero_d_block(S, st, R, 3)
        blk.tpl_init1 = S.ge1e.tpl
    _call(R, "shape_pfres", S, st)
    _gen(S, st, R)
    _own(R, "write_fc", write_fc)(S, st)
    _call(R, "loopflux", S, st)
    _call(R, "probefield", S, st)
    _call(R, "time_gen", S, st)
    _call(R, "time_step", S, st)
    _call(R, "v_sec", S, st)
    if float(g2.tt) > t_end - 0.5 * tay:
        ph.i_imp = 0
        S.c_eq_state.key_equil = 0
        S.c_eq_state.i_en2 = 1
        mm["i_en3"] = 0
        _own(R, "dump_full_diagnostics", dump_full_diagnostics)(S, st)
        S.con1.kzref = 1
        S.con2.krref = 1
        return True
    return False


def _ptoke1_loop(S, st, R, niter, nmax):
    while True:
        niter += 1
        _call(R, "ptoke1", S, st)
        if not (int(S.efit5.it1) != 0 and niter < nmax):
            return niter


def _map_bta(S, st, R):
    _own(R, "map_tor", map_tor)(S, st)
    _own(R, "eq_res_ps", eq_res_ps)(S, st)
    _call(R, "bta", S, st)


def crossing_step(S, st, R):
    """``equil_c`` label 1001 to the ``return`` at line 1218, entered with ``i_en2 = 1``.

    Branches (15 MA run at tt = 1200 ms takes the first option of each):
    ``tt > time_end`` -> label 3323 (no; not ported); ``i_en2 > 1`` -> 2323 (no);
    ``i_con = 3`` -> ``s_zpp/shape_rpp/shape_udd`` (no, i_con = 0; via R);
    ``kzref = 1 and krref = -1`` -> ``stab/avr/movem`` (never: lines 698-699
    set both to 1 just before the jump; not ported);
    ``i_pres = 0 and k_ener != 1`` -> ``enit_kav`` (no, k_ener = 1; via R);
    ``i_gen = 0`` -> ``gen`` (yes).
    """
    mm = _memo(st)
    if os.environ.get("CEDES_DMOD_LP_DEFER") == "late":
        # Trap: defer the crossing step's loop/probe products until after time_step.
        m3.lp_defer_begin(st)
    if float(S.ge2.tt) > float(S.c_eq_block1.time_end):
        raise NotImplementedError("equil_c label 3323 (tt > time_end)")
    if int(S.c_eq_state.i_en2) > 1:
        raise NotImplementedError("equil_c label 2323 (free-boundary step) is not part of M3a")
    blk = S.c_eq_block1
    mm["ksteps"] += 1
    S.ge1e.tpl = float(blk.tpl_init) + float(S.halo3.d_tpl) * (mm["ksteps"] - 1)
    _own(R, "bc_state_dump", bc_state_dump)(S, st)
    _own(R, "ppx_pffx_tab", ppx_pffx_tab)(S, st)
    S.efit5.it1 = 1
    _own(R, "lim_mesh", lim_mesh)(S, st)
    _own(R, "ves_pind", ves_pind)(S, st)
    S.halo10.self_v = 0.2 * float(S.halo9.fluxt0)
    S.con2.rref = S.cont13e.rmag
    S.con1.zref = S.cont13.zmag
    _own(R, "brz_vec_r", brz_vec_r)(S, st)
    S.c_eq_phasec_i.next2 = blk.next_in
    if int(S.keys13.i_con) == 3:
        for r in ("s_zpp", "shape_rpp", "shape_udd"):
            _call(R, r, S, st)
    _ptoke1_loop(S, st, R, 1, 200)
    for r in ("write_surf", "write_prof0"):
        _own(R, r, _noop)(S, st)
    _map_bta(S, st, R)
    for r in ("pp_calc", "pff_calc", "ppx_pffx", "ppx_pffx_corr2"):
        _call(R, r, S, st)
    _own(R, "ppx_pffx_tab", ppx_pffx_tab)(S, st)
    S.efit5.it1 = 1
    _ptoke1_loop(S, st, R, 0, 100)
    _map_bta(S, st, R)
    _own(R, "kpl_out", kpl_out)(S, st)
    if int(S.con1.kzref) == 1 and int(S.con2.krref) == -1:
        raise NotImplementedError("stab/avr/movem branch (kzref=1, krref=-1)")
    S.ge2.ntay = 0
    _call(R, "trian", S, st)
    n = int(S.n_m.n)
    S.en6.vn[:n] = S.mid2.vi[:n] / 1.0e5
    if I_PRES == 0 and int(S.keys4.k_ener) != 1:
        _call(R, "enit_kav", S, st)
    _call(R, "q_calc", S, st)
    _call(R, "v_sec", S, st)
    _call(R, "loopflux", S, st)
    _call(R, "probefield", S, st)
    _call(R, "shape_pfres", S, st)
    _gen(S, st, R)
    _own(R, "write_fc", write_fc)(S, st)
    _call(R, "time_gen", S, st)
    _call(R, "time_step", S, st)
    r = S.c_eq_phasec_r
    r.psi_eav0 = PSI_EAV
    r.eps20 = S.ge4.eps2
    r.rmag_in = S.cont13e.rmag
    r.zmag_in = S.cont13.zmag
    S.halo2e.next0 = S.keys5.next
    S.halo2.k_q = 0
    S.halo2.k_d = 0
    S.halo2.kaxis = 0
    r.eu_in = S.ge7.eu
    S.keys7.i_c = I_C0
    r.um_help = S.pol4.um
    r.vm_help = S.pol4.vm
    S.c_add1.omg_ppx = 1.0
    _own(R, "separ_coor", separ_coor)(S, st)
    for r_ in ("write_surf", "write_prof0"):
        _own(R, r_, _noop)(S, st)
    _call(R, "index_calc", S, st)


def equil_c_step(S, st, R):
    """One ``equil_c`` call while ``key_equil = 2|3`` (lines 231-705, 1001-1218)."""
    st_ = S.c_eq_state
    st_.i_en2 = int(st_.i_en2) + 1
    if int(st_.i_en2) == 1:
        raise NotImplementedError("equil_c start-up block (i_en2 = 1)")
    if int(st_.key_equil) in (2, 3):
        if ptoke0_step(S, st, R):
            crossing_step(S, st, R)
        return
    raise NotImplementedError("equil_c label 2323 (free-boundary step) is not part of M3a")


def default_registry(st):
    """Registry entries for routines already ported in ``cedes.dmod``."""
    from cedes.dmod import m2_circuit as m2
    from cedes.dmod import m8_time_step as m8

    return {
        "ptoke1": lambda S, st_: m3.ptoke1(S, st_, S.c_tab1.pptab, S.c_tab1.fptab),
        "gen": lambda S, st_: m2.gen(S),
        "time_gen": lambda S, st_: m2.time_gen(S),
        "shape_pfres": lambda S, st_: m2.shape_pfres(S, st_, st_.memo.setdefault("shape_pfres", {})),
        "time_step": lambda S, st_: m8.time_step(S),
    }
