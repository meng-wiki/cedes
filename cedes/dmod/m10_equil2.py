"""M10: the ``equil2`` phase (``tt > tt_kavin``), ``equil2_c`` in n_matlab_kav2.f:25-2442.

DINA switches from ``equil`` (0-D energy group) to ``equil2`` after 3.5 s. The
step then solves the 1-D electron/ion energy equations (``ENERGY``,
zu0_w.f:178) with the transport coefficients of ``ENIT_c`` (eni_imp_H.f:17)
and the energy balance of ``DOPP_c`` (dop_imp_new.f:23). This module ports
``equil2_c`` and every callee that changes COMMON on the ITER 15 MA run:

``shape_emo`` (sh_d3d.f:1966), ``den_read_t`` (sh1_N2.f:1139),
``dens_prof`` (add.f:2093), ``bet_li_dat``/``tem_con2``/``li_d`` (disr.f),
``gamma_z1..4_read`` (eni_imp_H.f:1483-1791), ``dens_prog_dt``
(ndop1_new2_400.f:4681), ``vic_tay``/``vic_t_edge``/``vic_dens_dt``
(victor_imp_new1_H.f), ``z_cur_calc`` (ndop1_new2_400.f:2142),
``time_st_ppx_pffx`` (ndop1_new2_400.f:4393), ``ENERGY`` with ``PROGPM``
(progonu.f:63), ``ENIT_c`` with ``ZRAD``/``AReffm`` (atsv_kav.f:252/299),
``bohm_gb`` (Bohm_gyroBohm_L.f), ``p_loss`` (eni_imp_H.f:1274) and ``DOPP_c``
with ``w_filter`` (sh_d3d.f:66) and ``dop_vs_pfw_1.inc``.

DINA is built with ``-freal-4-real-8 -fno-automatic``: every REAL is double
and every local keeps its value between calls (zero before the first call).
Those locals live in ``st.memo['m10']``. ``write_prof0``/``write_surf`` and
the ``print``/file output change no COMMON and are skipped.

The CS1 end-of-burn test follows the v8 ``libdina.so`` of the reference run:
``pf(3)/pf_turns(3)`` against ``CS1_eob``, and with ``pf_turns(3) <= 1`` (no
``pf_turns.dat``: ``pf(3)`` is kA*turn) ``pf(3)`` over the CS1 ``n_turn`` of
``control_init_1.dat`` (``cs1_nturn``), latching ``tt_dw``. The reference run
latches at 47.192 s; ``libdina.base.so`` lacks ``cs1_nturn`` and latches at 22.456 s.
"""
from __future__ import annotations

import math
import os

import numpy as np

from cedes.dmod import geom
from cedes.dmod import m7_dopp as m7d
from cedes.dmod.m7_zerod import _s_inter3, _spread

F = np.float64
NPO = 310
PNOR = 6.25e8


def _cs1_nturn(M):
    """``cs1_nturn`` (n_matlab_kav2.f): CS1 column of the ``!n_turn`` row of ``control_init_1.dat``."""
    if "cs1_nturn" not in M:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kmc", "control_init_1.dat")
        with open(path) as fh:
            lines = fh.read().splitlines()
        k = next(i for i, ln in enumerate(lines) if "!n_turn" in ln)
        if lines[k].split()[2] != "CS1":
            raise RuntimeError("cs1_nturn: column 3 is not CS1")
        xnt = float(lines[k + 1].split()[2])
        if xnt <= 0.0:
            raise RuntimeError("cs1_nturn: bad CS1 n_turn")
        M["cs1_nturn"] = xnt
    return M["cs1_nturn"]


def _pw(x, y):
    """Fortran ``x**y`` with a real exponent (libm ``pow``; NaN/inf instead of exceptions)."""
    try:
        return math.pow(x, y)
    except ValueError:
        return math.nan
    except OverflowError:
        return math.inf


def _div(a, b):
    a, b = float(a), float(b)
    if b == 0.0:
        if a == 0.0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _M(st):
    return st.memo.setdefault("m10", {})


def _interp_last(tt, t_t, y_t, val):
    """The DINA table read: linear interpolation, the last bracketing interval wins; ``val`` if none."""
    for i in range(1, len(t_t)):
        if (tt - t_t[i - 1]) * (tt - t_t[i]) <= 0.0:
            t_coef = (tt - t_t[i - 1]) / (t_t[i] - t_t[i - 1])
            val = y_t[i - 1] + t_coef * (y_t[i] - y_t[i - 1])
    return val


def _table_once(M, key, build):
    if key not in M:
        M[key] = build()
    return M[key]


# ------------------------------------------------------------------ tables
def shape_emo(S, st):
    """``shape_emo`` (sh_d3d.f:1966): auxiliary heating ``emoe/emoq`` from ``c_emo_c7`` (t in s)."""
    M = _M(st)
    c = S.c_emo_c7

    def build():
        nt = int(c.n_t_c7)
        return (c.t_t_c7[:nt] * 1000.0, c.emoe_t_c7[:nt].copy(), c.emoq_t_c7[:nt].copy())

    t_t, e_t, q_t = _table_once(M, "shape_emo", build)
    tt = float(S.ge2.tt)
    e14 = S.en14
    for i in range(1, len(t_t)):
        if (tt - t_t[i - 1]) * (tt - t_t[i]) <= 0.0:
            t_coef = (tt - t_t[i - 1]) / (t_t[i] - t_t[i - 1])
            emoe = e_t[i - 1] + t_coef * (e_t[i] - e_t[i - 1])
            emoq = q_t[i - 1] + t_coef * (q_t[i] - q_t[i - 1])
            e14.emoe = emoe * PNOR
            e14.emoq = emoq * PNOR


def den_read_t(S, st):
    """``den_read_t`` (sh1_N2.f:1139): programmed ``pt0_p`` from ``c_dens_c8`` (t in s)."""
    M = _M(st)
    c = S.c_dens_c8

    def build():
        nt = int(c.n_t_c8)
        return (c.t_t_c8[:nt] * 1000.0, c.den_t_c8[:nt].copy())

    t_t, d_t = _table_once(M, "den_read_t", build)
    den = _interp_last(float(S.ge2.tt), t_t, d_t, M.get("den_read_t.den", 0.0))
    M["den_read_t.den"] = den
    S.c_imas2.pt0_p = den


def dens_prof(S, st=None):
    """``dens_prof`` (add.f:2093): ``pt0`` profile from ``en2e`` and ``pne = pd0 + pt0``."""
    n = int(S.n_m.n)
    e = S.en2e
    a = S.ge3.a
    pd0, pt0, pne = S.en1.pd0, S.en1.pt0, S.en1.pne
    for i in range(n):
        pt0[i] = e.pt0_b + _pw(1.0 - _pw(a[i], e.pw_p), 1.0) * (e.pt0_a - e.pt0_b)
        pne[i] = pd0[i] + pt0[i]


def bet_li_dat(S, st=None):
    """``bet_li_dat`` (disr.f:1)."""
    S.c_mit_r2.t_beta = 7000.e5
    S.c_mit_r2.alf_beta = 0.85
    S.c_mit_r3.t_li = 60000.e5
    S.v_delta_time.delta_time = 20000.


def tem_con2(S, st):
    """``tem_con2`` (disr.f:29): the temperature drop at ``t_beta`` (700 s here: never on 0-5 s)."""
    M = _M(st)
    tt = float(S.ge2.tt)
    if tt >= float(S.c_mit_r2.t_beta) and M.get("tem_con2.i_en", 0) <= 1:
        raise NotImplementedError("tem_con2 temperature drop (tt >= t_beta)")


def li_d(S, st):
    """``li_d`` (disr.f:113)."""
    M = _M(st)
    tt = float(S.ge2.tt)
    ntay = int(S.ge2.ntay)
    h = S.halo2e
    if tt >= float(S.c_mit_r3.t_li) and M.get("li_d.i_en", 0) <= 1:
        raise NotImplementedError("li_d current drop (tt >= t_li)")
    h.n_dif = 1 if ntay == int(h.li_drop) else 0


def _gamma_read(S, st, k):
    blk, nz_blk = {1: ("c_gamma_z1_c9", "vic_imp1"), 2: ("c_gamma_z2_c5", "vic_imp2"),
                   3: ("c_gamma_z3_c10", "vic_imp3"), 4: ("c_gamma_z4_c11", "vic_imp4")}[k]
    suf = {1: "c9", 2: "c5", 3: "c10", 4: "c11"}[k]
    M = _M(st)
    c = S.blocks[blk]
    v = S.blocks[nz_blk]
    key = f"gamma_z{k}_read"
    if key not in M:
        nt = int(c[f"n_t_{suf}"])
        M[key] = (c[f"t_t_{suf}"][:nt].copy(), c[f"pn_d_t_{suf}"][:nt].copy())
        v[f"nz_imp{k}"] = int(c[f"nz_imp{k}_{suf}"])
    t_t, y_t = M[key]
    v[f"coef_imp{k}"] = _interp_last(float(S.ge2.tt), t_t, y_t, float(v[f"coef_imp{k}"]))
    if k == 2:
        S.c_imp_out3.gamma_z2 = v.coef_imp2
        S.c_div25.n_imp[1] = int(v.nz_imp2)


def gamma_z_reads(S, st):
    for k in (1, 2, 3, 4):
        _gamma_read(S, st, k)


def dens_prog_dt(S, st=None):
    """``dens_prog_dt_c`` (ndop1_new2_400.f:4694): scale ``pd0, pt0`` to the programmed averages."""
    n = int(S.n_m.n)
    vi, ha = S.mid2.vi, S.ge3.ha
    pd0, pt0, pne = S.en1.pd0, S.en1.pt0, S.en1.pne
    pp_d = pp_t = vv = F(0.0)
    for i in range(1, n):
        vv = vv + vi[i] * ha[i]
        p_ion_d = 0.5 * (pd0[i] + pd0[i - 1])
        p_ion_t = +0.5 * (pt0[i] + pt0[i - 1])
        pp_d = pp_d + p_ion_d * vi[i] * ha[i]
        pp_t = pp_t + p_ion_t * vi[i] * ha[i]
    pp_d = pp_d / vv
    pp_t = pp_t / vv
    if int(S.en33.kcchp) == 1:
        c = S.c_imas2
        al1_d = c.pd0_p / pp_d
        al1_t = c.pt0_p / pp_t if pp_t > 1.e-8 else 0.0
        for i in range(n):
            pd0[i] = pd0[i] * al1_d
            pt0[i] = pt0[i] * al1_t
            pne[i] = pd0[i] + pt0[i]


def vic_tay(S, st=None):
    """``vic_tay_c`` (victor_imp_new1_H.f:1158)."""
    v = S.vic_tay_simul
    v.tay_simul = S.c_tay_simul_c13.tay_simul_c13
    v.tt_1 = 2500000.
    v.tt_2 = 2700000.


def vic_t_edge(S, st):
    """``vic_t_edge_c`` (victor_imp_new1_H.f:339): edge temperatures."""
    M = _M(st)
    tt = float(S.ge2.tt)
    if "vic_t_edge.i_sh" not in M:
        M["vic_t_edge.i_sh"] = 1
    if tt > 100.e3 and float(S.v_r_lh.r_lh) >= 1.1 and M.get("vic_t_edge.i_lh", 0) == 0:
        M["vic_t_edge.i_lh"] = 1
    n = int(S.n_m.n)
    te0, tq0 = S.en2.te0, S.en2.tq0
    te0[n - 1] = 25.
    if int(S.c_ge5.ksepa) == 1:
        te0[n - 1] = 100.
    if int(S.vic_004.key_lh) == 1:
        te0[n - 1] = 190.
    tq0[n - 1] = te0[n - 1]


def vic_dens_dt(S, st):
    """``vic_dens_dt_c`` (victor_imp_new1_H.f:2745): ramp-down density programme."""
    M = _M(st)
    c = S.c_imas2
    pcchp = c.pd0_p + c.pt0_p
    if "vic_dens_dt.i_sh" not in M:
        M["vic_dens_dt.i_sh"] = 1
        M["vic_dens_dt.pcchp_end"] = float(S.c_pcchp_end_c15.pcchp_end_c15)
    ntay, tt = int(S.ge2.ntay), float(S.ge2.tt)
    tt_dw = float(S.vic_005.tt_dw)
    dt_term_h = float(S.vic_014.dt_term_h)
    eu, tpl, pi = float(S.ge7.eu), float(S.ge1e.tpl), float(S.ge1.pi)
    dt, dt_1 = 100.e3, 4.e3
    pcchp_end = M["vic_dens_dt.pcchp_end"]
    key_gamma = M.get("vic_dens_dt.key_gamma", 0)
    if dt_term_h < 1.e-5:
        if ntay > 30 and tt > tt_dw and key_gamma == 0:
            key_gamma = 1
            M["vic_dens_dt.pcchp_help"] = pcchp
        if key_gamma == 1:
            pcchp_help = M["vic_dens_dt.pcchp_help"]
            pcchp = pcchp_help - (pcchp_help - pcchp_end) * (tt - tt_dw) / dt_1
        if tt > tt_dw + dt_1 and key_gamma == 1:
            key_gamma = 2
            M["vic_dens_dt.gamma_mem"] = (pcchp / 10.) * pi * (eu * eu) * 1.e-4 / (tpl / 1.e3)
        if key_gamma == 2:
            pcchp = 10. * M["vic_dens_dt.gamma_mem"] * (tpl / 1.e3) / (pi * (eu * eu) * 1.e-4)
    else:
        if ntay > 30 and tt > tt_dw and key_gamma == 0:
            key_gamma = 1
            M["vic_dens_dt.gamma_end"] = 0.6
            M["vic_dens_dt.gamma_beg"] = (pcchp / 10.) * pi * (eu * eu) * 1.e-4 / (tpl / 1.e3)
        if key_gamma == 1:
            gb, ge = M["vic_dens_dt.gamma_beg"], M["vic_dens_dt.gamma_end"]
            M["vic_dens_dt.gamma_mem"] = (tt_dw + dt - tt) * (gb - ge) / dt + ge
            pcchp = 10. * M["vic_dens_dt.gamma_mem"] * (tpl / 1.e3) / (pi * (eu * eu) * 1.e-4)
        if key_gamma == 1 and int(S.vic_006.key_h_to_l) == 1:
            M["vic_dens_dt.tt_1"] = tt
            key_gamma = 2
            M["vic_dens_dt.gamma_end"] = 0.05
            M["vic_dens_dt.gamma_beg"] = M["vic_dens_dt.gamma_mem"]
        if key_gamma == 2:
            gb, ge = M["vic_dens_dt.gamma_beg"], M["vic_dens_dt.gamma_end"]
            gm = (M.get("vic_dens_dt.tt_1", 0.0) + dt_1 - tt) * (gb - ge) / dt_1 + ge
            if gm < ge:
                gm = ge
            M["vic_dens_dt.gamma_mem"] = gm
            pcchp = 10. * gm * (tpl / 1.e3) / (pi * (eu * eu) * 1.e-4)
    M["vic_dens_dt.key_gamma"] = key_gamma
    S.ge8e.pcchp = pcchp
    al1 = pcchp / (c.pd0_p + c.pt0_p)
    c.pd0_p = c.pd0_p * al1
    c.pt0_p = c.pt0_p * al1


def vic_prof_chg1(S, st):
    """``vic_prof_chg1_c`` (victor_imp_new1_H.f:2347): H-to-L density profile change over 500 ms."""
    M = _M(st)
    tt = float(S.ge2.tt)
    if "vic_prof_chg1.tt_in" not in M:
        M["vic_prof_chg1.tt_in"] = tt
        M["vic_prof_chg1.tt_fin"] = tt + 500.
    tt_in, tt_fin = M["vic_prof_chg1.tt_in"], M["vic_prof_chg1.tt_fin"]
    alfa_fin, beta_fin, alfa_in, beta_in = 3., 1., 8., 0.5
    if tt <= tt_fin:
        alfa = alfa_in + (alfa_fin - alfa_in) * (tt - tt_in) / (tt_fin - tt_in)
        beta = beta_in + (beta_fin - beta_in) * (tt - tt_in) / (tt_fin - tt_in)
    else:
        alfa, beta = alfa_fin, beta_fin
    e = S.en2e
    a, pd0, pt0 = S.ge3.a, S.en1.pd0, S.en1.pt0
    for i in range(int(S.n_m.n)):
        f = _pw(1. - _pw(float(a[i]), alfa), beta)
        pd0[i] = e.pd0_b + f * (e.pd0_a - e.pd0_b)
        pt0[i] = e.pt0_b + f * (e.pt0_a - e.pt0_b)


def z_cur_calc(S, st=None):
    """``z_cur_calc_c`` (ndop1_new2_400.f:2152): current centroid height."""
    n, m = int(S.n_m.n), int(S.n_m.m)
    rs0 = float(S.ge1e.rs0)
    pp, pff = S.dfm4.pp, S.dfm4.pff
    xpl, ypl = S.eq4.xpl, S.eq4.ypl
    coef = 10. / (4. * float(S.ge1.pi))
    tok = z_cur = 0.0
    for i in range(1, n):
        ppi, pffi = float(pp[i]), float(pff[i])
        for j in range(1, m - 1):
            u1, v1 = float(xpl[i, j]), float(ypl[i, j])
            u2, v2 = float(xpl[i - 1, j]), float(ypl[i - 1, j])
            u3, v3 = float(xpl[i - 1, j - 1]), float(ypl[i - 1, j - 1])
            u4, v4 = float(xpl[i, j - 1]), float(ypl[i, j - 1])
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
    S.vic_rz_cur.z_cur = z_cur / tok


def time_st_ppx_pffx(S, st=None):
    """``time_st_ppx_pffx_c`` (ndop1_new2_400.f:4404)."""
    n = int(S.n_m.n)
    p6, p = S.pol6, S.pol6_add1
    p.ppx2[:n] = p.ppx1[:n]
    p.ppx1[:n] = p6.ppx[:n]
    p.pffx2[:n] = p.pffx1[:n]
    p.pffx1[:n] = p6.pffx[:n]


# ------------------------------------------------------------------ atomic data
def _areffm(nz, te):
    """``AReffm`` (atsv_kav.f:299) for one charge-state set, ``Nk = 1``, ``Kz = nz + 1``.

    Returns ``(Z1, Z2, Rad)``: mean charge, mean squared charge, radiation rate.
    """
    ei, tem, sp = _spread(nz)
    iy = nz + 1
    t10 = math.log10(1000. * te)
    srf = _s_inter3(t10, tem, sp[:, 2, :iy], sp[:, 3, :iy])
    sif = _s_inter3(t10, tem, sp[:, 0, :iy], sp[:, 1, :iy])
    radf = _s_inter3(t10, tem, sp[:, 4, :iy], sp[:, 5, :iy])
    sif = [float(x) for x in sif]
    srf = [float(x) for x in srf]
    for i in range(nz):
        sif[i] = _pw(10.0, sif[i])
        srf[i + 1] = _pw(10.0, srf[i + 1])
    yy = [0.0] * iy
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
        z1 = z1 + yy[i] * i1
        z2 = z2 + yy[i] * i1 * i1
        rad = rad + yy[i] * _pw(10.0, float(radf[i]))
        i1 = i + 1
    return z1 / y, z2 / y, rad / y


def zrad(nz, te, cache=None):
    """``ZRAD`` (atsv_kav.f:252): ``(0.16*Rad, Z1, Z2)`` for ``k = 1, 2, 3``."""
    key = (int(nz), float(te))
    if cache is not None and key in cache:
        return cache[key]
    z1, z2, rad = _areffm(int(nz), float(te))
    out = (0.16 * rad, z1, z2)
    if cache is not None:
        cache[key] = out
    return out


# ------------------------------------------------------------------ ENIT_c
def _bohm_gb(S):
    """``bohm_gb_c`` (Bohm_gyroBohm_L.f:20) with ``hi_Bohm``/``hi_gBohm``."""
    n = int(S.n_m.n)
    bt = float(S.dfm7.bt0)
    a_m, r_m = S.mid6.a_m, S.mid6.r_m
    dfmax, te0, pne, q = S.dfm3.dfmax, S.en2.te0, S.en1.pne, S.dfm4.q
    he, xi = S.bohm.he_bgb, S.bohm.xi_bgb
    r_in = 1.0e-2 * float(r_m[n - 1] - a_m[n - 1])
    r_out = 1.0e-2 * float(r_m[n - 1] + a_m[n - 1])
    btor = 0.1 * bt
    flux = [float(dfmax[i]) * 1.e-5 for i in range(n)]
    pibtor = math.pi * btor
    a0 = 0.5 * (r_out - r_in)
    for j in range(n):
        if j == 0:
            ylp = ylt = 0.0
            a0bt = 0.0
        else:
            rho = math.sqrt(flux[j] / pibtor)
            rhom = math.sqrt(flux[j - 1] / pibtor)
            drho = rho - rhom
            zne = 0.5 * (pne[j] + pne[j - 1])
            ylp = abs(pne[j] * te0[j] - pne[j - 1] * te0[j - 1]) / (drho * zne)
            a0bt = a0 / btor
            ylt = abs((te0[j] - te0[j - 1]) / drho)
        hb = 2.0e-4 * a0bt * ylp * (q[j] * q[j])
        xlr = math.sqrt(te0[j]) / (btor * btor)
        hg = 5.0e-6 * ylt * xlr
        he[j] = hb + hg
        xi[j] = 2.0 * hb + 0.5 * hg
    for j in range(n):
        he[j] = he[j] + 1.e-5
        xi[j] = xi[j] + 1.e-5


def _p_loss(S, st):
    """``p_loss_c`` (eni_imp_H.f:1286): radiation-loss profile ``qpr`` normalised to the 0-D loss."""
    M = _M(st)
    n = int(S.n_m.n)
    pi = float(S.ge1.pi)
    tt = float(S.ge2.tt)
    if "p_loss.t_t" not in M:
        t_t = [0.0, 1.5, 3.5, 100.0, 9.1e8]
        t_t = [t * 1000. for t in t_t]
        p_loss = float(S.c_imp_out2.qlos_imp)
        M["p_loss.t_t"] = t_t
        M["p_loss.p_t"] = [p_loss, p_loss, p_loss, 0.0, 0.0]
    t_t, p_t = M["p_loss.t_t"], M["p_loss.p_t"]
    power_ech = _interp_last(tt, t_t, p_t, M.get("p_loss.power_ech", 0.0))
    M["p_loss.power_ech"] = power_ech
    qpr, te0, vi, ha = S.ge6.qpr, S.en2.te0, S.mid2.vi, S.ge3.ha
    summ = 0.0
    for i in range(1, n):
        qpr[i] = te0[i]
        summ = summ + qpr[i] * 2. * pi * vi[i] * ha[i]
    al1 = power_ech / (summ / PNOR)
    for i in range(1, n):
        qpr[i] = qpr[i] * al1


def enit(S, st):
    """``ENIT_c`` (eni_imp_H.f:17): 1-D transport coefficients and sources (``key_t11 = 1``)."""
    M = _M(st)
    n = int(S.n_m.n)
    pi = float(S.ge1.pi)
    ntay, tay, ttb = int(S.ge2.ntay), float(S.ge2.tay), float(S.ge2.tt)
    ai, ha = S.ge3.ai, S.ge3.ha
    vi = S.mid2.vi
    gra1, gra2 = S.mid3.gra1, S.mid3.gra2
    a_m, r_m = S.mid6.a_m, S.mid6.r_m
    bsq, fasp = S.mid7.bsq, S.mid7.fasp
    psi, pfi = S.dfm2.psi8, S.dfm2.pfi
    q, f = S.dfm4.q, S.dfm4.f
    bt = float(S.dfm7.bt0)
    ajb, sigk, ajbn = S.dfm8.ajb, S.dfm8.sigk, S.dfm8e.ajbn
    zeff, qpr = S.ge6.zeff, S.ge6.qpr
    eu, rs = float(S.ge7.eu), float(S.ge7.rout)
    e1 = S.en1
    pne, pd0, pt0, ph0 = e1.pne, e1.pd0, e1.pt0, e1.ph0
    te0, tq0 = S.en2.te0, S.en2.tq0
    qe0, qq0, qdg = S.en9.qe0, S.en9.qq0, S.en9.qdg
    dxe, dxq = S.en10.dxe, S.en10.dxq
    pnal, pnaln = S.en12.pnal, S.en12.pnaln
    talfa = float(S.en12.talfa)
    e14 = S.en14
    emoe, emoq, ndop = float(e14.emoe), float(e14.emoq), int(e14.ndop)
    qde0, qdq0 = e14.qde0, e14.qdq0
    qnet = S.en15.qnet
    qtor, qdh, qpe, qpq = S.en16.qtor, S.en16.qdh, S.en16.qpe, S.en16.qpq
    qbeam = S.en16e.qbeam
    qae, qaq, sal = S.en17.qae, S.en17.qaq, S.en17.sal
    pin, pin0, q11, pal = S.en18.pin, S.en18.pin0, S.en18.q11, S.en18.pal
    e19 = S.en19
    dd, dt, dh, eee = float(e19.dd), float(e19.dt), float(e19.dh), float(e19.eee)
    qce, xii = S.en21.qce, S.en22.xii
    wie, wcx = S.en23.wie, S.en23.wcx
    zhib, tego = float(S.en25.zhib), float(S.en25.tego)
    dl = S.en26["del"]
    nij = int(S.en27.nij)
    x_e, x_i = S.en32.x_e, S.en32.x_i
    anom_e, anom_i = float(S.en33.anom_e), float(S.en33.anom_i)
    key_t11, kcchp = int(S.en33.key_t11), int(S.en33.kcchp)
    ndh = int(S.keys8.ndh)
    ro_bar, alf_bar = float(S.c_ener2.ro_bar), float(S.c_ener2.alf_bar)
    tt_h = float(S.vic_scen_data.tt_h)
    vimp = [S.vic_imp, S.vic_imp1, S.vic_imp2, S.vic_imp3, S.vic_imp4]
    nzs = [int(vimp[0].nz_imp), int(vimp[1].nz_imp1), int(vimp[2].nz_imp2), int(vimp[3].nz_imp3),
           int(vimp[4].nz_imp4)]
    coefs = [None, float(vimp[1].coef_imp1), float(vimp[2].coef_imp2), float(vimp[3].coef_imp3),
             float(vimp[4].coef_imp4)]

    qe0[0] = 0.
    qq0[0] = 0.
    dl[0] = 0.
    M["enit.i_en"] = i_en = M.get("enit.i_en", 0) + 1
    if i_en == 1:
        M["enit.w_heat1"] = 0.
        M["enit.w_heat2"] = 0.33333
    w_heat1, w_heat2 = M["enit.w_heat1"], M["enit.w_heat2"]
    summ = 0.0
    for i in range(1, n):
        if ttb >= tt_h:
            summ = summ + _pw(1. - _pw(ai[i], 1.5), 2.) * 2. * pi * vi[i] * ha[i]
        elif w_heat1 <= ai[i] <= w_heat2:
            summ = summ + 2. * pi * vi[i] * ha[i]
    aemoe = _div(emoe, summ)
    aemoq = _div(emoq, summ)
    for i in range(1, n):
        qde0[i] = 0.
        qdq0[i] = 0.
        if ttb >= tt_h:
            w = 1. - _pw(ai[i], 1.5)
            w = w * w
            qde0[i] = aemoe * w
            qdq0[i] = aemoq * w
        elif w_heat1 <= ai[i] <= w_heat2:
            qde0[i] = aemoe
            qdq0[i] = aemoq
    if i_en == 1:
        M["enit.k_bohm"] = int(S.c_bohm_gbohm_c12.k_bohm_c12)
    k_bohm = M["enit.k_bohm"]

    cache = {}
    w_imp = [0.0] * 5
    q_imp = np.zeros(n)
    talfa2 = np.zeros(n)
    coef_imp = float(vimp[0].coef_imp)
    for i in range(n):
        te_k = float(te0[i]) * 1.e-3
        zz = [zrad(nzs[k], te_k, cache) for k in range(5)]
        coef_imp = float(pnal[i]) / float(pne[i])
        pne1 = float(pd0[i]) + float(pt0[i])
        p_imp = [None] + [pne1 * coefs[k] for k in range(1, 5)]
        z = [zz[k][1] for k in range(5)]
        zsq = [zz[k][2] for k in range(5)]
        pne[i] = (pd0[i] + pt0[i] + pnal[i] * z[0] + p_imp[1] * z[1] + p_imp[2] * z[2]
                  + p_imp[3] * z[3] + p_imp[4] * z[4])
        zeff[i] = (pd0[i] + pt0[i] + pnal[i] * zsq[0] + p_imp[1] * zsq[1] + p_imp[2] * zsq[2]
                   + p_imp[3] * zsq[3] + p_imp[4] * zsq[4]) / pne[i]
        pn2 = float(pne[i]) * float(pne[i])
        cimp = [coef_imp] + coefs[1:]
        qs = [zz[k][0] * pn2 * cimp[k] * 1.e6 * 6.25e-4 for k in range(5)]
        qi = qs[0]
        for k in range(1, 5):
            qi = qi + qs[k]
        q_imp[i] = qi
        talfa2[i] = talfa * 1.0 / (1.0 - 0.8 * (ai[i] * ai[i]))
        for k in range(5):
            w_imp[k] = w_imp[k] + qs[k] * 2. * pi * vi[i] * ha[i]
    vimp[0].coef_imp = coef_imp
    w_imp = [w / PNOR for w in w_imp]
    S.vic_012.w_imp2 = w_imp[1]
    S.vic_012.w_imp3 = w_imp[2]
    S.vic_012.w_imp4 = w_imp[3]
    S.vic_012.w_imp5 = w_imp[4]
    S.vic_013.w_imp = w_imp[0] + w_imp[1] + w_imp[2] + w_imp[3] + w_imp[4]
    if k_bohm == 1:
        _bohm_gb(S)
    he_bgb, xi_bgb = S.bohm.he_bgb, S.bohm.xi_bgb

    pbe = np.zeros(n)
    pbi = np.zeros(n)
    for i in range(1, n):
        pbe[i] = pne[i] * te0[i]
        pbi[i] = (pd0[i] + pt0[i] + ph0[i]) * tq0[i]
    pbe[0] = pbe[1]
    pbi[0] = pbi[1]
    sq1836 = math.sqrt(1836.0)
    sq2 = math.sqrt(2.0)
    p23 = 2. / 3.
    for i in range(1, n):
        dtbe = (te0[i] - te0[i - 1]) / (te0[i] + te0[i - 1] * 0.5 * ha[i])
        pg = 0.5 * (pne[i] + pne[i - 1])
        tge = 0.5 * (te0[i] + te0[i - 1])
        if tge <= 0.:
            tge = 1.
        if pg <= 0.:
            pg = 1.
        qlog = 16.
        pot = (2. * pd0[i] + 3. * pt0[i] + 1. * ph0[i]) / pne[i]
        tgi = 0.5 * (tq0[i] + tq0[i - 1])
        vii = 7.2e6 / (math.sqrt(pot) * _pw(abs(tgi), 1.5)) * pg * qlog / 15.
        vei = vii * sq1836 * _pw(tgi / tge, 1.5)
        z_i = float(zeff[i])
        vee = vei / (z_i * z_i)
        epi = float(a_m[i]) / float(r_m[i])
        wi = 9.57e3 * bt / pot * 1.e3
        we = 1.76e7 * bt * 1.e3
        vti = math.sqrt(1.9 * abs(tgi) / pot) * 1.e6
        vte = math.sqrt(1836.0 * tge / tgi) * vti
        ri = vti / wi
        bp0 = -psi[i] / (2. * pi * rs) * gra1[i]
        q_i = epi * bt / bp0
        epi15 = _pw(epi, 1.5)
        di = ri * ri * (q_i * q_i) / epi15 * vii
        vi0 = sq2 * q[i] * rs * vii / (vti * epi15)
        re = vte / we
        de = re * re * (q[i] * q[i]) / epi15 * vee
        ve0 = sq2 * q[i] * rs * vee / (vte * epi15)
        ft = 1. - (1. - epi) * (1. - epi) / (math.sqrt(1.0 - epi * epi) * (1. + 1.46 * math.sqrt(epi)))
        enu = 0.6913 * qlog * rs * q[i] * pg / (tge * tge * epi * math.sqrt(epi))
        cr = 0.56 / z_i * (3. - z_i) / (3. + z_i)
        xsi = 0.58 + 0.2 * z_i
        ale = 3.4 / z_i * (1.13 + z_i) / (2.67 + z_i)
        sigk[i] = 0.5 * ale * (1. - ft / (1. + xsi * enu)) * (1. - cr / (1. + xsi * enu))
        p_e = 0.5 * (pbe[i] + pbe[i - 1])
        p_i = 0.5 * (pbi[i] + pbi[i - 1])
        p_ed = (pbe[i] - pbe[i - 1]) / (psi[i] * ha[i])
        p_id = (pbi[i] - pbi[i - 1]) / (psi[i] * ha[i])
        t_e = 0.5 * (te0[i] + te0[i - 1])
        t_i = 0.5 * (tq0[i] + tq0[i - 1])
        t_ed = (te0[i] - te0[i - 1]) / (psi[i] * ha[i])
        t_id = (tq0[i] - tq0[i - 1]) / (psi[i] * ha[i])
        xft = ft / (1. - ft)
        z2 = z_i * z_i
        dxft = (1.414 * z_i + z2 + xft * (0.754 + 2.657 * z_i + 2. * z2)
                + xft * xft * (0.348 + 1.243 * z_i + z2))
        alft = -1.172 / (1. + 0.462 * xft)
        pl31 = (0.745 + 2.21 * z_i + z2 + xft * (0.348 + 1.243 * z_i + z2)) / dxft
        pl32 = (0.884 + 2.074 * z_i) / dxft
        a1e = p_ed / p_e
        a1i = p_id / p_i
        a2e = t_ed / t_e
        a2i = t_id / t_i
        cinv = 1. / (z_i * t_e / t_i)
        pl310 = pl31 * (f[i] * rs * 1.e-3) * p_e * xft
        pl320 = -pl32 * (f[i] * rs * 1.e-3) * p_e * xft
        aj = pl310 * (a1e + cinv * (a1i + alft * a2i)) + pl320 * a2e
        aj = aj * (1.6 * 2. * pi * 1.e+5)
        aj = aj * (1.e-7 * 10.)
        ajbn[i] = aj / bt
        ajbn[0] = 0.
        ajbn[1] = 0.5 * ajbn[2]
        ajb[i] = ajbn[i]
        ajb[1] = ajbn[1]
        pkis = (0.66 + 1.88 * math.sqrt(epi) - 1.54 * epi) * bsq[i]
        pki = 0.66 * (pkis / 0.66 / (1. + 1.03 * math.sqrt(vi0) + 0.31 * vi0)
                      + 1.77 * epi15 * vi0 * fasp[i] / (1. + 0.74 * epi15 * vi0))
        dxq[i] = 1.5 * zeff[i] * pki * di * 1.e-3 * gra2[i]
        x_i[i] = 0.1 * pki * di * 1.e-3
        dxq[i] = anom_i * dxq[i]
        x_i[i] = anom_i * x_i[i]
        pke = 0.66 * (1. / (1. + 1.03 * math.sqrt(ve0) + 0.31 * ve0)
                      + 1.77 * (epi * epi * epi) * ve0 / (1. + 0.74 * epi15 * ve0))
        if key_t11 == 1:
            dxe[i] = pke * de * 1.e-3 * gra2[i]
            x_e[i] = 0.1 * pke * de * 1.e-3
        dl[i] = 700. * (pg * pg) * z2 / pot / _pw(abs(tge), 1.5)
        qdh[i] = qdg[i]
        qtor[i] = 1.e-3 * (pg * pg) * math.sqrt(abs(tge)) * z2
        xt = 710. * eu / (rs * math.sqrt(tge))
        fi = 2.e-8 * _pw(tge, 1.5) * math.sqrt(bt / (eu * pne[i])) * math.sqrt(1. + xt)
        qce[i] = 1.5 * 0.265e-5 * bt * bt * tge * fi
        tqi = float(tq0[i])
        teti = tqi / 93800.
        sech = (2.56 * _pw(tqi, -2. / 3.) * (1. + 7. * _pw(teti, 3. / 4.))
                / _pw(1. + 242. * _pw(teti, 13. / 4.), 0.5) * math.exp(-200. / _pw(tqi, 1. / 3.)))
        sal[i] = sech * pd0[i] * pt0[i]
        pnal[i] = (sal[i] + pnaln[i] / tay) / (1. / tay + 1. / talfa2[i])
        qnet[i] = 14.6e6 * sal[i]
        za1 = 4. / _pw(pot, p23)
        z1 = (dd * 2. + dt * 3. + dh * 1.) / _pw(pot, p23)
        ena1 = 14.8 * te0[i] * za1
        en1 = 14.8 * te0[i] * z1
        ua = ena1 / 3.5e6
        u = _div(en1, eee)
        uas = math.sqrt(ua)
        us = math.sqrt(u)
        aal = ua * (0.6 + 1. / 3. * math.log((1. - uas + ua) / ((1. + uas) * (1. + uas)))
                    + 1.1547 * math.atan((2. - uas) / math.sqrt(3.0) / uas))
        al = u * (0.6 + 1. / 3. * math.log((1. - us + u) / ((1. + us) * (1. + us)))
                  + 1.1547 * math.atan((2. - us) / math.sqrt(3.0) / us))
        ts = 6.27e-2 / qlog * _pw(tge, 1.5) / pg
        pin[i] = (pin0[i] + sal[i] * tay) / (1. + 2. * tay / ts)
        q11[i] = 3.5e6 / ts * 2. * pin[i]
        pal[i] = 2. / 3. * q11[i] * ts
        qae[i] = 3.5e6 * (1. - aal) * sal[i]
        qaq[i] = 3.5e6 * aal * sal[i]
        qpe[i] = (1. - al) * qbeam[i]
        qpq[i] = al * qbeam[i]
        nal = 1
        qe0[i] = ndh * qdh[i] - qtor[i] + qpe[i] * nij + qae[i] * nal + qde0[i] * ndop - qce[i]
        qq0[i] = qpq[i] * nij + qaq[i] * nal + qdq0[i] * ndop
        higo = zhib / tego * (0.3 + ai[i] * ai[i]) * eu * eu
        if key_t11 in (0, 2):
            x_e[i] = 0.1 * higo
            dxe[i] = higo * gra2[i]
        x11 = (0.5 * 1.e4 * math.sqrt(tge / pot) * _pw(ai[i] * eu / rs, 1.75)
               / (q[i] * pg * rs))
        x11 = x11 * anom_e
        if key_t11 in (1, 3):
            x_e[i] = 0.1 * x11
            dxe[i] = x11 * gra2[i]
        if kcchp == 0:
            xii[i] = dxe[i]
        if kcchp == 1:
            xii[i] = dxe[i] * 1.e-1
        if k_bohm == 1:
            dxe[i] = 10. * he_bgb[i] * gra2[i]
            dxq[i] = 10. * xi_bgb[i] * gra2[i] + dxq[i]
        else:
            dxq[i] = 2. * dxe[i]
        if key_t11 == 3:
            dxe[i] = dxe[i] * zhib
            dxq[i] = dxq[i] * zhib
    S.en17.nal = 1
    _p_loss(S, st)
    for i in range(1, n):
        wie[i] = 0.
        wcx[i] = 0.
        qe0[i] = qe0[i] - q_imp[i]
        qe0[i] = qe0[i] - qpr[i]
        if ai[i] >= ro_bar:
            dxe[i] = alf_bar * dxe[i]
            dxq[i] = alf_bar * dxq[i]
        dxe[i] = abs(dxe[i])
        dxq[i] = abs(dxq[i])
    zeff[0] = zeff[1]
    if ntay == 0:
        return
    if key_t11 in (0, 2):
        return
    if int(S.vic_004.key_lh) == 0 or int(S.vic_006.key_h_to_l) == 1:
        return
    raise NotImplementedError("ENIT_c H-mode transport (coppi, key_lh = 1)")


# ------------------------------------------------------------------ ENERGY
def _obr(a):
    d = a[0] * a[3] - a[1] * a[2]
    if abs(d) <= 1.e-18:
        raise FloatingPointError("OBR: singular 2x2")
    return [a[3] / d, -a[1] / d, -a[2] / d, a[0] / d]


def _ymh(c, d):
    return [c[0] * d[0] + c[1] * d[2], c[0] * d[1] + c[1] * d[3],
            c[2] * d[0] + c[3] * d[2], c[2] * d[1] + c[3] * d[3]]


def _ymhb(a, b):
    return [a[0] * b[0] + a[1] * b[1], a[2] * b[0] + a[3] * b[1]]


def progpm(S, n):
    """``PROGPM`` (progonu.f:63): 2x2 block sweep on ``en3`` with ``LL != 3``."""
    e = S.en3
    A, B, C, TT1, ALF, U = e.a, e.b, e.c, e.tt1, e.alf, e.u
    T, Z, W, Fv = e.t, e.z, e.w, e.f
    U[1, :] = 0.
    alg1 = [0.0] * 4
    if int(S.en11.ll) == 3:
        raise NotImplementedError("PROGPM LL = 3")
    for i in range(1, n - 1):
        rr = [float(A[i, j]) + float(B[i, j]) + float(C[i, j]) for j in range(4)]
        cc = [float(C[i, j]) for j in range(4)]
        aa = [float(A[i, j]) for j in range(4)]
        alg = [float(ALF[i + 1, j]) for j in range(4)]
        alm1 = alg1
        uu = [float(U[i, j]) for j in range(4)]
        ff = [float(Fv[i, j]) for j in range(2)]
        zz = [float(Z[i, j]) for j in range(2)]
        alg1 = _obr(alg)
        ALF[i + 1, :] = alg1
        dd = _ymh(aa, alm1)
        ee = _ymh(cc, alg1)
        t1 = [float(TT1[i, j]) for j in range(4)]
        ee = [ee[j] + t1[j] for j in range(4)]
        dd = [dd[j] + t1[j] for j in range(4)]
        sum2 = _ymh(dd, uu)
        sm = [sum2[j] - rr[j] for j in range(4)]
        sum2 = _ymh(sm, alg1)
        vv = [ee[j] + sum2[j] for j in range(4)]
        vv1 = _obr(vv)
        ss = _ymhb(dd, zz)
        ss = [ss[j] + ff[j] for j in range(2)]
        zz = _ymhb(vv1, ss)
        uu = _ymh(vv1, sm)
        U[i + 1, :] = uu
        Z[i + 1, :] = zz
    uu = [float(U[n - 1, j]) for j in range(4)]
    tt = [float(T[n - 1, j]) for j in range(2)]
    ss = _ymhb(uu, tt)
    W[n - 1, :] = [ss[0] + Z[n - 1, 0], ss[1] + Z[n - 1, 1]]
    for i in range(n - 1, 1, -1):
        ww = [float(W[i, 0]), float(W[i, 1])]
        alg1 = [float(ALF[i, j]) for j in range(4)]
        ss = _ymhb(alg1, ww)
        zz = [float(Z[i - 1, 0]), float(Z[i - 1, 1])]
        tt = [float(T[i, 0]) - ss[0], float(T[i, 1]) - ss[1]]
        uu = [float(U[i - 1, j]) for j in range(4)]
        ss = _ymhb(uu, tt)
        T[i - 1, :] = tt
        W[i - 1, :] = [ss[0] + zz[0], ss[1] + zz[1]]


def energy(S, st):
    """``ENERGY`` (zu0_w.f:178) with ``kcchp = 1`` (no ``TP``)."""
    M = _M(st)
    n = int(S.n_m.n)
    ntay, tay = int(S.ge2.ntay), float(S.ge2.tay)
    ai, ha2, ha = S.ge3.ai, S.ge3.ha2, S.ge3.ha
    eps1 = float(S.ge4.eps1)
    pne, pd0, pt0, ph0 = S.en1.pne, S.en1.pd0, S.en1.pt0, S.en1.ph0
    e2 = S.en2
    te0, tq0, ten, tqn, we0, wq0 = e2.te0, e2.tq0, e2.ten, e2.tqn, e2.we0, e2.wq0
    e4 = S.en4
    vi = S.en6.vn
    e10 = S.en10
    gge, ggen, dxe, dxq, wu, ug, vg = e10.gge, e10.ggen, e10.dxe, e10.dxq, e10.wu, e10.ug, e10.vg
    qe0, qq0 = S.en9.qe0, S.en9.qq0
    dl = S.en26["del"]
    ken2 = int(S.en11.ken2)
    e3 = S.en3
    fmax = float(S.dfm3.dfmax[n - 1])
    fmax0 = math.sqrt(float(S.dfm3.dfmax0[n - 1]))
    fmax1 = math.sqrt(fmax)
    kd2 = 0
    df = 0.
    if ntay > 2:
        kd2 = 2
        df = -(fmax1 - fmax0) / (fmax1 * tay)
    S.en11.nne = 0
    S.en7.nnt = 0
    n1 = n - 1
    paw1 = 5. / 3.
    paw2 = 2. / 3.
    alfa = 1.5
    fko = 1.
    vi1 = np.zeros(n + 1)
    fz = np.zeros(n + 1)
    gg = np.zeros(n + 1)
    vu = np.zeros(n + 1)
    dh1 = np.zeros(n + 1)
    dh2 = np.zeros(n + 1)
    i = 1
    dh1[i] = 2. * ha[i] / (2. * ha[i] + ha[i + 1])
    dh2[i] = ha[i + 1] / (2. * ha[i] + ha[i + 1])
    for i in range(2, n1):
        dh1[i] = ha[i] / (ha[i] + ha[i + 1])
        dh2[i] = ha[i + 1] / (ha[i] + ha[i + 1])
    for i in range(2, n):
        vu[i] = vi[i]
        vi1[i] = _pw(vi[i], paw1)
        fz[i] = 1. / _pw(vi[i], paw2)
    fe = np.zeros(n + 1)
    fq = np.zeros(n + 1)
    for i in range(1, n1):
        fes = fko * (fz[i] * ggen[i] * dh2[i] + fz[i + 1] * ggen[i + 1] * dh1[i]) * alfa / tay
        fe[i] = fes * ten[i]
        fq[i] = fes * tqn[i]
    enit(S, st)
    ug[1] = 0.
    vg[1] = 0.
    hg = np.zeros(n + 1)
    a = M.setdefault("energy.a", np.zeros(NPO + 1))
    b = M.setdefault("energy.b", np.zeros(NPO + 1))
    c = M.setdefault("energy.c", np.zeros(NPO + 1))
    while True:  # label 1000
        for i in range(1, n):
            wu[i] = e4.wd0[i] + e4.wt0[i] + e4.wh0[i]
        for i in range(2, n):
            pp = 0.5 * (pd0[i] + pd0[i - 1] + pt0[i] + pt0[i - 1] + ph0[i] + ph0[i - 1])
            ug[i] = wu[i] + (0.5 * kd2 * ai[i] * df + e4.vd[i]) * pp * vi[i]
            gg[i] = vi1[i] * pp
            vg[i] = -ug[i] / pp * ken2
            hg[i] = pne[i]
        hg[1] = pne[1]
        if ntay == 0:
            break
        beta = 2.5
        for i in range(2, n1):
            w = 2. * ha2[i]
            s = dh1[i] + dh2[i]
            a[i] = -ug[i] / w * beta * s
            b[i] = (ug[i + 1] - ug[i]) / w * beta * s
            c[i] = ug[i + 1] / w * beta * s
            b[i] = b[i] + alfa * (dh2[i] * fz[i] * gg[i] + dh1[i] * fz[i + 1] * gg[i + 1]) / tay
            a[i] = a[i] - hg[i - 1] / ha[i] * vg[i] * dh2[i]
            c[i] = c[i] + hg[i + 1] / ha[i + 1] * vg[i + 1] * dh1[i]
            b[i] = b[i] + hg[i] / ha[i] * vg[i] * dh2[i] - hg[i] / ha[i + 1] * vg[i + 1] * dh1[i]
        a[1] = 0.
        i = 1
        w = 2. * ha2[i]
        s = dh1[i] + dh2[i]
        b[i] = ug[i + 1] / w * beta * s
        c[i] = ug[i + 1] / w * beta * s
        b[i] = b[i] + alfa * (dh2[i] * fz[i] * gg[i] + dh1[i] * fz[i + 1] * gg[i + 1]) / tay
        c[i] = c[i] + hg[i + 1] / ha[i + 1] * vg[i + 1] * dh1[i]
        b[i] = b[i] - hg[i] / ha[i + 1] * vg[i + 1] * dh1[i]
        AA, BB, CC, TT1, ALF, FF = e3.a, e3.b, e3.c, e3.tt1, e3.alf, e3.f
        for i in range(1, n1):
            AA[i, 0] = a[i]
            AA[i, 1] = 0.
            AA[i, 2] = 0.
            AA[i, 3] = a[i]
            CC[i, 0] = c[i]
            CC[i, 1] = 0.
            CC[i, 2] = 0.
            CC[i, 3] = c[i]
            dels = dl[i] * vu[i] * dh2[i] + dl[i + 1] * vu[i + 1] * dh1[i]
            BB[i, 0] = b[i] + dels
            BB[i, 3] = BB[i, 0]
            BB[i, 1] = -dels
            BB[i, 2] = -dels
            pg = 0.5 * (pne[i] + pne[i + 1]) * vu[i + 1]
            ALF[i + 1, 0] = -dxe[i + 1] / ha[i + 1] * pg
            ALF[i + 1, 3] = -dxq[i + 1] / ha[i + 1] * pg
            ALF[i + 1, 1] = 0.
            ALF[i + 1, 2] = 0.
            TT1[i, 0] = 1. / ha2[i]
            TT1[i, 3] = TT1[i, 0]
            TT1[i, 1] = 0.
            TT1[i, 2] = 0.
            FF[i, 0] = fe[i] + qe0[i] * vu[i] * dh2[i] + qe0[i + 1] * vu[i + 1] * dh1[i]
            FF[i, 1] = fq[i] + qq0[i] * vu[i] * dh2[i] + qq0[i + 1] * vu[i + 1] * dh1[i]
        T = e3.t
        T[n - 1, 0] = te0[n - 1]
        T[n - 1, 1] = tq0[n - 1]
        progpm(S, n)
        conv = True
        for i in range(1, n):
            if T[i, 0] < 2.:
                T[i, 0] = 2.
            if T[i, 1] < 2.:
                T[i, 1] = 2.
            if abs(T[i, 0] - te0[i]) > eps1 * abs(te0[i]) or abs(T[i, 1] - tq0[i]) > eps1 * abs(tq0[i]):
                conv = False
                break
        if conv:
            for i in range(1, n):
                te0[i] = T[i, 0]
                tq0[i] = T[i, 1]
                we0[i] = e3.w[i, 0]
                wq0[i] = e3.w[i, 1]
            we0[0] = 0.
            wq0[0] = 0.
            break
        for i in range(1, n):
            te0[i] = T[i, 0]
            tq0[i] = T[i, 1]
        S.en11.nne = int(S.en11.nne) + 1
        if int(S.en11.nne) > 200:
            raise RuntimeError("ENERGY: nn > 200")
    for i in range(1, n):
        gge[i] = gg[i]
    te0[0] = te0[1]
    tq0[0] = tq0[1]
    pne[0] = pne[1]


# ------------------------------------------------------------------ DOPP_c
def _w_filter(M, wen2, tt, tay):
    k = "w_filter."
    if M.get(k + "time", 0.0) < tt - 0.5 * tay:
        M[k + "e1"] = M.get(k + "f9a", 0.0)
        M[k + "v1"] = M.get(k + "f9af", 0.0)
        M[k + "time1"] = M.get(k + "time", 0.0)
    M[k + "time"] = tt
    M[k + "f9a"] = wen2
    M[k + "i_en"] = M.get(k + "i_en", 0) + 1
    if M[k + "i_en"] == 1:
        M[k + "e1"] = M[k + "f9a"]
        M[k + "f9af"] = M[k + "e1"]
        M[k + "v1"] = M[k + "f9af"]
        M[k + "time1"] = M[k + "time"]
    taup = 5. * tay
    qqp = 0.5 * (M[k + "time"] - M[k + "time1"]) / taup
    M[k + "f9af"] = (qqp * (M[k + "f9a"] + M[k + "e1"]) - (qqp - 1.0) * M[k + "v1"]) / (qqp + 1.0)
    return M[k + "f9af"]


def dopp(S, st):
    """``DOPP_c`` (dop_imp_new.f:23) and ``dop_vs_pfw_1.inc``: energy balance, confinement times.

    The ``zrad`` calls at the end of ``DOPP_c`` only feed print-outs and are skipped.
    """
    with np.errstate(all="ignore"):
        _dopp(S, st)


def _dopp(S, st):
    M = _M(st)
    n = int(S.n_m.n)
    pi = float(S.ge1.pi)
    ntay, tay, tt = int(S.ge2.ntay), float(S.ge2.tay), float(S.ge2.tt)
    tpl = float(S.ge1e.tpl)
    eu, rs, eksk = float(S.ge7.eu), float(S.ge7.rout), float(S.ge7.elong)
    bt = float(S.dfm7.bt0)
    q = S.dfm4.q
    qn = float(q[n - 1])
    anom_e = float(S.en33.anom_e)
    key_t11 = int(S.en33.key_t11)
    k_ener = int(S.keys4.k_ener)
    M["dopp.i_en"] = i_en = M.get("dopp.i_en", 0) + 1
    if i_en == 1:
        S.en25.zhib = 0.45
    e1, e2 = S.en1, S.en2
    pne, pd0, pt0, ph0 = e1.pne, e1.pd0, e1.pt0, e1.ph0
    te0, tq0, we0, wq0 = e2.te0, e2.tq0, e2.we0, e2.wq0
    e4 = S.en4
    vg, ug = S.en10.vg, S.en10.ug
    vi, ha = S.mid2.vi, S.ge3.ha
    vn = S.en6.vn
    ken2 = float(S.en11.ken2)
    t6 = S.c_temp6
    t6.wdr_d = e4.wd0[n - 1] * 2. * pi
    t6.wdr_t = e4.wt0[n - 1] * 2. * pi
    wdre = wdrq = F(0.)
    for i in range(1, n):
        wdre = wdre + ken2 * (pne[i] * te0[i] - pne[i - 1] * te0[i - 1]) * vg[i]
        wdrq = wdrq + ken2 * (pne[i] * tq0[i] - pne[i - 1] * tq0[i - 1]) * vg[i]
    wdr = 2.5 * ug[n - 1]
    wdre = wdre + wdr * 0.5 * (te0[n - 2] + te0[n - 1])
    wdrq = wdre + wdr * 0.5 * (tq0[n - 2] + tq0[n - 1])
    welt = 2. * pi * we0[n - 1] / vn[n - 1] * vi[n - 1]
    wiot = 2. * pi * wq0[n - 1] / vn[n - 1] * vi[n - 1]
    welp = 2. * pi * wdre / vn[n - 1] * vi[n - 1]
    wiop = 2. * pi * wdrq / vn[n - 1] * vi[n - 1]
    wel = welt + welp
    wio = wiot + wiop
    qce, qae, qaq = S.en21.qce, S.en17.qae, S.en17.qaq
    qpe, qpq, qtor, qdh = S.en16.qpe, S.en16.qpq, S.en16.qtor, S.en16.qdh
    qpr, zeff = S.ge6.qpr, S.ge6.zeff
    qde0, qdq0, qnet = S.en14.qde0, S.en14.qdq0, S.en15.qnet
    qe0, qq0 = S.en9.qe0, S.en9.qq0
    wie, wcx = S.en23.wie, S.en23.wcx
    pnal = S.en12.pnal
    sd0, st0, sh0 = S.en5.sd0, S.en5.st0, S.en5.sh0
    z = F(0.)
    wen2 = wen_e = wen_i = qen2 = z
    wae = waq = wpe = wpq = wtor = wdh = wde = wdq = wnet = z
    ppch = pion = palf = vv = tec = tqc = phh = prim = wion = wper = pist = qc = zeff_avr = z
    for i in range(1, n):
        dqd = pi * vi[i] * ha[i]
        phh = phh + dqd * (ph0[i] + ph0[i - 1])
        qc = qc + dqd * 2. * qce[i]
        wae = wae + dqd * 2. * qae[i]
        waq = waq + dqd * 2. * qaq[i]
        wpe = wpe + dqd * 2. * qpe[i]
        wpq = wpq + dqd * 2. * qpq[i]
        wtor = wtor + dqd * 2. * qtor[i]
        prim = prim + dqd * 2. * qpr[i]
        wion = wion + dqd * 2. * wie[i]
        wper = wper + dqd * 2. * wcx[i]
        wdh = wdh + dqd * 2. * qdh[i]
        wde = wde + dqd * 2. * qde0[i]
        wdq = wdq + dqd * 2. * qdq0[i]
        wnet = wnet + dqd * 2. * qnet[i]
        pm = 1.5 * 0.5 * (pne[i] + pne[i - 1])
        wen2 = wen2 + dqd * (te0[i] + tq0[i] + te0[i - 1] + tq0[i - 1]) * pm
        wen_e = wen_e + dqd * (te0[i] + te0[i - 1]) * pm
        wen_i = wen_i + dqd * (tq0[i] + tq0[i - 1]) * pm
        qen2 = qen2 + 1.0 * dqd * 2 * (qe0[i] + qq0[i])
        tqc = tqc + pi * (tq0[i] + tq0[i - 1]) * vi[i] * ha[i]
        tec = tec + pi * (te0[i] + te0[i - 1]) * vi[i] * ha[i]
        ppch = ppch + pi * (pne[i] + pne[i - 1]) * vi[i] * ha[i]
        pion = pion + dqd * (pd0[i] + pd0[i - 1] + pt0[i] + pt0[i - 1] + ph0[i] + ph0[i - 1])
        palf = palf + dqd * (pnal[i] + pnal[i - 1])
        zeff_avr = zeff_avr + zeff[i] * 2. * pi * vi[i] * ha[i]
        pist = pist + dqd * 2. * (sd0[i] + st0[i] + sh0[i])
        vv = vv + vi[i] * ha[i]
    if ntay == 0:
        M["dopp.qen1"] = qen2
    vv = 2. * pi * vv
    tqc = tqc / vv
    tec = tec / vv
    pcch = ppch / vv
    pion = pion / vv
    palf = palf / vv
    zeff_avr = zeff_avr / vv
    wnet = wnet / PNOR
    M["dopp.sumn"] = M.get("dopp.sumn", 0.0) + tay * wnet * 1.e-3
    wen2 = wen2 / PNOR
    wen_e = wen_e / PNOR
    wen_i = wen_i / PNOR
    qen2 = qen2 / PNOR
    wae, qc, waq, wpe, wpq = wae / PNOR, qc / PNOR, waq / PNOR, wpe / PNOR, wpq / PNOR
    wtor, wdh, prim = wtor / PNOR, wdh / PNOR, prim / PNOR
    wion, wper = wion / PNOR, wper / PNOR
    wde, wdq = wde / PNOR, wdq / PNOR
    ptot = wae + waq + wde + wdq + wpe + wpq
    ptot = ptot + abs(wdh)
    if abs(ptot) < 1.e-5:
        ptot = F(1.e-5)
    wel, wio, welt, wiot = wel / PNOR, wio / PNOR, welt / PNOR, wiot / PNOR
    S.c_temp6.wel = wel
    S.c_temp6.wio = wio
    S.ge6e.zeff_a = zeff_avr
    p_sep = qen2
    wen1 = float(S.en28.wen1)
    p_sep_tot = p_sep - (wen2 - wen1) / tay
    S.vic_009.p_sep_tot = p_sep_tot
    wtp = wel + wio
    S.en28.wen1 = wen2
    S.en28.wen2 = wen2
    tene = F(1.)
    if k_ener == 1:
        tene = wen2 / (welt + wiot + 1.e-8)
    if tene > 10.e3:
        tene = F(10.e3)
    talfa = 3.0 * abs(tene)
    S.en12.talfa = talfa
    pot = 0.5 * (2. + 3.)
    S.en13.pot = pot
    pcch_ = pcch
    teit_95 = M.get("dopp.teit_95", 0.0)
    p_sep_a = abs(p_sep)
    if ntay < 3:
        p_sep_a = 1.0
    if ntay > 30:
        teit_95 = (0.023 * _pw(tpl * 1.e-3, 0.96) * _pw(rs * 1.e-2, 1.83) * _pw(eu / rs, -0.06)
                   * _pw(pcch_, 0.4) * _pw(bt * 0.1, 0.03) * _pw(eksk, 0.64) * _pw(pot, 0.2)
                   / _pw(p_sep_a, 0.73) * 1000.)
    M["dopp.teit_95"] = teit_95
    if ntay > 30:
        eksk_a = float(S.v_surface.surface) / (pi * eu * eu) * 1.e4
        S.c_teit_98.teit_98 = (0.0562 * _pw(tpl * 1.e-3, 0.93) * _pw(bt * 0.1, 0.15) * _pw(pcch_, 0.41)
                               * _pw(pot, 0.19) * _pw(rs * 1.e-2, 1.97) * _pw(eu / rs, 0.58)
                               * _pw(eksk_a, 0.78) / _pw(p_sep_a, 0.69) * 1000.)
    teit_98 = float(S.c_teit_98.teit_98)
    p_lh = (2.84 / pot * _pw(bt * 0.1, 0.82) * _pw(0.1 * pcch_, 0.58) * (rs * 1.e-2)
            * _pw(eu * 1.e-2, 0.81))
    r_lh = p_sep_a / p_lh
    S.v_r_lh.r_lh = r_lh
    gamma = (pcch_ / 10.) * pi * (eu * eu) * 1.e-4 / (tpl / 1.e3)
    teoh = (0.14 * eksk * (eu * rs * 1.e-4) * _pw(bt * 0.1, 1.1) * gamma
            / (1. + 0.64 * (bt * 0.1) * (eksk * eksk) * (gamma * gamma)) * 1000.)
    S.en25.tego = teoh
    tepr = teoh
    if (wde + wdq) > 3.:
        tepr = min(teit_95, teoh)
        if r_lh > 1:
            tepr = teit_98
        if ntay <= 30:
            tepr = teoh
    if key_t11 in (2, 3):
        raise NotImplementedError("DOPP_c key_t11 = 2/3")
    if ntay <= 30:
        tepr = teoh
    tepr = tepr / anom_e
    if ntay < 1:
        tepr = teoh
    if tene <= 0:
        tene = tepr
    if ntay > 1 and k_ener == 1 and key_t11 in (0, 2, 3):
        zhib = float(S.en25.zhib)
        zhib0 = zhib
        zhib = zhib * (0.5 + 0.5 * tene / tepr)
        S.en25.zhib = 0.5 * (zhib0 + zhib)
    S.c_ener5.tene = tene
    qtep = (wnet + wae + waq) / (wde + wdq + 1.e-5)
    S.maksim_02.qtep = qtep
    uact = wdh / tpl * 1.e3
    vs = M.get("dopp.vs", 0.0)
    if ntay <= 1:
        vs = float(S.vic_scen_data.vs_start)
    if ntay > 2:
        vs = vs + uact * tay * 1.e-3
    M["dopp.vs"] = vs
    S.temp_al.cal = ptot / (wtor + qc + wel + wio)
    _w_filter(M, qen2, tt, tay)
    S.vic_imp.nz_imp = 2
    S.c_br4.wdh = wdh
    S.ge8.pcch = pcch
    S.maksim_01.tqc = tqc
    S.vic_012.pion = pion
    S.vic_012.palf = palf
    S.v_t_edge.tec = tec
    if int(S.c_ge5.ksepa) == 1:
        M["dopp.dist_min"], M["dopp.rdist_min"], M["dopp.zdist_min"] = min_dist(S, M)
        M["dopp.dnb"] = min_dist_pfw(S)
    S.igr.igr = 1
    S.igr.tgr[0] = tt
    S.c_temp5.ypsol = p_sep_a
    _include(S, st, dict(
        pi=pi, n=n, ntay=ntay, tay=tay, tt=tt, tpl=tpl, eu=eu, eksk=eksk, tec=tec, tqc=tqc, pcch=pcch,
        wde=wde, wdq=wdq, wae=wae, waq=waq, wnet=wnet, vs=vs, tene=tene, qc=qc, wtor=wtor,
        qtep=qtep, zeff_a=zeff_avr, uact=uact, p_sep_tot=p_sep_tot, wel=wel, wio=wio, p_sep=p_sep,
        wtp=wtp, r_lh=r_lh, wdh=wdh, teit_95=teit_95, teit_98=teit_98))
    key_help = M.get("dopp.key_help", 0)
    if key_help == 0:
        S.vic_006.key_h_to_l = 0
    if ntay > 5 and tt > float(S.vic_005.tt_dw) + float(S.vic_014.dt_term_h):
        M["dopp.key_help"] = 1
        S.vic_006.key_h_to_l = 1


def _include(S, st, L):
    """``dop_vs_pfw_1.inc`` in ``DOPP_c``: the parts that change COMMON, then ``write_data_in_time``."""
    M = _M(st)
    pi, ntay, tay, tt, tpl = L["pi"], L["ntay"], L["tay"], L["tt"], L["tpl"]
    eu, eksk = L["eu"], L["eksk"]
    if S.dfm12.betj > 5.0:
        S.dfm12.betj = 5.0
    betpj = float(S.dfm12.betj)
    rmag, zmag = float(S.cont13e.rmag), float(S.cont13.zmag)
    pcch = float(L["pcch"])
    gamma = (pcch / 10.) * pi * (eu * eu) * 1.e-4 / (tpl / 1.e3)
    S.maksim_02.gamma = gamma
    vs = L["vs"]
    c_ip = 0.1 * 4 * pi * rmag * 1.e-2 * tpl * 1.e-3
    if ntay == int(S.keys5.next):
        M["dopp.vs_0"] = 0.25 * c_ip
    vs_0 = M.get("dopp.vs_0", 0.0)
    c_e_old = (vs_0 + vs) / c_ip
    m7d.s_calc(S)
    s_plasma = float(S.vic_005.s_plasma)
    wae, waq, wnet = L["wae"], L["waq"], L["wnet"]
    w_fusion = wnet + wae + waq
    S.vic_017.w_fusion = w_fusion
    gfus = float(S.maksim_02.gfus)
    if ntay <= 2:
        gfus = 0.
    if ntay > 2:
        gfus = gfus + w_fusion * tay * 1.e-3 / 3600.
    S.maksim_02.gfus = gfus
    wdop = L["wde"] + L["wdq"]
    p_hl = 0.082 / 2.5 * _pw(pcch / 10., 0.73) * _pw(5.3, 0.74) * _pw(s_plasma / 1.e4, 0.98)
    pmag_out_1 = float(S.dfm2.dm0[0]) * 1.e-5
    pf, pf_turns = S.pf1.pf, S.v_turn.pf_turns
    zvc, u_kd = S.vic_satur.zvconverter, S.vic_kavin.u_kd
    _ygr(S, M, L, gamma=gamma, betpj=betpj, rmag=rmag, zmag=zmag, pcch=pcch, wdop=wdop,
         w_fusion=w_fusion, s_plasma=s_plasma, p_hl=p_hl)
    v = S.vic_vs1_vs3
    v.curr_vs3 = pf[11] / 4.
    v.u_vs3 = u_kd[11] * 4. * 1.e-3
    v.curr_vs1 = -pf[6] / pf_turns[6] - pf[7] / pf_turns[7] + pf[8] / pf_turns[8] + pf[9] / pf_turns[9]
    v.u_vs1 = -u_kd[6] * pf_turns[6] * 1.e-3
    vrz = S.vic_rz_cur
    a = dict(
        tt=tt, tpl=tpl, betpj=betpj, uli=S.dfm15.uli, r_cur=vrz.r_cur, z_cur=vrz.z_cur,
        eksk=eksk, pcch=pcch, zeff_a=L["zeff_a"], tec=L["tec"], te_ax=S.en2.te0[0], tqc=L["tqc"],
        tq_ax=S.en2.tq0[0], tene=L["tene"], zsep=S.eq15.zsep, rsep=S.eq15.rsep, c_e_old=c_e_old,
        rmag=rmag, gamma=gamma, vs=vs, q_95=S.halo5.q_95, q_ax=S.dfm4.q[1], zvel=float(S.cont13.zvel) * 10.0,
        psi_pf=float(S.vic_003.psi_pf), psi_ax=pmag_out_1, uact=L["uact"],
        pf=[pf[i] / pf_turns[i] for i in range(11)],
        zv=[zvc[i] * pf_turns[i] * 1.0e-3 for i in range(11)],
        u_vs1=float(v.u_vs1), u_vs3=float(v.u_vs3), curr_vs1=float(v.curr_vs1), curr_vs3=float(v.curr_vs3),
        wdop=wdop, qtep=L["qtep"], w_fusion=w_fusion, w_alfa=wae + waq, s_plasma=s_plasma / 1.0e4,
        p_hl=p_hl, zmag=zmag, wtor=L["wtor"], qc=L["qc"], w_imp=float(S.vic_013.w_imp), gfus=gfus,
        p_sep_tot=L["p_sep_tot"], dist_min_xx=M.get("dopp.dist_min", 0.0),
        rdist_min_xx=M.get("dopp.rdist_min", 0.0), zdist_min_xx=M.get("dopp.zdist_min", 0.0),
        dnb=M.get("dopp.dnb", np.zeros(24)),
    )
    S.maksim_02.qtep = m7d.write_data_in_time(S, st.memo, a)


def _bound_points(S, ds=1.0):
    """Boundary contour resampled every ``ds`` cm, segment by segment (``Rbb``, ``Zbb`` loops)."""
    nb = int(S.eq8.jbound)
    rb, zb = S.eq8.xbound[:nb], S.eq8.ybound[:nb]
    rr, zz = [], []
    for i in range(nb - 1):
        dr, dz = rb[i + 1] - rb[i], zb[i + 1] - zb[i]
        nd = int(math.sqrt(dr * dr + dz * dz) / ds)
        jj = np.arange(nd, dtype=float)
        rr.append(rb[i] + dr * jj / float(nd))
        zz.append(zb[i] + dz * jj / float(nd))
    return np.concatenate(rr), np.concatenate(zz)


def min_dist(S, M):
    """``min_dist_c`` (min_distance_1cm_w.f): closest limiter point to the plasma boundary."""
    lim = M.get("min_dist.lim2")
    if lim is None:
        ke = int(S.eq2.ke)
        xu, yu = S.eq2.xu[:ke], S.eq2.yu[:ke]
        rl, zl = [], []
        for i in range(ke - 1):
            dr, dz = xu[i + 1] - xu[i], yu[i + 1] - yu[i]
            nd = int(math.sqrt(dr * dr + dz * dz) / 1.0)
            j = np.arange(nd, dtype=float)
            rl.append(xu[i] + dr * j / nd)
            zl.append(yu[i] + dz * j / nd)
        rl.append(xu[ke - 1:ke])
        zl.append(yu[ke - 1:ke])
        lim = M["min_dist.lim2"] = (np.concatenate(rl), np.concatenate(zl))
    rl, zl = lim
    rb, zb = _bound_points(S)
    dr = rb[:, None] - rl[None, :]
    dz = zb[:, None] - zl[None, :]
    d = np.sqrt(dr * dr + dz * dz)
    k = int(np.argmin(d))
    d_min = float(d.flat[k])
    if not d_min < 1e8:
        return 1e8, M.get("dopp.rdist_min", 0.0), M.get("dopp.zdist_min", 0.0)
    j = k % rl.size
    return d_min, float(rl[j]), float(zl[j])


_PFW_R = np.array([408.53] * 11 + [410.53, 615.29, 697.7, 765.39, 808.79, 826.97, 833.17, 834.98,
                                    810.29, 759.13, 728.24, 677.42, 626.61])
_PFW_Z = np.array([-250.37, -199.75, -149.14, -98.37, -47.61, 3.21, 54.02, 104.84, 155.66, 206.42, 257.19,
                   307.85, 423.0, 355.26, 282.22, 207.47, 168.47, 116.0, 10.77, -87.86, -179.58, -225.44,
                   -264.89, -304.34])


def _pfw_cross(S, psep, r1, z1, r2, z2):
    """Last crossing of ``psep`` along (r1, z1)-(r2, z2) sampled every cm; ``None`` if none."""
    d = math.sqrt((r2 - r1) * (r2 - r1) + (z2 - z1) * (z2 - z1))
    nd = int(d / 1.0)
    jj = np.arange(nd, dtype=float)
    rp = r1 + (r2 - r1) * jj / float(nd)
    zp = z1 + (z2 - z1) * jj / float(nd)
    x, y, dx, dy = S.eq1.x, S.eq1.y, float(S.eq1.dx), float(S.eq1.dy)
    ps = np.array([geom.boxd1(S.eq1.psi, x, y, dx, dy, float(a), float(b))[0] for a, b in zip(rp, zp)])
    hit = None
    for j in range(1, nd):
        if (ps[j - 1] - psep) * (ps[j] - psep) <= 0.0:
            t = (psep - ps[j - 1]) / (ps[j] - ps[j - 1])
            hit = (rp[j - 1] + t * (rp[j] - rp[j - 1]), zp[j - 1] + t * (zp[j] - zp[j - 1]))
    return hit, d


def _pfw_leg(S, psep, r1, z1, r2, z2):
    hit, d = _pfw_cross(S, psep, r1, z1, r2, z2)
    if hit is not None:
        return hit[0], hit[1], math.sqrt((hit[0] - r1) * (hit[0] - r1) + (hit[1] - z1) * (hit[1] - z1))
    alf = 100.0 / d
    r3, z3 = r1 + (r1 - r2) * alf, z1 + (z1 - z2) * alf
    hit, _ = _pfw_cross(S, psep, r1, z1, r3, z3)
    if hit is not None:
        return hit[0], hit[1], -math.sqrt((hit[0] - r1) * (hit[0] - r1) + (hit[1] - z1) * (hit[1] - z1))
    return 99999.0, 0.0, 99999.0


def min_dist_pfw(S):
    """``min_dist_c_pfw`` (min_distance_pfw_1cm.f): boundary gaps to 24 first-wall points and the
    two divertor-leg strike distances into ``c_grib2``."""
    x, y = S.eq1.x, S.eq1.y
    g = S.c_grib2
    if 5.5642e2 < x[0] or 5.5642e2 > x[-1] or -4.5743e2 < y[0] or -4.5743e2 > y[-1]:
        g.rp1, g.zp1, g.dist1 = 99999.0, 0.0, 99999.0
        g.rp2, g.zp2, g.dist2 = 99999.0, 0.0, 99999.0
        return np.zeros(24)
    rb, zb = _bound_points(S)
    dr = rb[None, :] - _PFW_R[:, None]
    dz = zb[None, :] - _PFW_Z[:, None]
    dnb = np.minimum(1e8, np.sqrt(dr * dr + dz * dz).min(axis=1))
    psep = float(S.fluxc6.psep)
    g.rp1, g.zp1, g.dist1 = _pfw_leg(S, psep, 5.5642e2, -4.5743e2, 5.5642e2, -3.924e2)
    g.rp2, g.zp2, g.dist2 = _pfw_leg(S, psep, 4.1624e2, -3.9175e2, 4.4745e2, -3.2775e2)
    return dnb


def _ygr(S, M, L, **v):
    """``dop_vs_pfw_1.inc``: time-trace column ``ygr(:,1)`` as DOPP_c fills it."""
    g = S.igr.ygr
    y = np.array(g[:178, 0], dtype=float)
    pf, vch = S.pf1.pf, S.cont1.vchopper
    pf_turns, zvc = S.v_turn.pf_turns, S.vic_satur.zvconverter
    u_1, u_kd, u_ffw = S.vic_kavin.u_1, S.vic_kavin.u_kd, S.v_ffw.u_ffw
    gaps, gaps0 = S.cont20.gaps, S.abcdx.gaps0
    ct5 = S.c_temp5
    n = L["n"]
    y[0] = L["tpl"] / 1.e3
    y[1] = v["betpj"]
    y[2] = L["eu"]
    y[3] = S.dfm15.uli
    y[4] = v["rmag"]
    y[5] = v["zmag"]
    y[6] = L["wdh"]
    y[7] = L["eksk"]
    y[8] = v["pcch"] / 10.
    y[9] = v["gamma"]
    y[11] = S.vic_psi_av.psiext_av
    y[12] = L["tec"]
    y[13] = L["tqc"]
    y[14] = S.en2.te0[0]
    y[15] = S.en2.tq0[0]
    y[16] = v["wdop"]
    y[17] = S.halo5.q_95
    y[18] = S.dfm4.q[1]
    y[19] = L["vs"]
    y[20] = L["tene"]
    y[21] = S.eq15.zsep
    y[22] = S.vic_012.pion
    for k, nm in zip(range(23, 38), ("ygsol", "yte", "yti", "ygsep", "yne", "ypsol", "ycnim", "yqpk",
                                     "yndt", "ymu", "ypalp", "yaim", "ypedpi", "ygdt", "ygpuf")):
        y[k] = ct5[nm]
    pd0 = S.en1.pd0
    y[38] = pd0[n - 1]
    y[39] = pd0[0] / pd0[n - 1]
    y[40], y[41], y[42], y[43] = ct5.ypn, ct5.ynhe, ct5.ygelm, ct5.yglfs
    for i in range(6):
        y[44 + i] = gaps[i] - gaps0[i]
    for i in range(12):
        y[50 + 2 * i] = pf[i] / 1.e3
        y[51 + 2 * i] = vch[i]
        y[74 + i] = zvc[i] * pf_turns[i]
        y[86 + i] = u_1[i]
        y[98 + i] = u_kd[i]
    y[110] = S.eq15.rsep
    y[111] = L["teit_95"]
    y[112] = L["teit_98"]
    y[113] = S.vic_018.r_lh_new
    y[114] = L["eksk"] if int(S.c_ge5.ksepa) == 0 else S.vic_elong.elong_sep
    for i in range(11):
        y[115 + i] = u_ffw[i]
    for i in range(6):
        y[126 + 2 * i] = gaps[i]
        y[127 + 2 * i] = gaps0[i]
    y[138] = L["qc"]
    y[139] = L["wtor"]
    y[140] = S.vic_013.w_imp
    y[141] = S.vic_imp.coef_imp
    y[142] = L["wae"] + L["waq"]
    y[143] = v["s_plasma"] / 1.e4
    y[144] = L["qtep"]
    y[145] = v["w_fusion"]
    y[10] = v["w_fusion"]
    y[146] = L["wae"] + L["waq"] + v["wdop"]
    y[147] = v["p_hl"]
    y[148] = M.get("dopp.dist_min", 0.0)
    y[149] = M.get("dopp.rdist_min", 0.0)
    y[150] = M.get("dopp.zdist_min", 0.0)
    y[151] = S.vic_psi_av.psipl_av
    y[152:171] = M.get("dopp.dnb", np.zeros(24))[:19]
    y[171], y[172] = S.c_ramp2.rsep2, S.c_ramp2.zsep2
    y[173], y[174] = S.vic_008.rsep2_r, S.vic_008.zsep2_r
    y[175] = gaps[int(S.cont21.n_ga)]
    y[176], y[177] = S.c_grib2.dist1, S.c_grib2.dist2
    g[:178, 0] = y
    S.ng_igr.ng = 178


# ------------------------------------------------------------------ equil2_c
def _init(S, st, R):
    """``equil2_c`` first call (n_matlab_kav2.f:217-418)."""
    M = _M(st)
    S.ge4.eps2 = 1.e-5
    S.c_con9.key_sig_coef = 1.0
    S.c_ener2.ro_bar = 0.9
    S.c_ener2.alf_bar = 1.
    S.c_ramp1.del_ramp = 0.1
    S.ge1.pi = 4. * math.atan(1.)
    S.efit4.coef_efit = 10. / (4. * float(S.ge1.pi))
    S.ge2.ntay = 0
    shape_emo(S, st)
    den_read_t(S, st)
    R["n_dd_read"](S, st)
    dens_prof(S, st)
    if int(S.c_tran2.k_dens_ext) == 1 and int(S.keys4.k_ener) == 1:
        raise NotImplementedError("dens_corr")
    bet_li_dat(S, st)
    M["zv_max_help"] = 0.01e5
    M["zv_max"] = 1.e10
    M["n_svd"] = 10
    M["i_avr"] = 0
    S.c_cont3.tau_p = 100.
    M["eps20"] = M["eps20_mem"] = float(S.ge4.eps2)
    n = int(S.n_m.n)
    S.en6.vn[:n] = S.mid2.vi[:n] / 1.e5
    gamma_z_reads(S, st)
    k_ener = int(S.keys4.k_ener)
    if k_ener != 1 or int(S.en33.kcchp) != 1:
        raise NotImplementedError("equil2 with k_ener != 1 or kcchp != 1")
    dens_prog_dt(S, st)
    R["pp_calc"](S, st)
    energy(S, st)
    R["pp_calc"](S, st)
    dopp(S, st)
    vic_tay(S, st)
    S.vic_006.key_h_to_l = 0
    M["tt_h_to_l"] = 1.e8
    S.vic_007.tt_emo = 200.e3
    S.vic_scen_data.tt_h = 66100.
    M["tt_avr"] = 66100.
    S.vic_scen_data.betp_flat = 0.678
    S.vic_scen_data.coef_kessel_1 = 1.2
    M["tay_dw"] = float(S.c_dw_c14.tay_dw_c14)
    M["del_tt"] = 0.
    M["i_lim"] = 0
    M["time_to"] = 20.e6
    M["time_back"] = 200.e6
    ke = int(S.eq2.ke)
    S.vic_016_imas.xu_dist[:ke] = S.eq2.xu[:ke]
    S.vic_016_imas.yu_dist[:ke] = S.eq2.yu[:ke]
    c1 = S.c_tt_kavin2_c1
    S.vic_016.tt_rampup = c1.tt_rampup_c1
    M["dt_end_sim"] = float(c1.dt_end_sim_c1)
    M["dtpl_term_l"] = float(c1.dtpl_term_l_c1)
    M["cip_end"] = float(c1.cip_end_c1)
    M["cs1_eob"] = float(c1.cs1_eob_c1)
    S.vic_014.dt_term_h = 0.0 * 1e3
    S.vic_scen_data.tt_h = 1.e8
    S.c_imas_t_end2.t_end2 = 1.e10


def equil2(S, st, R):
    """``equil2_c`` (n_matlab_kav2.f:25): one step of the 1-D transport phase."""
    M = _M(st)
    c = S.c_ien_equil2
    c.i_en = int(c.i_en) + 1
    if int(c.i_en) == 1:
        _init(S, st, R)
    _main(S, st, R)


def _main(S, st, R):
    """``equil2_c`` from label 2323 (n_matlab_kav2.f:1047-2361)."""
    M = _M(st)
    S.ge5.kpr = 1
    ntay = int(S.ge2.ntay)
    tt = float(S.ge2.tt)
    nxt = int(S.keys5.next)
    tt_rampup = float(S.vic_016.tt_rampup)
    if tt > tt_rampup + 1100. and float(S.vic_018.r_lh_new) > 1. and M.get("key_help", 0) == 0:
        M["key_help"] = 1
        S.vic_scen_data.tt_h = tt
    pf3 = float(S.pf1.pf[2])
    pt3 = float(S.v_turn.pf_turns[2])
    cs1_help = pf3 / pt3
    if pt3 <= 1.0:
        cs1_help = pf3 / _cs1_nturn(M)
    if cs1_help < M["cs1_eob"] and M.get("k_cs1", 0) == 0 and tt > 0.0:
        M["k_cs1"] = 1
        M["tt_eob"] = tt - 1.e-3
        S.vic_005.tt_dw = M["tt_eob"]
    if tt > M["time_to"] and tt <= M["time_back"] and M["i_lim"] == 0:
        raise NotImplementedError("new_lim")
    if tt > 30.e3:
        M["zv_max"] = M["zv_max_help"]
    S.vic_mario_ksepa.ksepa_0 = S.c_ge5.ksepa
    M["eps20"] = M["eps20_mem"]
    tay_simul = float(S.vic_tay_simul.tay_simul)
    if ntay > nxt + 1 and float(S.ge2.tay) < tay_simul * 0.99 and ntay < nxt + 30:
        S.ge2.tay = float(S.ge2.tay) * 1.2
        if float(S.ge2.tay) > tay_simul:
            S.ge2.tay = tay_simul
        R["cam_t"](S, st)
        R["shape_pfres"](S, st)
        R["inv_gen"](S, st)
    if tt > float(S.cont18.time_disr):
        raise NotImplementedError("disruption (tt > time_disr)")
    if tt >= float(S.en14e.t_dop):
        S.en14.ndop = 1
    tt_dw = float(S.vic_005.tt_dw)
    if tt < tt_dw:
        M["tpl_flat"] = float(S.ge1e.tpl)
    if tt >= tt_dw and float(S.ge2.tay) > M["tay_dw"]:
        raise NotImplementedError("ramp-down time step (tt >= tt_dw)")
    if int(S.keys7.i_c) == 1:
        raise NotImplementedError("avr/movem with i_c = 1")
    S.c_avr1.int_2000 = 0
    shape_emo(S, st)
    if tt > tt_dw + float(S.vic_014.dt_term_h) + 20.:
        S.en14.emoe = 0.
    if ntay > 15 and int(S.vic_004.key_lh) == 1 and int(S.vic_006.key_h_to_l) == 0:
        raise NotImplementedError("vic_feed_aux")
    den_read_t(S, st)
    R["n_dd_read"](S, st)
    vic_dens_dt(S, st)
    if float(S.ge1e.tpl) < -1000.:
        raise NotImplementedError("tpl < -1000")
    li_d(S, st)
    tem_con2(S, st)
    S.efit5.it1 = 1
    R["shape_pfres"](S, st)
    S.c_avr1.int_2000 = 0
    tay = float(S.ge2.tay)
    while True:  # label 2000
        S.c_avr1.int_2000 = int(S.c_avr1.int_2000) + 1
        ntay = int(S.ge2.ntay)
        if ntay > 2:
            om = float(S.c_add1.omg_ppx) * 0.99
            if om <= 0.5:
                om = 0.5
            S.c_add1.omg_ppx = om
            R["ppx_pffx"](S, st)
            R["ppx_pffx_corr2"](S, st)
        zvel_0 = float(S.cont13.zvel)
        S.ge4.eps2 = M["eps20"]
        S.vic_int_2005.int_2005 = 0
        if int(S.con2.krref) == -3:
            raise NotImplementedError("krref = -3")
        while True:  # label 2005
            S.vic_int_2005.int_2005 = int(S.vic_int_2005.int_2005) + 1
            if int(S.c_force_vctrl.k_force_vctrl) == 1:
                S.con1.kzref = 1
                S.con2.krref = 0
                S.con1.zref = S.c_force_vctrl.zref_force
            R["ptoke1"](S, st)
            R["loopflux"](S, st)
            R["probefield"](S, st)
            R["index_calc"](S, st)
            S.cont13e.rmag = S.pol4.um
            S.cont13.zmag = S.pol4.vm
            if ntay > nxt:
                S.cont9.brad = 0.
                S.con2.bvert = 0.
            if tt >= 70.e6:
                S.pf2.vchopper[:] = 0.
            R["shape_pfres"](S, st)
            R["gen"](S, st)
            c13, c13e = S.cont13, S.cont13e
            c13.zvel = (c13.zmag - c13e.zmag0) / tay
            if abs(float(c13.zvel)) > M["zv_max"]:
                raise NotImplementedError("zv_max vertical-velocity clamp")
            if int(S.vic_int_2005.int_2005) > 10:
                S.ge4.eps2 = S.ge4.eps2 * 1.5
            if int(S.vic_int_2005.int_2005) > 50:
                break
            if int(S.efit5.it1) == 0:
                c13.delzmag = c13.zmag - M.get("zmag_in", 0.)
                c13.delrmag = c13e.rmag - M.get("rmag_in", 0.)
                c13.zvel = (c13.zmag - c13e.zmag0) / tay
                M["zvel_tran"] = float(c13.zvel)
                c13e.rvel = (c13e.rmag - c13e.rmag0) / tay
                break
        R["ppx_pffx_save1"](S, st)
        zvel = float(S.cont13.zvel)
        if abs(zvel - zvel_0) > (0.05 * abs(zvel) + 1.e-3) and int(S.c_avr1.int_2000) < 11:
            S.efit5.it1 = 1
        R["map_ps"](S, st)
        R["transf_b_tor"](S, st)
        R["tpl_cal"](S, st)
        S.c_cont3.tau_p = 5. * tay
        R["pp_calc"](S, st)
        R["pff_calc"](S, st)
        z_cur_calc(S, st)
        rz = S.vic_rz_cur
        M["zvel_tran"] = float((rz.z_cur - rz.z_cur0) / tay)
        if int(S.c_avr1.int_2000) > 50:
            break
        R["bta"](S, st)
        if int(S.efit5.it1) != 0 and int(S.c_avr1.int_2000) < 10:
            continue
        time_eq = float(S.c_imas_time_eq.time_eq)
        if time_eq - 0.5 * tay <= tt < time_eq + 0.5 * tay:
            raise NotImplementedError("write_equil at time_eq")
        S.cont13.zvel = M["zvel_tran"]
        break
    # label 5555
    R["bta"](S, st)
    if float(S.ge2.tt) > float(S.vic_scen_data.tt_h) - 500.:
        raise NotImplementedError("vic_prof_chg (H-mode profile change)")
    if float(S.ge2.tt) > M["tt_h_to_l"] - 500.:
        vic_prof_chg1(S, st)
    gamma_z_reads(S, st)
    dens_prog_dt(S, st)
    n = int(S.n_m.n)
    S.en6.vn[:n] = S.mid2.vi[:n] / 1.e5
    vic_t_edge(S, st)
    energy(S, st)
    q = S.dfm4.q
    if float(S.c_q_test.q_test) <= 0.1:
        S.c_q_test.q_test = 0.97
    q_test = float(S.c_q_test.q_test)
    q_min = float(q[1])
    for i in range(2, n):
        if q[i] <= q_min:
            q_min = float(q[i])
    ntay = int(S.ge2.ntay)
    if ntay > 10 and q_min <= q_test:
        R["zyb"](S, st)
        R["pp_calc"](S, st)
        R["pff_calc"](S, st)
    S.vic_004.key_lh = 0
    if int(S.vic_006.key_h_to_l) == 1:
        M["tt_h_to_l"] = float(S.ge2.tt)
    if float(S.ge2.tt) > float(S.vic_scen_data.tt_h):
        S.vic_004.key_lh = 1
    if int(S.vic_006.key_h_to_l) == 1:
        S.vic_004.key_lh = 0
    if ntay == nxt:
        R["shape_pfres"](S, st)
        R["gen"](S, st)
    R["v_sec"](S, st)
    R["q_calc"](S, st)
    dopp(S, st)
    R["time_gen"](S, st)
    R["time_step"](S, st)
    time_st_ppx_pffx(S, st)
    R["time_out"](S, st)
    cip_min = abs(M["cip_end"]) * 1.e3
    if int(S.ge2.ntay) < 5000 or float(S.ge1e.tpl) > cip_min:
        return
    raise NotImplementedError("equil2 current ramp-down (label 3323)")
