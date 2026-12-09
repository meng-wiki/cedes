"""Numeric body of ``ENIT_c``: the impurity loop, Bohm/gyro-Bohm and the transport loop.

Expressions are the Python ones, in the same order. ``_pw`` is ``_cpow``.
``zrad``'s per-call cache is not repeated: ``areffm`` is deterministic, so
calling it again returns the same bits. Memo updates and ``p_loss`` stay in Python.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from cedes.dmod._nb import _cpow, areffm

PNOR = 6.25e8


@nb.njit
def _div(a, b):
    if b == 0.0:
        if a == 0.0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


@nb.njit
def _zrad(nz, te, tem, sp):
    z1, z2, rad = areffm(nz, te, tem, sp)
    return 0.16 * rad, z1, z2


@nb.njit
def enit_numeric(
    n, pi, tay, ttb, tt_h, bt, rs, eu, talfa, emoe, emoq, ndop,
    dd, dt, dh, eee, zhib, tego, nij, anom_e, anom_i, key_t11, kcchp, ndh,
    w_heat1, w_heat2, elo, ehi, k_bohm,
    coef1, coef2, coef3, coef4,
    nz0, tem0, sp0, nz1, tem1, sp1, nz2, tem2, sp2, nz3, tem3, sp3, nz4, tem4, sp4,
    ai, ha, vi, gra1, gra2, a_m, r_m, bsq, fasp, psi, q, f, dfmax,
    ajb, sigk, ajbn, zeff, pne, pd0, pt0, ph0, te0, tq0,
    qe0, qq0, qdg, dxe, dxq, pnal, pnaln, qde0, qdq0, qnet,
    qtor, qdh, qpe, qpq, qbeam, qae, qaq, sal, pin, pin0, q11, pal, qce, xii,
    dl, x_e, x_i, he, xi, q_imp,
):
    # Electron band is [elo, ehi]. Ions stay on [w_heat1, w_heat2].
    # With the default band the two sums match the previous single sum.
    sum_e = 0.0
    sum_i = 0.0
    for i in range(1, n):
        if ttb >= tt_h:
            dw = _cpow(1.0 - _cpow(ai[i], 1.5), 2.0) * 2.0 * pi * vi[i] * ha[i]
            sum_e = sum_e + dw
            sum_i = sum_i + dw
        else:
            vol = 2.0 * pi * vi[i] * ha[i]
            if elo <= ai[i] <= ehi:
                sum_e = sum_e + vol
            if w_heat1 <= ai[i] <= w_heat2:
                sum_i = sum_i + vol
    aemoe = _div(emoe, sum_e)
    aemoq = _div(emoq, sum_i)
    for i in range(1, n):
        qde0[i] = 0.0
        qdq0[i] = 0.0
        if ttb >= tt_h:
            w = 1.0 - _cpow(ai[i], 1.5)
            w = w * w
            qde0[i] = aemoe * w
            qdq0[i] = aemoq * w
        else:
            if elo <= ai[i] <= ehi:
                qde0[i] = aemoe
            if w_heat1 <= ai[i] <= w_heat2:
                qdq0[i] = aemoq

    talfa2a = np.empty(n)
    w0 = 0.0
    w1 = 0.0
    w2 = 0.0
    w3 = 0.0
    w4 = 0.0
    coef_imp = 0.0
    for i in range(n):
        te_k = te0[i] * 1.0e-3
        r0, z0, s0 = _zrad(nz0, te_k, tem0, sp0)
        r1, z1, s1 = _zrad(nz1, te_k, tem1, sp1)
        r2, z2, s2 = _zrad(nz2, te_k, tem2, sp2)
        r3, z3, s3 = _zrad(nz3, te_k, tem3, sp3)
        r4, z4, s4 = _zrad(nz4, te_k, tem4, sp4)
        coef_imp = pnal[i] / pne[i]
        pne1 = pd0[i] + pt0[i]
        p1 = pne1 * coef1
        p2 = pne1 * coef2
        p3 = pne1 * coef3
        p4 = pne1 * coef4
        pne[i] = (pd0[i] + pt0[i] + pnal[i] * z0 + p1 * z1 + p2 * z2 + p3 * z3 + p4 * z4)
        zeff[i] = (pd0[i] + pt0[i] + pnal[i] * s0 + p1 * s1 + p2 * s2 + p3 * s3 + p4 * s4) / pne[i]
        pn2 = pne[i] * pne[i]
        qs0 = r0 * pn2 * coef_imp * 1.0e6 * 6.25e-4
        qs1 = r1 * pn2 * coef1 * 1.0e6 * 6.25e-4
        qs2 = r2 * pn2 * coef2 * 1.0e6 * 6.25e-4
        qs3 = r3 * pn2 * coef3 * 1.0e6 * 6.25e-4
        qs4 = r4 * pn2 * coef4 * 1.0e6 * 6.25e-4
        qi = qs0
        qi = qi + qs1
        qi = qi + qs2
        qi = qi + qs3
        qi = qi + qs4
        q_imp[i] = qi
        talfa2a[i] = talfa * 1.0 / (1.0 - 0.8 * (ai[i] * ai[i]))
        w0 = w0 + qs0 * 2.0 * pi * vi[i] * ha[i]
        w1 = w1 + qs1 * 2.0 * pi * vi[i] * ha[i]
        w2 = w2 + qs2 * 2.0 * pi * vi[i] * ha[i]
        w3 = w3 + qs3 * 2.0 * pi * vi[i] * ha[i]
        w4 = w4 + qs4 * 2.0 * pi * vi[i] * ha[i]

    if k_bohm == 1:
        r_in = 1.0e-2 * (r_m[n - 1] - a_m[n - 1])
        r_out = 1.0e-2 * (r_m[n - 1] + a_m[n - 1])
        btor = 0.1 * bt
        pibtor = math.pi * btor
        a0 = 0.5 * (r_out - r_in)
        for j in range(n):
            if j == 0:
                ylp = 0.0
                ylt = 0.0
                a0bt = 0.0
            else:
                fluxj = dfmax[j] * 1.0e-5
                fluxjm = dfmax[j - 1] * 1.0e-5
                rho = math.sqrt(fluxj / pibtor)
                rhom = math.sqrt(fluxjm / pibtor)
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
            he[j] = he[j] + 1.0e-5
            xi[j] = xi[j] + 1.0e-5

    sq1836 = math.sqrt(1836.0)
    sq2 = math.sqrt(2.0)
    p23 = 2.0 / 3.0
    for i in range(1, n):
        talfa2 = talfa2a[i]
        pbe_i = pne[i] * te0[i]
        pbi_i = (pd0[i] + pt0[i] + ph0[i]) * tq0[i]
        pbe_m = pne[i - 1] * te0[i - 1] if i > 1 else pbe_i
        pbi_m = (pd0[i - 1] + pt0[i - 1] + ph0[i - 1]) * tq0[i - 1] if i > 1 else pbi_i
        dtbe = (te0[i] - te0[i - 1]) / (te0[i] + te0[i - 1] * 0.5 * ha[i])
        pg = 0.5 * (pne[i] + pne[i - 1])
        tge = 0.5 * (te0[i] + te0[i - 1])
        if tge <= 0.0:
            tge = 1.0
        if pg <= 0.0:
            pg = 1.0
        qlog = 16.0
        pot = (2.0 * pd0[i] + 3.0 * pt0[i] + 1.0 * ph0[i]) / pne[i]
        tgi = 0.5 * (tq0[i] + tq0[i - 1])
        vii = 7.2e6 / (math.sqrt(pot) * _cpow(abs(tgi), 1.5)) * pg * qlog / 15.0
        vei = vii * sq1836 * _cpow(tgi / tge, 1.5)
        z_i = zeff[i]
        vee = vei / (z_i * z_i)
        epi = a_m[i] / r_m[i]
        wi = 9.57e3 * bt / pot * 1.0e3
        we = 1.76e7 * bt * 1.0e3
        vti = math.sqrt(1.9 * abs(tgi) / pot) * 1.0e6
        vte = math.sqrt(1836.0 * tge / tgi) * vti
        ri = vti / wi
        bp0 = -psi[i] / (2.0 * pi * rs) * gra1[i]
        q_i = epi * bt / bp0
        epi15 = _cpow(epi, 1.5)
        di = ri * ri * (q_i * q_i) / epi15 * vii
        vi0 = sq2 * q[i] * rs * vii / (vti * epi15)
        re = vte / we
        de = re * re * (q[i] * q[i]) / epi15 * vee
        ve0 = sq2 * q[i] * rs * vee / (vte * epi15)
        ft = 1.0 - (1.0 - epi) * (1.0 - epi) / (math.sqrt(1.0 - epi * epi) * (1.0 + 1.46 * math.sqrt(epi)))
        enu = 0.6913 * qlog * rs * q[i] * pg / (tge * tge * epi * math.sqrt(epi))
        cr = 0.56 / z_i * (3.0 - z_i) / (3.0 + z_i)
        xsi = 0.58 + 0.2 * z_i
        ale = 3.4 / z_i * (1.13 + z_i) / (2.67 + z_i)
        sigk[i] = 0.5 * ale * (1.0 - ft / (1.0 + xsi * enu)) * (1.0 - cr / (1.0 + xsi * enu))
        p_e = 0.5 * (pbe_i + pbe_m)
        p_i = 0.5 * (pbi_i + pbi_m)
        p_ed = (pbe_i - pbe_m) / (psi[i] * ha[i])
        p_id = (pbi_i - pbi_m) / (psi[i] * ha[i])
        t_e = 0.5 * (te0[i] + te0[i - 1])
        t_i = 0.5 * (tq0[i] + tq0[i - 1])
        t_ed = (te0[i] - te0[i - 1]) / (psi[i] * ha[i])
        t_id = (tq0[i] - tq0[i - 1]) / (psi[i] * ha[i])
        xft = ft / (1.0 - ft)
        z2 = z_i * z_i
        dxft = (1.414 * z_i + z2 + xft * (0.754 + 2.657 * z_i + 2.0 * z2)
                + xft * xft * (0.348 + 1.243 * z_i + z2))
        alft = -1.172 / (1.0 + 0.462 * xft)
        pl31 = (0.745 + 2.21 * z_i + z2 + xft * (0.348 + 1.243 * z_i + z2)) / dxft
        pl32 = (0.884 + 2.074 * z_i) / dxft
        a1e = p_ed / p_e
        a1i = p_id / p_i
        a2e = t_ed / t_e
        a2i = t_id / t_i
        cinv = 1.0 / (z_i * t_e / t_i)
        pl310 = pl31 * (f[i] * rs * 1.0e-3) * p_e * xft
        pl320 = -pl32 * (f[i] * rs * 1.0e-3) * p_e * xft
        aj = pl310 * (a1e + cinv * (a1i + alft * a2i)) + pl320 * a2e
        aj = aj * (1.6 * 2.0 * pi * 1.0e+5)
        aj = aj * (1.0e-7 * 10.0)
        ajbn[i] = aj / bt
        ajbn[0] = 0.0
        ajbn[1] = 0.5 * ajbn[2]
        ajb[i] = ajbn[i]
        ajb[1] = ajbn[1]
        pkis = (0.66 + 1.88 * math.sqrt(epi) - 1.54 * epi) * bsq[i]
        pki = 0.66 * (pkis / 0.66 / (1.0 + 1.03 * math.sqrt(vi0) + 0.31 * vi0)
                      + 1.77 * epi15 * vi0 * fasp[i] / (1.0 + 0.74 * epi15 * vi0))
        dxq[i] = 1.5 * zeff[i] * pki * di * 1.0e-3 * gra2[i]
        x_i[i] = 0.1 * pki * di * 1.0e-3
        dxq[i] = anom_i * dxq[i]
        x_i[i] = anom_i * x_i[i]
        pke = 0.66 * (1.0 / (1.0 + 1.03 * math.sqrt(ve0) + 0.31 * ve0)
                      + 1.77 * (epi * epi * epi) * ve0 / (1.0 + 0.74 * epi15 * ve0))
        if key_t11 == 1:
            dxe[i] = pke * de * 1.0e-3 * gra2[i]
            x_e[i] = 0.1 * pke * de * 1.0e-3
        dl[i] = 700.0 * (pg * pg) * z2 / pot / _cpow(abs(tge), 1.5)
        qdh[i] = qdg[i]
        qtor[i] = 1.0e-3 * (pg * pg) * math.sqrt(abs(tge)) * z2
        xt = 710.0 * eu / (rs * math.sqrt(tge))
        fi = 2.0e-8 * _cpow(tge, 1.5) * math.sqrt(bt / (eu * pne[i])) * math.sqrt(1.0 + xt)
        qce[i] = 1.5 * 0.265e-5 * bt * bt * tge * fi
        tqi = tq0[i]
        teti = tqi / 93800.0
        sech = (2.56 * _cpow(tqi, -2.0 / 3.0) * (1.0 + 7.0 * _cpow(teti, 3.0 / 4.0))
                / _cpow(1.0 + 242.0 * _cpow(teti, 13.0 / 4.0), 0.5) * math.exp(-200.0 / _cpow(tqi, 1.0 / 3.0)))
        sal[i] = sech * pd0[i] * pt0[i]
        pnal[i] = (sal[i] + pnaln[i] / tay) / (1.0 / tay + 1.0 / talfa2)
        qnet[i] = 14.6e6 * sal[i]
        za1 = 4.0 / _cpow(pot, p23)
        z1p = (dd * 2.0 + dt * 3.0 + dh * 1.0) / _cpow(pot, p23)
        ena1 = 14.8 * te0[i] * za1
        en1 = 14.8 * te0[i] * z1p
        ua = ena1 / 3.5e6
        u = _div(en1, eee)
        uas = math.sqrt(ua)
        us = math.sqrt(u)
        aal = ua * (0.6 + 1.0 / 3.0 * math.log((1.0 - uas + ua) / ((1.0 + uas) * (1.0 + uas)))
                    + 1.1547 * math.atan((2.0 - uas) / math.sqrt(3.0) / uas))
        al = u * (0.6 + 1.0 / 3.0 * math.log((1.0 - us + u) / ((1.0 + us) * (1.0 + us)))
                  + 1.1547 * math.atan((2.0 - us) / math.sqrt(3.0) / us))
        ts = 6.27e-2 / qlog * _cpow(tge, 1.5) / pg
        pin[i] = (pin0[i] + sal[i] * tay) / (1.0 + 2.0 * tay / ts)
        q11[i] = 3.5e6 / ts * 2.0 * pin[i]
        pal[i] = 2.0 / 3.0 * q11[i] * ts
        qae[i] = 3.5e6 * (1.0 - aal) * sal[i]
        qaq[i] = 3.5e6 * aal * sal[i]
        qpe[i] = (1.0 - al) * qbeam[i]
        qpq[i] = al * qbeam[i]
        nal = 1
        qe0[i] = ndh * qdh[i] - qtor[i] + qpe[i] * nij + qae[i] * nal + qde0[i] * ndop - qce[i]
        qq0[i] = qpq[i] * nij + qaq[i] * nal + qdq0[i] * ndop
        higo = zhib / tego * (0.3 + ai[i] * ai[i]) * eu * eu
        if key_t11 == 0 or key_t11 == 2:
            x_e[i] = 0.1 * higo
            dxe[i] = higo * gra2[i]
        x11 = (0.5 * 1.0e4 * math.sqrt(tge / pot) * _cpow(ai[i] * eu / rs, 1.75)
               / (q[i] * pg * rs))
        x11 = x11 * anom_e
        if key_t11 == 1 or key_t11 == 3:
            x_e[i] = 0.1 * x11
            dxe[i] = x11 * gra2[i]
        if kcchp == 0:
            xii[i] = dxe[i]
        if kcchp == 1:
            xii[i] = dxe[i] * 1.0e-1
        if k_bohm == 1:
            dxe[i] = 10.0 * he[i] * gra2[i]
            dxq[i] = 10.0 * xi[i] * gra2[i] + dxq[i]
        else:
            dxq[i] = 2.0 * dxe[i]
        if key_t11 == 3:
            dxe[i] = dxe[i] * zhib
            dxq[i] = dxq[i] * zhib
    return coef_imp, w0 / PNOR, w1 / PNOR, w2 / PNOR, w3 / PNOR, w4 / PNOR
