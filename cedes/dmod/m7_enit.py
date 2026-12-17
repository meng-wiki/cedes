"""M7: ``enit_kav`` (eni_ae.f:1, body ``ENIT_kav_c`` eni_ae.f:14-1006).

Coefficients of the 1-D electron/ion energy equations solved afterwards by
``DOPP_kav``: neoclassical conductivity ``sigk``, bootstrap current ``ajb``/
``ajbn`` (Sauter, via ``BSCOEFF``/``neobscoeff`` eni_ae.f:1106/1216), heat
conductivities ``dxe dxq x_e x_i xii``, exchange ``del`` and the sources
``qe0 qq0`` (ohmic, bremsstrahlung, alpha, beam, auxiliary, ECH).
Helpers ported inline: ``ech0_heat`` (1008), ``ech1_heat`` (1041),
``ech2_heat`` (1073), ``aux_prof`` (1377), ``aux_prof_80`` (1554).

The routine has no hidden ``save`` state that influences its outputs, so
``st`` is accepted only for interface uniformity.
"""
from __future__ import annotations

import numpy as np


def _bscoeff(pft, pq, pR, peps, pte, pne, pti, pni, pzeff, pzion):
    """``BSCOEFF`` + ``neobscoeff`` (eni_ae.f:1106, 1216); vectorized."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lne = np.where((pne > 0.0) & (pte > 0.0),
                       31.3 - np.log(np.sqrt(1.e19 * pne) / pte), 17.0)
        lni = np.where((pni > 0.0) & (pti > 0.0),
                       30.0 - np.log(pzion ** 3.0 * np.sqrt(1.e19 * pni)
                                     / np.abs(pti) ** 1.5), 17.0)
    nue = 6.921E+1 * pq * pR * pne * pzeff * lne / (pte * pte * peps ** 1.5)
    nui = 4.900E+1 * pq * pR * pni * pzion ** 4 * lni / (pti * pti * peps ** 1.5)

    ft, zz = pft, pzeff
    sqe = np.sqrt(nue)
    f31 = ft / (1. + (1. - 0.1 * ft) * sqe + 0.5 * (1. - ft) * nue / zz)
    f32ee = ft / (1. + 0.26 * (1. - ft) * sqe
                  + 0.18 * (1. - 0.37 * ft) * nue / np.sqrt(zz))
    f32ei = ft / (1. + (1. + 0.6 * ft) * sqe
                  + 0.85 * (1. - 0.37 * ft) * nue * (1. + zz))
    f34 = ft / (1. + (1. - 0.1 * ft) * sqe + 0.5 * (1. - 0.5 * ft) * nue / zz)
    alfa0 = -1.17 * (1. - ft) / (1. - 0.22 * ft - 0.19 * ft ** 2)
    zp1 = zz + 1.
    l31 = f31 * ((1. + 1.4 / zp1)
                 - f31 * (1.9 / zp1 - f31 * (0.3 / zp1 + 0.2 / zp1 * f31)))
    l32 = ((0.05 + 0.62 * zz) / zz / (1. + 0.44 * zz) * (f32ee - f32ee ** 4)
           + f32ee ** 2 * (1. - 1.2 * f32ee + 0.2 * f32ee ** 2) / (1. + 0.22 * zz)
           - (0.56 + 1.93 * zz) / zz / (1. + 0.44 * zz) * (f32ei - f32ei ** 4)
           + f32ei ** 2 * (1. - 0.55 * f32ei - 0.45 * f32ei ** 2)
           * 4.95 / (1. + 2.48 * zz)
           + 1.2 / (1. + 0.5 * zz) * (f32ee ** 4 - f32ei ** 4))
    l34 = f34 * ((1. + 1.4 / zp1)
                 - f34 * (1.9 / zp1 - f34 * (0.3 / zp1 + 0.2 / zp1 * f34)))
    sqi = np.sqrt(nui)
    n2f6 = nui ** 2 * ft ** 6
    alfa = (((alfa0 + 0.25 * (1. - ft ** 2) * sqi) / (1. + 0.5 * sqi)
             + 0.315 * n2f6) / (1. + 0.15 * n2f6))
    return l31, l32, l34, alfa


def _aux_gauss(power, ro, dl, pw, ai, w, pnor):
    """Gaussian deposition of ``aux_prof_c`` (eni_ae.f:1447-1471)."""
    q = np.exp(-np.abs((ro - ai) / dl) ** pw)
    return q * (power / np.sum(q * w)) * pnor


def enit_kav(S, st=None):
    n = int(S.n_m.n)
    s = slice(1, n)          # Fortran i = 2..n
    sm = slice(0, n - 1)     # i-1
    pi = S.ge1.pi
    bt = S.dfm7.bt0
    rs = S.ge7.rout
    eu = S.ge7.eu
    tay = S.ge2.tay

    vi, spo = S.mid2.vi, S.mid2.spo
    gra1, gra2 = S.mid3.gra1, S.mid3.gra2
    a_m, r_m = S.mid6.a_m, S.mid6.r_m
    bsq, fasp = S.mid7.bsq, S.mid7.fasp
    psi, dm0 = S.dfm2.psi8, S.dfm2.dm0
    q, f = S.dfm4.q, S.dfm4.f
    ai, ha = S.ge3.ai, S.ge3.ha
    zeff = S.ge6.zeff[s]
    pne, pd0, pt0, ph0 = S.en1.pne, S.en1.pd0, S.en1.pt0, S.en1.ph0
    te0, tq0 = S.en2.te0, S.en2.tq0
    en9, en10, en14, en16, en17 = S.en9, S.en10, S.en14, S.en16, S.en17
    en18, en12, en19, en33 = S.en18, S.en12, S.en19, S.en33
    anom_e, anom_i = en33.anom_e, en33.anom_i
    key_t11, kcchp = int(en33.key_t11), int(en33.kcchp)

    en9.qe0[0] = 0.
    en9.qq0[0] = 0.
    S.en26["del"][0] = 0.

    psi_nor = (dm0[0] - dm0[:n]) / (dm0[0] - dm0[n - 1])

    # --- auxiliary heating profiles QDE0/QDQ0 (eni_ae.f:200-230)
    w = 2. * pi * vi[s] * ha[s]
    summ = np.sum((1. - ai[s] ** 2) * w)
    en14.qde0[s] = en14.emoe / summ * (1. - ai[s] ** 2)
    en14.qdq0[s] = en14.emoq / summ * (1. - ai[s] ** 2)
    i_ech = int(S.c_ech0.i_ech)
    if i_ech == 1:
        en14.qde0[s] += S.c_ech2.sb_ech1[s]
        en14.qde0[s] += S.c_ech4.sb_ech2[s]
    if i_ech == 2:
        en14.qde0[s] += S.c_ech6.sb_ech[s]
    pnor = 6.25E8
    ce10, ce11 = S.c_ener10, S.c_ener11
    ce10.pow_el = 2.
    ce11.pow_ion = 2.
    if ce10.power_el > 1.e-8:
        en14.qde0[s] += _aux_gauss(ce10.power_el, ce10.ro_el, ce10.del_el,
                                   ce10.pow_el, ai[s], w, pnor)
    if ce11.power_ion > 1.e-8:
        en14.qdq0[s] += _aux_gauss(ce11.power_ion, ce11.ro_ion, ce11.del_ion,
                                   ce11.pow_ion, ai[s], w, pnor)
    en14.qde0[s] += S.c_ener12.p_e[s]
    en14.qdq0[s] += S.c_ener12.p_i[s]

    # --- main loop DO 1 I=2,N, vectorized
    pbe = pne[:n] * te0[:n]
    pbi = (pd0[:n] + pt0[:n] + ph0[:n]) * tq0[:n]
    hai = ha[s]
    dtbe = (te0[s] - te0[sm]) / ((te0[s] + te0[sm]) * 0.5 * hai)
    pg = 0.5 * (pne[s] + pne[sm])
    tge = 0.5 * (te0[s] + te0[sm])
    tge = np.where(tge <= 0., 1., tge)
    pg = np.where(pg <= 0., 1., pg)
    qlog = 16.
    pot = (2. * pd0[s] + 3. * pt0[s] + 1. * ph0[s]) / pne[s]
    tgi = 0.5 * (tq0[s] + tq0[sm])
    vii = 7.2E6 / (np.sqrt(pot) * np.abs(tgi) ** 1.5) * pg * qlog / 15.
    vei = vii * np.sqrt(1836.) * (tgi / tge) ** 1.5
    vee = vei / zeff ** 2
    epi = a_m[s] / r_m[s]
    wi = 9.57E3 * bt / pot * 1.E3
    we = 1.76e7 * bt * 1.E3
    vti = np.sqrt(1.9 * np.abs(tgi) / pot) * 1.E6
    vte = np.sqrt(1836. * tge / tgi) * vti
    ri = vti / wi
    bp0 = -psi[s] / (2. * pi * rs) * gra1[s]
    q_i = epi * bt / bp0
    di = ri ** 2 * q_i ** 2 / epi ** 1.5 * vii
    qi_ = q[s]
    vi0 = np.sqrt(2.) * qi_ * rs * vii / (vti * epi ** 1.5)
    re = vte / we
    de = re ** 2 * qi_ ** 2 / epi ** 1.5 * vee
    ve0 = np.sqrt(2.) * qi_ * rs * vee / (vte * epi ** 1.5)

    ft = 1. - (1. - epi) ** 2 / (np.sqrt(1. - epi ** 2) * (1. + 1.46 * np.sqrt(epi)))
    enu = 0.6913 * qlog * rs * qi_ * pg / (tge ** 2 * epi * np.sqrt(epi))
    cr = 0.56 / zeff * (3. - zeff) / (3. + zeff)
    xsi = 0.58 + 0.2 * zeff
    ale = 3.4 / zeff * (1.13 + zeff) / (2.67 + zeff)
    S.dfm8.sigk[s] = 0.5 * ale * (1. - ft / (1. + xsi * enu)) * (1. - cr / (1. + xsi * enu))

    p_e = 0.5 * (pbe[1:] + pbe[:-1])
    p_i = 0.5 * (pbi[1:] + pbi[:-1])
    psh = psi[s] * hai
    p_ed = (pbe[1:] - pbe[:-1]) / psh
    p_id = (pbi[1:] - pbi[:-1]) / psh
    t_e = 0.5 * (te0[s] + te0[sm])
    t_i = 0.5 * (tq0[s] + tq0[sm])
    t_ed = (te0[s] - te0[sm]) / psh
    t_id = (tq0[s] - tq0[sm]) / psh
    d_e = 0.5 * (pne[s] + pne[sm])
    d_ed = (pne[s] - pne[sm]) / psh

    xft = ft / (1. - ft)
    dxft = (1.414 * zeff + zeff ** 2 + xft * (0.754 + 2.657 * zeff + 2. * zeff ** 2)
            + xft ** 2 * (0.348 + 1.243 * zeff + zeff ** 2))
    alft = -1.172 / (1. + 0.462 * xft)
    pl31 = (0.745 + 2.21 * zeff + zeff ** 2
            + xft * (0.348 + 1.243 * zeff + zeff ** 2)) / dxft
    pl32 = (0.884 + 2.074 * zeff) / dxft
    a1e = p_ed / p_e
    a1i = p_id / p_i
    a2e = t_ed / t_e
    a2i = t_id / t_i
    cinv = p_i / p_e
    frs = f[s] * rs * 1.e-3
    pl310 = pl31 * frs * p_e * xft
    pl320 = -pl32 * frs * p_e * xft
    ajbn = pl310 * (a1e + cinv * (a1i + alft * a2i)) + pl320 * a2e
    ajbn = ajbn * (1.6 * 2. * pi * 1.e+5)
    ajbn = ajbn * (1.e-7 * 10.)
    ajbn = ajbn / bt
    S.dfm8e.ajbn[s] = ajbn
    S.dfm8e.ajbn[0] = 0.
    S.dfm8e.ajbn[1] = 0.5 * S.dfm8e.ajbn[2]

    S.c_ener9.ft[s] = ft
    r_pe = p_e / (p_e + p_i)
    pl31, pl32, pl34, palfa = _bscoeff(ft, qi_, r_m[s] * 0.01, epi, t_e, d_e,
                                       t_i, d_e, zeff, zeff)
    c_boot = 2. * pi * 1.6 * 0.01
    ajb_sa = c_boot * (0.1 * f[s] * rs * 0.01) * (p_e + p_i) * (
        pl31 * d_ed / d_e + r_pe * (pl31 + pl32) * t_ed / t_e
        + (1. - r_pe) * (1. + pl34 / pl31 * palfa) * pl31 * t_id / t_i)
    ajb_sa = ajb_sa / (bt * 0.1)
    S.dfm8.ajb[s] = np.where(ajb_sa <= 0., 0., ajb_sa)

    pkis = (0.66 + 1.88 * np.sqrt(epi) - 1.54 * epi) * bsq[s]
    pki = 0.66 * (pkis / 0.66 / (1. + 1.03 * np.sqrt(vi0) + 0.31 * vi0)
                  + 1.77 * epi ** 1.5 * vi0 * fasp[s] / (1. + 0.74 * epi ** 1.5 * vi0))
    dxq = 1.5 * zeff * pki * di * 1.E-3 * gra2[s]
    S.c_ener8.x_i_neo[s] = 0.1 * 1.5 * zeff * pki * di * 1.E-3
    x_i = 0.1 * pki * di * 1.E-3
    en10.dxq[s] = anom_i * dxq
    S.en32.x_i[s] = anom_i * x_i
    pke = 0.66 * (1. / (1. + 1.03 * np.sqrt(ve0) + 0.31 * ve0)
                  + 1.77 * epi ** 3 * ve0 / (1. + 0.74 * epi ** 1.5 * ve0))
    S.c_ener8.x_e_neo[s] = 0.1 * pke * de * 1.E-3
    dxe = en10.dxe[s].copy()
    x_e = S.en32.x_e[s].copy()
    if key_t11 in (1, 2):
        dxe = pke * de * 1.E-3 * gra2[s]
        x_e = 0.1 * pke * de * 1.E-3

    S.en26["del"][s] = 700. * pg ** 2 * zeff ** 2 / pot / np.abs(tge) ** 1.5
    en16.qdh[s] = en9.qdg[s]
    en16.qtor[s] = 1.E-3 * pg ** 2 * np.sqrt(np.abs(tge)) * zeff ** 2
    xt = 710. * eu / (rs * np.sqrt(tge))
    fi = 2.e-8 * tge ** 1.5 * np.sqrt(bt / (eu * pne[s])) * np.sqrt(1. + xt)
    S.en21.qce[s] = 0.265e-5 * bt * bt * tge * fi

    tq = tq0[s]
    teti = tq / 93800.
    sech = (2.56 * tq ** (-2. / 3.) * (1. + 7. * teti ** (3. / 4.))
            / (1. + 242. * teti ** (13. / 4.)) ** 0.5 * np.exp(-200. / tq ** (1. / 3.)))
    sal = sech * pd0[s] * pt0[s]
    en17.sal[s] = sal
    en12.pnal[s] = (sal + en12.pnaln[s] / tay) / (1. / tay + 1. / en12.talfa)
    S.en15.qnet[s] = 14.6E6 * sal

    za1 = 4. / pot ** (2. / 3.)
    z1 = (en19.dd * 2. + en19.dt * 3. + en19.dh * 1.) / pot ** (2. / 3.)
    ua = 14.8 * te0[s] * za1 / 3.5E6
    u = 14.8 * te0[s] * z1 / en19.eee
    uas = np.sqrt(ua)
    us = np.sqrt(u)
    aal = ua * (0.6 + 1. / 3. * np.log((1. - uas + ua) / (1. + uas) ** 2)
                + 1.1547 * np.arctan((2. - uas) / np.sqrt(3.) / uas))
    al = u * (0.6 + 1. / 3. * np.log((1. - us + u) / (1. + us) ** 2)
              + 1.1547 * np.arctan((2. - us) / np.sqrt(3.) / us))
    ts = 6.27e-2 / qlog * tge ** 1.5 / pg
    en18.pin[s] = (en18.pin0[s] + sal * tay) / (1. + 2. * tay / ts)
    en18.q11[s] = 3.5e6 / ts * 2. * en18.pin[s]
    en18.pal[s] = 2. / 3. * en18.q11[s] * ts
    en17.qae[s] = 3.5E6 * (1. - aal) * sal
    en17.qaq[s] = 3.5E6 * aal * sal
    qbeam = S.en16e.qbeam[s]
    en16.qpe[s] = (1. - al) * qbeam
    en16.qpq[s] = al * qbeam
    en17.nal = 1
    nij, ndop, ndh = int(S.en27.nij), int(en14.ndop), int(S.keys8.ndh)
    en9.qe0[s] = (ndh * en16.qdh[s] - en16.qtor[s] - en21.qce[s] + en16.qpe[s] * nij
                  + en17.qae[s] * 1 + en14.qde0[s] * ndop)
    en9.qq0[s] = en16.qpq[s] * nij + en17.qaq[s] * 1 + en14.qdq0[s] * ndop

    if key_t11 == 0 or key_t11 > 3:
        zt = np.float64(S.en25.zhib) / S.en25.tego
        xig = zt * (0.3 + ai[s] ** 2) * eu * eu
        x_e = 0.1 * xig
        dxe = xig * gra2[s]
    if key_t11 == 3:
        zt = np.float64(S.en25.zhib) / S.en25.tego
        xig2 = zt * ai[s] ** 2 * eu * eu * (te0[s] / te0[0])
        x_e = 0.1 * xig2
        dxe = xig2 * gra2[s]
    a_mi = 0.5 * (a_m[s] + a_m[sm])
    r_mi = 0.5 * (r_m[s] + r_m[sm])
    qim = 0.5 * (q[s] + q[sm])
    x11 = 1.e4 * np.sqrt(tge / pot) * ((a_mi / r_mi) ** 1.75) / (qim * pg * r_mi)
    x11 = np.where(psi_nor[1:] >= S.c_ener2.ro_bar, x11 * S.c_ener2.alf_bar, x11)
    if key_t11 == 1:
        x11 = x11 * anom_e
        x_e = 0.1 * x11 + 3. * x_e
        dxe = x11 * gra2[s] + 3. * dxe
    if key_t11 == 2:
        x_e = 0.1 * x11 + 3. * x_e
        dxe = (x11 * gra2[s] + 3. * dxe) * S.en25.zhib
    en10.dxe[s] = dxe
    S.en32.x_e[s] = x_e
    S.en22.xii[s] = dxe * 1.e-1 if kcchp == 1 else dxe

    S.en23.wie[s] = 0.
    S.en23.wcx[s] = 0.
    S.dfm8.ajb[1] = 0.5 * S.dfm8.ajb[2]

    key_ext = int(S.c_ener4.key_ext)
    if key_ext == 0:
        S.c_imas1.dxe0[:n] = en10.dxe[:n]
        S.c_imas1.dxq0[:n] = en10.dxq[:n]
        S.c_imas1.ajb0[:n] = S.dfm8.ajb[:n]
    if key_ext == 1:
        ce3, ext = S.c_ener3, S.c_ener7.ext_transp
        if ext[1] > 0.:
            en10.dxe[:n] = 10. * ce3.dxe_ext[:n] * gra2[:n]
        if ext[2] > 0.:
            en10.dxq[:n] = 10. * ce3.dxq_ext[:n] * gra2[:n] * anom_i
        if ext[3] > 0.:
            S.dfm8.ajb[:n] = ce3.ajb_ext[:n]
