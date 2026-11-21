"""M6: plasma current and poloidal-flux diffusion, ``tpl_cal`` (ndop1_new2_400.f:298-526).

``tpl_cal_c`` sets the edge boundary condition (``UDM, ZDM, L3`` in /dfm1/),
calls ``DIFMF_1_c`` (ddunew0.f:14-699) to advance ``dm0`` one implicit step
with ``PROGP`` (progonu.f:49), and sets ``tpl`` from the edge flux gradient
when ``ntay > next``. ``hel_c`` (ndop1_new2_400.f:539) gives the internal
helicity ``heli``. ``inter_h0`` (inh.f:35) is the three-point quadratic.

Arrays below are 1-based copies (index 0 unused) so the code reads like the
Fortran. Hidden ``save`` locals kept in ``st.memo``:

- ``tpl_cal.i_en``   call counter (initial 0); ``pll_help`` only feeds prints.
- ``tpl_cal.hel_0``  ``heli`` of the last ``n_dif = 0`` call (initial 0), read
  by the ``n_dif = 1`` branch.
- ``difmf_1.coef_sigk``  0 until a call with ``key_sig_coef = 1`` sets 0.38
  (static, never otherwise assigned).

``dfma(2)`` in ``DIFMF_1_c`` is never assigned and stays at its static zero.
"""
from __future__ import annotations

import numpy as np


def _p1(a, n):
    """1-based float copy of the first ``n`` entries (plus one spare slot)."""
    out = np.zeros(n + 2)
    out[1:n + 1] = a[:n]
    return out


def inter_h0(f, aii, n, teta):
    """``inter_h0`` (inh.f:35): quadratic through points n-2, n-1, n (1-based) at ``teta``."""
    i = n - 1
    a0, a1, a2 = aii[i - 1], aii[i], aii[i + 1]
    f0, f1, f2 = f[i - 1], f[i], f[i + 1]
    delt = (a2 ** 2 * a1 + a1 ** 2 * a0 + a0 ** 2 * a2
            - a0 ** 2 * a1 - a1 ** 2 * a2 - a2 ** 2 * a0)
    aak = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
    bbk = (a2 ** 2 * f1 + a1 ** 2 * f0 + a0 ** 2 * f2
           - a0 ** 2 * f1 - a1 ** 2 * f2 - a2 ** 2 * f0) / delt
    cck = f1 - aak * a1 ** 2 - bbk * a1
    return aak * teta * teta + bbk * teta + cck


def progp(n, A, B, C, TT1, ALF, T, F, zn, un, eps0, ll):
    """``PROGP`` (progonu.f:49). 1-based arrays; ``T`` holds ``T(N)`` on entry when ``ll != 3``.

    Returns ``(T, W)``; ``T`` is modified in place.
    """
    U = np.zeros(n + 2)
    Z = np.zeros(n + 2)
    W = np.zeros(n + 2)
    d1 = 0.0
    for i in range(2, n):
        r1 = A[i] + B[i] + C[i]
        e1 = C[i] / ALF[i + 1] + TT1[i]
        if not abs(e1) > eps0:
            raise FloatingPointError(f"PROGP: E1 MALO at i={i}: {e1}")
        if i != 2:
            d1 = A[i] / ALF[i] + TT1[i]
        g1 = d1 * U[i] - r1
        bb = 1.0 / (e1 + g1 / ALF[i + 1])
        U[i + 1] = bb * g1
        Z[i + 1] = bb * (F[i] + d1 * Z[i])
    if ll == 3:
        T[n] = (zn - Z[n]) / (U[n] - un)
    W[n] = U[n] * T[n] + Z[n]
    for i in range(n, 2, -1):
        T[i - 1] = T[i] - W[i] / ALF[i]
        W[i - 1] = U[i - 1] * T[i - 1] + Z[i - 1]
    return T, W


def hel(n, dm0, q, pfi, ha):
    """``hel_c`` (ndop1_new2_400.f:539), 1-based arrays. Sets ``q(1)=q(2)``; returns ``heli``."""
    q[1] = q[2]
    psend = dm0[1] - dm0[n]
    q_h = 0.0
    q_ph = 0.0
    for i in range(2, n + 1):
        q_h = q_h + pfi[i] * ha[i] / psend
        psv = (dm0[1] - dm0[i]) / psend
        q_ph = q_ph + pfi[i] * ha[i] * psv / psend
    return (q_h - q_ph) * (psend * 1.0e-5) ** 2


def difmf_1(S, st):
    """``DIFMF_1`` / ``DIFMF_1_c`` (ddunew0.f:1-699): one implicit step of poloidal-flux diffusion.

    Reads /dfm1/ (UDM, ZDM, L3, SIG0) set by ``tpl_cal``; writes /dfm2/ psi, pfi, dm0,
    /dfm4/ q, /dfm8/ ajb(2), sigk, /dfm10/ ajf, aje, /dfm11/ c20, tok2, /dfm13/,
    /dfm13e/ tokuv, /dfm14/ tokae, enae (and ajae with user ECCD), /en9e/ volt, /sig/ sig,
    and /vic_015_imas/ sigma_dina when ``k_ener = -1``.
    """
    memo = st.memo
    n = int(S.n_m.n)
    pi = float(S.ge1.pi)
    rs0 = float(S.ge1e.rs0)
    nxt = int(S.keys5.next)
    ntay = int(S.ge2.ntay)
    tay = float(S.ge2.tay)
    tt = float(S.ge2.tt)
    k_ener = int(S.keys4.k_ener)
    sig0 = float(S.dfm1.sig0)
    udm, zdm, l3 = float(S.dfm1.udm), float(S.dfm1.zdm), int(S.dfm1.l3)
    eps0 = float(S.ge4.eps0)

    psi = _p1(S.dfm2.psi8, n)
    pfi = _p1(S.dfm2.pfi, n)
    dm0 = _p1(S.dfm2.dm0, n)
    dmn = _p1(S.dfm2.dmn, n)
    dfmax = _p1(S.dfm3.dfmax, n)
    dfmax0 = _p1(S.dfm3.dfmax0, n)
    q = _p1(S.dfm4.q, n)
    fx = _p1(S.dfm4.f, n)
    ajb = _p1(S.dfm8.ajb, n)
    sigk = _p1(S.dfm8.sigk, n)
    aj0 = _p1(S.dfm9.aj0, n)
    ajae = _p1(S.dfm14.ajae, n)
    te0 = _p1(S.en2.te0, n)
    c2 = _p1(S.mid1.c2, n)
    c3 = _p1(S.mid1.c3, n)
    spo = _p1(S.mid2.spo, n)
    ai = _p1(S.ge3.ai, n)
    ha2 = _p1(S.ge3.ha2, n)
    a1 = _p1(S.ge3.a, n)
    ha = _p1(S.ge3.ha, n)
    zeff = _p1(S.ge6.zeff, n)
    volt = _p1(S.en9e.volt, n)
    sig = _p1(S.sig.sig, n)
    aje = _p1(S.dfm10.aje, n)
    ajf = _p1(S.dfm10.ajf, n)
    c20 = _p1(S.dfm11.c20, n)
    tok2 = _p1(S.dfm11.tok2, n)

    sig0_new = 9.0 / (4.0 * pi * sig0) * 1.0e4
    if int(S.c_con9.key_sig_coef) == 1:
        memo["difmf_1.coef_sigk"] = 0.38
    coef_sigk = memo.get("difmf_1.coef_sigk", 0.0)

    dm_help = dmn.copy()
    ptor = 1.0 if ntay > nxt else 0.0

    f = np.zeros(n + 2)
    f[2:n + 1] = fx[2:n + 1]
    pfi[2:n + 1] = 2.0 * pi * rs0 * c3[2:n + 1] * fx[2:n + 1]

    for i in range(2, n + 1):
        psi[i] = (dm0[i] - dm0[i - 1]) / ha[i]
        q[i] = -pfi[i] / psi[i]
        if abs(sigk[i]) <= 1.0e-3:
            sigk[i] = 1.0 / zeff[i]

    if k_ener == -1:
        sigma_jetto = _p1(S.vic_015_imas.sigma_jetto, n)
        sigma_dina = _p1(S.vic_015_imas.sigma_dina, n)
        ov_zeff = 1.0 / zeff[1] * 1.0
        sigk[1] = ov_zeff
        sigk_jetto = np.zeros(n + 2)
        sigk_jetto[1] = sigma_jetto[1] / (te0[1] ** 1.5)
        for i in range(2, n + 1):
            txx = 0.5 * (te0[i] + te0[i - 1])
            sigk_jetto[i] = sigma_jetto[i] / (txx ** 1.5)
        sigk_jetto[2:n + 1] = sigk_jetto[2:n + 1] / sigk_jetto[1] * ov_zeff
        sigk_jetto[1] = ov_zeff
        sigma_dina[1:n + 1] = sigma_jetto[1:n + 1] * sigk[1:n + 1] / sigk_jetto[1:n + 1]
        S.vic_015_imas.sigma_dina[:n] = sigma_dina[1:n + 1]

    ajb[2] = 0.5 * ajb[3]
    kbu = 0 if ntay < 4 else 1
    kuv = 0
    kae = 0
    eu = S.c_eccd_user
    if int(eu.k_eccd_user) == 1 and ntay >= 4:
        neu = int(eu.n_eccd_user)
        if neu > 0:
            val = float(eu.aj_eccd_table[0])
            for k in range(neu):
                if tt >= eu.tt_eccd_user[k]:
                    val = float(eu.aj_eccd_table[k])
            eu.aj_eccd_user = val
        kae = 1
        ajae[1:n + 1] = float(eu.aj_eccd_user)
        S.dfm14.ajae[:n] = ajae[1:n + 1]

    if int(S.c_sauter_resistivity.k_sauter_resistivity) == 1 and tt >= float(S.c_sauter_params.sauter_start_ms):
        raise NotImplementedError("DIFMF_1_c Sauter resistivity branch (k_sauter_resistivity=1) not ported")

    n2 = n - 1
    tsig = np.zeros(n + 2)
    for i in range(2, n + 1):
        txx = 0.5 * (te0[i] + te0[i - 1])
        if abs(sigk[i]) <= 1.0e-3:
            sigk[i] = 1.0 / zeff[i]
        tsig[i] = txx ** 1.5 * sigk[i] / (1.0 + coef_sigk * ai[i])

    alfa, beta = 1.0, 0.0
    vg = np.zeros(n + 2); ug = np.zeros(n + 2); hg = np.zeros(n + 2); gg = np.zeros(n + 2)
    fz = np.zeros(n + 2); fji = np.zeros(n + 2); teta = np.zeros(n + 2); gk = np.zeros(n + 2)
    dfma = np.zeros(n + 2); dh1 = np.zeros(n + 2); dh2 = np.zeros(n + 2)
    hg[2] = 1.0
    gg[2] = 1.0
    sig[2] = 0.0
    teta[2] = 1.0 / ha2[2]
    dh1[2] = 2.0 * ha[2] / (2.0 * ha[2] + ha[3])
    dh2[2] = ha[3] / (2.0 * ha[2] + ha[3])
    i = np.arange(3, n2 + 1)
    dh1[i] = ha[i] / (ha[i] + ha[i + 1])
    dh2[i] = ha[i + 1] / (ha[i] + ha[i + 1])

    i = np.arange(3, n + 1)
    sig[i] = sig0 / tsig[i] / c3[i] * f[i]
    gk[i] = -c2[i] / f[i]
    gg[i] = 1.0
    hg[i] = 1.0
    fz[i] = 1.0 / sig[i]
    teta[i] = 1.0 / ha2[i]
    fji[i] = ((kuv * aj0[i] + kbu * ajb[i] + kae * ajae[i]) * 9.0e3
              / (sig0_new * tsig[i] * pfi[i]) * 2.0 * pi * spo[i] * rs0 * f[i])
    dfma[i] = -ptor * (dfmax[i] - dfmax0[i]) / tay
    vg[i] = 1.0 / pfi[i] * fz[i]

    A = np.zeros(n + 2); B = np.zeros(n + 2); C = np.zeros(n + 2)
    i = np.arange(3, n2 + 1)
    dh = dh1[i] + dh2[i]
    A[i] = -ug[i] / (2.0 * ha2[i]) * beta * dh
    B[i] = (ug[i + 1] - ug[i]) / (2.0 * ha2[i]) * beta * dh
    C[i] = ug[i + 1] / (2.0 * ha2[i]) * beta * dh
    B[i] = B[i] + alfa * (dh2[i] * fz[i] * gg[i] + dh1[i] * fz[i + 1] * gg[i + 1]) / tay
    A[i] = A[i] - hg[i - 1] / ha[i] * vg[i] * dh2[i] * dfma[i]
    C[i] = C[i] + hg[i + 1] / ha[i + 1] * vg[i + 1] * dh1[i] * dfma[i]
    B[i] = (B[i] + hg[i] / ha[i] * vg[i] * dh2[i] * dfma[i]
            - hg[i] / ha[i + 1] * vg[i + 1] * dh1[i] * dfma[i])
    A[2] = 0.0
    dh = dh1[2] + dh2[2]
    B[2] = ug[3] / (2.0 * ha2[2]) * beta * dh
    C[2] = ug[3] / (2.0 * ha2[2]) * beta * dh
    B[2] = B[2] + alfa * (dh2[2] * fz[2] * gg[2] + dh1[2] * fz[3] * gg[3]) / tay
    C[2] = C[2] + hg[3] / ha[3] * vg[3] * dh1[2] * dfma[2]
    B[2] = B[2] - hg[2] / ha[3] * vg[3] * dh1[2] * dfma[2]

    agk = np.zeros(n + 2)
    agk[3:n + 1] = gk[3:n + 1] / ha[3:n + 1]
    fdm = np.zeros(n + 2)
    i = np.arange(2, n2 + 1)
    fdm[i] = (alfa * (fz[i] * gg[i] * dh2[i] + fz[i + 1] * gg[i + 1] * dh1[i]) / tay * dmn[i]
              + fz[i] * fji[i] * dh2[i] + fz[i + 1] * fji[i + 1] * dh1[i])

    dm = np.zeros(n + 2)
    dm[n] = dm0[n]
    dm, wdm0 = progp(n, A, B, C, teta, agk, dm, fdm, zdm, udm, eps0, l3)
    dm0[2:n + 1] = dm[2:n + 1]

    i = np.arange(3, n + 1)
    psi[i] = wdm0[i] / gk[i]
    q[i] = -pfi[i] / psi[i]

    i = np.arange(2, n)
    wgt = fz[i] * gg[i] * dh2[i] + fz[i + 1] * gg[i + 1] * dh1[i]
    aje[i] = +alfa * wgt / tay * (dm0[i] - dmn[i])
    ajf[i] = ((dm0[i + 1] - dm0[i]) / ha[i + 1] * vg[i + 1] * dh1[i] * dfma[i]
              + (dm0[i] - dm0[i - 1]) / ha[i] * vg[i] * dh2[i] * dfma[i])
    volt[i] = -(aje[i] + ajf[i]) / 100.0 / wgt
    c_fi = 9.0e3 / (sig0_new * tsig[i] * pfi[i]) * 2.0 * pi * spo[i] * rs0 * f[i]
    c_fi1 = 9.0e3 / (sig0_new * tsig[i + 1] * pfi[i + 1]) * 2.0 * pi * spo[i + 1] * rs0 * f[i]
    fbut = fz[i] * ajb[i] * c_fi * dh2[i] + fz[i + 1] * ajb[i + 1] * c_fi1 * dh1[i]
    fuv = fz[i] * aj0[i] * c_fi * dh2[i] + fz[i + 1] * aj0[i + 1] * c_fi1 * dh1[i]
    fae = fz[i] * ajae[i] * c_fi * dh2[i] + fz[i + 1] * ajae[i + 1] * c_fi1 * dh1[i]
    volt[n] = inter_h0(volt, a1, n - 1, 1.0)

    tokel = tokfi = tokbut = tokuv = tokae = enae = 0.0
    for k, ii in enumerate(range(2, n)):
        tokbut = tokbut + fbut[k] * ha2[ii]
        tokuv = tokuv + fuv[k] * ha2[ii]
        tokae = tokae + fae[k] * ha2[ii]
        tokel = tokel + aje[ii] * ha2[ii]
        enae = enae + fae[k] * ha2[ii] / spo[ii] * 2.0 * pi * spo[ii] * rs0
        tokfi = tokfi + ajf[ii] * ha2[ii]
    coef = 10.0 / (4.0 * pi)
    S.dfm13.tokbut = tokbut * coef * f[n]
    S.dfm13e.tokuv = tokuv * coef * f[n]
    S.dfm14.tokae = tokae * coef * f[n]
    S.dfm14.enae = enae * coef * f[n] * 3.2e-8 * 10.0
    S.dfm13.tokel = tokel * coef * f[n]
    S.dfm13.tokfi = tokfi * coef * f[n]

    psi[2] = 0.5 * dh1[2] * psi[3]
    dm0[1] = dm0[2] - psi[2] * ha[2]
    q[2] = -pfi[2] / psi[2]

    c20[1] = 0.0
    c20[2:n + 1] = -c2[2:n + 1] * psi[2:n + 1]
    i = np.arange(3, n)
    aje[i] = coef * (c20[i] * dh2[i] + c20[i + 1] * dh1[i])
    aje[1] = 0.0
    aje[2] = coef * inter_h0(c20, ai, 3, a1[2])
    i = np.arange(2, n)
    tok2[i] = (aje[i] - aje[i - 1]) / (spo[i] * ha[i])
    tok2[3] = coef * wdm0[3] * f[3] / (ha[2] + 0.5 * ha[3]) / (spo[3] * dh1[2])
    tok2[1] = tok2[2]
    q[1] = q[2]

    S.dfm2.psi8[:n] = psi[1:n + 1]
    S.dfm2.pfi[:n] = pfi[1:n + 1]
    S.dfm2.dm0[:n] = dm0[1:n + 1]
    S.dfm2.dmn[:n] = dm_help[1:n + 1]
    S.dfm4.q[:n] = q[1:n + 1]
    S.dfm8.ajb[:n] = ajb[1:n + 1]
    S.dfm8.sigk[:n] = sigk[1:n + 1]
    S.dfm10.aje[:n] = aje[1:n + 1]
    S.dfm10.ajf[:n] = ajf[1:n + 1]
    S.dfm11.c20[:n] = c20[1:n + 1]
    S.dfm11.tok2[:n] = tok2[1:n + 1]
    S.en9e.volt[:n] = volt[1:n + 1]
    S.sig.sig[:n] = sig[1:n + 1]


def tpl_cal(S, st):
    """``tpl_cal`` / ``tpl_cal_c`` (ndop1_new2_400.f:298-526).

    Reads /ge1e/ tpl, /eq15/ pll, /eq15e/ pll0 tpl0, /fluxc9/ fdd fdd0, /halo2e/ n_dif nmix,
    /efit4/ coef, /eq11/ psval; writes /dfm1/ udm zdm l3, /eq15e/ udd, /pol2/ qx,
    /ge1e/ tpl (when ntay > next), /c_mit_r1/ heli, /c_new_halo10/ dpsi_ax, plus
    everything ``difmf_1`` writes.
    """
    memo = st.memo
    n = int(S.n_m.n)
    pi = float(S.ge1.pi)
    ntay = int(S.ge2.ntay)
    tay = float(S.ge2.tay)
    nxt = int(S.keys5.next)
    coef = float(S.efit4.coef_efit)
    n_dif = int(S.halo2e.n_dif)

    memo["tpl_cal.i_en"] = memo.get("tpl_cal.i_en", 0) + 1

    if n_dif == 0:
        fn = float(S.dfm4.f[n - 1])
        S.dfm1.udm = 0.0
        S.dfm1.zdm = float(S.ge1e.tpl) * 4.0 * pi / (10.0 * fn)
        S.dfm1.l3 = 3
        udd = -(float(S.fluxc9.fdd) - float(S.fluxc9.fdd0)) / (tay * 100.0)
        S.eq15e.udd = udd
        if ntay > nxt:
            udm = 4.0 * pi / (10.0 * float(S.eq15.pll) * fn)
            S.dfm1.udm = udm
            S.dfm1.zdm = udm * (-float(S.dfm2.dmn[n - 1])
                                + float(S.eq15e.pll0) * float(S.eq15e.tpl0) + udd * tay * 100.0)

        difmf_1(S, st)

        dm0, dmn = S.dfm2.dm0, S.dfm2.dmn
        S.c_new_halo10.dpsi_ax = (dm0[0] - dmn[0]) / (2.0 * pi)
        S.pol2.qx[:n] = S.dfm4.q[:n]
        tpl_tor = -coef * S.mid1.c2[n - 1] * S.dfm2.psi8[n - 1]
        if ntay > nxt:
            S.ge1e.tpl = tpl_tor

        q = _p1(S.dfm4.q, n)
        heli = hel(n, _p1(dm0, n), q, _p1(S.dfm2.pfi, n), _p1(S.ge3.ha, n))
        S.dfm4.q[0] = q[1]
        S.c_mit_r1.heli = heli
        memo["tpl_cal.hel_0"] = heli

    if n_dif == 1:
        S.eq15e.udd = 0.0
        nmix = int(S.halo2e.nmix)
        q = _p1(S.dfm4.q, n)
        pfi = _p1(S.dfm2.pfi, n)
        ha = _p1(S.ge3.ha, n)
        psi = _p1(S.dfm2.psi8, n)
        dm0 = _p1(S.dfm2.dm0, n)
        dmn = _p1(S.dfm2.dmn, n)
        psval1 = float(S.eq11.psval[0])
        q[1:nmix + 1] = q[nmix]

        def rebuild():
            dm0[1] = 2.0 * pi * psval1
            for i in range(2, n + 1):
                psi[i] = -pfi[i] / q[i]
                dm0[i] = dm0[i - 1] + psi[i] * ha[i]
                dmn[i] = dm0[i]

        rebuild()
        heli = hel(n, dm0, q, pfi, ha)
        al1 = np.sqrt(heli / memo.get("tpl_cal.hel_0", 0.0))
        q[1:n + 1] = q[1:n + 1] * al1
        S.pol2.qx[:n] = q[1:n + 1]
        rebuild()
        S.ge1e.tpl = -coef * S.mid1.c2[n - 1] * psi[n]
        S.c_mit_r1.heli = heli
        S.dfm4.q[:n] = q[1:n + 1]
        S.dfm2.psi8[:n] = psi[1:n + 1]
        S.dfm2.dm0[:n] = dm0[1:n + 1]
        S.dfm2.dmn[:n] = dmn[1:n + 1]
