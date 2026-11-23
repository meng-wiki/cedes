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

from cedes.dmod import _difmf_nb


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

    if int(S.c_con9.key_sig_coef) == 1:
        memo["difmf_1.coef_sigk"] = 0.38
    coef_sigk = memo.get("difmf_1.coef_sigk", 0.0)

    dm_help = dmn.copy()
    ptor = 1.0 if ntay > nxt else 0.0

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

    (tokbut, tokuv, tokae, enae, tokel, tokfi,
     w3, dh1_2, f3, fn, err) = _difmf_nb.difmf_numeric(
        n, pi, rs0, tay, sig0, coef_sigk, ptor, float(kbu), float(kuv), float(kae),
        udm, zdm, l3, eps0,
        psi, pfi, dm0, dmn, dfmax, dfmax0, q, fx, ajb, sigk, aj0, ajae,
        te0, c2, c3, spo, ai, ha2, ha, zeff, volt, sig, aje, ajf, c20)
    if err:
        raise FloatingPointError("PROGP: E1 MALO")
    coef = 10.0 / (4.0 * pi)
    S.dfm13.tokbut = tokbut * coef * fn
    S.dfm13e.tokuv = tokuv * coef * fn
    S.dfm14.tokae = tokae * coef * fn
    S.dfm14.enae = enae * coef * fn * 3.2e-8 * 10.0
    S.dfm13.tokel = tokel * coef * fn
    S.dfm13.tokfi = tokfi * coef * fn
    volt[n] = inter_h0(volt, a1, n - 1, 1.0)
    aje[2] = coef * inter_h0(c20, ai, 3, a1[2])
    i = np.arange(2, n)
    tok2[i] = (aje[i] - aje[i - 1]) / (spo[i] * ha[i])
    tok2[3] = coef * w3 * f3 / (ha[2] + 0.5 * ha[3]) / (spo[3] * dh1_2)
    tok2[1] = tok2[2]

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
