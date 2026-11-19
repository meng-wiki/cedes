"""One-dimensional ENERGY on the ITER dina path, as written in ``zu0_w.f``.

The coefficients below are the assignments in that routine and in ``ENIT``
(``eni_imp_H.f``). They are not rewritten in SI. Lengths that enter ``MIDC``
are centimetres and the poloidal stream function is the eqdsk value
``ψ_SI / 1e-5`` (``write_eqdsk_scen_tok.f``). ``pne = ne / 1e19`` because
``eni_imp_H.f`` writes ``pne * 1e19``.

``n_matlab_kav.f`` sets ``kcchp = 1``, ``key_t11 = 1``, ``ndh = 1``, ``nal = 1``,
``ndop = 1``, ``ken2 = 1``, ``ll = 1``, ``anom_e = anom_i = 1`` and ``bt0 = 53``.
``k_Bohm = 1`` is the value under the Bohm/gyroBohm line in
``machines/iter/15MA_40ka/dina_data.dat``. That branch overwrites ``DXE`` and
adds to ``DXQ`` after the T-11 assignment, so the heat equation sees the Bohm
conductivities. ``nij`` is not assigned on this driver, so the beam terms that
multiply it are zero. ``kcchp = 0`` (the call to ``TP``) is not used.
"""

from __future__ import annotations

import numpy as np

from cedes.equilibrium.dina_picard import COEF, PSI_TO_SI, interp_quadratic

PNOR = 6.25e8
EPS1 = 1.0e-3
BT0_KG = 53.0
EU_CM = 160.0
RS_CM = 588.0
EMOE = 0.2 * PNOR
EMOQ = 0.0
NDH = 1.0
NAL = 1.0
NDOP = 1.0
NIJ = 0.0
TT_H_MS = 0.0
W_HEAT1 = 0.0
W_HEAT2 = 0.33333
MAX_NN = 200
ALFA_P = 1000.0
TFILT_EMO_S = 0.2


class _AuxHeat:
    """``victor_imp_new1_H.f`` filter. Burn-down (``tt > tt_dw``) is not applied."""

    emoe: float = EMOE
    emoq: float = EMOQ
    del_emo: float = 0.0
    betp_flat: float = 0.0
    key_aux: int = 0
    tt_aux_ms: float = 0.0
    betp_help: float = 0.0
    betp_help1: float = 0.0


def update_aux_heat(betp: float, dt_s: float, t_ms: float) -> tuple[float, float]:
    """One step of the βp filter. ``betp_flat`` starts at 0, the unset common."""
    a = _AuxHeat
    betp_flat0 = 0.5
    tt = float(t_ms)
    tt_end = 30.0e3
    tt_end1 = 42.0e3
    if float(betp) >= betp_flat0 and a.key_aux == 0:
        a.key_aux = 1
        a.tt_aux_ms = tt
        a.betp_help = a.betp_flat
        a.betp_help1 = a.betp_flat - 0.045
    if a.key_aux == 1:
        span = max(tt_end - a.tt_aux_ms, 1.0)
        a.betp_flat = betp_flat0 + ((tt - a.tt_aux_ms) / span) * (a.betp_help1 - betp_flat0)
    if a.betp_flat > a.betp_help1 and a.key_aux == 1:
        a.key_aux = 2
        a.tt_aux_ms = tt
        if a.betp_flat > a.betp_help1:
            a.betp_flat = a.betp_help1
    if a.key_aux == 2:
        span = max(tt_end1 - a.tt_aux_ms, 1.0)
        a.betp_flat = a.betp_help1 + ((tt - a.tt_aux_ms) / span) * (a.betp_help - a.betp_help1)
        if a.betp_flat > a.betp_help:
            a.betp_flat = a.betp_help
    decay = float(np.exp(-float(dt_s) / TFILT_EMO_S))
    a.del_emo = decay * a.del_emo + (1.0 - decay) * (float(betp) - a.betp_flat) * (-ALFA_P)
    if a.del_emo > 0.0 or float(betp) <= a.betp_flat:
        a.del_emo = 0.0
    a.emoe = a.emoe + a.del_emo * PNOR
    a.emoq = a.emoq + a.del_emo * PNOR
    if a.emoe < 0.0:
        a.emoe = 0.0
    if a.emoq < 0.0:
        a.emoq = 0.0
    return a.emoe, a.emoq


def _ymh(c, d):
    """``YMH``: product of two 2×2 blocks stored as ``(a11, a12, a21, a22)``."""
    a = np.empty(4, dtype=np.float64)
    a[0] = c[0] * d[0] + c[1] * d[2]
    a[1] = c[0] * d[1] + c[1] * d[3]
    a[2] = c[2] * d[0] + c[3] * d[2]
    a[3] = c[2] * d[1] + c[3] * d[3]
    return a


def _ymhb(a, b):
    """``YMHB``: 2×2 block times a 2-vector."""
    return np.array(
        [a[0] * b[0] + a[1] * b[1], a[2] * b[0] + a[3] * b[1]],
        dtype=np.float64,
    )


def _obr(a, eps=1.0e-18):
    """``OBR``. ``DEL`` below ``eps`` is the stop in ``progonu.f``."""
    det = a[0] * a[3] - a[1] * a[2]
    if abs(det) <= eps:
        raise ValueError(f"PROGPM matrix is singular (det={det})")
    return np.array([a[3] / det, -a[1] / det, -a[2] / det, a[0] / det], dtype=np.float64)


def progpm(a, b, c, tt1, alf, f, t_edge, zn=None, un=None, ll=1):
    """``PROGPM`` (``progonu.f``). Arrays are 0-based mirrors of the Fortran index.

    ``ll = 1`` on this case, so the ``ll = 3`` edge formula is skipped and
    ``T(n)`` stays at the edge temperature ``ENERGY`` stored before the call.
    ``U(2)`` and ``Z(2)`` stay zero: the forward sweep writes from node 3.
    """
    n = int(a.shape[0])
    u = np.zeros((n, 4), dtype=np.float64)
    z = np.zeros((n, 2), dtype=np.float64)
    t = np.zeros((n, 2), dtype=np.float64)
    w = np.zeros((n, 2), dtype=np.float64)
    t[n - 1] = np.asarray(t_edge, dtype=np.float64)
    alg1 = np.zeros(4, dtype=np.float64)
    for I in range(2, n):
        i = I - 1
        rr = a[i] + b[i] + c[i]
        aa = a[i].copy()
        cc = c[i].copy()
        alg = alf[I].copy()
        alm1 = alg1.copy()
        uu = u[i].copy()
        ff = f[i].copy()
        zz = z[i].copy()
        alg1 = _obr(alg)
        alf[I] = alg1
        dd = _ymh(aa, alm1) + tt1[i]
        ee = _ymh(cc, alg1) + tt1[i]
        sm = _ymh(dd, uu) - rr
        vv = ee + _ymh(sm, alg1)
        vv1 = _obr(vv)
        ss = _ymhb(dd, zz) + ff
        z[I] = _ymhb(vv1, ss)
        u[I] = _ymh(vv1, sm)
    if int(ll) == 3:
        if zn is None or un is None:
            raise ValueError("PROGPM ll=3 needs ZN and UN")
        gg1 = _obr(np.asarray(un, dtype=np.float64) - u[n - 1])
        t[n - 1] = _ymhb(gg1, z[n - 1] - np.asarray(zn, dtype=np.float64))
    w[n - 1] = _ymhb(u[n - 1], t[n - 1]) + z[n - 1]
    for K in range(3, n + 1):
        I = n - K + 3
        i = I - 1
        ss = _ymhb(alf[i], w[i])
        tt = t[i] - ss
        ww = _ymhb(u[i - 1], tt) + z[i - 1]
        t[i - 1] = tt
        w[i - 1] = ww
    return t, w


def radial_labels(ha):
    """``a``, ``ai``, ``ha2`` from the spacing loop in ``ndop1_new2_400.f``."""
    ha = np.asarray(ha, dtype=np.float64)
    n = ha.size
    a = np.cumsum(ha)
    a[0] = 0.0
    if n:
        a[-1] = 1.0
    ai = np.zeros(n)
    if n > 1:
        ai[1:] = 0.5 * (a[1:] + a[:-1])
    ha2 = np.zeros(n)
    if n > 1:
        ha2[:-1] = np.diff(ai)
        ha2[-1] = a[-1] - ai[-1]
    return a, ai, ha2


def qdh_of(qdg):
    """``QDH(I) = QDG(I)``. The division by ``T**1.5 / sigk`` is commented out."""
    return np.asarray(qdg, dtype=np.float64)


def qdg_of(tok1, volt, s, vi):
    """``QDG`` in ``TOKK`` (``diter_1.f``), including ``PNOR = 6.25e8``."""
    tok1 = np.asarray(tok1, dtype=np.float64)
    volt = np.asarray(volt, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    vi = np.asarray(vi, dtype=np.float64)
    out = np.zeros_like(tok1)
    for i in range(1, tok1.size):
        if abs(vi[i]) < 1.0e-30:
            continue
        out[i] = (1.0e-6 * PNOR) * (tok1[i] * 1.0e3) * abs(volt[i]) * s[i] / (2.0 * np.pi * vi[i])
        out[i] = abs(out[i])
    return out


def qtor_of(pg, tge, zeff):
    """``QTOR(I) = 1e-3 * PG**2 * sqrt(|TGE|) * ZEFF**2``."""
    return 1.0e-3 * pg ** 2 * np.sqrt(abs(tge)) * zeff ** 2


def del_of(pg, tge, zeff, pot):
    """``DEL(I) = 700 * PG**2 * ZEFF**2 / POT / |TGE|**1.5``. ``DEL(1) = 0``."""
    return 700.0 * pg ** 2 * zeff ** 2 / pot / abs(tge) ** 1.5


def volt_inductive(dm0, dmn, tay, ajf=None, weight=None):
    """``volt = -(aje + ajf) / 100 / weight`` (``ddunew0.f``).

    ``aje = weight / tay * (dm0 - dmn)`` with ``alfa = 1``, so the inductive
    piece is ``-(dm0 - dmn) / (100 * tay)``. ``ajf`` is the ``DIFMF_3`` term
    ``ajf = -fi_dot * alfa1 * (...)``. It is zero when ``dfmax`` has not moved.
    """
    dm0 = np.asarray(dm0, dtype=np.float64)
    dmn = np.asarray(dmn, dtype=np.float64)
    volt = np.zeros_like(dm0)
    if dm0.size < 3 or float(tay) == 0.0:
        return volt
    volt[1:-1] = -(dm0[1:-1] - dmn[1:-1]) / (100.0 * float(tay))
    if ajf is not None and weight is not None:
        aj = np.asarray(ajf, dtype=np.float64)
        w = np.asarray(weight, dtype=np.float64)
        ok = np.abs(w[1:-1]) > 1.0e-30
        extra = np.zeros(dm0.size - 2)
        extra[ok] = -aj[1:-1][ok] / (100.0 * w[1:-1][ok])
        volt[1:-1] = volt[1:-1] + extra
    volt[0] = volt[1]
    volt[-1] = volt[-2]
    return volt


def hi_bohm(te, ane, q, flux, btor, r_in, r_out, j):
    """``hi_Bohm``. Index ``j`` is 0-based; the Fortran ``J = 1`` branch is ``j = 0``."""
    if j == 0:
        return 0.0
    pi = np.pi
    rho = np.sqrt(flux[j] / (pi * btor))
    rhom = np.sqrt(flux[j - 1] / (pi * btor))
    drho = rho - rhom
    if abs(drho) < 1.0e-30:
        return 0.0
    zne = 0.5 * (ane[j] + ane[j - 1])
    ylp = abs(ane[j] * te[j] - ane[j - 1] * te[j - 1]) / (drho * zne)
    a0 = 0.5 * (r_out - r_in)
    return 2.0e-4 * (a0 / btor) * ylp * q[j] ** 2


def hi_gbohm(te, flux, btor, j):
    """``hi_gBohm``. The Fortran ``J = 1`` branch is ``j = 0``."""
    if j == 0:
        return 0.0
    pi = np.pi
    rho = np.sqrt(flux[j] / (pi * btor))
    rhom = np.sqrt(flux[j - 1] / (pi * btor))
    drho = rho - rhom
    if abs(drho) < 1.0e-30:
        return 0.0
    ylt = abs((te[j] - te[j - 1]) / drho)
    xlr = np.sqrt(te[j]) / btor ** 2
    return 5.0e-6 * ylt * xlr


def bohm_chi(te, pne, q, dfmax, bt_kG, a_m, r_m, gra2, dxq_neo):
    """``bohm_gb_c`` then the ``k_Bohm = 1`` overwrite of ``DXE`` and ``DXQ``.

    ``xleft`` and ``xright`` are in centimetres. ``flux = dfmax * 1e-5`` and
    ``btor = 0.1 * bt`` are the conversions written in ``Bohm_gyroBohm_L.f``.
    ``DXE = 10 * he_bgb * GRA2`` and
    ``DXQ = 10 * xi_bgb * GRA2 + DXQ`` are the lines in ``eni_imp_H.f``.
    Both conductivities are then shifted by ``1e-5`` inside ``bohm_gb_c``.
    """
    te = np.asarray(te, dtype=np.float64)
    pne = np.asarray(pne, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    dfmax = np.asarray(dfmax, dtype=np.float64)
    a_m = np.asarray(a_m, dtype=np.float64)
    r_m = np.asarray(r_m, dtype=np.float64)
    gra2 = np.asarray(gra2, dtype=np.float64)
    n = te.size
    btor = 0.1 * float(bt_kG)
    xleft = r_m[-1] - a_m[-1]
    xright = r_m[-1] + a_m[-1]
    r_in = 1.0e-2 * xleft
    r_out = 1.0e-2 * xright
    flux = dfmax * 1.0e-5
    he = np.zeros(n)
    xi = np.zeros(n)
    for j in range(n):
        hb = hi_bohm(te, pne, q, flux, btor, r_in, r_out, j)
        hg = hi_gbohm(te, flux, btor, j)
        he[j] = hb + hg + 1.0e-5
        xi[j] = 2.0 * hb + 0.5 * hg + 1.0e-5
    dxe = 10.0 * he * gra2
    dxq = 10.0 * xi * gra2 + np.asarray(dxq_neo, dtype=np.float64)
    return dxe, dxq


def _deposition(ai, vi, ha, t_ms):
    """``QDE0`` / ``QDQ0`` in ``ENIT``.

    ``n_matlab_kav.f`` does not assign ``tt_h``. The comparison ``ttb >= tt_h``
    therefore uses 0, which selects ``(1 - ai**1.5)**2``. ``emoe = 0.2 * PNOR``
    and ``emoq = 0`` are the assignments after ``read_data``.
    """
    n = ai.size
    shape = np.zeros(n)
    if float(t_ms) >= TT_H_MS:
        shape[1:] = (1.0 - ai[1:] ** 1.5) ** 2
    else:
        band = (ai >= W_HEAT1) & (ai <= W_HEAT2)
        shape[band] = 1.0
        shape[0] = 0.0
    summ = 0.0
    for i in range(1, n):
        summ += shape[i] * 2.0 * np.pi * vi[i] * ha[i]
    qde = np.zeros(n)
    qdq = np.zeros(n)
    if abs(summ) < 1.0e-30:
        return qde, qdq
    qde[1:] = (_AuxHeat.emoe / summ) * shape[1:]
    qdq[1:] = (_AuxHeat.emoq / summ) * shape[1:]
    return qde, qdq


def _power_ech(tt_ms):
    """The table ``p_loss_c`` writes before ``get_data_in_time``.

    That call replaces the 3.2708 entries with ``qlos_imp``. The table is not
    what ``_qpr`` uses.
    """
    t = np.array([0.0, 1500.0, 3500.0, 1.0e5, 9.1e11])
    p = np.array([3.2708, 3.2708, 3.2708, 0.0, 0.0])
    tt = float(tt_ms)
    if tt <= t[0]:
        return float(p[0])
    if tt >= t[-1]:
        return float(p[-1])
    k = int(np.searchsorted(t, tt))
    span = t[k] - t[k - 1]
    coef = 0.0 if span == 0.0 else (tt - t[k - 1]) / span
    return float(p[k - 1] + coef * (p[k] - p[k - 1]))


def _qpr(te, vi, ha, qlos_imp):
    """``p_loss_c`` after ``get_data_in_time``: the power is ``qlos_imp``.

    ``qpr = te0``, scaled so the volume integral is that power. ``qlos_imp``
    is ``sel(1)*0.1 + sel(2)*0.1``. ``sel`` is filled by ``en_loss_zog``,
    which this step does not run, so the value passed in is 0.
    """
    n = te.size
    raw = np.array(te, dtype=np.float64, copy=True)
    raw[0] = 0.0
    summ = 0.0
    for i in range(1, n):
        summ += raw[i] * 2.0 * np.pi * vi[i] * ha[i]
    summ_e = summ / PNOR
    if abs(summ_e) < 1.0e-30:
        return np.zeros(n)
    al1 = float(qlos_imp) / summ_e
    out = raw * al1
    out[0] = 0.0
    return out


def _alpha_split(te, ti, pd, pt, pne, pg, qlog=16.0):
    """``SAL``, ``AAl`` and the ``QAE`` / ``QAQ`` lines. ``Eee`` is not used.

    ``QAE = 3.5e6 * (1 - AAl) * SAL`` and ``QAQ = 3.5e6 * AAl * SAL`` replace
    the commented ``q11`` split.
    """
    n = te.size
    sal = np.zeros(n)
    aal = np.zeros(n)
    for i in range(1, n):
        tq = ti[i]
        teti = tq / 93800.0
        sech = (
            2.56 * tq ** (-2.0 / 3.0)
            * (1.0 + 7.0 * teti ** (0.75))
            / (1.0 + 242.0 * teti ** (13.0 / 4.0)) ** 0.5
            * np.exp(-200.0 / tq ** (1.0 / 3.0))
        )
        sal[i] = sech * pd[i] * pt[i]
        tge = 0.5 * (te[i] + te[i - 1])
        if tge <= 0.0:
            tge = 1.0
        pot = (2.0 * pd[i] + 3.0 * pt[i]) / pne[i] if pne[i] != 0.0 else 1.0
        if pot <= 0.0:
            pot = 1.0
        za1 = 4.0 / pot ** (2.0 / 3.0)
        ena1 = 14.8 * te[i] * za1
        ua = ena1 / 3.5e6
        uas = np.sqrt(max(ua, 0.0))
        if uas <= 0.0:
            aal[i] = 0.0
            continue
        aal[i] = ua * (
            0.6
            + (1.0 / 3.0) * np.log((1.0 - uas + ua) / (1.0 + uas) ** 2)
            + 1.1547 * np.arctan((2.0 - uas) / np.sqrt(3.0) / uas)
        )
    return sal, aal


def _qce(tge, pg, pne, bt, eu, rs):
    """Cyclotron ``qce`` in ``ENIT``."""
    if tge <= 0.0 or pne <= 0.0 or eu <= 0.0:
        return 0.0
    xt = 710.0 * eu / (rs * np.sqrt(tge))
    fi = 2.0e-8 * tge ** 1.5 * np.sqrt(bt / (eu * pne)) * np.sqrt(1.0 + xt)
    return 1.5 * 0.265e-5 * bt * bt * tge * fi


def electron_ion_sources(te, ti, pne, pd, pt, ph, zeff, qdg, vi, ha, ai, tt_ms,
                         bt=BT0_KG, eu=EU_CM, rs=RS_CM, q_imp=None, qlos_imp=0.0):
    """``QE0`` and ``QQ0`` as assembled in ``ENIT``, then ``p_loss``.

    ``QE0 = ndh*QDH - QTOR + QpE*nij + QAE*nal + QDE0*ndop - qce``,
    then ``QE0 = QE0 - q_imp - qpr``. ``nij = 0`` on this driver, so the
    beam piece is zero. ``QQ0 = QpQ*nij + QAQ*nal + QDQ0*ndop``.
    """
    te = np.asarray(te, dtype=np.float64)
    ti = np.asarray(ti, dtype=np.float64)
    pne = np.asarray(pne, dtype=np.float64)
    n = te.size
    qde, qdq = _deposition(ai, vi, ha, tt_ms)
    sal, aal = _alpha_split(te, ti, pd, pt, pne, None)
    qe0 = np.zeros(n)
    qq0 = np.zeros(n)
    exch = np.zeros(n)
    for i in range(1, n):
        pg = 0.5 * (pne[i] + pne[i - 1])
        tge = 0.5 * (te[i] + te[i - 1])
        if tge <= 0.0:
            tge = 1.0
        if pg <= 0.0:
            pg = 1.0
        pot = (2.0 * pd[i] + 3.0 * pt[i] + 1.0 * ph[i]) / pne[i]
        if pot <= 0.0:
            pot = 1.0
        qdh = qdh_of(qdg[i])
        qtor = qtor_of(pg, tge, zeff[i])
        qae = 3.5e6 * (1.0 - aal[i]) * sal[i]
        qaq = 3.5e6 * aal[i] * sal[i]
        qce = _qce(tge, pg, pne[i], bt, eu, rs)
        qe0[i] = NDH * qdh - qtor + 0.0 * NIJ + qae * NAL + qde[i] * NDOP - qce
        qq0[i] = 0.0 * NIJ + qaq * NAL + qdq[i] * NDOP
        exch[i] = del_of(pg, tge, zeff[i], pot)
    if q_imp is not None:
        qe0[1:] = qe0[1:] - np.asarray(q_imp, dtype=np.float64)[1:]
    qe0[1:] = qe0[1:] - _qpr(te, vi, ha, qlos_imp)[1:]
    return qe0, qq0, exch


def _weights(ha):
    n = ha.size
    dh1 = np.zeros(n)
    dh2 = np.zeros(n)
    if n > 2:
        dh1[1] = 2.0 * ha[1] / (2.0 * ha[1] + ha[2])
        dh2[1] = ha[2] / (2.0 * ha[1] + ha[2])
    for i in range(2, n - 1):
        dh1[i] = ha[i] / (ha[i] + ha[i + 1])
        dh2[i] = ha[i + 1] / (ha[i] + ha[i + 1])
    return dh1, dh2


def energy_step(te, ti, pne, pd, pt, ph, zeff, vi, ha, ai, ha2, gra2, dxe, dxq,
                qdg, ggen, ten, tqn, tt_ms, tay, ntay, dfmax, dfmax0, vd=None, q_imp=None,
                qlos_imp=0.0):
    """One call of ``ENERGY``, including the ``ENIT`` iteration up to ``nn > 200``.

    ``GGEN``, ``TEN`` and ``TQN`` are the values copied at the previous
    ``time_step`` (``GGEN = GGE``, ``TEN = TE0``). ``WD0 = WT0 = WH0 = 0``
    because the density step is not this routine. ``ken2 = 1``. ``ll = 1``.
    """
    te = np.array(te, dtype=np.float64, copy=True)
    ti = np.array(ti, dtype=np.float64, copy=True)
    n = te.size
    pne = np.asarray(pne, dtype=np.float64)
    zeff = np.asarray(zeff, dtype=np.float64)
    vi = np.asarray(vi, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    ai = np.asarray(ai, dtype=np.float64)
    ha2 = np.asarray(ha2, dtype=np.float64)
    dxe = np.array(dxe, dtype=np.float64, copy=True)
    dxq = np.array(dxq, dtype=np.float64, copy=True)
    qdg = np.asarray(qdg, dtype=np.float64)
    ggen = np.zeros(n) if ggen is None else np.asarray(ggen, dtype=np.float64)
    ten = te.copy() if ten is None else np.asarray(ten, dtype=np.float64)
    tqn = ti.copy() if tqn is None else np.asarray(tqn, dtype=np.float64)
    vd = np.zeros(n) if vd is None else np.asarray(vd, dtype=np.float64)
    dh1, dh2 = _weights(ha)
    fmax = float(dfmax[-1])
    fmax0 = np.sqrt(abs(float(dfmax0[-1])))
    fmax1 = np.sqrt(abs(fmax))
    kd2 = 0.0
    df = 0.0
    if int(ntay) > 2 and fmax1 != 0.0:
        kd2 = 2.0
        df = -(fmax1 - fmax0) / (fmax1 * float(tay))
    vu = np.zeros(n)
    vi1 = np.zeros(n)
    fz = np.zeros(n)
    for i in range(2, n):
        vu[i] = vi[i]
        vi1[i] = vi[i] ** (5.0 / 3.0)
        vi2 = vi[i] ** (2.0 / 3.0)
        fz[i] = 0.0 if vi2 == 0.0 else 1.0 / vi2
    alfa = 1.5
    beta = 2.5
    nn = 0
    converged = False
    while True:
        qe0, qq0, exch = electron_ion_sources(
            te, ti, pne, pd, pt, ph, zeff, qdg, vi, ha, ai, tt_ms, q_imp=q_imp,
            qlos_imp=qlos_imp,
        )
        fe = np.zeros(n)
        fq = np.zeros(n)
        for i in range(1, n - 1):
            fes = (fz[i] * ggen[i] * dh2[i] + fz[i + 1] * ggen[i + 1] * dh1[i]) * alfa / float(tay)
            fe[i] = fes * ten[i]
            fq[i] = fes * tqn[i]
        gg = np.zeros(n)
        ug = np.zeros(n)
        for i in range(2, n):
            pp = 0.5 * (
                pd[i] + pd[i - 1] + pt[i] + pt[i - 1] + ph[i] + ph[i - 1]
            )
            ug[i] = (0.5 * kd2 * ai[i] * df + vd[i]) * pp * vi[i]
            gg[i] = vi1[i] * pp
        hg = pne.copy()
        aa = np.zeros((n, 4))
        bb = np.zeros((n, 4))
        cc = np.zeros((n, 4))
        tt1 = np.zeros((n, 4))
        alf = np.zeros((n, 4))
        ff = np.zeros((n, 2))
        for I in range(3, n):
            i = I - 1
            a_s = -ug[i] / (2.0 * ha2[i]) * beta * (dh1[i] + dh2[i])
            b_s = (ug[i + 1] - ug[i]) / (2.0 * ha2[i]) * beta * (dh1[i] + dh2[i])
            c_s = ug[i + 1] / (2.0 * ha2[i]) * beta * (dh1[i] + dh2[i])
            b_s = b_s + alfa * (
                dh2[i] * fz[i] * gg[i] + dh1[i] * fz[i + 1] * gg[i + 1]
            ) / float(tay)
            # VG = -UG / PP * ken2, and ken2 = 1. WU is zero in this step.
            pp_i = 0.5 * (pd[i] + pd[i - 1] + pt[i] + pt[i - 1] + ph[i] + ph[i - 1])
            pp_n = 0.5 * (pd[i + 1] + pd[i] + pt[i + 1] + pt[i] + ph[i + 1] + ph[i])
            vg_i = 0.0 if pp_i == 0.0 else -ug[i] / pp_i
            vg_n = 0.0 if pp_n == 0.0 else -ug[i + 1] / pp_n
            a_s = a_s - hg[i - 1] / ha[i] * vg_i * dh2[i]
            c_s = c_s + hg[i + 1] / ha[i + 1] * vg_n * dh1[i]
            b_s = b_s + hg[i] / ha[i] * vg_i * dh2[i] - hg[i] / ha[i + 1] * vg_n * dh1[i]
            aa[i, 0] = a_s
            aa[i, 3] = a_s
            cc[i, 0] = c_s
            cc[i, 3] = c_s
            dels = exch[i] * vu[i] * dh2[i] + exch[i + 1] * vu[i + 1] * dh1[i]
            bb[i, 0] = b_s + dels
            bb[i, 3] = bb[i, 0]
            bb[i, 1] = -dels
            bb[i, 2] = -dels
            pg = 0.5 * (pne[i] + pne[i + 1]) * vu[i + 1]
            alf[I, 0] = -dxe[I] / ha[I] * pg
            alf[I, 3] = -dxq[I] / ha[I] * pg
            tt1[i, 0] = 1.0 / ha2[i]
            tt1[i, 3] = tt1[i, 0]
            ff[i, 0] = fe[i] + qe0[i] * vu[i] * dh2[i] + qe0[i + 1] * vu[i + 1] * dh1[i]
            ff[i, 1] = fq[i] + qq0[i] * vu[i] * dh2[i] + qq0[i + 1] * vu[i + 1] * dh1[i]
        I = 2
        i = 1
        b_s = ug[i + 1] / (2.0 * ha2[i]) * beta * (dh1[i] + dh2[i])
        c_s = b_s
        b_s = b_s + alfa * (dh2[i] * fz[i] * gg[i] + dh1[i] * fz[i + 1] * gg[i + 1]) / float(tay)
        pp_n = 0.5 * (pd[2] + pd[1] + pt[2] + pt[1] + ph[2] + ph[1])
        vg_n = 0.0 if pp_n == 0.0 else -ug[2] / pp_n
        c_s = c_s + hg[2] / ha[2] * vg_n * dh1[i]
        b_s = b_s - hg[i] / ha[2] * vg_n * dh1[i]
        aa[i, 0] = 0.0
        aa[i, 3] = 0.0
        cc[i, 0] = c_s
        cc[i, 3] = c_s
        dels = exch[i] * vu[i] * dh2[i] + exch[i + 1] * vu[i + 1] * dh1[i]
        bb[i, 0] = b_s + dels
        bb[i, 3] = bb[i, 0]
        bb[i, 1] = -dels
        bb[i, 2] = -dels
        pg = 0.5 * (pne[i] + pne[i + 1]) * vu[i + 1]
        alf[I, 0] = -dxe[I] / ha[I] * pg
        alf[I, 3] = -dxq[I] / ha[I] * pg
        tt1[i, 0] = 1.0 / ha2[i]
        tt1[i, 3] = tt1[i, 0]
        ff[i, 0] = fe[i] + qe0[i] * vu[i] * dh2[i] + qe0[i + 1] * vu[i + 1] * dh1[i]
        ff[i, 1] = fq[i] + qq0[i] * vu[i] * dh2[i] + qq0[i + 1] * vu[i + 1] * dh1[i]
        solved, _w = progpm(aa, bb, cc, tt1, alf, ff, np.array([te[-1], ti[-1]]))
        solved[:, 0] = np.where(solved[:, 0] < 2.0, 2.0, solved[:, 0])
        solved[:, 1] = np.where(solved[:, 1] < 2.0, 2.0, solved[:, 1])
        close = True
        for i in range(1, n):
            if abs(solved[i, 0] - te[i]) > EPS1 * abs(te[i]):
                close = False
            if abs(solved[i, 1] - ti[i]) > EPS1 * abs(ti[i]):
                close = False
        te[1:] = solved[1:, 0]
        ti[1:] = solved[1:, 1]
        te[0] = te[1]
        ti[0] = ti[1]
        if close:
            converged = True
            break
        nn += 1
        if nn > MAX_NN:
            break
    gg_out = np.zeros(n)
    for i in range(2, n):
        pp = 0.5 * (pd[i] + pd[i - 1] + pt[i] + pt[i - 1] + ph[i] + ph[i - 1])
        gg_out[i] = (vi[i] ** (5.0 / 3.0)) * pp
    return {
        "te": te,
        "ti": ti,
        "gge": gg_out,
        "nn": nn,
        "converged": converged,
    }


def midc_geometry(r_cm, z_cm, ha):
    """``GRA1``, ``GRA2``, ``VI``, ``S``, ``C2``, ``C3``, ``a_m``, ``r_m`` from ``MIDC``.

    ``r_cm`` and ``z_cm`` are the surface coordinates in centimetres, the unit
    of ``xpl, ypl``. The angle grid is periodic and has no duplicated endpoint.
    """
    r_cm = np.asarray(r_cm, dtype=np.float64)
    z_cm = np.asarray(z_cm, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    n, m = r_cm.shape
    gra1 = np.zeros(n)
    gra2 = np.zeros(n)
    vi = np.zeros(n)
    s = np.zeros(n)
    c2 = np.zeros(n)
    c3 = np.zeros(n)
    a_m = np.zeros(n)
    r_m = np.zeros(n)
    for i in range(1, n):
        area = vol = g1 = g2 = c2_sum = c3_sum = 0.0
        xmin, xmax = 1.0e30, -1.0e30
        h = ha[i]
        for j in range(m):
            j0 = (j - 1) % m
            u1, v1 = r_cm[i, j], z_cm[i, j]
            u2, v2 = r_cm[i - 1, j], z_cm[i - 1, j]
            u4, v4 = r_cm[i, j0], z_cm[i, j0]
            u3, v3 = r_cm[i - 1, j0], z_cm[i - 1, j0]
            xmin = min(xmin, u1)
            xmax = max(xmax, u1)
            ua = u1 - u2 + u4 - u3
            ut = u1 - u4 + u2 - u3
            va = v1 - v2 + v4 - v3
            vt = v1 - v4 + v2 - v3
            ds = 0.25 * (ua * vt - va * ut)
            uc = 0.25 * (u1 + u2 + u3 + u4)
            if abs(ds) < 1.0e-18 or abs(uc) < 1.0e-18:
                continue
            g22 = 0.25 * (ut * ut + vt * vt)
            area += ds
            vol += uc * ds
            g1 += uc * np.sqrt(g22)
            g2 += uc / ds * g22
            c2_sum += g22 / (uc * ds)
            c3_sum += ds / uc
        if h == 0.0 or vol == 0.0:
            continue
        s[i] = area / h
        vi[i] = vol / h
        c2[i] = c2_sum * h / (2.0 * np.pi)
        c3[i] = c3_sum / (h * 2.0 * np.pi)
        gra2[i] = g2 * h / vi[i]
        gra1[i] = g1 / vi[i]
        a_m[i] = 0.5 * (xmax - xmin)
        r_m[i] = 0.5 * (xmax + xmin)
    if n:
        r_m[0] = r_cm[0, 0]
        a_m[0] = a_m[1] if n > 1 else 0.0
    return {
        "gra1": gra1, "gra2": gra2, "vi": vi, "s": s, "c2": c2, "c3": c3,
        "a_m": a_m, "r_m": r_m,
    }


def tok1_of(c2, psi_1d, s, ai):
    """``tok1`` inside ``TOKK``: ``DKOF * (2*aak*ai + bbk) / s``."""
    c2 = np.asarray(c2, dtype=np.float64)
    psi_1d = np.asarray(psi_1d, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    ai = np.asarray(ai, dtype=np.float64)
    n = c2.size
    c20 = np.zeros(n)
    if n > 1:
        c20[1:] = -c2[1:] * psi_1d[1:]
    aak, bbk, _cck = interp_quadratic(c20, ai)
    tok1 = np.zeros(n)
    for i in range(1, n):
        if abs(s[i]) < 1.0e-30:
            continue
        tok1[i] = COEF * (2.0 * aak[i] * ai[i] + bbk[i]) / s[i]
    if n > 1:
        tok1[0] = tok1[1]
    return tok1


def _interp(s_src, y, s_dst):
    s_src = np.asarray(s_src, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(s_src)
    return np.interp(np.asarray(s_dst, dtype=np.float64), s_src[order], y[order])


def q_imp_of(pne, te0=None, species=None):
    """``q_imp`` after ``zrad(..., k=1)`` in ``eni_imp_H.f``.

    ``te_zrad = te0*1e-3``. ``res(1) = 0.16*Rad`` from ``AReffm`` and
    ``imp/sp{Z}.dat``. Each species adds
    ``res * pne**2 * coef * 1e6 * 6.25e-4``. A missing table adds nothing.
    ``species`` is ``(path, coef)``. No list means every ``res`` stays 0.
    """
    pne = np.asarray(pne, dtype=np.float64)
    out = np.zeros(pne.shape, dtype=np.float64)
    if te0 is None or not species:
        return out
    from cedes.transport.atomic import zrad_k1
    from pathlib import Path

    te_keV = np.asarray(te0, dtype=np.float64) * 1.0e-3
    for path, coef in species:
        if not path or not Path(path).is_file():
            continue
        res = np.asarray(zrad_k1(path, te_keV), dtype=np.float64)
        out = out + res * pne ** 2 * float(coef) * 1.0e6 * 6.25e-4
    return out


def q_imp_species(imp_dir, scenario, tt_ms):
    """Species whose charge and fraction the 15MA loop actually writes.

    Before 3.5 s ``equil`` calls ``gamma_z_read`` and ``gamma_z2_read`` only.
    ``nz_imp1`` is not assigned there, so that term is omitted.
    After 3.5 s ``equil2`` calls ``gamma_z1`` through ``gamma_z4``.
    The first term uses ``coef_imp = pnal/pne``. This step does not evolve
    ``pnal``, so that coefficient stays 0. A missing ``sp`` file is skipped.
    """
    from pathlib import Path

    if scenario is None:
        return []
    root = Path(str(imp_dir or ""))
    gamma = getattr(scenario, "gamma", {})

    def frac(name):
        if name not in gamma:
            return None
        return float(gamma[name].at(float(tt_ms)))

    def add(found, z, coef):
        if z is None or coef is None:
            return
        path = root / f"sp{int(z)}.dat"
        if path.is_file():
            found.append((str(path), float(coef)))

    found = []
    if float(tt_ms) <= 3500.0:
        add(found, 74, frac("gamma_z2"))
    else:
        add(found, 4, frac("gamma_z1"))
        add(found, 74, frac("gamma_z2"))
        add(found, 18, frac("gamma_z3"))
        add(found, getattr(scenario, "z_imp4", None), frac("gamma_z4"))
    return found


def bsq_fasp(r_cm, z_cm, ha, psi, f, rs0, um):
    """``bsq`` and ``fasp`` from the ``diter_1.f`` contour sum.

    ``M1 = M - 1`` and the poloidal index runs ``J = 2 .. M1``.
    ``b0 = f(2) * rs0 / um``. ``fasp = 0.5/sqrt(epi) * (bsq - bsqi)``
    with ``bsqi`` inverted after dividing by ``VI``.
    """
    r_cm = np.asarray(r_cm, dtype=np.float64)
    z_cm = np.asarray(z_cm, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    psi = np.asarray(psi, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    n, m = r_cm.shape
    bsq = np.zeros(n)
    fasp = np.zeros(n)
    if m < 4 or n < 2 or f.size < 2 or float(um) == 0.0 or float(rs0) == 0.0:
        return bsq, fasp
    b0 = float(f[1]) * float(rs0) / float(um)
    if b0 == 0.0:
        return bsq, fasp
    for i in range(1, n):
        acc = acc_i = vol = 0.0
        xmin, xmax = 1.0e30, -1.0e30
        for j in range(1, m - 1):
            u1, v1 = r_cm[i, j], z_cm[i, j]
            u2, v2 = r_cm[i - 1, j], z_cm[i - 1, j]
            u4, v4 = r_cm[i, j - 1], z_cm[i, j - 1]
            u3, v3 = r_cm[i - 1, j - 1], z_cm[i - 1, j - 1]
            xmin = min(xmin, u1)
            xmax = max(xmax, u1)
            ua = u1 - u2 + u4 - u3
            ut = u1 - u4 + u2 - u3
            va = v1 - v2 + v4 - v3
            vt = v1 - v4 + v2 - v3
            ds = 0.25 * (ua * vt - va * ut)
            uc = 0.25 * (u1 + u2 + u3 + u4)
            if ds == 0.0 or uc == 0.0:
                continue
            g22 = 0.25 * (ut * ut + vt * vt)
            gg = uc * ds
            bp_j = -np.sqrt(g22) / (2.0 * np.pi * gg) * psi[i] * ha[i]
            bt = f[i] * float(rs0) / uc
            acc += b0 ** 2 / (bp_j ** 2 + bt ** 2) * ds * uc
            acc_i += (bp_j ** 2 + bt ** 2) / b0 ** 2 * ds * uc
            vol += uc * ds
        if vol == 0.0:
            continue
        bsq[i] = acc / vol
        bsqi = acc_i / vol
        if bsqi == 0.0:
            continue
        bsqi = 1.0 / bsqi
        epi = 0.5 * (xmax - xmin) / (0.5 * (xmax + xmin)) if xmax + xmin != 0.0 else 0.0
        if epi <= 0.0:
            continue
        fasp[i] = 0.5 / np.sqrt(epi) * (bsq[i] - bsqi)
    return bsq, fasp


def neo_ion_dxq(te, ti, pne, pd, pt, ph, q, psi, gra1, gra2, a_m, r_m, rs0, zeff,
                bsq, fasp, bt_kG=53.0):
    """Ion neoclassical ``DXQ`` from ``eni_imp_H.f``, then ``anom_i = 1``.

    ``bsq`` and ``fasp`` are the ``diter_1.f`` contour sums. ``bp0`` is still
    ``-psi / (2*pi*rs) * gra1``, which is what ``Q_I`` uses.
    """
    te = np.asarray(te, dtype=np.float64)
    ti = np.asarray(ti, dtype=np.float64)
    pne = np.asarray(pne, dtype=np.float64)
    pd = np.asarray(pd, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64)
    ph = np.asarray(ph, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    psi = np.asarray(psi, dtype=np.float64)
    gra1 = np.asarray(gra1, dtype=np.float64)
    gra2 = np.asarray(gra2, dtype=np.float64)
    a_m = np.asarray(a_m, dtype=np.float64)
    r_m = np.asarray(r_m, dtype=np.float64)
    n = te.size
    dxq = np.zeros(n)
    qlog = 16.0
    b0 = float(bt_kG)
    for i in range(1, n):
        if r_m[i] <= 0.0:
            continue
        epi = a_m[i] / r_m[i]
        if epi <= 0.0:
            continue
        pg = 0.5 * (pne[i] + pne[i - 1])
        tgi = 0.5 * (ti[i] + ti[i - 1])
        if pg <= 0.0:
            pg = 1.0
        if tgi == 0.0:
            tgi = 1.0
        pot = (2.0 * pd[i] + 3.0 * pt[i] + ph[i]) / max(pne[i], 1.0e-12)
        if pot <= 0.0:
            continue
        vii = 7.2e6 / (np.sqrt(pot) * abs(tgi) ** 1.5) * pg * qlog / 15.0
        vti = np.sqrt(1.9 * abs(tgi) / pot) * 1.0e6
        wi = 9.57e3 * b0 / pot * 1.0e3
        if wi == 0.0 or vti == 0.0:
            continue
        ri = vti / wi
        bp0 = -psi[i] / (2.0 * np.pi * rs0) * gra1[i]
        if bp0 == 0.0:
            continue
        q_i = epi * b0 / bp0
        di = ri ** 2 * q_i ** 2 / epi ** 1.5 * vii
        vi0 = np.sqrt(2.0) * q[i] * rs0 * vii / (vti * epi ** 1.5)
        pkis = (0.66 + 1.88 * np.sqrt(epi) - 1.54 * epi) * bsq[i]
        pki = 0.66 * (
            pkis / 0.66 / (1.0 + 1.03 * np.sqrt(abs(vi0)) + 0.31 * vi0)
            + 1.77 * epi ** 1.5 * vi0 * fasp[i] / (1.0 + 0.74 * epi ** 1.5 * vi0)
        )
        dxq[i] = 1.0 * 1.5 * float(zeff) * pki * di * 1.0e-3 * gra2[i]
    return dxq


def energy_on_equilibrium(
    *,
    psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted,
    s_rho, te_rho, ti_rho, ne_rho, F_rho, q_rho,
    tay_ms, ntay, zeff, tt_ms,
    ggen_rho=None, ten_rho=None, tqn_rho=None,
    dfmax_prev=None, dm0_prev=None,
    n_d_rho=None, n_t_rho=None,
    q_species=None,
    betp=None,
):
    """Run ``ENERGY`` on the flux surfaces and return ``Te``, ``Ti`` on ``s_rho``.

    ``F`` is the SI toroidal flux function. ``f = 10 * F / R0`` so that
    ``f * rs0_cm / R_cm`` is the field in kG, which is the unit ``bt0`` uses.
    ``dm0 = 2π * ψ_SI / 1e-5``.
    """
    from cedes.cde.difmf3 import normalized_ha
    from cedes.equilibrium.surfaces import flux_surfaces

    R_s, Z_s, s_surf, _psi_n = flux_surfaces(
        psi, R, Z, float(R_A), float(Z_A), float(psi_A), float(psi_B), bool(diverted),
    )
    R_s = np.asarray(R_s, dtype=np.float64)
    Z_s = np.asarray(Z_s, dtype=np.float64)
    s_surf = np.asarray(s_surf, dtype=np.float64)
    n = s_surf.size
    ha = normalized_ha(R_s, Z_s)
    _a, ai, ha2 = radial_labels(ha)
    te = _interp(s_rho, te_rho, s_surf)
    ti = _interp(s_rho, ti_rho, s_surf)
    ne = _interp(s_rho, ne_rho, s_surf)
    q = _interp(s_rho, q_rho, s_surf)
    f_si = _interp(s_rho, F_rho, s_surf)
    r0_m = max(float(R_A), 1.0e-6)
    f = 10.0 * f_si / r0_m
    rs0 = r0_m * 100.0
    edge = 0.995 if diverted else 1.0
    psi_n = np.clip(s_surf, 0.0, 1.0) ** 2 * edge
    psval_si = float(psi_A) + psi_n * (float(psi_B) - float(psi_A))
    dm0 = 2.0 * np.pi * psval_si / PSI_TO_SI
    if dm0_prev is None or np.asarray(dm0_prev).size != n:
        dmn = dm0.copy()
    else:
        dmn = np.asarray(dm0_prev, dtype=np.float64)
    geo = midc_geometry(R_s * 100.0, Z_s * 100.0, ha)
    pfi = np.zeros(n)
    for i in range(1, n):
        pfi[i] = 2.0 * np.pi * rs0 * geo["c3"][i] * f[i]
    dfmax = np.cumsum(pfi * ha)
    dfmax[0] = 0.0
    if dfmax_prev is None or np.asarray(dfmax_prev).size != n:
        dfmax0 = dfmax.copy()
    else:
        dfmax0 = np.asarray(dfmax_prev, dtype=np.float64)
    psi_1d = np.zeros(n)
    for i in range(1, n):
        if abs(q[i]) < 1.0e-8:
            continue
        psi_1d[i] = -pfi[i] / q[i]
    tok1 = tok1_of(geo["c2"], psi_1d, geo["s"], ai)
    from cedes.cde.difmf3 import ajf_weight

    ajf, weight = ajf_weight(
        te, ne / 1.0e19, q, f, ha, dm0, dfmax, dfmax0, tay_ms, rs0, float(zeff),
        pfi, geo["a_m"], geo["r_m"],
    )
    volt = volt_inductive(dm0, dmn, tay_ms, ajf, weight)
    qdg = qdg_of(tok1, volt, geo["s"], geo["vi"])
    pne = ne / 1.0e19
    if n_d_rho is None:
        pd = pne.copy()
    else:
        pd = _interp(s_rho, n_d_rho, s_surf) / 1.0e19
    if n_t_rho is None:
        pt = np.zeros(n)
    else:
        pt = _interp(s_rho, n_t_rho, s_surf) / 1.0e19
    from cedes.transport.dina_density import dens_prog_dt, pd0_p_of, pt0_p_of

    pd, pt, pne = dens_prog_dt(pd, pt, geo["vi"], ha, pd0_p_of(tt_ms), pt0_p_of(tt_ms))
    ph = np.zeros(n)
    z = np.full(n, float(zeff))
    bsq, fasp = bsq_fasp(R_s * 100.0, Z_s * 100.0, ha, psi_1d, f, rs0, r0_m * 100.0)
    dxq_neo = neo_ion_dxq(
        te, ti, pne, pd, pt, ph, q, psi_1d, geo["gra1"], geo["gra2"],
        geo["a_m"], geo["r_m"], rs0, float(zeff), bsq, fasp,
    )
    dxe, dxq = bohm_chi(
        te, pne, q, dfmax, BT0_KG, geo["a_m"], geo["r_m"], geo["gra2"], dxq_neo,
    )
    if betp is not None and np.isfinite(betp):
        update_aux_heat(float(betp), float(tay_ms) * 1.0e-3, float(tt_ms))
    ggen = None if ggen_rho is None else _interp(s_rho, ggen_rho, s_surf)
    ten = None if ten_rho is None else _interp(s_rho, ten_rho, s_surf)
    tqn = None if tqn_rho is None else _interp(s_rho, tqn_rho, s_surf)
    stepped = energy_step(
        te, ti, pne, pd, pt, ph, z, geo["vi"], ha, ai, ha2, geo["gra2"],
        dxe, dxq, qdg, ggen, ten, tqn, tt_ms, tay_ms, ntay, dfmax, dfmax0,
        q_imp=q_imp_of(pne, te, q_species),
    )
    if float(tt_ms) > 3500.0:
        from cedes.transport.dina_zyb import mix_profiles, should_mix
        if should_mix(q, ntay):
            mixed = mix_profiles(
                q, stepped["te"], stepped["ti"], ha, ai, dm0, dfmax, geo["vi"], pd, pt,
            )
            if mixed["hit"]:
                stepped["te"] = mixed["te"]
                stepped["ti"] = mixed["ti"]
    return {
        "te": _interp(s_surf, stepped["te"], s_rho),
        "ti": _interp(s_surf, stepped["ti"], s_rho),
        "ggen": _interp(s_surf, stepped["gge"], s_rho),
        "dfmax": dfmax,
        "dm0": dm0,
        "s_surf": s_surf,
        "nn": stepped["nn"],
        "converged": stepped["converged"],
        "qdg": qdg,
        "ne": _interp(s_surf, pne, s_rho) * 1.0e19,
        "n_d": _interp(s_surf, pd, s_rho) * 1.0e19,
        "n_t": _interp(s_surf, pt, s_rho) * 1.0e19,
    }
