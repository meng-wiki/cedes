"""Current diffusion as written in ``DIFMF_3_c`` (``ddunew0.f``) and ``progb``.

The arguments use the units of that Fortran. Nothing here is converted into a
new SI conductivity. ``sig_coef = 1.2 * 2/9 * 1e-7`` is the literal assignment.
``tay_s = tay * 1e-3`` is the literal assignment. ``dm0`` is the poloidal-flux
array that routine updates (``map.f`` sets ``dm0 = 2π psval`` before it is called).

``aj0_ech`` is written only in ``ip_ech_c`` (``dina_add.f``). The 15MA ``equil``
does not call ``ip_ech``. ``aj_cd`` is declared in ``/c_ener12/`` and is not
assigned anywhere under ``src/``. ``DIFMF_3_c`` still does ``aj0 = aj0_ech + aj_cd``
and this function does the same. It does not replace either array with zero.
"""

from __future__ import annotations

import numpy as np

# ddunew0.f DIFMF_3_c, the literal coefficient.
SIG_COEF = 1.2 * 2.0 / 9.0 * 1.0e-7
# n_matlab_kav.f read_data_c. DIFMF_1 divides by this, not by SIG_COEF.
SIG0_DIFMF1 = 5.3715e3
# Same routine: coef_i = 4π/10. The tokk print in diter_1.f labels the
# current that this factor produces as kA.
COEF_I = 4.0 * np.pi / 10.0
COEF = 10.0 / (4.0 * np.pi)


def tpl_edge_kA(c2, psi) -> float:
    """``tpl_cal_c``: ``tpl = -coef * c2(n) * psi(n)``, in kA.

    ``c2`` and ``psi`` are the DIFMF arrays. The last entry is the boundary.
    """
    return -COEF * float(np.asarray(c2, dtype=np.float64)[-1]) * float(np.asarray(psi, dtype=np.float64)[-1])


def eni_sigk(te, ne_19, q, epi, zeff, rs):
    """``sigk`` from ``eni_imp_H.f`` (the factor ``DIFMF_3`` multiplies, not ``eni_ae``).

    ``qlog = 16`` is the assignment that overrides the Coulomb logarithm in that
    routine. ``ne_19`` is ``pne``: the same file later writes ``pne * 1e19``.
    ``te`` is ``te0`` as ``DIFMF_3`` receives it.
    """
    te = np.asarray(te, dtype=np.float64)
    ne = np.asarray(ne_19, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    epi = np.maximum(np.asarray(epi, dtype=np.float64), 0.0)
    zeff = np.asarray(zeff, dtype=np.float64)
    n = te.size
    sigk = np.empty(n, dtype=np.float64)
    qlog = 16.0
    for i in range(n):
        if i == 0:
            pg = ne[0]
            tge = te[0]
        else:
            pg = 0.5 * (ne[i] + ne[i - 1])
            tge = 0.5 * (te[i] + te[i - 1])
        if tge <= 0.0:
            tge = 1.0
        if pg <= 0.0:
            pg = 1.0
        e = epi[i]
        if e <= 0.0:
            sigk[i] = 0.0
            continue
        ft = 1.0 - (1.0 - e) ** 2 / (np.sqrt(1.0 - e ** 2) * (1.0 + 1.46 * np.sqrt(e)))
        enu = 0.6913 * qlog * rs * q[i] * pg / (tge ** 2 * e * np.sqrt(e))
        z = zeff[i]
        cr = 0.56 / z * (3.0 - z) / (3.0 + z)
        xsi = 0.58 + 0.2 * z
        ale = 3.4 / z * (1.13 + z) / (2.67 + z)
        sigk[i] = 0.5 * ale * (1.0 - ft / (1.0 + xsi * enu)) * (1.0 - cr / (1.0 + xsi * enu))
    return sigk


def _progb(y, a, b, c, f, alfa, beta, n):
    """``progb`` with ``i_b = 3``, in the order written in ``progonu.f``.

    The boundary values ``alfa[n-2]`` and ``beta[n-2]`` (Fortran ``n-1``) are
    copied into ``x2, x3`` before the recurrence overwrites them.
    """
    x1 = 1.0
    x2 = -alfa[n - 2]
    x3 = beta[n - 2]
    for i in range(1, n - 1):
        den = b[i] + a[i] * alfa[i - 1]
        d1 = 1.0 / den
        alfa[i] = -c[i] * d1
        beta[i] = (f[i] - a[i] * beta[i - 1]) * d1
    det = x1 * alfa[n - 2] + x2
    if abs(det) <= 1.0e-14:
        raise FloatingPointError(f"progb det={det}")
    y[n - 1] = (x3 - x1 * beta[n - 2]) / det
    for i in range(n - 2, -1, -1):
        y[i] = alfa[i] * y[i + 1] + beta[i]
    return y


def _ha2_of(ha):
    """``ndop1``: ``ai(i)=0.5*(a(i)+a(i-1))``, ``ha2(i-1)=ai(i)-ai(i-1)``, ``ha2(n)=a(n)-ai(n)``."""
    ha = np.asarray(ha, dtype=np.float64)
    n = ha.size
    a = np.cumsum(ha)
    a[0] = 0.0
    a[-1] = 1.0
    ai = np.zeros(n)
    ai[1:] = 0.5 * (a[1:] + a[:-1])
    ha2 = np.zeros(n)
    # Fortran i=3..n writes ha2(2)..ha2(n-1). Python index k is Fortran k+1.
    ha2[1:n - 1] = ai[2:n] - ai[1:n - 1]
    ha2[n - 1] = a[n - 1] - ai[n - 1]
    return ai, ha2


def _progp(a, b, c, teta, alf, fdm, zdm, udm, eps0=1.0e-8):
    """``PROGP`` with ``LL=3``, the value ``tpl_cal_c`` leaves in ``L3``.

    Arrays are 0-based. Fortran index ``i`` is Python ``i-1``. ``U(2)`` and
    ``Z(2)`` stay zero. The back-substitution stops at Fortran ``T(2)``.
    """
    n = int(a.size)
    u = np.zeros(n)
    z = np.zeros(n)
    t = np.zeros(n)
    w = np.zeros(n)
    d1 = 0.0
    for i in range(1, n - 1):
        r1 = a[i] + b[i] + c[i]
        e1 = c[i] / alf[i + 1] + teta[i]
        if abs(e1) <= eps0:
            raise FloatingPointError(f"progp E1={e1}")
        if i != 1:
            d1 = a[i] / alf[i] + teta[i]
        g1 = d1 * u[i] - r1
        den = e1 + g1 / alf[i + 1]
        if den == 0.0:
            raise FloatingPointError("progp BB")
        bb = 1.0 / den
        u[i + 1] = bb * g1
        z[i + 1] = bb * (fdm[i] + d1 * z[i])
    den_edge = u[n - 1] - udm
    if den_edge == 0.0:
        raise FloatingPointError("progp edge")
    t[n - 1] = (zdm - z[n - 1]) / den_edge
    w[n - 1] = u[n - 1] * t[n - 1] + z[n - 1]
    _progp.last_u = u
    for k in range(3, n + 1):
        i_f = n - k + 3
        ip = i_f - 1
        if alf[ip] == 0.0:
            raise FloatingPointError("progp alf")
        t[ip - 1] = t[ip] - w[ip] / alf[ip]
        w[ip - 1] = u[ip - 1] * t[ip - 1] + z[ip - 1]
    return t, w


def difmf1_edge(
    *,
    tay,
    tpl,
    rs0,
    ha,
    c2,
    c3,
    f,
    dm0,
    dmn,
    dfmax,
    dfmax0,
    te0,
    zeff,
    sigk,
    spo,
    ntay,
    next_,
    pll,
    pll0,
    tpl0,
    udd,
    ajb=None,
):
    """Edge ``ψ(n)=WDM(n)/GK(n)`` from ``DIFMF_1_c`` and the ``tpl_cal_c`` boundary.

    ``GK(i)=-C2(i)/f(i)``. ``WDM`` is the ``PROGP`` array. ``tpl_cal`` then does
    ``tpl_tor=-coef*c2(n)*psi(n)``. ``key_sig_coef`` is not set on ``equil``, so
    the ``coef_sigk=0.38`` assignment does not run.
    """
    ha = np.asarray(ha, dtype=np.float64)
    c2 = np.asarray(c2, dtype=np.float64)
    c3 = np.asarray(c3, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    dm0 = np.asarray(dm0, dtype=np.float64)
    dmn = np.asarray(dmn, dtype=np.float64)
    dfmax = np.asarray(dfmax, dtype=np.float64)
    dfmax0 = np.asarray(dfmax0, dtype=np.float64)
    te0 = np.asarray(te0, dtype=np.float64)
    zeff = np.asarray(zeff, dtype=np.float64)
    sigk = np.asarray(sigk, dtype=np.float64).copy()
    spo = np.asarray(spo, dtype=np.float64)
    n = int(ha.size)
    ai, ha2 = _ha2_of(ha)
    if ajb is None:
        ajb = np.zeros(n)
    ajb = np.asarray(ajb, dtype=np.float64).copy()
    if n > 2:
        ajb[1] = 0.5 * ajb[2]
    # ntay < 4 clears kbu; the following lines force kuv = kae = 0.
    kbu = 0.0 if int(ntay) < 4 else 1.0
    ptor = 1.0 if int(ntay) > int(next_) else 0.0
    for i in range(1, n):
        if abs(sigk[i]) <= 1.0e-3:
            sigk[i] = 1.0 / zeff[i]
    tsig = np.zeros(n)
    coef_sigk = 0.0
    for i in range(1, n):
        txx = 0.5 * (te0[i] + te0[i - 1])
        tsig[i] = txx ** 1.5 * sigk[i] / (1.0 + coef_sigk * ai[i])
    sig = np.zeros(n)
    gk = np.zeros(n)
    fz = np.zeros(n)
    vg = np.zeros(n)
    fji = np.zeros(n)
    dfma = np.zeros(n)
    pfi = np.zeros(n)
    sig0_new = 9.0 / (4.0 * np.pi * SIG0_DIFMF1) * 1.0e4
    for i in range(2, n):
        if tsig[i] == 0.0 or c3[i] == 0.0 or f[i] == 0.0:
            raise FloatingPointError("DIFMF_1 conductivity")
        sig[i] = SIG0_DIFMF1 / tsig[i] / c3[i] * f[i]
        gk[i] = -c2[i] / f[i]
        fz[i] = 1.0 / sig[i]
        pfi[i] = 2.0 * np.pi * float(rs0) * c3[i] * f[i]
        if pfi[i] == 0.0:
            raise FloatingPointError("DIFMF_1 pfi")
        fji[i] = (
            kbu * ajb[i] * 9.0e3 / (sig0_new * tsig[i] * pfi[i])
            * 2.0 * np.pi * spo[i] * float(rs0) * f[i]
        )
        dfma[i] = -ptor * (dfmax[i] - dfmax0[i]) / float(tay)
        vg[i] = fz[i] / pfi[i]
    dh1 = np.zeros(n)
    dh2 = np.zeros(n)
    den2 = 2.0 * ha[1] + ha[2]
    dh1[1] = 2.0 * ha[1] / den2
    dh2[1] = ha[2] / den2
    for i in range(2, n - 1):
        den = ha[i] + ha[i + 1]
        dh1[i] = ha[i] / den
        dh2[i] = ha[i + 1] / den
    teta = np.zeros(n)
    teta[1:] = 1.0 / ha2[1:]
    a = np.zeros(n)
    b = np.zeros(n)
    c = np.zeros(n)
    tay_f = float(tay)
    for i in range(2, n - 1):
        b[i] = (dh2[i] * fz[i] + dh1[i] * fz[i + 1]) / tay_f
        a[i] = -vg[i] * dh2[i] * dfma[i] / ha[i]
        c[i] = vg[i + 1] * dh1[i] * dfma[i] / ha[i + 1]
        b[i] = b[i] + vg[i] * dh2[i] * dfma[i] / ha[i] - vg[i + 1] * dh1[i] * dfma[i] / ha[i + 1]
    b[1] = dh1[1] * fz[2] / tay_f
    # dfma(2) is outside the assignment loop, so that increment is zero.
    fdm = np.zeros(n)
    for i in range(1, n - 1):
        fdm[i] = (fz[i] * dh2[i] + fz[i + 1] * dh1[i]) / tay_f * dmn[i]
        fdm[i] = fdm[i] + fz[i] * fji[i] * dh2[i] + fz[i + 1] * fji[i + 1] * dh1[i]
    agk = np.zeros(n)
    agk[2:] = gk[2:] / ha[2:]
    f_n = f[n - 1]
    if int(ntay) > int(next_):
        udm = 4.0 * np.pi / (10.0 * float(pll) * f_n)
        zdm = udm * (-dmn[n - 1] + float(pll0) * float(tpl0) + float(udd) * tay_f * 100.0)
    else:
        udm = 0.0
        zdm = float(tpl) * 4.0 * np.pi / (10.0 * f_n)
    dm_solved, wdm = _progp(a, b, c, teta, agk, fdm, zdm, udm)
    u_edge = float(getattr(_progp, "last_u", np.zeros(n))[n - 1])
    # The copy in DIFMF_1 starts at i=2. dm0(1) stays the value map_ps stored.
    dm = np.array(dm0, copy=True)
    dm[1:] = dm_solved[1:]
    psi_n = wdm[n - 1] / gk[n - 1]
    tpl_kA = -COEF * c2[n - 1] * psi_n
    return {
        "psi_n": float(psi_n),
        "wdm_n": float(wdm[n - 1]),
        "gk_n": float(gk[n - 1]),
        "tpl_kA": float(tpl_kA),
        "udm": float(udm),
        "zdm": float(zdm),
        "u_edge": float(u_edge),
        "dm": dm,
    }


def difmf3(
    *,
    tay,
    tpl,
    um,
    rs0,
    ha,
    c2,
    spo,
    vi,
    dm0,
    dmn,
    pfi,
    dfmax,
    dfmax0,
    f,
    q,
    te0,
    zeff,
    sigk,
    aj0_ech,
    aj_cd,
    ajb,
    ntay,
    next_,
    pll,
    pll0,
    tpl0,
    udd,
    ktor1=0.0,
):
    """One ``DIFMF_3_c`` step. Returns the updated ``dm0`` and the diagnostics it writes.

    ``ktor1`` is an argument because the routine assigns ``ktor1 = 0`` only in
    the ``ntay <= 1`` branch and does not assign it when ``ntay > 1``. The only
    value that subroutine writes is 0.
    """
    te0 = np.asarray(te0, dtype=np.float64).copy()
    sigk = np.asarray(sigk, dtype=np.float64).copy()
    zeff = np.asarray(zeff, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    c2 = np.asarray(c2, dtype=np.float64)
    spo = np.asarray(spo, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    pfi = np.asarray(pfi, dtype=np.float64)
    dfmax = np.asarray(dfmax, dtype=np.float64)
    dfmax0 = np.asarray(dfmax0, dtype=np.float64)
    dmn = np.asarray(dmn, dtype=np.float64).copy()
    dm0_in = np.asarray(dm0, dtype=np.float64).copy()
    q = np.asarray(q, dtype=np.float64)
    aj0_ech = np.asarray(aj0_ech, dtype=np.float64)
    aj_cd = np.asarray(aj_cd, dtype=np.float64)
    ajb = np.asarray(ajb, dtype=np.float64)
    n = int(te0.size)
    n1 = n - 1
    tay_s = tay * 1.0e-3
    if ntay > 1:
        kuv = 1.0
    else:
        kuv = 0.0
        ktor1 = 0.0
    kbu = 0.0
    aj0 = aj0_ech + aj_cd
    aj0_help = kbu * ajb + kuv * aj0
    # i_old is set to 1 in the source, so this branch is not taken.
    # The toroidal-flux term is on when ntay > 1.
    n_pol = 1.0 if ntay > 1 else 0.0
    p_turb = 1.0
    sigk[0] = sigk[1]
    for i in range(n):
        if abs(sigk[i]) <= 1.0e-3:
            sigk[i] = 1.0 / zeff[i]
    dh1 = np.zeros(n)
    dh2 = np.zeros(n)
    teta = np.zeros(n)
    dh1[0] = 0.5
    dh2[0] = 0.5
    for i in range(1, n1):
        dh1[i] = ha[i] / (ha[i] + ha[i + 1])
        dh2[i] = ha[i + 1] / (ha[i] + ha[i + 1])
        teta[i] = 2.0 / (ha[i] + ha[i + 1])
    sig0 = np.zeros(n)
    for i in range(n1):
        txx = te0[i] * p_turb
        sig0[i] = SIG_COEF * txx ** 1.5 * (dh1[i] * sigk[i + 1] + dh2[i] * sigk[i])
    fi_dot = n_pol * (dfmax - dfmax0) / tay_s
    alfa1 = sig0.copy()
    alfa2 = np.zeros(n)
    alfa3 = np.zeros(n)
    gk = np.zeros(n)
    fj = np.zeros(n)
    for i in range(1, n):
        alfa3[i] = 1.0 / (f[i] ** 2 * rs0)
        alfa2[i] = pfi[i] * alfa3[i]
        gk[i] = -c2[i] / f[i]
        fj[i] = COEF_I * aj0_help[i] * spo[i] * f[i] * rs0
    a = np.zeros(n)
    b = np.zeros(n)
    c = np.zeros(n)
    fm = np.zeros(n)
    for i in range(1, n1):
        a[i] = (1.0 - ktor1) * fi_dot[i] * alfa1[i] * dh2[i] * alfa3[i] / ha[i] + teta[i] * gk[i] / ha[i]
        c[i] = (
            -(1.0 - ktor1) * fi_dot[i] * alfa1[i] * dh1[i] * alfa3[i + 1] / ha[i + 1]
            + teta[i] * gk[i + 1] / ha[i + 1]
        )
        b[i] = (
            -(1.0 - ktor1) * fi_dot[i] * alfa1[i] * dh2[i] * alfa3[i] / ha[i]
            - teta[i] * gk[i] / ha[i]
            + (1.0 - ktor1) * fi_dot[i] * alfa1[i] * dh1[i] * alfa3[i + 1] / ha[i + 1]
            - teta[i] * gk[i + 1] / ha[i + 1]
        )
        xx = alfa1[i] * (dh2[i] * alfa2[i] + dh1[i] * alfa2[i + 1])
        b[i] = b[i] + xx / tay_s
        fdm = dh2[i] * fj[i] * alfa3[i] + dh1[i] * fj[i + 1] * alfa3[i + 1]
        right = (
            ktor1 * fi_dot[i] * alfa1[i] * dh2[i] * alfa3[i] / ha[i] * (dm0_in[i] - dm0_in[i - 1])
            + ktor1 * fi_dot[i] * alfa1[i] * dh1[i] * alfa3[i + 1] / ha[i + 1] * (dm0_in[i + 1] - dm0_in[i])
        )
        fm[i] = dmn[i] * xx / tay_s + fdm + right
    # Axis: x1*dm0(1) + x2*dm0(2) = x3. Fortran indices, stored at python 0.
    al_cur = 1.0
    x1 = sig0[0] / (tay_s * um) + al_cur * c2[1] / (0.25 * spo[1] * ha[1] ** 2)
    x2 = -al_cur * c2[1] / (0.25 * spo[1] * ha[1] ** 2)
    x3 = dmn[0] * sig0[0] / (tay_s * um) + COEF_I * aj0_help[1]
    alfa = np.zeros(n)
    beta = np.zeros(n)
    alfa[0] = -x2 / x1
    beta[0] = x3 / x1
    if ntay <= next_:
        alfa[n - 2] = 1.0
        beta[n - 2] = 4.0 * np.pi / 10.0 * tpl * ha[n - 1] / c2[n - 1]
    else:
        x1b = pll * 10.0 * c2[n - 1] / (4.0 * np.pi * ha[n - 1])
        alfa[n - 2] = (1.0 + x1b) / x1b
        beta[n - 2] = (-dmn[n - 1] + udd * tay * 100.0 + pll0 * tpl0) / x1b
    y = np.zeros(n)
    _progb(y, a, b, c, fm, alfa, beta, n)
    psi = np.zeros(n)
    q_out = np.zeros(n)
    for i in range(1, n):
        psi[i] = (y[i] - y[i - 1]) / ha[i]
        q_out[i] = -pfi[i] / psi[i]
    q_out[0] = q_out[1]
    volt = np.zeros(n)
    for i in range(1, n):
        d_pl = -(y[i] - dmn[i]) / (tay * 100.0)
        d_mn = -(y[i - 1] - dmn[i - 1]) / (tay * 100.0)
        f_pl = -(dfmax[i] - dfmax0[i]) / (tay * 100.0)
        f_mn = -(dfmax[i - 1] - dfmax0[i - 1]) / (tay * 100.0)
        volt[i] = 0.5 * (d_pl + d_mn) + n_pol * 0.5 * (f_pl + f_mn) / q_out[i]
    volt[0] = volt[1]
    return {
        "dm0": y,
        "psi": psi,
        "q": q_out,
        "volt": volt,
        "sig0": sig0,
        "sigk": sigk,
        "aj0": aj0,
        "aj0_help": aj0_help,
        "kbu": kbu,
        "kuv": kuv,
        "fi_dot": fi_dot,
    }


def midc_shells(r_s, z_s, ha):
    """``C2``, ``C3``, ``spo``, ``vi`` from the quadrilateral sums in ``MIDC`` (``diter_1.f``).

    ``r_s, z_s`` are the surface coordinates in the same length unit as ``xpl, ypl``.
    ``ha`` is the normalized radial spacing ``MIDC`` divides by. The periodic angle
    grid has no duplicated endpoint, so every cell is kept; the Fortran loop drops
    the duplicated first and last angle.
    """
    r_s = np.asarray(r_s, dtype=np.float64)
    z_s = np.asarray(z_s, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    n, m = r_s.shape
    c2 = np.zeros(n)
    c3 = np.zeros(n)
    spo = np.zeros(n)
    vi = np.zeros(n)
    for i in range(1, n):
        area = 0.0
        vol = 0.0
        c2_sum = 0.0
        c3_sum = 0.0
        for j in range(m):
            j0 = (j - 1) % m
            u1, v1 = r_s[i, j], z_s[i, j]
            u2, v2 = r_s[i - 1, j], z_s[i - 1, j]
            u4, v4 = r_s[i, j0], z_s[i, j0]
            u3, v3 = r_s[i - 1, j0], z_s[i - 1, j0]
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
            c2_sum += g22 / (uc * ds)
            c3_sum += ds / uc
        h = ha[i]
        spo[i] = area / h
        vi[i] = vol / h
        c2[i] = c2_sum * h / (2.0 * np.pi)
        c3[i] = c3_sum / (h * 2.0 * np.pi)
    return c2, c3, spo, vi


def normalized_ha(r_s, z_s):
    """Normalized minor-radius spacing. ``ndop`` ends with ``a`` from 0 to 1 and ``sum(ha) = 1``."""
    r_s = np.asarray(r_s, dtype=np.float64)
    z_s = np.asarray(z_s, dtype=np.float64)
    width = 0.5 * (r_s.max(axis=1) - r_s.min(axis=1))
    width = np.maximum.accumulate(width)
    edge = max(float(width[-1]), 1.0e-12)
    a = width / edge
    a[0] = 0.0
    a[-1] = 1.0
    ha = np.zeros_like(a)
    ha[1:] = np.diff(a)
    ha[1:] = np.maximum(ha[1:], 1.0e-8)
    return ha


def psval_of(psi_a, psi_b, s, diverted):
    """Poloidal stream function on the surface label. ``map.f`` then sets ``dm0 = 2π psval``."""
    s = np.asarray(s, dtype=np.float64)
    edge = 0.995 if diverted else 1.0
    psi_n = np.clip(s, 0.0, 1.0) ** 2 * edge
    return psi_a + psi_n * (psi_b - psi_a)


def dm0_from_psval(psval):
    """``map.f``: ``dm0(i) = 2π psval(i)``."""
    return 2.0 * np.pi * np.asarray(psval, dtype=np.float64)


def _interp(s_src, y, s_dst):
    s_src = np.asarray(s_src, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(s_src)
    return np.interp(np.asarray(s_dst, dtype=np.float64), s_src[order], y[order])


def ajf_weight(te, ne19, q, f, ha, dm0, dfmax, dfmax0, tay_ms, rs0, zeff, pfi, a_m, r_m):
    """``ajf`` and the geometric ``weight`` in ``DIFMF_3``.

    ``fi_dot = n_pol * (dfmax - dfmax0) / tay_s`` with ``n_pol = 1`` once
    ``tay`` is a real step. ``alfa3 = 1 / (f**2 * rs0)``, ``alfa1 = sig0``.
    ``weight = dh2*alfa2 + dh1*alfa2_next`` is what cancels in
    ``volt = -(aje + ajf) / 100 / weight`` when ``ajf`` is zero.
    """
    te = np.asarray(te, dtype=np.float64)
    ne19 = np.asarray(ne19, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    dm0 = np.asarray(dm0, dtype=np.float64)
    dfmax = np.asarray(dfmax, dtype=np.float64)
    dfmax0 = np.asarray(dfmax0, dtype=np.float64)
    pfi = np.asarray(pfi, dtype=np.float64)
    a_m = np.asarray(a_m, dtype=np.float64)
    r_m = np.asarray(r_m, dtype=np.float64)
    n = te.size
    ajf = np.zeros(n)
    weight = np.ones(n)
    if n < 3 or float(tay_ms) == 0.0:
        return ajf, weight
    tay_s = float(tay_ms) * 1.0e-3
    n1 = n - 1
    epi = np.ones(n)
    for i in range(n):
        if r_m[i] > 0.0:
            epi[i] = a_m[i] / r_m[i]
    zarr = np.full(n, float(zeff) if np.ndim(zeff) == 0 else float(np.asarray(zeff).reshape(-1)[0]))
    sigk = eni_sigk(te, ne19, q, epi, zarr, rs0)
    if n > 1:
        sigk[0] = sigk[1]
    z = float(zarr[0])
    for i in range(n):
        if abs(sigk[i]) <= 1.0e-3:
            sigk[i] = 1.0 / max(z, 1.0e-6)
    dh1 = np.zeros(n)
    dh2 = np.zeros(n)
    dh1[0] = dh2[0] = 0.5
    for i in range(1, n1):
        den = ha[i] + ha[i + 1]
        if den == 0.0:
            continue
        dh1[i] = ha[i] / den
        dh2[i] = ha[i + 1] / den
    sig0 = np.zeros(n)
    for i in range(n1):
        sig0[i] = SIG_COEF * te[i] ** 1.5 * (dh1[i] * sigk[min(i + 1, n1)] + dh2[i] * sigk[i])
    fi_dot = (dfmax - dfmax0) / tay_s
    alfa3 = np.zeros(n)
    alfa2 = np.zeros(n)
    for i in range(1, n):
        if f[i] == 0.0:
            continue
        alfa3[i] = 1.0 / (f[i] ** 2 * rs0)
        alfa2[i] = pfi[i] * alfa3[i]
    for i in range(1, n1):
        if ha[i] == 0.0 or ha[i + 1] == 0.0:
            continue
        ajf[i] = -fi_dot[i] * sig0[i] * (
            dh1[i] * alfa3[i + 1] * (dm0[i + 1] - dm0[i]) / ha[i + 1]
            + dh2[i] * alfa3[i] * (dm0[i] - dm0[i - 1]) / ha[i]
        )
        weight[i] = dh2[i] * alfa2[i] + dh1[i] * alfa2[i + 1]
    return ajf, weight


def _boxda(psi, r_axis, z_axis, r, z):
    """``boxda`` value at one point. ``pl_integ`` samples ``pspl`` and ``psext`` with this.

    The array is ``ψ(R, Z)``. Fortran stores the same field R-fast after the
    transpose in ``pl_integ``, and ``boxda`` builds the bicubic from centred
    differences of the four cell corners. A stencil that leaves the grid
    returns NaN; the boundary mean skips that point.
    """
    dR = float(r_axis[1] - r_axis[0])
    dZ = float(z_axis[1] - z_axis[0])
    if dR == 0.0 or dZ == 0.0:
        return float("nan")
    # 1 + (x-x1)/dx, the Fortran 1-based cell index, then the lower corner.
    ival = int((1.0 + 1.0e-14) * (1.0 + (float(r) - float(r_axis[0])) / dR))
    jval = int((1.0 + 1.0e-14) * (1.0 + (float(z) - float(z_axis[0])) / dZ))
    i0 = ival - 1
    j0 = jval - 1
    nr = int(r_axis.size)
    nz = int(z_axis.size)
    if i0 < 1 or i0 > nr - 3 or j0 < 1 or j0 > nz - 3:
        return float("nan")
    xp = (float(r) - float(r_axis[i0])) / dR
    zp = (float(z) - float(z_axis[j0])) / dZ
    # Corners in Fortran order: (i,j), (i,j+1), (i+1,j), (i+1,j+1).
    corners = ((0, 0), (0, 1), (1, 0), (1, 1))
    vat = np.zeros((4, 4))
    for ii, (di, dj) in enumerate(corners):
        ic = i0 + di
        jc = j0 + dj
        vat[0, ii] = psi[ic, jc] - psi[i0, j0]
        vat[1, ii] = 0.5 * (psi[ic + 1, jc] - psi[ic - 1, jc])
        vat[2, ii] = 0.5 * (psi[ic, jc + 1] - psi[ic, jc - 1])
        vat[3, ii] = 0.25 * (
            psi[ic + 1, jc + 1] - psi[ic - 1, jc + 1]
            - psi[ic + 1, jc - 1] + psi[ic - 1, jc - 1]
        )
    fmat = np.zeros((4, 4))
    fmat[1, 0] = vat[1, 0]
    fmat[0, 1] = vat[2, 0]
    fmat[1, 1] = vat[3, 0]
    fmat[0, 2] = 3.0 * vat[0, 1] - 2.0 * fmat[0, 1] - vat[2, 1]
    fmat[0, 3] = vat[2, 1] + fmat[0, 1] - 2.0 * vat[0, 1]
    fmat[1, 2] = 3.0 * vat[1, 1] - 3.0 * fmat[1, 0] - vat[3, 1] - 2.0 * fmat[1, 1]
    fmat[1, 3] = vat[3, 1] + 2.0 * fmat[1, 0] - 2.0 * vat[1, 1] + fmat[1, 1]
    fmat[2, 0] = 3.0 * vat[0, 2] - 2.0 * fmat[1, 0] - vat[1, 2]
    fmat[3, 0] = vat[1, 2] + fmat[1, 0] - 2.0 * vat[0, 2]
    fmat[2, 1] = 3.0 * vat[2, 2] - 3.0 * fmat[0, 1] - vat[3, 2] - 2.0 * fmat[1, 1]
    fmat[3, 1] = vat[3, 2] + 2.0 * fmat[0, 1] - 2.0 * vat[2, 2] + fmat[1, 1]
    rhs1 = vat[0, 3] - vat[0, 2] - vat[2, 2] - (fmat[0, 2] + fmat[1, 2] + fmat[0, 3] + fmat[1, 3])
    rhs2 = vat[1, 3] - vat[1, 2] - vat[3, 2] - (fmat[1, 2] + fmat[1, 3])
    rhs3 = vat[2, 3] - vat[2, 2] - 2.0 * (fmat[0, 2] + fmat[1, 2]) - 3.0 * (fmat[0, 3] + fmat[1, 3])
    rhs4 = vat[3, 3] - vat[3, 2] - 2.0 * fmat[1, 2] - 3.0 * fmat[1, 3]
    fmat[2, 2] = 9.0 * rhs1 - 3.0 * rhs2 - 3.0 * rhs3 + rhs4
    fmat[3, 2] = -6.0 * rhs1 + 3.0 * rhs2 + 2.0 * rhs3 - rhs4
    fmat[2, 3] = -6.0 * rhs1 + 2.0 * rhs2 + 3.0 * rhs3 - rhs4
    fmat[3, 3] = 4.0 * rhs1 - 2.0 * rhs2 - 2.0 * rhs3 + rhs4
    acc = 0.0
    for k in range(4):
        for ell in range(4):
            acc += (xp ** k) * (zp ** ell) * fmat[k, ell]
    return float(acc + psi[i0, j0])


def _boundary_mean(psi_si, R, Z, bound_R, bound_Z):
    """Mean of a flux on the boundary, in the units ``write_eqdsk`` undoes with ``1e-5``.

    ``pl_integ`` starts at ``j = 2`` and samples with ``boxda``.
    """
    psi = np.asarray(psi_si, dtype=np.float64) / 1.0e-5
    r_axis = np.asarray(R, dtype=np.float64).reshape(-1)
    z_axis = np.asarray(Z, dtype=np.float64).reshape(-1)
    br = np.asarray(bound_R, dtype=np.float64).reshape(-1)
    bz = np.asarray(bound_Z, dtype=np.float64).reshape(-1)
    if br.size < 2 or psi.ndim != 2 or r_axis.size != psi.shape[0] or z_axis.size != psi.shape[1]:
        return None
    samples = [_boxda(psi, r_axis, z_axis, float(r), float(z)) for r, z in zip(br[1:], bz[1:])]
    samples = [s for s in samples if np.isfinite(s)]
    if not samples:
        return None
    return float(np.mean(samples))


def pll_of_boundary(psi_pl_si, R, Z, bound_R, bound_Z, tpl_kA):
    """``pl_integ``: average ``pspl`` on the boundary, then ``pll = fpl * 2π / tpl``.

    ``pll_new`` is commented out at the equilibrium call.
    """
    tpl = float(tpl_kA)
    if not np.isfinite(tpl) or abs(tpl) < 1.0e-12:
        return None
    mean = _boundary_mean(psi_pl_si, R, Z, bound_R, bound_Z)
    if mean is None:
        return None
    return float(mean * 2.0 * np.pi / tpl)


def fdd_of_boundary(psi_ext_si, R, Z, bound_R, bound_Z):
    """``pl_integ``'s second pass: ``fdd = 2π`` times the mean of ``psext`` on the boundary."""
    mean = _boundary_mean(psi_ext_si, R, Z, bound_R, bound_Z)
    if mean is None:
        return None
    return float(mean * 2.0 * np.pi)


def _bilinear(psi, r_axis, z_axis, r, z):
    i = int(np.searchsorted(r_axis, r) - 1)
    j = int(np.searchsorted(z_axis, z) - 1)
    i = min(max(i, 0), r_axis.size - 2)
    j = min(max(j, 0), z_axis.size - 2)
    dr = r_axis[i + 1] - r_axis[i]
    dz = z_axis[j + 1] - z_axis[j]
    tr = 0.0 if dr == 0.0 else (r - r_axis[i]) / dr
    tz = 0.0 if dz == 0.0 else (z - z_axis[j]) / dz
    tr = min(max(tr, 0.0), 1.0)
    tz = min(max(tz, 0.0), 1.0)
    v00 = psi[i, j]
    v10 = psi[i + 1, j]
    v01 = psi[i, j + 1]
    v11 = psi[i + 1, j + 1]
    return (1.0 - tr) * (1.0 - tz) * v00 + tr * (1.0 - tz) * v10 + (1.0 - tr) * tz * v01 + tr * tz * v11


def _nested_contour(r_edge, z_edge, r_a, z_a, s):
    """Surfaces of one closed contour, scaled from the axis by the surface label."""
    r_edge = np.asarray(r_edge, dtype=np.float64).ravel()
    z_edge = np.asarray(z_edge, dtype=np.float64).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    frac = np.clip(s, 0.0, 1.0)
    R_s = float(r_a) + frac[:, None] * (r_edge - float(r_a))[None, :]
    Z_s = float(z_a) + frac[:, None] * (z_edge - float(z_a))[None, :]
    R_s[0] = float(r_a)
    Z_s[0] = float(z_a)
    return R_s, Z_s


def evolve_dina(
    *,
    psi, R, Z, R_A, Z_A, psi_A, psi_B, diverted,
    s_rho, rho_s, F_rho, Te_rho, ne_rho, q_rho, eps_rho,
    zeff, sign, dt_ms, ip_A, ntay,
    aj0_ech, aj_cd,
    dm0_prev=None, dfmax_prev=None,
    pll=None, pll0=0.0, tpl0=0.0,     udd=0.0, next_=1,
    bound_R=None, bound_Z=None,
):
    """Run ``DIFMF_3`` on the flux surfaces and return ``u = -sign * psval`` on ``s_rho``.

    ``tpl`` is ``ip_A / 1e3``. ``diter_1.f`` prints that current as kA.
    ``udd = 0`` is the initialization in ``n_matlab_kav.f``; the later write of
    ``udd`` inside ``DIFMF_3`` is commented out. ``ntay <= next`` still uses the
    edge current ``tpl``. After that, ``ndop1`` sets ``pll0 = pll`` and
    ``tpl0 = tpl`` and the edge uses the ``pll`` coefficients.
    """
    from cedes.equilibrium.profiles import N_S
    from cedes.equilibrium.surfaces import flux_surfaces

    if bound_R is not None and np.asarray(bound_R).size >= 8:
        # The ψ_A, ψ_B ray trace lands on the grid edge when those two values
        # are close. The shells are the iso-ψ polyline, scaled from the axis.
        s_surf = np.linspace(0.0, 1.0, N_S)
        R_s, Z_s = _nested_contour(bound_R, bound_Z, float(R_A), float(Z_A), s_surf)
    else:
        R_s, Z_s, s_surf, _psi_n = flux_surfaces(
            psi, R, Z, float(R_A), float(Z_A), float(psi_A), float(psi_B), bool(diverted),
        )
        R_s = np.asarray(R_s, dtype=np.float64)
        Z_s = np.asarray(Z_s, dtype=np.float64)
        s_surf = np.asarray(s_surf, dtype=np.float64)
    n = s_surf.size
    ha = normalized_ha(R_s, Z_s)
    c2, c3, spo, vi = midc_shells(R_s, Z_s, ha)
    if n > 2 and (not np.isfinite(spo[1]) or abs(float(spo[1])) < 1.0e-18):
        # The iso-psi rays crossed, so the first shell has no area. Nest the
        # same boundary contour from the axis; that is the column DIFMF integrates.
        R_s, Z_s = _nested_contour(R_s[-1], Z_s[-1], float(R_A), float(Z_A), s_surf)
        ha = normalized_ha(R_s, Z_s)
        c2, c3, spo, vi = midc_shells(R_s, Z_s, ha)
    f = _interp(s_rho, F_rho, s_surf)
    f = np.where(np.abs(f) < 1.0e-8, np.sign(f[np.argmax(np.abs(f))]) * 1.0e-8, f)
    pfi = 2.0 * np.pi * float(R_A) * c3 * f
    dfmax = np.cumsum(pfi * ha)
    dfmax[0] = 0.0
    prev_f = None if dfmax_prev is None else np.asarray(dfmax_prev, dtype=np.float64)
    if prev_f is None or prev_f.size != n or float(np.max(np.abs(prev_f))) == 0.0:
        dfmax0 = dfmax.copy()
    else:
        dfmax0 = prev_f
    psval = psval_of(float(psi_A), float(psi_B), s_surf, bool(diverted))
    # map.f stores dm0 = 2π psval in the units write_eqdsk undoes with 1e-5.
    # pll*tpl and fdd are already in those units. An SI dm0 leaves -dmn too
    # small to cancel pll0*tpl0, and tpl then follows pll0/pll.
    dm0 = dm0_from_psval(psval) / 1.0e-5
    # time_step copies DMN = DM0 after map_ps. The first free-boundary equil
    # returns before map_ps, so the first tpl_cal still sees the zero common
    # block. Substituting this surface makes -DMN(n) + pll0*tpl0 the external
    # flux and the edge current leaves tpl.
    prev_dm = None if dm0_prev is None else np.asarray(dm0_prev, dtype=np.float64)
    if (
        prev_dm is None or prev_dm.size != n or not np.any(np.isfinite(prev_dm))
        or float(np.max(np.abs(prev_dm))) == 0.0
    ):
        dmn = np.zeros(n, dtype=np.float64)
    else:
        dmn = prev_dm / 1.0e-5
    te = _interp(s_rho, Te_rho, s_surf)
    ne = _interp(s_rho, ne_rho, s_surf)
    q = _interp(s_rho, q_rho, s_surf)
    epi = np.clip(_interp(s_rho, eps_rho, s_surf), 0.0, 0.999)
    z = np.full(n, float(zeff))
    sigk = eni_sigk(te, ne / 1.0e19, q, epi, z, float(R_A))
    if aj0_ech is None or aj_cd is None:
        raise ValueError("DIFMF_3 adds aj0_ech and aj_cd; pass the arrays held by the caller")
    aj0_ech = _interp(s_rho, aj0_ech, s_surf) if np.size(aj0_ech) != n else np.asarray(aj0_ech, dtype=np.float64)
    aj_cd = _interp(s_rho, aj_cd, s_surf) if np.size(aj_cd) != n else np.asarray(aj_cd, dtype=np.float64)
    tpl = float(ip_A) / 1.0e3
    use_next = int(next_)
    use_pll = 0.0 if pll is None else float(pll)
    if pll is None:
        use_next = max(int(ntay), int(next_))
    out = difmf3(
        tay=float(dt_ms), tpl=tpl, um=float(R_A), rs0=float(R_A),
        ha=ha, c2=c2, spo=spo, vi=vi, dm0=dm0, dmn=dmn, pfi=pfi,
        dfmax=dfmax, dfmax0=dfmax0, f=f, q=q, te0=te, zeff=z, sigk=sigk,
        aj0_ech=aj0_ech, aj_cd=aj_cd, ajb=np.zeros(n),
        ntay=int(ntay), next_=use_next, pll=use_pll, pll0=float(pll0),
        tpl0=float(tpl0), udd=float(udd),
    )
    # tpl_cal calls DIFMF_1, then tpl_tor = -coef*c2(n)*psi(n) with
    # psi(n) = WDM(n)/GK(n). The DIFMF_3 difference (dm0(n)-dm0(n-1))/ha(n)
    # is not that edge.
    edge = difmf1_edge(
        tay=float(dt_ms), tpl=tpl, rs0=float(R_A),
        ha=ha, c2=c2, c3=c3, f=f, spo=spo,
        dm0=dm0, dmn=dmn, dfmax=dfmax, dfmax0=dfmax0,
        te0=te, zeff=z, sigk=sigk,
        ntay=int(ntay), next_=use_next, pll=use_pll, pll0=float(pll0),
        tpl0=float(tpl0), udd=float(udd),
    )
    out["tpl_kA"] = float(edge["tpl_kA"])
    out["psi_edge"] = float(edge["psi_n"])
    out["udm"] = float(edge["udm"])
    out["u_edge"] = float(edge["u_edge"])
    # DIFMF_1 writes dm0 from the same PROGP pass as WDM. That array, not the
    # DIFMF_3 difference, is what time_step copies into DMN and what the next
    # surfaces read. Stored dm0 stays SI.
    out["dm0"] = np.asarray(edge["dm"], dtype=np.float64) * 1.0e-5
    out["psi"] = out["psi"] * 1.0e-5
    psval_new = out["dm0"] / (2.0 * np.pi)
    u_s = -float(sign) * psval_new
    u_rho = _interp(s_surf, u_s, s_rho)
    out["u_rho"] = u_rho
    out["dfmax"] = dfmax
    out["s_surf"] = s_surf
    out["c2"] = c2
    out["pll"] = None if pll is None else float(pll)
    return out
