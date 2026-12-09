"""Numeric body of ``DIFMF_1`` after the preamble (``pfi``, the first ``psi``/``q``).

``txx ** 1.5`` is a numpy scalar power, so it is libm ``pow`` via ``_cpow``.
The two ``inter_h0`` calls and ``tok2`` stay in Python: they use numpy-scalar
``** 2``, which is also ``pow`` and is already bitwise there.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from cedes.dmod._nb import _cpow


@nb.njit
def _progp(n, A, B, C, TT1, ALF, T, F, zn, un, eps0, ll, W):
    """``PROGP``. Returns 1 when DINA would raise ``E1 MALO``."""
    U = np.zeros(n + 2)
    Z = np.zeros(n + 2)
    d1 = 0.0
    for i in range(2, n):
        r1 = A[i] + B[i] + C[i]
        e1 = C[i] / ALF[i + 1] + TT1[i]
        if not abs(e1) > eps0:
            return 1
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
    return 0


@nb.njit
def difmf_numeric(
    n, pi, rs0, tay, sig0, coef_sigk, ptor, kbu, kuv, kae,
    udm, zdm, l3, eps0,
    psi, pfi, dm0, dmn, dfmax, dfmax0, q, fx, ajb, sigk, aj0, ajae,
    te0, c2, c3, spo, ai, ha2, ha, zeff, volt, sig, aje, ajf, c20,
):
    """Mutates the 1-based arrays. Returns sums plus the three scalars ``tok2`` needs, and an error flag."""
    n2 = n - 1
    sig0_new = 9.0 / (4.0 * pi * sig0) * 1.0e4
    f = np.zeros(n + 2)
    tsig = np.zeros(n + 2)
    for i in range(2, n + 1):
        f[i] = fx[i]
        txx = 0.5 * (te0[i] + te0[i - 1])
        if abs(sigk[i]) <= 1.0e-3:
            sigk[i] = 1.0 / zeff[i]
        tsig[i] = _cpow(txx, 1.5) * sigk[i] / (1.0 + coef_sigk * ai[i])

    vg = np.zeros(n + 2)
    ug = np.zeros(n + 2)
    hg = np.zeros(n + 2)
    gg = np.zeros(n + 2)
    fz = np.zeros(n + 2)
    fji = np.zeros(n + 2)
    teta = np.zeros(n + 2)
    gk = np.zeros(n + 2)
    dfma = np.zeros(n + 2)
    dh1 = np.zeros(n + 2)
    dh2 = np.zeros(n + 2)
    hg[2] = 1.0
    gg[2] = 1.0
    sig[2] = 0.0
    teta[2] = 1.0 / ha2[2]
    dh1[2] = 2.0 * ha[2] / (2.0 * ha[2] + ha[3])
    dh2[2] = ha[3] / (2.0 * ha[2] + ha[3])
    for i in range(3, n2 + 1):
        dh1[i] = ha[i] / (ha[i] + ha[i + 1])
        dh2[i] = ha[i + 1] / (ha[i] + ha[i + 1])
    for i in range(3, n + 1):
        sig[i] = sig0 / tsig[i] / c3[i] * f[i]
        gk[i] = -c2[i] / f[i]
        gg[i] = 1.0
        hg[i] = 1.0
        fz[i] = 1.0 / sig[i]
        teta[i] = 1.0 / ha2[i]
        acc = (kuv * aj0[i] + kbu * ajb[i] + kae * ajae[i]) * 9.0e3
        den = sig0_new * tsig[i] * pfi[i]
        fji[i] = acc / den * 2.0 * pi * spo[i] * rs0 * f[i]
        dfma[i] = -ptor * (dfmax[i] - dfmax0[i]) / tay
        vg[i] = 1.0 / pfi[i] * fz[i]

    A = np.zeros(n + 2)
    B = np.zeros(n + 2)
    C = np.zeros(n + 2)
    alfa = 1.0
    beta = 0.0
    for i in range(3, n2 + 1):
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
    for i in range(3, n + 1):
        agk[i] = gk[i] / ha[i]
    fdm = np.zeros(n + 2)
    for i in range(2, n2 + 1):
        fdm[i] = (alfa * (fz[i] * gg[i] * dh2[i] + fz[i + 1] * gg[i + 1] * dh1[i]) / tay * dmn[i]
                  + fz[i] * fji[i] * dh2[i] + fz[i + 1] * fji[i + 1] * dh1[i])

    dm = np.zeros(n + 2)
    wdm0 = np.zeros(n + 2)
    dm[n] = dm0[n]
    err = _progp(n, A, B, C, teta, agk, dm, fdm, zdm, udm, eps0, l3, wdm0)
    for i in range(2, n + 1):
        dm0[i] = dm[i]
    for i in range(3, n + 1):
        psi[i] = wdm0[i] / gk[i]
        q[i] = -pfi[i] / psi[i]

    tokbut = 0.0
    tokuv = 0.0
    tokae = 0.0
    enae = 0.0
    tokel = 0.0
    tokfi = 0.0
    for i in range(2, n):
        wgt = fz[i] * gg[i] * dh2[i] + fz[i + 1] * gg[i + 1] * dh1[i]
        aje_i = alfa * wgt / tay * (dm0[i] - dmn[i])
        ajf_i = ((dm0[i + 1] - dm0[i]) / ha[i + 1] * vg[i + 1] * dh1[i] * dfma[i]
                 + (dm0[i] - dm0[i - 1]) / ha[i] * vg[i] * dh2[i] * dfma[i])
        aje[i] = aje_i
        ajf[i] = ajf_i
        volt[i] = -(aje_i + ajf_i) / 100.0 / wgt
        c_fi = 9.0e3 / (sig0_new * tsig[i] * pfi[i]) * 2.0 * pi * spo[i] * rs0 * f[i]
        c_fi1 = 9.0e3 / (sig0_new * tsig[i + 1] * pfi[i + 1]) * 2.0 * pi * spo[i + 1] * rs0 * f[i]
        fbut = fz[i] * ajb[i] * c_fi * dh2[i] + fz[i + 1] * ajb[i + 1] * c_fi1 * dh1[i]
        fuv = fz[i] * aj0[i] * c_fi * dh2[i] + fz[i + 1] * aj0[i + 1] * c_fi1 * dh1[i]
        fae = fz[i] * ajae[i] * c_fi * dh2[i] + fz[i + 1] * ajae[i + 1] * c_fi1 * dh1[i]
        tokbut = tokbut + fbut * ha2[i]
        tokuv = tokuv + fuv * ha2[i]
        tokae = tokae + fae * ha2[i]
        tokel = tokel + aje_i * ha2[i]
        enae = enae + fae * ha2[i] / spo[i] * 2.0 * pi * spo[i] * rs0
        tokfi = tokfi + ajf_i * ha2[i]

    psi[2] = 0.5 * dh1[2] * psi[3]
    dm0[1] = dm0[2] - psi[2] * ha[2]
    q[2] = -pfi[2] / psi[2]
    c20[1] = 0.0
    for i in range(2, n + 1):
        c20[i] = -c2[i] * psi[i]
    coef = 10.0 / (4.0 * pi)
    for i in range(3, n):
        aje[i] = coef * (c20[i] * dh2[i] + c20[i + 1] * dh1[i])
    aje[1] = 0.0
    q[1] = q[2]
    return (tokbut, tokuv, tokae, enae, tokel, tokfi,
            wdm0[3], dh1[2], f[3], f[n], err)
