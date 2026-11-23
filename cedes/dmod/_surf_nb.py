"""Numba ``MIDC`` and the ``transf_b_tor`` re-grid loop.

Sums follow ``np.cumsum`` along the last axis (left to right). Element
arithmetic is the same left-to-right expression as ``m5_profiles.midc``.
``np.min`` / ``np.max`` pick an input, so a straight scan matches them.
No ``fastmath``.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from cedes.dmod._nb import _cpow, feet_p_rows


@nb.njit(cache=True)
def midc_pass(n, m, xpl, ypl, ha, psi, f, um, rs0, pi, rs,
              bsq, bsqi, fasp, a_m, r_m, bp_0, ba, s_surf, spo, vi_a, c1, c2, c3, gra1, gra2):
    """One ``MIDC`` pass. Writes surface slots ``1 .. n-1`` and the two scalars' neighbours.

    Returns ``(d1, d2, s_bound)``. ``r_m[0]`` and ``ba[0]`` are set here too.
    """
    b0 = f[1] * rs0 / um
    # Python ``float(f[1]) ** 2`` is libm pow, and that is not always ``b0 * b0``.
    b0sq = _cpow(b0, 2.0)
    two_pi = 2.0 * pi
    d1 = 0.0
    d2 = 0.0
    s_bound = 0.0
    nj = m - 2
    for i_s in range(1, n):
        ic = i_s - 1
        hi = ha[i_s]
        psii = psi[i_s]
        fi = f[i_s]
        s = 0.0
        vi = 0.0
        sb = 0.0
        sqi = 0.0
        bav = 0.0
        dl = 0.0
        ss = 0.0
        bpb = 0.0
        sc1 = 0.0
        sc2 = 0.0
        sc3 = 0.0
        sg2 = 0.0
        sg1 = 0.0
        xmin = 1.0e5
        xmax = -1.0e5
        for j in range(nj):
            u1 = xpl[i_s, j + 1]
            v1 = ypl[i_s, j + 1]
            u2 = xpl[ic, j + 1]
            v2 = ypl[ic, j + 1]
            u3 = xpl[ic, j]
            v3 = ypl[ic, j]
            u4 = xpl[i_s, j]
            v4 = ypl[i_s, j]
            ua = ((u1 - u2) + u4) - u3
            ut = ((u1 - u4) + u2) - u3
            va = ((v1 - v2) + v4) - v3
            vt = ((v1 - v4) + v2) - v3
            ds = 0.25 * (ua * vt - va * ut)
            uc = 0.25 * (u1 + u2 + u3 + u4)
            g22 = 0.25 * (ut * ut + vt * vt)
            gg = uc * ds
            sg = math.sqrt(g22)
            bp = sg / (two_pi * gg)
            bp = (-bp) * psii * hi
            uc_inv_f = fi * rs0 / uc
            bt2 = uc_inv_f * uc_inv_f
            bp2 = bp * bp
            bpbt = bp2 + bt2
            s = s + ds
            vi = vi + uc * ds
            sb = sb + (b0sq / bpbt) * ds * uc
            sqi = sqi + (bpbt / b0sq) * ds * uc
            bav = bav + math.sqrt(bpbt) * ds
            dl = dl + sg
            ss = ss + (two_pi * sg) * uc
            bpb = bpb + ((bp * sg) * uc) / rs
            sc1 = sc1 + sg
            sc2 = sc2 + g22 / (uc * ds)
            dsuc = ds / uc
            sc3 = sc3 + dsuc
            sg2 = sg2 + (uc / ds) * g22
            sg1 = sg1 + uc * sg
            if u1 < xmin:
                xmin = u1
            if u1 > xmax:
                xmax = u1
        sb = sb / vi
        sqi = 1.0 / (sqi / vi)
        am = 0.5 * (xmax - xmin)
        rm = 0.5 * (xmax + xmin)
        epi = am / rm
        bsq[i_s] = sb
        bsqi[i_s] = sqi
        fasp[i_s] = (0.5 / math.sqrt(epi)) * (sb - sqi)
        a_m[i_s] = am
        r_m[i_s] = rm
        bp_0[i_s] = bpb / dl
        ba[i_s] = bav / s
        s_surf[i_s] = ss
        vi_s = vi / hi
        spo[i_s] = s / hi
        vi_a[i_s] = vi_s
        c1[i_s] = sc1
        c2[i_s] = (sc2 * hi) / two_pi
        gra2[i_s] = (sg2 * hi) / vi_s
        gra1[i_s] = sg1 / vi_s
        c3[i_s] = sc3 / (hi * two_pi)
        d1 = d1 + sc3
        d2 = d2 + (sc3 * f[i_s]) * rs0
        s_bound = ss
    ba[0] = ba[1]
    r_m[0] = xpl[0, 0]
    return d1, d2, s_bound


@nb.njit(cache=True)
def _xpl_from_ro(n, mp, ro, xpl, ypl, uk, vk, um, vm):
    for i in range(n):
        for j in range(mp):
            xpl[i, j] = um + ro[i, j] * (uk[j] - um)
            ypl[i, j] = vm + ro[i, j] * (vk[j] - vm)


@nb.njit(cache=True)
def transf_loop(n, mp, ro, xpl, ypl, uk, vk, um, vm, ha, psi, f, a, rs0, pi, rs,
                 bsq, bsqi, fasp, a_m, r_m, bp_0, ba, s_surf, spo, vi_a, c1, c2, c3, gra1, gra2,
                 fx, pfi, dfmaxc, dfmax, q):
    """``transf_b_tor`` up to 10 passes. Returns ``it_int``. ``d1, d2, s_bound`` land in ``q[0]`` spare? No.

    The caller reads ``c3`` and the metric arrays after return. ``d1``, ``d2`` and
    ``s_bound`` are returned.
    """
    qz = np.empty((n, mp))
    poa = np.empty(n)
    help_ = np.empty(n)
    it = 0
    d1 = 0.0
    d2 = 0.0
    s_bound = 0.0
    while True:
        it += 1
        _xpl_from_ro(n, mp, ro, xpl, ypl, uk, vk, um, vm)
        d1, d2, s_bound = midc_pass(
            n, mp, xpl, ypl, ha, psi, f, um, rs0, pi, rs,
            bsq, bsqi, fasp, a_m, r_m, bp_0, ba, s_surf, spo, vi_a, c1, c2, c3, gra1, gra2)
        dfmax[0] = 0.0
        for i in range(1, n):
            fx[i] = f[i]
            help_[i] = dfmaxc[i]
        for i in range(1, n):
            pfi[i] = (2.0 * pi) * rs0 * c3[i] * fx[i]
        dfmaxc[0] = 0.0
        acc = 0.0
        for i in range(1, n):
            acc = acc + pfi[i] * ha[i]
            dfmaxc[i] = acc
        fmax = dfmaxc[n - 1]
        poa[0] = 0.0
        for i in range(1, n):
            poa[i] = math.sqrt(dfmaxc[i] / fmax)
        for i in range(n):
            for j in range(mp):
                qz[i, j] = ro[i, j]
        feet_p_rows(qz, poa, a, ro, n, mp)
        err = 0.0
        errp = 0.0
        for i in range(1, n):
            e = abs(poa[i] - a[i]) / a[i]
            if e > err:
                err = e
            e = abs(help_[i] - dfmaxc[i]) / dfmaxc[i]
            if e > errp:
                errp = e
        if errp > 1.0e-5 and it < 10:
            continue
        if err > 1.0e-5 and it < 10:
            continue
        break
    dfmax[0] = 0.0
    for i in range(1, n):
        dfmax[i] = dfmaxc[i]
        q[i] = -pfi[i] / psi[i]
    return it, d1, d2, s_bound
