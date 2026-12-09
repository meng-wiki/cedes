"""``zyb`` from ``zyb0_0.f``, the call ``equil2`` makes after 3.5 s.

``q_test`` is unset on entry. ``equil2`` writes 0.97 when ``q_test <= 0.1``.
The mix runs when ``ntay > 10`` and ``q_min <= q_test``. Temperatures inside
the mixed region become ``0.99`` times the density-weighted average.
"""

from __future__ import annotations

import numpy as np


def q_test_of(q_test):
    if q_test is None or float(q_test) <= 0.1:
        return 0.97
    return float(q_test)


def should_mix(q, ntay, q_test=None) -> bool:
    q = np.asarray(q, dtype=np.float64)
    if q.size < 3 or int(ntay) <= 10:
        return False
    q_min = float(np.min(q[1:]))
    return q_min <= q_test_of(q_test)


def mix_profiles(q, te, ti, ha, ai, dm0, dfmax, vi, pd, pt):
    """One ``zyb`` call. ``i_dif = 1``. Returns updated arrays and ``ires``."""
    q = np.array(q, dtype=np.float64, copy=True)
    te = np.array(te, dtype=np.float64, copy=True)
    ti = np.array(ti, dtype=np.float64, copy=True)
    ha = np.asarray(ha, dtype=np.float64)
    ai = np.asarray(ai, dtype=np.float64)
    dm0 = np.array(dm0, dtype=np.float64, copy=True)
    dfmax = np.asarray(dfmax, dtype=np.float64)
    vi = np.asarray(vi, dtype=np.float64)
    pd = np.asarray(pd, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64)
    n = q.size
    fmax = float(dfmax[-1])
    if n > 2:
        dm0[0] = dm0[1] - q[1] * 0.0
        dm0[0] = dm0[1] - (dm0[1] - dm0[0])
    ps = dm0 + ai * ai * fmax
    imin = int(np.argmin(ps))
    if imin < 2:
        return {"te": te, "ti": ti, "q": q, "dm0": dm0, "ires": -1, "hit": False}
    imax = n - 1
    for i in range(imin + 1, n):
        if ps[i] >= ps[1]:
            imax = i
            break
    po1 = np.zeros(imin + 1)
    ps1 = np.zeros(imin + 1)
    for j in range(imin + 1):
        po1[j] = ai[imin - j]
        ps1[j] = ps[imin - j]
    po = np.zeros(imin + 1)
    for j in range(1, imin + 1):
        for i in range(imin, imax):
            if i + 1 >= n:
                break
            if ps[i] <= ps1[j] <= ps[i + 1] and ps[i + 1] != ps[i]:
                deps = (ps1[j] - ps[i]) / (ps[i + 1] - ps[i])
                po2 = ai[i] + deps * (ai[i + 1] - ai[i])
                rad = po2 ** 2 - po1[j] ** 2
                po[j] = np.sqrt(rad) if rad > 0.0 else 0.0
    h0 = np.zeros_like(po)
    h0[1:] = po[1:] - po[:-1]
    dm0[0] = ps1[1] if imin >= 1 else dm0[0]
    for j in range(1, imin + 1):
        if h0[j] == 0.0:
            continue
        for i in range(1, imax + 1):
            if i >= n:
                break
            if po[j - 1] <= ai[i] <= po[j]:
                deps = (ai[i] - po[j - 1]) / h0[j]
                dm0[i] = ps1[j - 1] + deps * (ps1[j] - ps1[j - 1]) - ai[i] * ai[i] * fmax
    ii = min(imax + 1, n - 1)
    psi = np.zeros(n)
    for i in range(1, ii + 1):
        if ha[i] == 0.0:
            continue
        psi[i] = (dm0[i] - dm0[i - 1]) / ha[i]
        if psi[i] != 0.0:
            q[i] = -2.0 * ai[i] * fmax / psi[i]
    if n > 3 and ha[2] + 0.5 * ha[3] != 0.0:
        dh1 = 2.0 * ha[2] / (2.0 * ha[2] + ha[3])
        psi[1] = 0.5 * dh1 * psi[2]
        q[1] = q[2]
        q[0] = q[1]
        dm0[0] = dm0[1] - psi[1] * ha[1]
    ene = eni = pav = 0.0
    for i in range(1, ii + 1):
        pdc = 0.5 * (pd[i] + pd[i - 1])
        ptc = 0.5 * (pt[i] + pt[i - 1])
        dens = (pdc + ptc) * vi[i] * ha[i]
        pav += dens
        eni += dens * 0.5 * (ti[i] + ti[i - 1])
        ene += dens * 0.5 * (te[i] + te[i - 1])
    if pav != 0.0:
        tec = 0.99 * ene / pav
        tqc = 0.99 * eni / pav
        te[: ii + 1] = tec
        ti[: ii + 1] = tqc
    return {"te": te, "ti": ti, "q": q, "dm0": dm0, "ires": 1, "hit": True}
