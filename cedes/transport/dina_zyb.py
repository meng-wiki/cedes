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
    # W144 fix1（抬落点）：镜像生产路径 m7_inputs.zyb 的抬落点，用本函数自身的
    # q=-2·ai·fmax/psi 约定（与 line 87 同式），把核心 q 抬到 1.05。
    raise_q_landing(q, 2.0 * ai * fmax, psi, dm0, ha)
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


# ------------------------------------------------------------------ W144
SAWTOOTH_Q_AFTER = 1.05        # 崩塌后 q0 落点（触发阈值 0.97 余量 3% → 8%）
SAWTOOTH_S_CRIT = 0.15         # Porcelli 剪切阈值 s1 = ρ dq/dρ |q=1
SAWTOOTH_REFRACTORY_MS = 150.0  # 最小锯齿间隔（电阻扩散时间量级，兜底）


def raise_q_landing(q, pfi, psi, dm0, ha, q_after=SAWTOOTH_Q_AFTER):
    """W144 fix1（抬落点）：把崩塌后的核心 q 抬到 ``q_after``。

    Kadomtsev 全重联把 q0 送到 ≈1.0（触发阈值 0.97 余量仅 3%），网格/螺旋度噪声
    即再触发，周期比真实电阻扩散时间短几十倍。把 q<q_after 的核心区抬到 q_after，
    并从最外交点 k_out 向内重建 psi/dm0（q=-pfi/psi，与 difmf_1 同式），保持
    dm0[k_out] 固定（区外磁通不变）。抬到 1.05 后电阻扩散需几十 ms 才拉回 0.97。

    与 cde/sawtooth.py ``clamp`` 的梯度缩放同义；与 m6_tpl_cal.py n_dif==1 分支的
    rebuild 同一约定（psi=-pfi/q、dm0 累加）。0-based 数组就地修改，
    psi[i]=(dm0[i]-dm0[i-1])/ha[i]、q[i]=-pfi[i]/psi[i]（i=1..n-1）。
    """
    q = np.asarray(q, dtype=np.float64)
    pfi = np.asarray(pfi, dtype=np.float64)
    psi = np.asarray(psi, dtype=np.float64)
    dm0 = np.asarray(dm0, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    n = q.shape[0]
    if n < 3:
        return
    k_out = 0
    for i in range(1, n):
        if q[i] < q_after:
            k_out = i
    if k_out < 1:
        return
    for i in range(k_out, 0, -1):
        if ha[i] != 0.0:
            psi[i] = -pfi[i] / q_after
            dm0[i - 1] = dm0[i] - psi[i] * ha[i]
    q[: k_out + 1] = q_after
