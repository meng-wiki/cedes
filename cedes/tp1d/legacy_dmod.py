# -*- coding: utf-8 -*-
"""tp1d.legacy_dmod — dmod ``_energy_nb.py`` 的 numpy-only 逐点移植（T2/T3 对照基准）。

忠实移植 ``zu0_w.f`` 的 ``ENERGY``/``PROGPM``（``_energy_nb.py:151-274`` +
``m10_equil2.py:693-747``），操作顺序与 numba 原版一致，以期 bit 级一致（T2 <1e-9）。
2×2（T_e/T_i）块三对角、θ=1 后向欧拉、密度冻结、β=2.5 对流、2eV 硬地板。

边界：numpy-only，禁 import cedes.dmod。系数（dxe/dxq/del/qe0/qq0）由调用方经
enit_kav（M2a coefficients.py 的同源物）在步首计算后传入。
"""
from __future__ import annotations

import math

import numpy as np


def _obr(a0, a1, a2, a3):
    """2×2 逆：[[a0,a1],[a2,a3]]^-1。返回 (singular, r0, r1, r2, r3)。"""
    d = a0 * a3 - a1 * a2
    if abs(d) <= 1.0e-18:
        return 1, 0.0, 0.0, 0.0, 0.0
    return 0, a3 / d, -a1 / d, -a2 / d, a0 / d


def _progpm(n, A, B, C, TT1, ALF, U, T, Z, W, Fv):
    """PROGPM：2×2 块扫描（前消 + 回代）。返回 1 表示 2×2 奇异。"""
    for j in range(U.shape[1]):
        U[1, j] = 0.0
    alg10 = 0.0
    alg11 = 0.0
    alg12 = 0.0
    alg13 = 0.0
    for i in range(1, n - 1):
        rr0 = float(A[i, 0]) + float(B[i, 0]) + float(C[i, 0])
        rr1 = float(A[i, 1]) + float(B[i, 1]) + float(C[i, 1])
        rr2 = float(A[i, 2]) + float(B[i, 2]) + float(C[i, 2])
        rr3 = float(A[i, 3]) + float(B[i, 3]) + float(C[i, 3])
        cc0 = float(C[i, 0])
        cc1 = float(C[i, 1])
        cc2 = float(C[i, 2])
        cc3 = float(C[i, 3])
        aa0 = float(A[i, 0])
        aa1 = float(A[i, 1])
        aa2 = float(A[i, 2])
        aa3 = float(A[i, 3])
        g0 = float(ALF[i + 1, 0])
        g1 = float(ALF[i + 1, 1])
        g2 = float(ALF[i + 1, 2])
        g3 = float(ALF[i + 1, 3])
        alm0, alm1, alm2, alm3 = alg10, alg11, alg12, alg13
        uu0 = float(U[i, 0])
        uu1 = float(U[i, 1])
        uu2 = float(U[i, 2])
        uu3 = float(U[i, 3])
        ff0 = float(Fv[i, 0])
        ff1 = float(Fv[i, 1])
        zz0 = float(Z[i, 0])
        zz1 = float(Z[i, 1])
        st, alg10, alg11, alg12, alg13 = _obr(g0, g1, g2, g3)
        if st:
            return 1
        ALF[i + 1, 0] = alg10
        ALF[i + 1, 1] = alg11
        ALF[i + 1, 2] = alg12
        ALF[i + 1, 3] = alg13
        dd0 = aa0 * alm0 + aa1 * alm2
        dd1 = aa0 * alm1 + aa1 * alm3
        dd2 = aa2 * alm0 + aa3 * alm2
        dd3 = aa2 * alm1 + aa3 * alm3
        ee0 = cc0 * alg10 + cc1 * alg12
        ee1 = cc0 * alg11 + cc1 * alg13
        ee2 = cc2 * alg10 + cc3 * alg12
        ee3 = cc2 * alg11 + cc3 * alg13
        t0 = float(TT1[i, 0])
        t1 = float(TT1[i, 1])
        t2 = float(TT1[i, 2])
        t3 = float(TT1[i, 3])
        ee0 = ee0 + t0
        ee1 = ee1 + t1
        ee2 = ee2 + t2
        ee3 = ee3 + t3
        dd0 = dd0 + t0
        dd1 = dd1 + t1
        dd2 = dd2 + t2
        dd3 = dd3 + t3
        s0 = dd0 * uu0 + dd1 * uu2
        s1 = dd0 * uu1 + dd1 * uu3
        s2 = dd2 * uu0 + dd3 * uu2
        s3 = dd2 * uu1 + dd3 * uu3
        sm0 = s0 - rr0
        sm1 = s1 - rr1
        sm2 = s2 - rr2
        sm3 = s3 - rr3
        s0 = sm0 * alg10 + sm1 * alg12
        s1 = sm0 * alg11 + sm1 * alg13
        s2 = sm2 * alg10 + sm3 * alg12
        s3 = sm2 * alg11 + sm3 * alg13
        vv0 = ee0 + s0
        vv1 = ee1 + s1
        vv2 = ee2 + s2
        vv3 = ee3 + s3
        st, v0, v1, v2, v3 = _obr(vv0, vv1, vv2, vv3)
        if st:
            return 1
        ss0 = dd0 * zz0 + dd1 * zz1
        ss1 = dd2 * zz0 + dd3 * zz1
        ss0 = ss0 + ff0
        ss1 = ss1 + ff1
        z0 = v0 * ss0 + v1 * ss1
        z1 = v2 * ss0 + v3 * ss1
        u0 = v0 * sm0 + v1 * sm2
        u1 = v0 * sm1 + v1 * sm3
        u2 = v2 * sm0 + v3 * sm2
        u3 = v2 * sm1 + v3 * sm3
        U[i + 1, 0] = u0
        U[i + 1, 1] = u1
        U[i + 1, 2] = u2
        U[i + 1, 3] = u3
        Z[i + 1, 0] = z0
        Z[i + 1, 1] = z1
    uu0 = float(U[n - 1, 0])
    uu1 = float(U[n - 1, 1])
    uu2 = float(U[n - 1, 2])
    uu3 = float(U[n - 1, 3])
    tt0 = float(T[n - 1, 0])
    tt1 = float(T[n - 1, 1])
    ss0 = uu0 * tt0 + uu1 * tt1
    ss1 = uu2 * tt0 + uu3 * tt1
    W[n - 1, 0] = ss0 + Z[n - 1, 0]
    W[n - 1, 1] = ss1 + Z[n - 1, 1]
    for i in range(n - 1, 1, -1):
        ww0 = float(W[i, 0])
        ww1 = float(W[i, 1])
        g0 = float(ALF[i, 0])
        g1 = float(ALF[i, 1])
        g2 = float(ALF[i, 2])
        g3 = float(ALF[i, 3])
        ss0 = g0 * ww0 + g1 * ww1
        ss1 = g2 * ww0 + g3 * ww1
        zz0 = float(Z[i - 1, 0])
        zz1 = float(Z[i - 1, 1])
        tt0 = float(T[i, 0]) - ss0
        tt1 = float(T[i, 1]) - ss1
        uu0 = float(U[i - 1, 0])
        uu1 = float(U[i - 1, 1])
        uu2 = float(U[i - 1, 2])
        uu3 = float(U[i - 1, 3])
        ss0 = uu0 * tt0 + uu1 * tt1
        ss1 = uu2 * tt0 + uu3 * tt1
        T[i - 1, 0] = tt0
        T[i - 1, 1] = tt1
        W[i - 1, 0] = ss0 + zz0
        W[i - 1, 1] = ss1 + zz1
    return 0


def energy_prep(n, ha, vi, ggen, ten, tqn, tay, dh1, dh2, vu, vi1, fz, fe, fq):
    """ENERGY 前置：dh1/dh2 网格权重、vu/vi1/fz 度量、fe/fq 时间项右端。"""
    n1 = n - 1
    paw1 = 5.0 / 3.0
    paw2 = 2.0 / 3.0
    alfa = 1.5
    fko = 1.0
    dh1[1] = 2.0 * ha[1] / (2.0 * ha[1] + ha[2])
    dh2[1] = ha[2] / (2.0 * ha[1] + ha[2])
    for i in range(2, n1):
        dh1[i] = ha[i] / (ha[i] + ha[i + 1])
        dh2[i] = ha[i + 1] / (ha[i] + ha[i + 1])
    for i in range(2, n):
        vu[i] = vi[i]
        vi1[i] = math.pow(vi[i], paw1)
        fz[i] = 1.0 / math.pow(vi[i], paw2)
    for i in range(1, n1):
        fes = fko * (fz[i] * ggen[i] * dh2[i] + fz[i + 1] * ggen[i + 1] * dh1[i]) * alfa / tay
        fe[i] = fes * ten[i]
        fq[i] = fes * tqn[i]


def energy_loop(n, ntay, tay, eps1, ken2, kd2, df, ha, ha2, ai, pne, pd0, pt0, ph0,
                te0, tq0, we0, wq0, vi, gge, dxe, dxq, wu, ug, vg, qe0, qq0, dl,
                wd0, wt0, wh0, vd, dh1, dh2, vu, vi1, fz, fe, fq, gg, hg, a, b, c,
                AA, BB, CC, TT1, ALF, U, T, Z, W, FF):
    """Label 1000 of ENERGY + PROGPM。返回 (status, nne)：0 收敛、1 奇异、2 >200 次。"""
    alfa = 1.5
    beta = 2.5
    n1 = n - 1
    nne = 0
    while True:
        for i in range(1, n):
            wu[i] = wd0[i] + wt0[i] + wh0[i]
        for i in range(2, n):
            pp = 0.5 * (pd0[i] + pd0[i - 1] + pt0[i] + pt0[i - 1] + ph0[i] + ph0[i - 1])
            ug[i] = wu[i] + (0.5 * kd2 * ai[i] * df + vd[i]) * pp * vi[i]
            gg[i] = vi1[i] * pp
            vg[i] = -ug[i] / pp * ken2
            hg[i] = pne[i]
        hg[1] = pne[1]
        if ntay == 0:
            break
        for i in range(2, n1):
            w = 2.0 * ha2[i]
            s = dh1[i] + dh2[i]
            a[i] = -ug[i] / w * beta * s
            b[i] = (ug[i + 1] - ug[i]) / w * beta * s
            c[i] = ug[i + 1] / w * beta * s
            b[i] = b[i] + alfa * (dh2[i] * fz[i] * gg[i] + dh1[i] * fz[i + 1] * gg[i + 1]) / tay
            a[i] = a[i] - hg[i - 1] / ha[i] * vg[i] * dh2[i]
            c[i] = c[i] + hg[i + 1] / ha[i + 1] * vg[i + 1] * dh1[i]
            b[i] = b[i] + hg[i] / ha[i] * vg[i] * dh2[i] - hg[i] / ha[i + 1] * vg[i + 1] * dh1[i]
        a[1] = 0.0
        w = 2.0 * ha2[1]
        s = dh1[1] + dh2[1]
        b[1] = ug[2] / w * beta * s
        c[1] = ug[2] / w * beta * s
        b[1] = b[1] + alfa * (dh2[1] * fz[1] * gg[1] + dh1[1] * fz[2] * gg[2]) / tay
        c[1] = c[1] + hg[2] / ha[2] * vg[2] * dh1[1]
        b[1] = b[1] - hg[1] / ha[2] * vg[2] * dh1[1]
        for i in range(1, n1):
            AA[i, 0] = a[i]
            AA[i, 1] = 0.0
            AA[i, 2] = 0.0
            AA[i, 3] = a[i]
            CC[i, 0] = c[i]
            CC[i, 1] = 0.0
            CC[i, 2] = 0.0
            CC[i, 3] = c[i]
            dels = dl[i] * vu[i] * dh2[i] + dl[i + 1] * vu[i + 1] * dh1[i]
            BB[i, 0] = b[i] + dels
            BB[i, 3] = BB[i, 0]
            BB[i, 1] = -dels
            BB[i, 2] = -dels
            pg = 0.5 * (pne[i] + pne[i + 1]) * vu[i + 1]
            ALF[i + 1, 0] = -dxe[i + 1] / ha[i + 1] * pg
            ALF[i + 1, 3] = -dxq[i + 1] / ha[i + 1] * pg
            ALF[i + 1, 1] = 0.0
            ALF[i + 1, 2] = 0.0
            TT1[i, 0] = 1.0 / ha2[i]
            TT1[i, 3] = TT1[i, 0]
            TT1[i, 1] = 0.0
            TT1[i, 2] = 0.0
            FF[i, 0] = fe[i] + qe0[i] * vu[i] * dh2[i] + qe0[i + 1] * vu[i + 1] * dh1[i]
            FF[i, 1] = fq[i] + qq0[i] * vu[i] * dh2[i] + qq0[i + 1] * vu[i + 1] * dh1[i]
        T[n - 1, 0] = te0[n - 1]
        T[n - 1, 1] = tq0[n - 1]
        if _progpm(n, AA, BB, CC, TT1, ALF, U, T, Z, W, FF):
            return 1, nne
        conv = True
        for i in range(1, n):
            if T[i, 0] < 2.0:
                T[i, 0] = 2.0
            if T[i, 1] < 2.0:
                T[i, 1] = 2.0
            if abs(T[i, 0] - te0[i]) > eps1 * abs(te0[i]) or abs(T[i, 1] - tq0[i]) > eps1 * abs(tq0[i]):
                conv = False
                break
        if conv:
            for i in range(1, n):
                te0[i] = T[i, 0]
                tq0[i] = T[i, 1]
                we0[i] = W[i, 0]
                wq0[i] = W[i, 1]
            we0[0] = 0.0
            wq0[0] = 0.0
            break
        for i in range(1, n):
            te0[i] = T[i, 0]
            tq0[i] = T[i, 1]
        nne = nne + 1
        if nne > 200:
            return 2, nne
    for i in range(1, n):
        gge[i] = gg[i]
    te0[0] = te0[1]
    tq0[0] = tq0[1]
    pne[0] = pne[1]
    return 0, nne


class LegacyRunner:
    """镜像 ``m10_equil2.energy()`` + ``m8_time_step`` 的 numpy 驱动。

    步进协议：调用方在每步前经 enit_kav 计算系数，再调用 :meth:`step`。
    ``step`` 内部完成 energy_prep → energy_loop → 时间项拷贝（ten/tqn/ggen）。
    """

    def __init__(self, n, ntay, tay, eps1, ken2, kd2, df, ai, ha, ha2, vi, pne,
                 pd0, pt0, ph0, te0, tq0, we0, wq0, gge, ggen, wd0, wt0, wh0, vd):
        self.n = int(n)
        self.ntay = int(ntay)
        self.tay = float(tay)
        self.eps1 = float(eps1)
        self.ken2 = float(ken2)
        self.kd2 = float(kd2)
        self.df = float(df)
        # 剖面（引用，不拷贝——由驱动方持有并随时间更新）
        self.ai = ai
        self.ha = ha
        self.ha2 = ha2
        self.vi = vi
        self.pne = pne
        self.pd0 = pd0
        self.pt0 = pt0
        self.ph0 = ph0
        self.te0 = te0
        self.tq0 = tq0
        self.we0 = we0
        self.wq0 = wq0
        self.gge = gge
        self.ggen = ggen
        self.wd0 = wd0
        self.wt0 = wt0
        self.wh0 = wh0
        self.vd = vd
        # 时间项前值
        self.ten = te0.copy()
        self.tqn = tq0.copy()
        # 工作数组
        nn = n + 1
        self.dh1 = np.zeros(nn)
        self.dh2 = np.zeros(nn)
        self.vu = np.zeros(nn)
        self.vi1 = np.zeros(nn)
        self.fz = np.zeros(nn)
        self.fe = np.zeros(nn)
        self.fq = np.zeros(nn)
        self.gg = np.zeros(nn)
        self.hg = np.zeros(nn)
        self.wu = np.zeros(nn)
        self.ug = np.zeros(nn)
        self.vg = np.zeros(nn)
        self.a = np.zeros(nn)
        self.b = np.zeros(nn)
        self.c = np.zeros(nn)
        self.AA = np.zeros((nn, 4))
        self.BB = np.zeros((nn, 4))
        self.CC = np.zeros((nn, 4))
        self.TT1 = np.zeros((nn, 4))
        self.ALF = np.zeros((nn, 4))
        self.U = np.zeros((nn, 4))
        self.T = np.zeros((nn, 4))
        self.Z = np.zeros((nn, 4))
        self.W = np.zeros((nn, 4))
        self.FF = np.zeros((nn, 4))
        self.nne_total = 0

    def step(self, dxe, dxq, dl, qe0, qq0):
        """一步 θ=1 推进。返回 (status, nne)。系数由调用方提供（enit_kav 步首值）。"""
        energy_prep(self.n, self.ha, self.vi, self.ggen, self.ten, self.tqn, self.tay,
                    self.dh1, self.dh2, self.vu, self.vi1, self.fz, self.fe, self.fq)
        st, nne = energy_loop(
            self.n, self.ntay, self.tay, self.eps1, self.ken2, self.kd2, self.df,
            self.ha, self.ha2, self.ai, self.pne, self.pd0, self.pt0, self.ph0,
            self.te0, self.tq0, self.we0, self.wq0, self.vi, self.gge, dxe, dxq,
            self.wu, self.ug, self.vg, qe0, qq0, dl,
            self.wd0, self.wt0, self.wh0, self.vd, self.dh1, self.dh2, self.vu,
            self.vi1, self.fz, self.fe, self.fq, self.gg, self.hg, self.a, self.b,
            self.c, self.AA, self.BB, self.CC, self.TT1, self.ALF, self.U, self.T,
            self.Z, self.W, self.FF)
        self.nne_total += nne
        # m8_time_step：时间项前值拷贝
        self.ten[:] = self.te0
        self.tqn[:] = self.tq0
        self.ggen[:] = self.gge
        return st, nne
