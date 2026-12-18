"""tp1d.coefficients — enit_kav 系数 numpy 移植（SI + raw 双轨）。

把 ``m7_enit.py`` 的 ``enit_kav`` 系数计算逐点移植到 tp1d（禁 numba、禁
import cedes.dmod）。输出 ``CoeffSet``：``raw`` 字段保持 dmod 原单位（供
T1 parity 与 checkpoint 里 enit_kav 写入值逐通道比对），``si`` 字段为求解器
口径（SI，见各字段换算）。

同源开关（§13A 单列 1 / W43 提示）：``source="enit_nb"`` 复现 ``_enit_nb.py``
能量系数的三处结构性差异（dmod 参考实跑口径），供 T3 干净对比：
  - dxq = 2·dxe          （χ_i 覆写为 2×Coppi-Tang χ_e，非新经典）
  - qce × 1.5            （回旋辐射系数）
  - key_t11==1 的 dxe/x_e 不加 3·新经典（dxe = x11·gra2，x_e = 0.1·x11）
默认 ``source="enit"`` 为生产口径（m7_enit.py 新经典 χ_i）。x11 公式的
0.5 因子与 ro_bar/alf_bar 实现位点差异为已知记录项（§13A 单列 2/4），不在
本开关内。

``k_bohm=1`` 时 enit 档补 Bohm/gyro-Bohm 分支（§16.1 P0）：dxe 覆写为
``10·he·⟨g²⟩``、dxq 叠加 ``10·xi·⟨g²⟩``（_enit_nb.py:284-287）。BGB 的
χ∝T^1.5 标度使损耗 ∝Ti^2.5 渐近快于 alpha ⟨σv⟩ 饱和，从而有有限固定点
Ti*≈10–25keV（无它则 ~8keV 交叉后源恒大于损、必然失控）。

单位换算常数显式命名（§8.2），单位事故只可能发生在本文件一处。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

# --- 单位换算常数（§8.2；与 stage.py 同值但独立命名，避免耦合）---
_POW_SI = 1.0e6 / (6.25e8 / 1.0e6)      # 1600.0：stored "MW/cm³×PNOR" → W/m³
_CM2_TO_M2 = 1.0e-4                      # cm²/s → m²/s（χ 扩散系数）
_CM2_INV_TO_M2_INV = 1.0e4               # 1/cm² → 1/m²（gra2 / ⟨g²⟩）

# χ_BGB 标定放大因子 F（§16.7 W67）：DINA 参考常数给 χ_BGB(15keV)≈5e-3 m²/s，
# 但 33MW NBI+α 平顶平衡需 ≈0.5–1 m²/s（ITER 级 χ_i~1 m²/s）。整体放大 F
# （hb/hg 同乘，保留 √T/T^1.5 标度与 q² 结构），F 以 M3c 案例 Ti*∈[12,25]keV
# 定标（锚 Eriksson Ti0=14.8keV@Q=10.3）。已知模型差异（§16.7），不进 T3 参考带。
CHI_BGB_SCALE: float = float(os.environ.get("CEDES_CHI_BGB_SCALE", "500.0"))  # W90 nkuai live 重扫定稿：F=500 全窗 75→100s 给 Ti@100s=14.5keV（锚 Eriksson 14.8）；F=300 在 live 1e20 密度下 alpha∝n² 点火 → Ti=22.9keV 失控

# 刚度仿真闭合（§16.7c W82）：χ_eff = χ_BGB · (n_ref / n_e)，电子/离子双通道同式。
# 临界梯度下 χ_eff = q/(n·∇T) = P/(n·T·V·|∇T/T|) ∝ 1/n（刚度：q 随 ∇T/T 走，损耗与 n 反比）。
# pne 以 1e19 m⁻³ 为单位，故 n_ref=1e20 m⁻³ → 10.0、n_e 下钳 1e19 m⁻³ → 1.0。
STIFFNESS_NREF: float = 10.0   # n_ref = 1e20 m⁻³（pne 单位）
STIFFNESS_NMIN: float = 1.0    # n_e 下钳 1e19 m⁻³（pne 单位），防除零/放大失控


# --------------------------------------------------------------------------- #
# 输入 / 输出数据类
# --------------------------------------------------------------------------- #


@dataclass
class CoeffInput:
    """enit_kav 系数计算所需的全量冻结剖面 + 几何（dmod 原单位）。

    由 stage.read_view 的补充层或 parity 测试从 checkpoint 状态构造（duck-typed，
    不 import cedes.dmod）。字段名对齐 m7_enit.py 的 S 字段。
    """

    n: int
    # 几何（冻结）
    ai: np.ndarray          # ge3.ai   归一化半径
    ha: np.ndarray          # ge3.ha   径向步
    vi: np.ndarray          # mid2.vi  壳体积
    spo: np.ndarray         # mid2.spo
    gra1: np.ndarray        # mid3.gra1
    gra2: np.ndarray        # mid3.gra2   ⟨(∇ρ)²⟩，1/cm²
    a_m: np.ndarray         # mid6.a_m
    r_m: np.ndarray         # mid6.r_m
    bsq: np.ndarray         # mid7.bsq
    fasp: np.ndarray        # mid7.fasp
    psi: np.ndarray         # dfm2.psi8
    dm0: np.ndarray         # dfm2.dm0
    q: np.ndarray           # dfm4.q
    f: np.ndarray           # dfm4.f
    pi: float               # ge1.pi
    bt: float               # dfm7.bt0   真空场（kG）
    rs: float               # ge7.rout   外半径 cm
    eu: float               # ge7.eu     小半径 cm
    # 剖面（冻结/当前）
    pne: np.ndarray         # en1.pne   1e19 m⁻³
    pd0: np.ndarray         # en1.pd0
    pt0: np.ndarray         # en1.pt0
    ph0: np.ndarray         # en1.ph0
    te0: np.ndarray         # en2.te0   eV
    tq0: np.ndarray         # en2.tq0   eV
    zeff: np.ndarray        # ge6.zeff
    qdg: np.ndarray         # en9.qdg   欧姆源（qdh=qdg）
    # 开关 / 模型标量
    key_t11: int
    kcchp: int
    anom_e: float
    anom_i: float
    ro_bar: float
    alf_bar: float
    zhib: float
    tego: float
    dfmax: np.ndarray = field(default=None)   # dfm3.dfmax 极向通量（1e5 Wb 存储），k_bohm=1 BGB 用
    k_bohm: int = 0                            # c_bohm_gbohm_c12.k_bohm_c12（1 = 开 BGB）
    chi_bgb_scale: float = field(default=None)  # χ_BGB 标定放大 F（§16.7）；None → CHI_BGB_SCALE


@dataclass
class CoeffSet:
    """enit_kav 系数输出（raw = dmod 原单位，si = 求解器 SI）。"""

    n: int
    # raw（dmod 原单位，parity 用）
    sigk: np.ndarray
    ajb: np.ndarray
    ajbn: np.ndarray
    dxe: np.ndarray
    dxq: np.ndarray
    x_e: np.ndarray
    x_i: np.ndarray
    xii: np.ndarray
    del_: np.ndarray
    qdh: np.ndarray
    qtor: np.ndarray
    qce: np.ndarray
    sal: np.ndarray
    qae: np.ndarray
    qaq: np.ndarray
    source: str = "enit"
    # SI 缓存（惰性，见 _to_si）
    _si: dict = field(default_factory=dict, repr=False)

    def to_si(self) -> dict:
        """返回求解器口径 SI 字段（W/m³、m²/s·m⁻² 等）。"""
        if not self._si:
            self._si = _to_si(self)
        return self._si


# --------------------------------------------------------------------------- #
# _bscoeff（Sauter 自举系数，eni_ae.f:1106/1216，向量化移植）
# --------------------------------------------------------------------------- #


def _bscoeff(pft, pq, pR, peps, pte, pne, pti, pni, pzeff, pzion):
    with np.errstate(divide="ignore", invalid="ignore"):
        lne = np.where((pne > 0.0) & (pte > 0.0),
                       31.3 - np.log(np.sqrt(1.0e19 * pne) / pte), 17.0)
        lni = np.where((pni > 0.0) & (pti > 0.0),
                       30.0 - np.log(pzion ** 3.0 * np.sqrt(1.0e19 * pni)
                                     / np.abs(pti) ** 1.5), 17.0)
    nue = 6.921e1 * pq * pR * pne * pzeff * lne / (pte * pte * peps ** 1.5)
    nui = 4.900e1 * pq * pR * pni * pzion ** 4 * lni / (pti * pti * peps ** 1.5)
    # W71：碰撞频率 floor 到 ≥0。负密度→负 nue/nui，NaN 温→NaN nue/nui（sqrt 前
    # 若不 floor，sqe/sqi 出 invalid value，NaN 污染自举电流/σ → 电流扩散崩溃）。
    nue = np.where((nue > 0.0) & np.isfinite(nue), nue, 0.0)
    nui = np.where((nui > 0.0) & np.isfinite(nui), nui, 0.0)

    ft, zz = pft, pzeff
    sqe = np.sqrt(nue)
    f31 = ft / (1.0 + (1.0 - 0.1 * ft) * sqe + 0.5 * (1.0 - ft) * nue / zz)
    f32ee = ft / (1.0 + 0.26 * (1.0 - ft) * sqe
                  + 0.18 * (1.0 - 0.37 * ft) * nue / np.sqrt(zz))
    f32ei = ft / (1.0 + (1.0 + 0.6 * ft) * sqe
                  + 0.85 * (1.0 - 0.37 * ft) * nue * (1.0 + zz))
    f34 = ft / (1.0 + (1.0 - 0.1 * ft) * sqe + 0.5 * (1.0 - 0.5 * ft) * nue / zz)
    alfa0 = -1.17 * (1.0 - ft) / (1.0 - 0.22 * ft - 0.19 * ft ** 2)
    zp1 = zz + 1.0
    l31 = f31 * ((1.0 + 1.4 / zp1)
                 - f31 * (1.9 / zp1 - f31 * (0.3 / zp1 + 0.2 / zp1 * f31)))
    l32 = ((0.05 + 0.62 * zz) / zz / (1.0 + 0.44 * zz) * (f32ee - f32ee ** 4)
           + f32ee ** 2 * (1.0 - 1.2 * f32ee + 0.2 * f32ee ** 2) / (1.0 + 0.22 * zz)
           - (0.56 + 1.93 * zz) / zz / (1.0 + 0.44 * zz) * (f32ei - f32ei ** 4)
           + f32ei ** 2 * (1.0 - 0.55 * f32ei - 0.45 * f32ei ** 2)
           * 4.95 / (1.0 + 2.48 * zz)
           + 1.2 / (1.0 + 0.5 * zz) * (f32ee ** 4 - f32ei ** 4))
    l34 = f34 * ((1.0 + 1.4 / zp1)
                 - f34 * (1.9 / zp1 - f34 * (0.3 / zp1 + 0.2 / zp1 * f34)))
    sqi = np.sqrt(nui)
    n2f6 = nui ** 2 * ft ** 6
    alfa = (((alfa0 + 0.25 * (1.0 - ft ** 2) * sqi) / (1.0 + 0.5 * sqi)
             + 0.315 * n2f6) / (1.0 + 0.15 * n2f6))
    return l31, l32, l34, alfa


def _bohm_gyrobohm(inp: CoeffInput, q: np.ndarray, gra2: np.ndarray,
                   s: slice, sm: slice, scale: float = 1.0):
    """k_bohm=1 的 Bohm/gyro-Bohm 扩散（_enit_nb.py:119-147 向量化移植）。

    返回 (he, xi)：面间量（对齐 s=1..n-1），已含 1e-5 地板。
      hb = 2e-4·(a0/B_t)·ylp·q²      （Bohm）
      hg = 5e-6·ylt·sqrt(T_e)/B_t²   （gyro-Bohm）
      he = hb + hg，xi = 2·hb + 0.5·hg
    ``scale``（§16.7）：χ_BGB 标定放大 F，hb/hg 同乘（保留 √T/T^1.5 标度与 q² 结构）。
    刚度仿真闭合（§16.7c W82）：he/xi 再乘 n_ref/n_e ∝ 1/n（n_e 面密度下钳 1e19）。
    """
    n = inp.n
    r_m = inp.r_m
    a_m = inp.a_m
    pne = inp.pne
    te0 = inp.te0
    bt = inp.bt

    r_in = 1.0e-2 * (r_m[n - 1] - a_m[n - 1])
    r_out = 1.0e-2 * (r_m[n - 1] + a_m[n - 1])
    btor = 0.1 * bt
    pibtor = np.pi * btor
    a0 = 0.5 * (r_out - r_in)
    a0bt = a0 / btor

    fluxj = inp.dfmax[s] * 1.0e-5
    fluxjm = inp.dfmax[sm] * 1.0e-5
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.sqrt(np.abs(fluxj) / pibtor)
        rhom = np.sqrt(np.abs(fluxjm) / pibtor)
        drho = rho - rhom
        zne = 0.5 * (pne[s] + pne[sm])
        ylp = np.abs(pne[s] * te0[s] - pne[sm] * te0[sm]) / (drho * zne)
        ylt = np.abs((te0[s] - te0[sm]) / drho)
    ylp = np.where(np.isfinite(ylp), ylp, 0.0)
    ylt = np.where(np.isfinite(ylt), ylt, 0.0)

    hb = scale * 2.0e-4 * a0bt * ylp * (q[s] * q[s])
    xlr = np.sqrt(np.abs(te0[s])) / (btor * btor)
    hg = scale * 5.0e-6 * ylt * xlr
    he = hb + hg + 1.0e-5
    xi = 2.0 * hb + 0.5 * hg + 1.0e-5
    # 刚度仿真闭合（§16.7c W82）：χ_eff = χ_BGB·(n_ref/n_e) ∝ 1/n，电子/离子双通道同式。
    # n_e 取面密度 zne（pne 单位 1e19 m⁻³），下钳 STIFFNESS_NMIN；n=1e20（zne=10）stiff=1 不动。
    stiff = STIFFNESS_NREF / np.maximum(zne, STIFFNESS_NMIN)
    he = he * stiff
    xi = xi * stiff
    return he, xi


# --------------------------------------------------------------------------- #
# 系数主计算（enit_kav 主循环 DO 1 I=2,N 的向量化移植）
# --------------------------------------------------------------------------- #


def coefficients(inp: CoeffInput, source: str = "enit") -> CoeffSet:
    """enit_kav 系数移植。``source`` ∈ {"enit", "enit_nb"}（§8.1 / §13A 单列 1）。

    .. deprecated::
        ``"enit_nb"``（同源档，qce×1.5、χ_i=2·χ_e）已弃用（W62 §16.5）：M3 唯一档为
        ``"enit"``（qce×1.0，BGB k_bohm=1）。分支保留仅供排查，生产勿用。
    """
    if source not in ("enit", "enit_nb"):
        raise ValueError(f"未知 source={source!r}（应 'enit' | 'enit_nb'）")

    n = inp.n
    s = slice(1, n)
    sm = slice(0, n - 1)

    pi = inp.pi
    bt = inp.bt
    rs = inp.rs
    eu = inp.eu

    ai = inp.ai
    ha = inp.ha
    gra1 = inp.gra1
    gra2 = inp.gra2
    a_m = inp.a_m
    r_m = inp.r_m
    bsq = inp.bsq
    fasp = inp.fasp
    psi = inp.psi
    dm0 = inp.dm0
    q = inp.q
    f = inp.f
    zeff = inp.zeff[s]
    pne = inp.pne
    pd0 = inp.pd0
    pt0 = inp.pt0
    ph0 = inp.ph0
    te0 = inp.te0
    tq0 = inp.tq0
    qdg = inp.qdg
    anom_e = inp.anom_e
    anom_i = inp.anom_i
    key_t11 = inp.key_t11
    kcchp = inp.kcchp

    # 输出数组（长度 n，对齐 enit_kav 的 COMMON 写入）
    sigk = np.zeros(n, dtype=np.float64)
    ajb = np.zeros(n, dtype=np.float64)
    ajbn = np.zeros(n, dtype=np.float64)
    dxe = np.zeros(n, dtype=np.float64)
    dxq = np.zeros(n, dtype=np.float64)
    x_e = np.zeros(n, dtype=np.float64)
    x_i = np.zeros(n, dtype=np.float64)
    xii = np.zeros(n, dtype=np.float64)
    del_ = np.zeros(n, dtype=np.float64)
    qdh = np.zeros(n, dtype=np.float64)
    qtor = np.zeros(n, dtype=np.float64)
    qce = np.zeros(n, dtype=np.float64)
    sal = np.zeros(n, dtype=np.float64)
    qae = np.zeros(n, dtype=np.float64)
    qaq = np.zeros(n, dtype=np.float64)

    psi_nor = (dm0[0] - dm0[:n]) / (dm0[0] - dm0[n - 1])

    # --- 主循环（向量化，s = 1..n-1）---
    pbe = pne[:n] * te0[:n]
    pbi = (pd0[:n] + pt0[:n] + ph0[:n]) * tq0[:n]
    hai = ha[s]
    pg = 0.5 * (pne[s] + pne[sm])
    tge = 0.5 * (te0[s] + te0[sm])
    tge = np.where(tge <= 0.0, 1.0, tge)
    pg = np.where(pg <= 0.0, 1.0, pg)
    qlog = 16.0
    pot = (2.0 * pd0[s] + 3.0 * pt0[s] + 1.0 * ph0[s]) / pne[s]
    tgi = 0.5 * (tq0[s] + tq0[sm])
    tgi = np.where(tgi <= 0.0, 1.0, tgi)   # W69：负/零离子温 → (tgi/tge)^1.5、sqrt(tge/tgi) 出 NaN
    vii = 7.2e6 / (np.sqrt(pot) * np.abs(tgi) ** 1.5) * pg * qlog / 15.0
    vei = vii * np.sqrt(1836.0) * (tgi / tge) ** 1.5
    vee = vei / zeff ** 2
    epi = a_m[s] / r_m[s]
    wi = 9.57e3 * bt / pot * 1.0e3
    we = 1.76e7 * bt * 1.0e3
    vti = np.sqrt(1.9 * np.abs(tgi) / pot) * 1.0e6
    vte = np.sqrt(1836.0 * tge / tgi) * vti
    ri = vti / wi
    bp0 = -psi[s] / (2.0 * pi * rs) * gra1[s]
    q_i = epi * bt / bp0
    di = ri ** 2 * q_i ** 2 / epi ** 1.5 * vii
    qi_ = q[s]
    vi0 = np.sqrt(2.0) * qi_ * rs * vii / (vti * epi ** 1.5)
    re = vte / we
    de = re ** 2 * qi_ ** 2 / epi ** 1.5 * vee
    ve0 = np.sqrt(2.0) * qi_ * rs * vee / (vte * epi ** 1.5)
    # W71：新经典碰撞频率 floor 到 ≥0（pot<0→NaN vii/vti→NaN vi0/ve0，负密度→负），
    # 杜绝 sqrt(vi0)/sqrt(ve0) 的 invalid value，NaN 不再污染 pki/pke→新经典 χ。
    vi0 = np.where((vi0 > 0.0) & np.isfinite(vi0), vi0, 0.0)
    ve0 = np.where((ve0 > 0.0) & np.isfinite(ve0), ve0, 0.0)

    ft = 1.0 - (1.0 - epi) ** 2 / (np.sqrt(1.0 - epi ** 2) * (1.0 + 1.46 * np.sqrt(epi)))
    enu = 0.6913 * qlog * rs * qi_ * pg / (tge ** 2 * epi * np.sqrt(epi))
    cr = 0.56 / zeff * (3.0 - zeff) / (3.0 + zeff)
    xsi = 0.58 + 0.2 * zeff
    ale = 3.4 / zeff * (1.13 + zeff) / (2.67 + zeff)
    sigk[s] = 0.5 * ale * (1.0 - ft / (1.0 + xsi * enu)) * (1.0 - cr / (1.0 + xsi * enu))

    # Sauter 自举（ajbn / ajb）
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

    xft = ft / (1.0 - ft)
    dxft = (1.414 * zeff + zeff ** 2 + xft * (0.754 + 2.657 * zeff + 2.0 * zeff ** 2)
            + xft ** 2 * (0.348 + 1.243 * zeff + zeff ** 2))
    alft = -1.172 / (1.0 + 0.462 * xft)
    pl31 = (0.745 + 2.21 * zeff + zeff ** 2
            + xft * (0.348 + 1.243 * zeff + zeff ** 2)) / dxft
    pl32 = (0.884 + 2.074 * zeff) / dxft
    a1e = p_ed / p_e
    a1i = p_id / p_i
    a2e = t_ed / t_e
    a2i = t_id / t_i
    cinv = p_i / p_e
    frs = f[s] * rs * 1.0e-3
    pl310 = pl31 * frs * p_e * xft
    pl320 = -pl32 * frs * p_e * xft
    ajbn[s] = pl310 * (a1e + cinv * (a1i + alft * a2i)) + pl320 * a2e
    ajbn[s] = ajbn[s] * (1.6 * 2.0 * pi * 1.0e5)
    ajbn[s] = ajbn[s] * (1.0e-7 * 10.0)
    ajbn[s] = ajbn[s] / bt
    ajbn[0] = 0.0
    ajbn[1] = 0.5 * ajbn[2]

    r_pe = p_e / (p_e + p_i)
    pl31, pl32, pl34, palfa = _bscoeff(ft, qi_, r_m[s] * 0.01, epi, t_e, d_e,
                                       t_i, d_e, zeff, zeff)
    c_boot = 2.0 * pi * 1.6 * 0.01
    ajb_sa = c_boot * (0.1 * f[s] * rs * 0.01) * (p_e + p_i) * (
        pl31 * d_ed / d_e + r_pe * (pl31 + pl32) * t_ed / t_e
        + (1.0 - r_pe) * (1.0 + pl34 / pl31 * palfa) * pl31 * t_id / t_i)
    ajb_sa = ajb_sa / (bt * 0.1)
    ajb[s] = np.where(ajb_sa <= 0.0, 0.0, ajb_sa)

    # 新经典 χ_i（dxq）、χ_e（dxe）
    pkis = (0.66 + 1.88 * np.sqrt(epi) - 1.54 * epi) * bsq[s]
    pki = 0.66 * (pkis / 0.66 / (1.0 + 1.03 * np.sqrt(vi0) + 0.31 * vi0)
                  + 1.77 * epi ** 1.5 * vi0 * fasp[s] / (1.0 + 0.74 * epi ** 1.5 * vi0))
    dxq[s] = 1.5 * zeff * pki * di * 1.0e-3 * gra2[s]
    x_i[s] = 0.1 * pki * di * 1.0e-3
    dxq[s] = anom_i * dxq[s]
    x_i[s] = anom_i * x_i[s]
    pke = 0.66 * (1.0 / (1.0 + 1.03 * np.sqrt(ve0) + 0.31 * ve0)
                  + 1.77 * epi ** 3 * ve0 / (1.0 + 0.74 * epi ** 1.5 * ve0))
    dxe_neo = pke * de * 1.0e-3 * gra2[s]
    x_e_neo = 0.1 * pke * de * 1.0e-3

    # 源项（qdh/qtor/qce/sal）
    del_[s] = 700.0 * pg ** 2 * zeff ** 2 / pot / np.abs(tge) ** 1.5
    qdh[s] = qdg[s]
    qtor[s] = 1.0e-3 * pg ** 2 * np.sqrt(np.abs(tge)) * zeff ** 2
    xt = 710.0 * eu / (rs * np.sqrt(tge))
    fi_ = 2.0e-8 * tge ** 1.5 * np.sqrt(bt / (eu * pne[s])) * np.sqrt(1.0 + xt)
    qce[s] = 0.265e-5 * bt * bt * tge * fi_

    tq = tq0[s]
    teti = tq / 93800.0
    sech = (2.56 * tq ** (-2.0 / 3.0) * (1.0 + 7.0 * teti ** (3.0 / 4.0))
            / (1.0 + 242.0 * teti ** (13.0 / 4.0)) ** 0.5 * np.exp(-200.0 / tq ** (1.0 / 3.0)))
    sal[s] = sech * pd0[s] * pt0[s]

    # α 慢化分流（Stix）
    za1 = 4.0 / pot ** (2.0 / 3.0)
    z1 = (pd0[s] * 2.0 + pt0[s] * 3.0 + ph0[s] * 1.0) / pot ** (2.0 / 3.0)
    ua = 14.8 * te0[s] * za1 / 3.5e6
    uas = np.sqrt(ua)
    aal = ua * (0.6 + 1.0 / 3.0 * np.log((1.0 - uas + ua) / (1.0 + uas) ** 2)
                + 1.1547 * np.arctan((2.0 - uas) / np.sqrt(3.0) / uas))
    qae[s] = 3.5e6 * (1.0 - aal) * sal[s]
    qaq[s] = 3.5e6 * aal * sal[s]

    # --- χ_e / χ_i 的 key_t11 分支 + x11（Coppi-Tang）---
    a_mi = 0.5 * (a_m[s] + a_m[sm])
    r_mi = 0.5 * (r_m[s] + r_m[sm])
    qim = 0.5 * (q[s] + q[sm])
    x11 = 1.0e4 * np.sqrt(tge / pot) * ((a_mi / r_mi) ** 1.75) / (qim * pg * r_mi)
    x11 = np.where(psi_nor[1:] >= inp.ro_bar, x11 * inp.alf_bar, x11)

    if key_t11 in (1, 2):
        dxe[s] = dxe_neo
        x_e[s] = x_e_neo
    if key_t11 == 0 or key_t11 > 3:
        zt = np.float64(inp.zhib) / inp.tego
        xig = zt * (0.3 + ai[s] ** 2) * eu * eu
        x_e[s] = 0.1 * xig
        dxe[s] = xig * gra2[s]
    if key_t11 == 3:
        zt = np.float64(inp.zhib) / inp.tego
        xig2 = zt * ai[s] ** 2 * eu * eu * (te0[s] / te0[0])
        x_e[s] = 0.1 * xig2
        dxe[s] = xig2 * gra2[s]

    if source == "enit":
        # 生产口径（m7_enit.py:274-283）：Coppi-Tang + 3·新经典
        if key_t11 == 1:
            x11 = x11 * anom_e
            x_e[s] = 0.1 * x11 + 3.0 * x_e[s]
            dxe[s] = x11 * gra2[s] + 3.0 * dxe[s]
        if key_t11 == 2:
            x_e[s] = 0.1 * x11 + 3.0 * x_e[s]
            dxe[s] = (x11 * gra2[s] + 3.0 * dxe[s]) * inp.zhib
        xii[s] = dxe[s] * 1.0e-1 if kcchp == 1 else dxe[s]
    else:  # source == "enit_nb" 同源口径（dxq=2·dxe、qce×1.5、x11 不加 3·neo）
        x11 = x11 * anom_e
        if key_t11 in (1, 3):
            x_e[s] = 0.1 * x11
            dxe[s] = x11 * gra2[s]
        xii[s] = dxe[s] * 1.0e-1 if kcchp == 1 else dxe[s]
        dxq[s] = 2.0 * dxe[s]          # k_bohm=0 覆写 χ_i = 2·χ_e_CT
        qce[s] = 1.5 * qce[s]          # _enit_nb.py:239 的 1.5×
        if key_t11 == 3:
            dxe[s] = dxe[s] * inp.zhib
            dxq[s] = dxq[s] * inp.zhib

    # k_bohm=1 Bohm/gyro-Bohm（_enit_nb.py:284-287）：enit 档 BGB 分支
    if source == "enit" and inp.k_bohm == 1:
        if inp.dfmax is None:
            # §16.7 fail-fast：k_bohm==1 却无 dfmax 意味着 BGB 静默未激活（历史上
            # 曾致 Ti 失控且难以定位）。此处显式抛错，杜绝「BGB 未激活」类事故重演。
            raise ValueError(
                "coefficients: k_bohm=1（BGB 档）要求 dfmax 非空；"
                "dfmax=None 将静默跳过 BGB 导致 Ti 失控（§16.7 fail-fast）")
        scale = CHI_BGB_SCALE if inp.chi_bgb_scale is None else float(inp.chi_bgb_scale)
        he_s, xi_s = _bohm_gyrobohm(inp, q, gra2, s, sm, scale=scale)
        dxe[s] = 10.0 * he_s * gra2[s]           # 覆写 χ_e·⟨g²⟩
        dxq[s] = 10.0 * xi_s * gra2[s] + dxq[s]  # 叠加到新经典 χ_i·⟨g²⟩
        if key_t11 == 3:                          # _enit_nb.py:289-291
            dxe[s] = dxe[s] * inp.zhib
            dxq[s] = dxq[s] * inp.zhib

    # 轴镜像 / 边界（对齐 enit_kav）
    ajb[1] = 0.5 * ajb[2]
    sigk[0] = 0.0
    del_[0] = 0.0
    x_e[0] = x_e[1]
    x_i[0] = x_i[1]
    dxe[0] = dxe[1]
    dxq[0] = dxq[1]
    xii[0] = xii[1]

    return CoeffSet(
        n=n,
        sigk=sigk, ajb=ajb, ajbn=ajbn,
        dxe=dxe, dxq=dxq, x_e=x_e, x_i=x_i, xii=xii,
        del_=del_, qdh=qdh, qtor=qtor, qce=qce,
        sal=sal, qae=qae, qaq=qaq,
        source=source,
    )


# --------------------------------------------------------------------------- #
# raw → SI（§8.2 双轨；求解器只吃 SI）
# --------------------------------------------------------------------------- #


def _to_si(c: CoeffSet) -> dict:
    """raw（dmod 原单位）→ SI 字段。

    换算（§8.1）：
      - dxe/dxq/x_e/x_i/xii：dmod "χ·gra2"（1/s）→ 数值不变（χ[cm²/s]×gra2[1/cm²]
        与 χ[m²/s]×gra2[1/m²] 相消），仅作为「已乘 ⟨g²⟩」的通量系数使用；
        纯 χ [m²/s] = χ_raw[cm²/s] × 1e-4（调用方需时自行拆分）。
      - del/qdh/qtor/qce/qae/qaq/sal：stored "MW/cm³×PNOR" → W/m³（×1600）。
      - sigk/ajb/ajbn：无量纲 / A/m²（ajb/ajbn 换算 M3 核对，此处透传 raw）。
    """
    return {
        "chi_e_times_g2": c.dxe.copy(),     # 1/s（已含 ⟨g²⟩）
        "chi_i_times_g2": c.dxq.copy(),
        "x_e": c.x_e.copy(),               # cm²/s（raw 口径，×1e-4 → m²/s）
        "x_i": c.x_i.copy(),
        "xii": c.xii.copy(),
        "sigk": c.sigk.copy(),
        "ajb": c.ajb.copy(),
        "ajbn": c.ajbn.copy(),
        "del": c.del_ * _POW_SI,           # W/(m³·eV)
        "qdh": c.qdh * _POW_SI,            # W/m³
        "qtor": c.qtor * _POW_SI,
        "qce": c.qce * _POW_SI,
        "qae": c.qae * _POW_SI,
        "qaq": c.qaq * _POW_SI,
        "sal_power": c.sal * 3.5e6 * _POW_SI,  # 3.5e6·sal，W/m³
    }
