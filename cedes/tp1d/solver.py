# -*- coding: utf-8 -*-
"""tp1d.solver — 1.5D 隐式输运求解器（spec §5-§7、§10 清洁实现）。

5 变量（n_e,n_D,n_T,T_e,T_i）、θ=1 后向欧拉、5×5 块三对角（广义块 Thomas）、
密度冻结（M2：密度行恒等）、有限体积通量、交换 dl 隐式进块对角。

与 legacy_dmod（dmod 逐点移植）的差别（§13 单列）：
  * 5×5 全结构 vs 2×2；cell-centered FVM vs dmod 面加权；
  * Picard×2（系数刷新重解）vs dmod 步首系数单解；
  * M2 无对流（Γ=0，密度冻结）vs dmod β=2.5 对流项。

M2b（P1-a）同源入口：
  ``make_recompute(...)`` 把系数（coefficients.py live）与源（assemble live providers）
  的复算封装成单一回调 ``recompute(te, ti) -> (si, sourceset)``；``advance`` 只消费该
  回调产出的 SourceSet.P_e/P_i 与 si["chi_*"]/si["del"]，与账本严格同源（SourceSet 是
  求解器与账本的唯一来源，双计/漏计结构上不可能）。

单位：剖面 SI（m、m⁻³、eV、W/m³），k = 1.602177e-19 J/eV（spec §4.3）。
numpy-only，禁 import cedes.dmod。
"""
from __future__ import annotations

import os
import warnings
from dataclasses import replace

import numpy as np

from cedes.tp1d.coefficients import CoeffInput, coefficients
from cedes.tp1d.sources import assemble

K_BOLTZ = 1.602177e-19  # J/eV
CFL_MAX = 0.4           # χ⟨g²⟩·Δt/Δρ² 上限（spec §10）
RESIDUAL_TOL = 0.20     # 单步最大相对增量（spec §5.3，>20% → dt 减半）
MIN_DET = 1.0e-30       # 块奇异判定（P3-b）

# W88/W90 CFL 上界开关（env CEDES_CFL_CLAMP="1" 重开）。θ=1 全隐式块 Thomas
# 无条件稳定，§10 的 CFL 上界是显式方案残留；关闭后 χ 随 T^1.5 自由增长，
# 让损耗∝T^2.5 追上 alpha（防点火失控）。W90 全窗验收 Ti@100s=14.5keV PASS → 默认关。
CFL_CLAMP = os.environ.get("CEDES_CFL_CLAMP", "0") != "0"

# W81 临时探针计数器（模块级，跨 advance 调用递增）
_W81_STEP = 0


# --------------------------------------------------------------------------- 块 Thomas
def _solve_block(M, b):
    """单个 p×p 块求解（P3-b：det<1e-30 显式护栏，再 np.linalg.solve）。"""
    if abs(np.linalg.det(M)) < MIN_DET:
        raise np.linalg.LinAlgError("块奇异：det < 1e-30（P3-b 护栏）")
    return np.linalg.solve(M, b)


def block_thomas(A, B, C, rhs):
    """广义块三对角求解（块 LU，每块 p×p 用 np.linalg.solve 部分主元）。

    A/B/C: (m, p, p)；rhs: (m, p)。返回 x: (m, p)。
    块奇异（LinAlgError）向上抛，调用方减 dt 重试（spec §7.2 / P3-d）。
    """
    m = A.shape[0]
    C_hat = np.empty_like(C)
    d_hat = np.empty_like(rhs)
    C_hat[0] = _solve_block(B[0], C[0])
    d_hat[0] = _solve_block(B[0], rhs[0])
    for i in range(1, m):
        D = B[i] - A[i] @ C_hat[i - 1]
        C_hat[i] = _solve_block(D, C[i])
        d_hat[i] = _solve_block(D, rhs[i] - A[i] @ d_hat[i - 1])
    x = np.empty_like(rhs)
    x[-1] = d_hat[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_hat[i] - C_hat[i] @ x[i + 1]
    return x


# --------------------------------------------------------------------------- 网格几何
def _cell_geometry(rho):
    """单元宽度 Δρ_i 与面间距 δ_j。

    Δρ_i = (ρ_{i+1} - ρ_{i-1})/2（i=2..n-2）；δ_j = ρ_{j+1} - ρ_j（j=0..n-2）。
    首格 i=1 特判（P3-a）：Δρ_1 = ρ_{1.5} - 0 = (ρ_1+ρ_2)/2（轴半格并入首格，
    与轴镜像 te[0]=te[1] 一致），而非中心差分 0.5(ρ_2-ρ_0)。
    """
    n = rho.shape[0]
    d_rho = np.empty(n)
    d_rho[0] = 0.0
    d_rho[1] = 0.5 * (rho[1] + rho[2])           # P3-a：轴→ρ_{1.5}
    d_rho[2:-1] = 0.5 * (rho[3:] - rho[1:-2])     # 内部：0.5(ρ_{i+1}-ρ_{i-1})
    d_rho[-1] = 0.0
    delta = rho[1:] - rho[:-1]  # 面间距，长度 n-1
    return d_rho, delta


def _face_coeff(rho, Vp, dens, kappa, dt, k=K_BOLTZ):
    """每内单元左右面扩散系数 G_left/G_right（含 k、Vp 归一）。

    G_{j} = k·Vp_{j+½}·n_{j+½}·κ_{j+½}/(Vp_i·Δρ_i·δ_j)，j 为 i 的右/左面。
    返回 (G_left, G_right)，长度 n（仅 1..n-2 有效，i=1 左面=0、i=n-2 右面用于边界）。
    """
    n = rho.shape[0]
    d_rho, delta = _cell_geometry(rho)
    Vp_f = 0.5 * (Vp[1:] + Vp[:-1])          # 面 Vp，长度 n-1
    dens_f = 0.5 * (dens[1:] + dens[:-1])     # 面密度
    kap_f = 0.5 * (kappa[1:] + kappa[:-1])    # 面 κ
    # 面通量系数（未除 Vp_i·Δρ_i·δ）
    num = k * Vp_f * dens_f * kap_f          # 长度 n-1
    G_right = np.zeros(n)
    G_left = np.zeros(n)
    for i in range(1, n - 1):
        denom = Vp[i] * d_rho[i]
        if i < n - 2:  # 右面 j=i（i+1 存在）
            G_right[i] = num[i] / (denom * delta[i])
        if i > 1:      # 左面 j=i-1（i-1 存在，i=1 为轴→0）
            G_left[i] = num[i - 1] / (denom * delta[i - 1])
    # i=n-2 的右面（面 j=n-2，即 i 与 Dirichlet 边 n-1 之间）
    i = n - 2
    G_right[i] = num[i] / (Vp[i] * d_rho[i] * delta[i])
    return G_left, G_right


# --------------------------------------------------------------------------- θ=1 能量步
def energy_step(rho, Vp, ne, nd, nt, te, ti, te_old, ti_old, chi_e_g2, chi_i_g2, dl,
                pe_src, pi_src, dt):
    """一次 θ=1 隐式推进（5×5，密度冻结）。返回 (te_new, ti_new)。

    rho/Vp/ne/nd/nt: 长度 n；te/ti/te_old/ti_old/chi_e_g2/chi_i_g2/dl/pe_src/pi_src:
    长度 n。求解域 i=1..n-2；i=0 轴镜像（解后 te[0]=te[1]）、i=n-1 Dirichlet（冻结）。

    密度行（P3-e）：rhs[0]=n_e、rhs[1]=n_D、rhs[2]=n_T（M2 冻结恒等，M3 密度方程
    激活前先用各自初值填占位，避免错把 n_e 塞进 n_D/n_T 行）。
    """
    n = rho.shape[0]
    m = n - 2  # 内单元数（i=1..n-2）
    p = 5

    Ge_l, Ge_r = _face_coeff(rho, Vp, ne, chi_e_g2, dt)
    Gi_l, Gi_r = _face_coeff(rho, Vp, ne, chi_i_g2, dt)

    A = np.zeros((m, p, p))
    B = np.zeros((m, p, p))
    C = np.zeros((m, p, p))
    rhs = np.zeros((m, p))

    t_e_edge = te[n - 1]
    t_i_edge = ti[n - 1]
    c_time = 1.5 * K_BOLTZ / dt

    for k, i in enumerate(range(1, n - 1)):
        n_i = ne[i]
        dl_i = dl[i]
        # 密度行（冻结）
        B[k, 0, 0] = 1.0
        B[k, 1, 1] = 1.0
        B[k, 2, 2] = 1.0
        rhs[k, 0] = ne[i]      # n_e 冻结
        rhs[k, 1] = nd[i]      # n_D（P3-e：占位冻结，用自身初值）
        rhs[k, 2] = nt[i]      # n_T（P3-e：占位冻结，用自身初值）
        # 电子能量行（行 3）
        B[k, 3, 3] = c_time * n_i + Ge_l[i] + Ge_r[i] + dl_i
        B[k, 3, 4] = -dl_i
        C[k, 3, 3] = -Ge_r[i]
        A[k, 3, 3] = -Ge_l[i]
        rhs[k, 3] = c_time * n_i * te_old[i] + pe_src[i]
        # 离子能量行（行 4，n_i=n_e 准中性）
        B[k, 4, 4] = c_time * n_i + Gi_l[i] + Gi_r[i] + dl_i
        B[k, 4, 3] = -dl_i
        C[k, 4, 4] = -Gi_r[i]
        A[k, 4, 4] = -Gi_l[i]
        rhs[k, 4] = c_time * n_i * ti_old[i] + pi_src[i]
        # 边界：i=n-2 的右面 Dirichlet 注入
        if i == n - 2:
            C[k, 3, 3] = 0.0
            C[k, 4, 4] = 0.0
            rhs[k, 3] += Ge_r[i] * t_e_edge
            rhs[k, 4] += Gi_r[i] * t_i_edge

    x = block_thomas(A, B, C, rhs)
    te_new = te.copy()
    ti_new = ti.copy()
    te_new[1:n - 1] = x[:, 3]
    ti_new[1:n - 1] = x[:, 4]
    te_new[0] = te_new[1]   # 轴镜像
    ti_new[0] = ti_new[1]
    return te_new, ti_new


# --------------------------------------------------------------------------- 步进 + 限幅
def clamp_limits(te, ti, ne, t_floor=20.0, n_floor=1.0e17):
    """§10 地板：T≥20eV、n≥1e17 m⁻³（就地）。"""
    te = np.maximum(te, t_floor)
    ti = np.maximum(ti, t_floor)
    ne = np.maximum(ne, n_floor)
    return te, ti, ne


def clamp_diffusivity(rho, chi_e_g2, chi_i_g2, dt):
    """P3-c：0 ≤ χ⟨g²⟩ ≤ 0.4·Δρ²/dt 钳制（spec §10 CFL），超限/负/NaN 钳制并 WARN。

    返回 (chi_e_c, chi_i_c, warned)。

    W69 修复：原实现用 ``np.minimum`` 只钳上限——负 χ（反扩散）原样通过，会把温度
    梯度当热源放大、非守恒造能（nkuai 首步 Ti ×54 失控的直接机制，探针 B 复现：
    负 χ 下 Ti→1e52）。此处改 ``np.clip`` 同时钳下限 0、NaN→0，杜绝反扩散。
    """
    d_rho, _ = _cell_geometry(rho)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(d_rho > 0.0, CFL_MAX * d_rho ** 2 / dt, np.inf)
    che = np.asarray(chi_e_g2, float)
    chi = np.asarray(chi_i_g2, float)
    che = np.where(np.isfinite(che), che, 0.0)   # NaN → 0（NaN 会穿透 clip）
    chi = np.where(np.isfinite(chi), chi, 0.0)
    if CFL_CLAMP:
        chi_e_c = np.clip(che, 0.0, cap)
        chi_i_c = np.clip(chi, 0.0, cap)
    else:
        # W88：移除 CFL 上界（θ=1 全隐式块 Thomas 无条件稳定，§10 上界为显式残留），
        # 仅保留下界 0（W69 负 χ 反扩散修复不可退）。让 χ 随 T^1.5 自由增长。
        chi_e_c = np.maximum(che, 0.0)
        chi_i_c = np.maximum(chi, 0.0)
    warned = bool((chi_e_c != che).any() or (chi_i_c != chi).any())
    if warned:
        if CFL_CLAMP:
            warnings.warn("χ⟨g²⟩ 超 CFL 上限或为负/NaN，已钳到 [0, 0.4·Δρ²/dt]（P3-c）",
                          RuntimeWarning)
        else:
            warnings.warn("χ⟨g²⟩ 为负/NaN，已钳到下界 0（W69 反扩散；CFL 上界已移除）",
                          RuntimeWarning)
    return chi_e_c, chi_i_c, warned


def suggest_dt(rho, chi_e_g2, chi_i_g2, te, ti, dt_cur, dt_max=2.0e-3):
    """§10 本地 dt 控制：CFL 限幅 + 恢复系数（≤dt_max）。

    - CFL：χ⟨g²⟩·Δt/Δρ² ≤ 0.4（面中心 κ 最大者主导）；
    - 恢复：dt 每步最多放大 1.2×（dt 减半重试后缓慢恢复，防过冲）；
    - 温度变化由 advance 的残差检查（>20% → dt 减半）单独控制，不在此重复。
    """
    delta = rho[1:] - rho[:-1]
    dr2 = delta * delta
    kappa = np.maximum(chi_e_g2, chi_i_g2)
    # CFL：χ⟨g²⟩·Δt/Δρ² ≤ 0.4
    kappa_mid = 0.5 * (kappa[1:] + kappa[:-1])
    nz = kappa_mid > 0.0
    if nz.any():
        dt_cfl = 0.4 * dr2[nz].min() / kappa_mid[nz].max()
    else:
        dt_cfl = dt_max
    dt_rec = 1.2 * dt_cur
    return min(dt_cfl, dt_rec, dt_max)


def _residual(te_new, ti_new, te_old, ti_old, floor=20.0):
    """单步最大相对增量（vs 上一步剖面，温度 floor=20eV）。"""
    d_te = np.abs(te_new - te_old) / np.maximum(np.abs(te_old), floor)
    d_ti = np.abs(ti_new - ti_old) / np.maximum(np.abs(ti_old), floor)
    return float(max(d_te.max(), d_ti.max()))


# --------------------------------------------------------------------------- 源/系数同源装配（P1-a）
def frozen_aux_deposition(view):
    """冻结辅助加热沉积（m7_enit.py:94-98 恒等重构）。

    勿读 checkpoint 陈旧 S.en14.qde0（其值 151.68 含 ECH 旧态）；用 emoe/emoq 标量 ×
    归一化 (1−ρ²) 剖面重构，恒有 ∫qde0 dV == emoe_W（W/m³）。
    """
    rho = np.asarray(view.rho, float)
    dV = np.asarray(view.dV, float)
    shape = 1.0 - rho ** 2
    denom = float(np.sum(shape * dV))
    if denom <= 0.0:
        z = np.zeros_like(shape)
        return z, z
    qde0 = (float(view.emoe_W) / denom) * shape
    qdq0 = (float(view.emoq_W) / denom) * shape
    return qde0, qdq0


def _live_view(frozen_view, te, ti, si, qde0, qdq0):
    """从冻结视图构造 live 视图（P1-a）。

    te/ti/q_ohmic/q_brems/q_cyclo/dl 用 live（si + 当前剖面）；q_de0/q_dq0 用正确冻结
    aux；其余（ne/nd/nt/q_qpr/sal_power/w_imp_MW 等）保持冻结。包裹类源
    （ohmic/brems/cyclotron）据此 live 复算，交换 provider 据 live dl 复算（同源）。
    """
    return replace(
        frozen_view,
        te=np.asarray(te, float),
        ti=np.asarray(ti, float),
        q_ohmic=si["qdh"],
        q_brems=si["qtor"],
        q_cyclo=si["qce"],
        dl=si["del"],
        q_de0=qde0,
        q_dq0=qdq0,
    )


def make_recompute(coeff_input, configs, frozen_view, source="enit", t_s=None, dt_s=0.0):
    """构建同源 recompute 回调（P1-a）：``recompute(te, ti) -> (si, sourceset)``。

    系数由 coefficients.py live 复算，源由 assemble()（live providers）复算，二者与
    账本严格同源（SourceSet 单一来源）。``advance`` 消费此回调，求解器 RHS =
    SourceSet.P_e/P_i，与账本读的是同一对象。

    ``t_s``/``dt_s``（M3b 亚步）：事件亚步时间窗传给 assemble；缺省 t_s 取
    frozen_view.t_s、dt_s=0（向后兼容 M2b）。
    """
    qde0, qdq0 = frozen_aux_deposition(frozen_view)
    if t_s is None:
        t_s = float(frozen_view.t_s)

    def recompute(te, ti):
        coeff_input.te0 = np.asarray(te, float)
        coeff_input.tq0 = np.asarray(ti, float)
        si = coefficients(coeff_input, source=source).to_si()
        lv = _live_view(frozen_view, te, ti, si, qde0, qdq0)
        ss = assemble(configs, lv, t_s, dt_s=dt_s)
        return si, ss

    return recompute


# --------------------------------------------------------------------------- 一步推进（P1-b）
def _density_substep(nd, nt, ne, S_D, S_T, dt, n_floor=1.0e17):
    """显式密度子步（M3b）：n_D += dt·S_D，n_T += dt·S_T，n_e = n_D + n_T（准中性）。

    S_D/S_T 为 1/(m³·s)（SourceSet 合并剖面）；地板保证非负、n_e≥n_floor。
    返回 (nd_new, nt_new, ne_new)。
    """
    nd = np.asarray(nd, dtype=np.float64)
    nt = np.asarray(nt, dtype=np.float64)
    if S_D is not None:
        nd = nd + dt * np.asarray(S_D, dtype=np.float64)
    if S_T is not None:
        nt = nt + dt * np.asarray(S_T, dtype=np.float64)
    nd = np.maximum(nd, 0.0)
    nt = np.maximum(nt, 0.0)
    ne = nd + nt
    ne = np.maximum(ne, n_floor)
    return nd, nt, ne


def _convection_source(rho, Vp, S_D, S_T, te, ti, k=K_BOLTZ):
    """(5/2)·T·Γ 对流热源散度（§16.3，v1 lag 显式）。

    Γ 用 tp1d 粒子通量；v1 密度行仍为源-only 显式子步，Γ 由源积分 lag
    （DINA ug 等价，§16.3「ug/vg 即 Γ 的载体」）：
      V'_face[j]·Γ_face[j] = cum[j] = Σ_{i≤j} (S_D+S_T)[i]·dV[i]（粒子率 s⁻¹）
      q_conv,α,face[j] = (5/2)·k·T_α,face[j]·Γ_face[j]
      conv_α[i] = −(1/Vp_i)·(V'·q_conv,α,face[i] − V'·q_conv,α,face[i-1])/Δρ_i
    返回 (conv_e, conv_i)（长度 n，W/m³，加进 pe_src/pi_src）。与 dt 无关。
    """
    n = rho.shape[0]
    d_rho, _ = _cell_geometry(rho)
    dV = Vp * d_rho                    # 格心体积元（轴/边 d_rho=0 → 贡献≈0）
    S_tot = np.asarray(S_D, float) + np.asarray(S_T, float)
    cum = np.cumsum(S_tot * dV)        # cum[j] = Σ_{i≤j} S[i]·dV[i]（s⁻¹）
    te_f = 0.5 * (te[1:] + te[:-1])    # 面温（j=0..n-2）
    ti_f = 0.5 * (ti[1:] + ti[:-1])
    f_e = 2.5 * k * te_f * cum[:-1]    # V'·q_conv,α 在面 j（W）
    f_i = 2.5 * k * ti_f * cum[:-1]
    conv_e = np.zeros(n)
    conv_i = np.zeros(n)
    denom = Vp[1:-1] * d_rho[1:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        conv_e[1:-1] = -(f_e[1:] - f_e[:-1]) / denom
        conv_i[1:-1] = -(f_i[1:] - f_i[:-1]) / denom
    conv_e = np.where(np.isfinite(conv_e), conv_e, 0.0)
    conv_i = np.where(np.isfinite(conv_i), conv_i, 0.0)
    return conv_e, conv_i


# --------------------------------------------------------------------------- W81 临时探针
def _w81_probe(state, recompute, dt_cur):
    """W81 诊断探针（临时）：逐格 dump 收敛态 χ/del/源，坐实「χ偏弱 vs 源过注入」。

    门控：env ``W81_PROBE_OUT`` 非空才生效，append 到该文件。每步一行摘要（``S,`` 前缀）；
    step∈FULL_STEPS 时逐格 dump（``C,`` 前缀）+ 逐源账（``B,`` 前缀）。
    纯读不写状态，任何异常吞掉（不影响生产跑）。
    """
    import os as _os
    global _W81_STEP
    try:
        _out = _os.environ.get("W81_PROBE_OUT", "")
        if not _out:
            return
        rho = np.asarray(state.geom.rho, float)
        Vp = np.asarray(state.geom.Vp, float)
        g2 = np.asarray(getattr(state.geom, "g2", np.ones_like(rho)), float)
        te = np.asarray(state.te, float)
        ti = np.asarray(state.ti, float)
        ne = np.asarray(state.ne, float)
        si, ss = recompute(te, ti)
        chi_e_raw = np.asarray(si["chi_e_times_g2"], float)
        chi_i_raw = np.asarray(si["chi_i_times_g2"], float)
        chi_e_c, chi_i_c, _ = clamp_diffusivity(rho, chi_e_raw, chi_i_raw, dt_cur)
        del_ = np.asarray(si["del"], float)
        pe = np.asarray(ss.P_e, float)
        pi = np.asarray(ss.P_i, float)
        d_rho, _ = _cell_geometry(rho)
        dV = Vp * d_rho
        # χ[m²/s] = dxe/(10·g2)（dxe = 10·he[cm²/s]·gra2[1/cm²]，g2 = gra2×1e4[m⁻²]）
        chi_e_m2s = np.where(g2 > 1.0e-30, chi_e_raw / (10.0 * g2), 0.0)
        chi_i_m2s = np.where(g2 > 1.0e-30, chi_i_raw / (10.0 * g2), 0.0)
        Pe_MW = float(np.sum(pe * dV)) / 1.0e6
        Pi_MW = float(np.sum(pi * dV)) / 1.0e6
        Pex_MW = float(np.sum(del_ * (te - ti) * dV)) / 1.0e6
        lines = [
            f"S,{_W81_STEP},{state.t_s:.6f},{te[0]:.6g},{ti[0]:.6g},{ne[0]:.6g},"
            f"{Pe_MW:.6g},{Pi_MW:.6g},{Pex_MW:.6g},"
            f"{float(chi_e_m2s.max()):.6g},{float(chi_i_m2s.max()):.6g},"
            f"{float(chi_e_m2s[1]):.6g},{float(del_[1]):.6g},{dt_cur:.6g}"
        ]
        if _W81_STEP in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) or (
            _W81_STEP > 2000 and _W81_STEP % 250 == 0
        ):
            for i in range(rho.shape[0]):
                lines.append(
                    f"C,{_W81_STEP},{i},{rho[i]:.6g},{te[i]:.6g},{ti[i]:.6g},"
                    f"{chi_e_raw[i]:.6g},{chi_i_raw[i]:.6g},"
                    f"{chi_e_c[i]:.6g},{chi_i_c[i]:.6g},"
                    f"{chi_e_m2s[i]:.6g},{chi_i_m2s[i]:.6g},"
                    f"{del_[i]:.6g},{pe[i]:.6g},{pi[i]:.6g}"
                )
            for s in ss.sources:
                _pe = 0.0 if s.P_e is None else float(np.sum(np.asarray(s.P_e, float) * dV)) / 1.0e6
                _pi = 0.0 if s.P_i is None else float(np.sum(np.asarray(s.P_i, float) * dV)) / 1.0e6
                lines.append(f"B,{_W81_STEP},{s.name},{_pe:.6g},{_pi:.6g}")
        with open(_out, "a") as _fh:
            _fh.write("\n".join(lines) + "\n")
    except Exception:
        pass
    finally:
        _W81_STEP += 1


def advance(state, recompute, dt, max_retry=3, evolve_density=False):
    """一步 Picard×2 推进（P1-b：残差 + dt 减半重试 + 诊断回填）。

    ``recompute(te, ti) -> (si, sourceset)`` 同源回调（make_recompute 产出）。
    返回 (state, converged)。state 就地更新 te/ti/ne/t_s/last_dt/n_picard/residual。

    - Picard×2：两次线性解、中间刷新系数+源；
    - 残差（_residual）> RESIDUAL_TOL（20%）→ dt 减半重试（≤max_retry 次）；
    - LinAlgError（块奇异，P3-d）同样 dt 减半重试；
    - 诊断回填：n_picard=2、residual=末次残差、last_dt=实际步长；
    - evolve_density（M3b）：能量收敛后显式密度子步（nd/nt/ne += dt·S_D/S_T）。
    """
    rho = state.geom.rho
    Vp = state.geom.Vp
    ne = state.ne
    nd = state.nd
    nt = state.nt
    te0 = state.te
    ti0 = state.ti

    dt_cur = dt
    te2 = te0.copy()
    ti2 = ti0.copy()
    res = 0.0
    converged = False
    for _attempt in range(max_retry + 1):
        try:
            si, ss = recompute(te0, ti0)
            # v1 对流（§16.3 lag）：Γ 用步首粒子源积分；M2 冻结密度 Γ=0（evolve_density=False）
            if evolve_density:
                conv_e, conv_i = _convection_source(rho, Vp, ss.S_D, ss.S_T, te0, ti0)
            else:
                conv_e = conv_i = 0.0
            chi_e, chi_i, _ = clamp_diffusivity(
                rho, si["chi_e_times_g2"], si["chi_i_times_g2"], dt_cur)
            te1, ti1 = energy_step(rho, Vp, ne, nd, nt, te0, ti0, te0, ti0,
                                   chi_e, chi_i, si["del"],
                                   ss.P_e + conv_e, ss.P_i + conv_i, dt_cur)
            # W69：中间 Picard 解钳到地板，防负温喂进第二次 recompute（→ 负/NaN χ → 反扩散）
            te1 = np.maximum(te1, 20.0)
            ti1 = np.maximum(ti1, 20.0)
            si, ss = recompute(te1, ti1)
            chi_e, chi_i, _ = clamp_diffusivity(
                rho, si["chi_e_times_g2"], si["chi_i_times_g2"], dt_cur)
            te2, ti2 = energy_step(rho, Vp, ne, nd, nt, te1, ti1, te0, ti0,
                                   chi_e, chi_i, si["del"],
                                   ss.P_e + conv_e, ss.P_i + conv_i, dt_cur)
            te2, ti2, ne = clamp_limits(te2, ti2, ne)
            res = _residual(te2, ti2, te0, ti0)
            if res <= RESIDUAL_TOL:
                converged = True
                break
            dt_cur *= 0.5
        except np.linalg.LinAlgError:
            dt_cur *= 0.5  # P3-d：块奇异减半重试

    state.te = te2
    state.ti = ti2
    # 密度子步（显式，M3b；M2b evolve_density=False 时跳过）
    if evolve_density:
        si, ss = recompute(te2, ti2)
        nd, nt, ne = _density_substep(nd, nt, ne, ss.S_D, ss.S_T, dt_cur)
    state.nd = nd
    state.nt = nt
    state.ne = ne
    state.t_s += dt_cur
    state.last_dt = dt_cur
    state.n_picard = 2
    state.residual = res
    _w81_probe(state, recompute, dt_cur)
    return state, converged


# --------------------------------------------------------------------------- 时间推进（solve 入口）
def solve(state, recompute, dt=2.0e-3, n_steps=100, fixed_dt=True, evolve_density=False):
    """时间推进循环（M2b solve 入口）。返回 (history, last_sourceset)。

    ``fixed_dt=True``（M2 固定 dt）：不调 suggest_dt；``fixed_dt=False``：每步末按
    suggest_dt 接线（M3 活耦合用）。``evolve_density``（M3b）：密度真实演化。
    """
    hist = {"te": [], "ti": [], "ne": [], "nd": [], "nt": [],
            "pe": [], "pi": [], "dl": [], "residual": []}
    dt_cur = dt
    last_ss = None
    for _step in range(n_steps):
        state, _converged = advance(state, recompute, dt_cur, evolve_density=evolve_density)
        si, ss = recompute(state.te, state.ti)
        last_ss = ss
        hist["te"].append(state.te.copy())
        hist["ti"].append(state.ti.copy())
        hist["ne"].append(state.ne.copy())
        hist["nd"].append(state.nd.copy())
        hist["nt"].append(state.nt.copy())
        hist["pe"].append(ss.P_e.copy())
        hist["pi"].append(ss.P_i.copy())
        hist["dl"].append(si["del"].copy())
        hist["residual"].append(state.residual)
        if not fixed_dt:
            dt_cur = suggest_dt(state.geom.rho, si["chi_e_times_g2"], si["chi_i_times_g2"],
                                state.te, state.ti, state.last_dt)
    return hist, last_ss
