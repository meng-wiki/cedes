# -*- coding: utf-8 -*-
"""tp1d.solver — 1.5D 隐式输运求解器（spec §5-§7、§10 清洁实现）。

5 变量（n_e,n_D,n_T,T_e,T_i）、θ=1 后向欧拉、5×5 块三对角（广义块 Thomas）、
密度冻结（M2：密度行恒等）、有限体积通量、交换 dl 隐式进块对角。

与 legacy_dmod（dmod 逐点移植）的差别（§13 单列）：
  * 5×5 全结构 vs 2×2；cell-centered FVM vs dmod 面加权；
  * Picard×2（系数刷新重解）vs dmod 步首系数单解；
  * M2 无对流（Γ=0，密度冻结）vs dmod β=2.5 对流项。

单位：剖面 SI（m、m⁻³、eV、W/m³），k = 1.602177e-19 J/eV（spec §4.3）。
numpy-only，禁 import cedes.dmod。
"""
from __future__ import annotations

import numpy as np

K_BOLTZ = 1.602177e-19  # J/eV


# --------------------------------------------------------------------------- 块 Thomas
def block_thomas(A, B, C, rhs):
    """广义块三对角求解（块 LU，每块 p×p 用 np.linalg.solve 部分主元）。

    A/B/C: (m, p, p)；rhs: (m, p)。返回 x: (m, p)。
    块奇异（LinAlgError）向上抛，调用方减 dt 重试（spec §7.2）。
    """
    m = A.shape[0]
    C_hat = np.empty_like(C)
    d_hat = np.empty_like(rhs)
    C_hat[0] = np.linalg.solve(B[0], C[0])
    d_hat[0] = np.linalg.solve(B[0], rhs[0])
    for i in range(1, m):
        D = B[i] - A[i] @ C_hat[i - 1]
        C_hat[i] = np.linalg.solve(D, C[i])
        d_hat[i] = np.linalg.solve(D, rhs[i] - A[i] @ d_hat[i - 1])
    x = np.empty_like(rhs)
    x[-1] = d_hat[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_hat[i] - C_hat[i] @ x[i + 1]
    return x


# --------------------------------------------------------------------------- 网格几何
def _cell_geometry(rho):
    """单元宽度 Δρ_i 与面间距 δ_j。

    Δρ_i = (ρ_{i+1} - ρ_{i-1})/2（i=1..n-2）；δ_j = ρ_{j+1} - ρ_j（j=0..n-2）。
    """
    n = rho.shape[0]
    d_rho = np.empty(n)
    d_rho[0] = 0.0
    d_rho[1:-1] = 0.5 * (rho[2:] - rho[:-2])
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
def energy_step(rho, Vp, ne, te, ti, te_old, ti_old, chi_e_g2, chi_i_g2, dl,
                pe_src, pi_src, dt):
    """一次 θ=1 隐式推进（5×5，密度冻结）。返回 (te_new, ti_new)。

    rho/Vp/ne: 长度 n；te/ti/te_old/ti_old/chi_e_g2/chi_i_g2/dl/pe_src/pi_src: 长度 n。
    求解域 i=1..n-2；i=0 轴镜像（解后 te[0]=te[1]）、i=n-1 Dirichlet（冻结）。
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
        rhs[k, 1] = ne[i]      # n_D（v1 准中性，占位冻结）
        rhs[k, 2] = ne[i]      # n_T（占位冻结）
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

    try:
        x = block_thomas(A, B, C, rhs)
    except np.linalg.LinAlgError:
        raise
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


def suggest_dt(rho, chi_e_g2, chi_i_g2, te, ti, dt_cur, dt_max=2.0e-3):
    """§10 本地 dt 控制。返回建议 dt（≤dt_max）。"""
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
    # 温度变化限幅
    dte = np.abs(np.diff(te[1:-1])).max()
    dti = np.abs(np.diff(ti[1:-1])).max()
    tmin = max(min(te[1:-1].min(), ti[1:-1].min()), 1.0)
    dt_lim = 0.2 * dt_cur
    if dte > 0.0:
        dt_lim = min(dt_lim, 0.1 * dt_cur * tmin / dte)
    if dti > 0.0:
        dt_lim = min(dt_lim, 0.1 * dt_cur * tmin / dti)
    return min(dt_cfl, dt_lim, dt_max)


def advance(rho, Vp, ne, te, ti, te_old, ti_old, dt, recompute):
    """一步 Picard×2 推进。``recompute(te, ti) -> (chi_e_g2, chi_i_g2, dl, pe, pi)``。

    系数/源由调用方（coefficients.py + 冻结 aux）从剖面复算；两次线性解、中间刷新系数。
    """
    chi_e, chi_i, dl, pe, pi = recompute(te, ti)
    te1, ti1 = energy_step(rho, Vp, ne, te, ti, te_old, ti_old, chi_e, chi_i, dl, pe, pi, dt)
    chi_e, chi_i, dl, pe, pi = recompute(te1, ti1)
    te2, ti2 = energy_step(rho, Vp, ne, te1, ti1, te_old, ti_old, chi_e, chi_i, dl, pe, pi, dt)
    te2, ti2, ne = clamp_limits(te2, ti2, ne)
    return te2, ti2
