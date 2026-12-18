"""gas provider — 气喷加料（粒子源，M3b 密度方程消费）。

M3b：S_D = V_total·(dn̄/dt)·shape（shape = nd/∫nd dV，pd0 同形，∫S_D dV ==
V_total·dn̄/dt），严格跟随程序密度表 n̄(t)（前向差分斜率，与密度子步 dt_s 对齐）。
meta["input"] 仍是编程密度目标（1e20 m⁻³，账本「编程密度跟踪」口径，非速率）。

§11 v1.2（W85）：补 **S_T 对称通道**（T 程序 `t_t_s`/`n_t_1e19`，dens.dat c_dens_c8）
与**值跟踪**（`track_tau_s`>0 时 S += (n̄_prog − ⟨n⟩)·V_total·shape/τ_track），闭合
resume 存点 −9% 初始偏移；跟踪项在 479–520 s 下坡段转负，自然成为粒子汇。

1-D 相密度由 n_dd_read 直接编程（不跑 en_01），气喷源不注入方程；本 provider
输出 S_D/S_T 供 0-D 相 / 1.5D 密度方程消费。单位铁律：程序值 1e19 m⁻³ → ×1e19
转 m⁻³（S_D/S_T 全程 SI，1/(m³·s)）。
"""
from __future__ import annotations

import numpy as np

from cedes.tp1d.sources import SourceSpec, register


def _program_slope(t_arr, n_arr, t_s, dt_s):
    """程序密度表在 t_s 处的斜率（1e19 m⁻³/s）。

    dt_s>0：前向差分 (n̄(t+dt_s)−n̄(t))/dt_s（与密度子步严格对齐，跟踪精确）；
    dt_s≤0：分段线性解析斜率（向后兼容单步）。
    """
    if dt_s > 0.0:
        n_now = float(np.interp(t_s, t_arr, n_arr))
        n_next = float(np.interp(t_s + dt_s, t_arr, n_arr))
        return (n_next - n_now) / dt_s
    i = int(np.searchsorted(t_arr, t_s, side="right")) - 1
    i = int(np.clip(i, 0, len(t_arr) - 2))
    denom = t_arr[i + 1] - t_arr[i]
    if denom <= 0.0:
        return 0.0
    return float(n_arr[i + 1] - n_arr[i]) / denom


def _program_nodes(p, key_t, key_n):
    """读程序密度表（时间轴 + 值轴 1e19 m⁻³），返回 (t_arr, n_arr) 或 (None, None)。"""
    t_nodes = p.get(key_t, ()) or ()
    n_nodes = p.get(key_n, ()) or ()
    if len(t_nodes) >= 2 and len(n_nodes) >= 2:
        return np.asarray(t_nodes, dtype=float), np.asarray(n_nodes, dtype=float)
    return None, None


@register("gas")
def gas(view, cfg, t_s, dt_s: float = 0.0):
    p = cfg.params
    track_tau_s = float(p.get("track_tau_s", 0.0) or 0.0)

    # D 程序（t_s / n_d_1e19）
    t_d, n_d_nodes = _program_nodes(p, "t_s", "n_d_1e19")
    if t_d is not None:
        n_d_1e19 = float(np.interp(t_s, t_d, n_d_nodes))
        dn_d_dt_1e19 = _program_slope(t_d, n_d_nodes, t_s, dt_s)
    else:
        n_d_1e19 = float(p.get("n_d_1e19", 0.0)) if not isinstance(p.get("n_d_1e19", 0.0), (list, tuple)) else 0.0
        dn_d_dt_1e19 = 0.0

    # T 程序（t_t_s / n_t_1e19，§11 新增，缺省 = 不注入 T、向后兼容）
    t_t, n_t_nodes = _program_nodes(p, "t_t_s", "n_t_1e19")
    if t_t is not None:
        n_t_1e19 = float(np.interp(t_s, t_t, n_t_nodes))
        dn_t_dt_1e19 = _program_slope(t_t, n_t_nodes, t_s, dt_s)
    else:
        n_t_1e19 = 0.0
        dn_t_dt_1e19 = 0.0

    V_total = float(np.sum(view.dV))
    N_D = float(np.sum(view.nd * view.dV))
    N_T = float(np.sum(view.nt * view.dV))

    def _particle_source(dn_dt_1e19, n_prog_1e19, N, shape):
        """单个成分（D/T）的粒子源 S（1/(m³·s)）= 斜率跟随 + 值跟踪。

        a) 斜率跟随：仅上坡段（dn̄/dt>0）注入 S += V_total·dn̄/dt·shape；
        b) 值跟踪：track_tau_s>0 时 S += (n̄_prog − ⟨n⟩)·V_total·shape/τ_track
           （可为负 = 下坡粒子汇）。
        无任何贡献（无斜率且无跟踪）返回 None。
        """
        has_slope = dn_dt_1e19 > 0.0
        has_track = track_tau_s > 0.0
        if not has_slope and not has_track:
            return None
        S = np.zeros_like(shape)
        if has_slope:
            dn_bar_dt = dn_dt_1e19 * 1.0e19  # m⁻³/s
            S += V_total * dn_bar_dt * shape
        if has_track:
            n_bar_prog = n_prog_1e19 * 1.0e19  # m⁻³
            n_bar = N / V_total  # ⟨n⟩ 体积平均
            S += (n_bar_prog - n_bar) * V_total * shape / track_tau_s
        return S

    S_D = None
    if V_total > 1.0e-30 and N_D > 1.0e-30:
        S_D = _particle_source(dn_d_dt_1e19, n_d_1e19, N_D, view.nd / N_D)

    S_T = None
    if t_t is not None and V_total > 1.0e-30 and N_T > 1.0e-30:
        S_T = _particle_source(dn_t_dt_1e19, n_t_1e19, N_T, view.nt / N_T)

    return SourceSpec(
        name=cfg.name,
        S_D=S_D,
        S_T=S_T,
        meta={
            "kind": "particle",
            "input": n_d_1e19 * 0.1,  # 编程密度目标（1e20 m⁻³；n_d_1e19 是 1e19 m⁻³ → ×0.1 = n_d_s）
            "input_unit": "1e20_m-3",
            "status": "INFO",
            "note": "气喷编程密度目标（n_dd_read 直接编程，1-D 相；M3b S_D/S_T 供密度方程，"
                    f"值跟踪 τ={track_tau_s:g}s）",
        },
    )
