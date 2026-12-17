"""gas provider — 气喷加料（粒子源，M3b 密度方程消费）。

M3b：S_D = V_total·(dn̄/dt)·shape（shape = nd/∫nd dV，pd0 同形，∫S_D dV ==
V_total·dn̄/dt），严格跟随程序密度表 n̄(t)（前向差分斜率，与密度子步 dt_s 对齐）。
meta["input"] 仍是编程密度目标（1e20 m⁻³，账本「编程密度跟踪」口径，非速率）。

1-D 相密度由 n_dd_read 直接编程（不跑 en_01），气喷源不注入方程；本 provider
输出 S_D 供 0-D 相 / 1.5D 密度方程消费。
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


@register("gas")
def gas(view, cfg, t_s, dt_s: float = 0.0):
    p = cfg.params
    t_nodes = p.get("t_s", ()) or ()
    n_d_nodes = p.get("n_d_1e19", ()) or ()
    if len(t_nodes) >= 2 and len(n_d_nodes) >= 2:
        t_arr = np.asarray(t_nodes, dtype=float)
        n_arr = np.asarray(n_d_nodes, dtype=float)
        n_d_1e19 = float(np.interp(t_s, t_arr, n_arr))
        dn_dt_1e19 = _program_slope(t_arr, n_arr, t_s, dt_s)
    else:
        n_d_1e19 = float(p.get("n_d_1e19", 0.0)) if not isinstance(p.get("n_d_1e19", 0.0), (list, tuple)) else 0.0
        dn_dt_1e19 = 0.0

    # M3b：气喷沉积 S_D（1/(m³·s)），仅在上坡段（dn̄/dt>0）注入，pd0 同形
    S_D = None
    if dn_dt_1e19 > 0.0:
        dn_bar_dt = dn_dt_1e19 * 1.0e19  # m⁻³/s
        V_total = float(np.sum(view.dV))
        N_D = float(np.sum(view.nd * view.dV))
        if V_total > 1.0e-30 and N_D > 1.0e-30:
            shape = view.nd / N_D  # 1/m³，∫shape dV = 1
            S_D = V_total * dn_bar_dt * shape  # 1/(m³·s)，∫S_D dV == V_total·dn̄/dt

    return SourceSpec(
        name=cfg.name,
        S_D=S_D,
        meta={
            "kind": "particle",
            "input": n_d_1e19 * 0.1,  # 编程密度目标（1e20 m⁻³；n_d_1e19 是 1e19 m⁻³ → ×0.1 = n_d_s）
            "input_unit": "1e20_m-3",
            "status": "INFO",
            "note": "气喷编程密度目标（n_dd_read 直接编程，1-D 相；M3b S_D 供密度方程）",
        },
    )
