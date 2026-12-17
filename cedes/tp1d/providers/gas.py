"""gas provider — 气喷加料（粒子源）。

1-D 相密度由 n_dd_read 直接编程（不跑 en_01），气喷源不注入方程；本 provider
输出 S_D 供 0-D 相 / 未来 1.5D 密度方程消费。M1 账本只报「编程密度跟踪」。
"""
from __future__ import annotations

import numpy as np

from cedes.tp1d.sources import SourceSpec, register


@register("gas")
def gas(view, cfg, t_s, dt_s: float = 0.0):
    p = cfg.params
    t_nodes = p.get("t_s", ()) or ()
    n_d_nodes = p.get("n_d_1e19", ()) or ()
    if len(t_nodes) >= 2 and len(n_d_nodes) >= 2:
        n_d_1e19 = float(np.interp(t_s, np.asarray(t_nodes, dtype=float), np.asarray(n_d_nodes, dtype=float)))
    else:
        n_d_1e19 = float(p.get("n_d_1e19", 0.0)) if not isinstance(p.get("n_d_1e19", 0.0), (list, tuple)) else 0.0

    return SourceSpec(
        name=cfg.name,
        meta={
            "kind": "particle",
            "input": n_d_1e19 * 0.1,  # 编程密度目标（1e20 m⁻³；n_d_1e19 是 1e19 m⁻³ → ×0.1 = n_d_s）
            "input_unit": "1e20_m-3",
            "status": "INFO",
            "note": "气喷编程密度目标（n_dd_read 直接编程，1-D 相）",
        },
    )
