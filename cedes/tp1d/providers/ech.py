"""ech provider — ECRH 沉积（包裹 c_ech4.sb_ech2，闭合校验）。"""
from __future__ import annotations

from cedes.tp1d.sources import SourceSpec, register


@register("ech")
def ech(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        P_e=view.q_ecrh,
        meta={
            "kind": "heating",
            "input": view.ech_in_MW,
            "input_unit": "MW",
            "status": "OK",
            "note": "Σp_e2 vs ∫sb_ech2 dV",
            "merge": False,  # ECH 沉积是「总辅助」qde0 的分量，账本单独对账、不并入合并剖面
        },
    )
