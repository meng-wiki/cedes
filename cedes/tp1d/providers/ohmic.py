"""ohmic provider — 欧姆加热（包裹 en16.qdh，SI 换算已在 stage）。"""
from __future__ import annotations

from cedes.tp1d.sources import SourceSpec, register


@register("ohmic")
def ohmic(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        P_e=view.q_ohmic * view.ndh,
        meta={
            "kind": "heating",
            "input": None,  # 自洽量 → 账本 input=integral
            "status": "INFO",
            "note": "∫qdh dV，自洽量（ndh 开关）",
        },
    )
