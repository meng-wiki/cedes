"""ech provider — ECRH 沉积（包裹 c_ech4.sb_ech2，闭合校验）。

W65：merge=True——ECH 必须并入求解器电子源（P_e）。此前 merge=False 使 ECH
只进账本、不进求解器，而「总辅助」qde0 经 frozen_aux_deposition 只重构了
emoe 分量（不含 ECH），导致 20 MW ECRH 静默缺失、live「ECRH→交换→Ti」耦合
断裂（本地 smoke 假阳性）。emoe 与 ECH 是不同分量，并入不双计。
"""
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
            "note": "Σp_e2 vs ∫sb_ech2 dV（W65 起并入 P_e）",
            "merge": True,
        },
    )
