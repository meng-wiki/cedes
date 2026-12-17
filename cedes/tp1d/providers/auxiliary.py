"""aux / emo_e / emo_i providers — 总辅助加热 + emo 分量（包裹）。

「总辅助」是 dmod 构造性归一化恒等（各输入分量之和 == ∫(qde0+qdq0)dV）的闭合
校验；emo 电子/离子是它的两个 0-D 输入分量（emoe/emoq，自洽 INFO 标量）。
"""
from __future__ import annotations

from cedes.tp1d.sources import SourceSpec, register


@register("aux")
def aux(view, cfg, t_s, dt_s: float = 0.0):
    aux_in_W = (
        view.emoe_W
        + view.emoq_W
        + view.ech_in_MW * 1.0e6
        + view.aux_el_MW * 1.0e6
        + view.aux_iq_MW * 1.0e6
        + view.p_c12_e_MW * 1.0e6
        + view.p_c12_i_MW * 1.0e6
    )
    return SourceSpec(
        name=cfg.name,
        P_e=view.q_de0,
        P_i=view.q_dq0,
        meta={
            "kind": "heating",
            "input": aux_in_W / 1.0e6,
            "input_unit": "MW",
            "status": "OK",
            "note": (
                f"emoe+emoq+ECH+aux({view.aux_el_MW:.3g}/{view.aux_iq_MW:.3g})"
                f"+c_ener12({view.p_c12_e_MW:.3g}/{view.p_c12_i_MW:.3g})"
            ),
        },
    )


@register("emo_e")
def emo_e(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        meta={
            "kind": "heating",
            "input": view.emoe_W / 1.0e6,
            "input_unit": "MW",
            "status": "INFO",
            "note": "emoe/PNOR；∫(emoe/summ·(1-ai²))dV == emoe 恒等",
            "merge": False,  # emo 电子分量（标量，无剖面）
        },
    )


@register("emo_i")
def emo_i(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        meta={
            "kind": "heating",
            "input": view.emoq_W / 1.0e6,
            "input_unit": "MW",
            "status": "INFO",
            "note": "emoq/PNOR；∫(emoq/summ·(1-ai²))dV == emoq 恒等",
            "merge": False,  # emo 离子分量（标量，无剖面）
        },
    )
