"""radiation providers — 轫致 / 回旋 / qpr / 线辐射（包裹，损耗）。

dmod 里损耗密度（qtor/qce/qpr）在能量方程被减去（正值），source_ledger 报
「损耗」为负（p_brem = -∫qtor）。SourceSpec.P_e 用真实符号（负 = 能量流出），
账本对 kind="loss" 直接取 ∫P_e dV 得负值，对齐 source_ledger。
线辐射是 0-D 标量（vic_013.w_imp），无剖面，SourceSpec 不含数组、meta["input"]
即标量值。
"""
from __future__ import annotations

from cedes.tp1d.sources import SourceSpec, register


@register("brems")
def brems(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        P_e=-view.q_brems,
        meta={"kind": "loss", "input": None, "status": "INFO", "note": "损耗，仅报量级"},
    )


@register("cyclotron")
def cyclotron(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        P_e=-view.q_cyclo,
        meta={"kind": "loss", "input": None, "status": "INFO", "note": "损耗，仅报量级"},
    )


@register("qpr")
def qpr(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        P_e=-view.q_qpr,
        meta={"kind": "loss", "input": None, "status": "INFO", "note": "损耗，仅报量级"},
    )


@register("line")
def line(view, cfg, t_s, dt_s: float = 0.0):
    return SourceSpec(
        name=cfg.name,
        meta={
            "kind": "loss",
            "input": -view.w_imp_MW,  # 标量损耗（MW），自洽 INFO
            "input_unit": "MW",
            "status": "INFO",
            "note": "损耗，仅报量级（0-D 标量）",
        },
    )
