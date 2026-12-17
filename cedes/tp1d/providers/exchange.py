"""exchange provider — 电子-离子交换（内部转移，净零）。

source_ledger 报 exch = ∫dl·(Te−Ti)dV（Te>Ti 为正，e→i）。P_e=−q、P_i=+q
（q = dl·(Te_keV−Ti_keV)），合并剖面净零；账本对 kind="exchange" 取 ∫P_i dV
得 e→i 转移值（input=0，恒 INFO）。
"""
from __future__ import annotations

from cedes.tp1d.sources import SourceSpec, register


@register("exchange")
def exchange(view, cfg, t_s):
    # view.te/view.ti 已是 eV，dl 单位 W/(m³·eV)；直接乘温度差
    q = view.dl * (view.te - view.ti)
    return SourceSpec(
        name=cfg.name,
        P_e=-q,
        P_i=q,
        meta={
            "kind": "exchange",
            "input": 0.0,
            "input_unit": "MW",
            "status": "INFO",
            "note": "内部转移，净零",
        },
    )
