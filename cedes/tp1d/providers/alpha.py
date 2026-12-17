"""alpha provider — 聚变自热（物理，transport/sources.py Bosch–Hale + Stix 分流）。

meta["input"] 仍取 dmod 的 sal 参考（∫3.5e6·sal dV，MW），对齐 source_ledger 的
「输入」列；P_e/P_i 用 Bosch–Hale 物理重算。parity 的 rel_err 即「物理 vs dmod
反应率」的差异（M1 已知偏差逐条记录）。

M3b：S_D=S_T=−S_fus（聚变消耗 1D+1T，pfus/(17.6MeV·e)），供密度方程消费。
"""
from __future__ import annotations

import numpy as np

from cedes.constants import E_CHARGE
from cedes.transport.sources import alpha_power
from cedes.tp1d.sources import SourceSpec, register

_FUSION_EV = 17.6e6  # DT 聚变释放能量（eV），每聚变消耗 1 个 D + 1 个 T


@register("alpha")
def alpha(view, cfg, t_s, dt_s: float = 0.0):
    ratio = (view.nd / 2.0 + view.nt / 3.0) / np.maximum(view.ne, 1.0)
    qe, qi, pfus = alpha_power(view.nd, view.nt, view.ti, view.te, ratio)
    input_MW = float(np.sum(view.sal_power * view.dV)) / 1.0e6
    S_fus = pfus / (_FUSION_EV * E_CHARGE)  # 聚变/(m³·s)，每聚变吃 1D+1T
    return SourceSpec(
        name=cfg.name,
        P_e=qe,
        P_i=qi,
        S_D=-S_fus,
        S_T=-S_fus,
        meta={
            "kind": "heating",
            "input": input_MW,
            "input_unit": "MW",
            "status": "OK",
            "note": "物理 α(BH+Stix) vs dmod ∫3.5e6·sal 参考",
        },
    )
