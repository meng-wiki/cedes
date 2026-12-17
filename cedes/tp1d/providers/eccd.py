"""eccd provider — 电子回旋电流驱动（物理，transport/eccd.py）。

j_cd [A/m²]，归一 ∫j_cd dA = I_drive；电流面元 dA = dV/(2πR)（环向近似）。
c_e2_A 是「满功率时的总驱动电流 A」，故 η = c_e2_A / P_full（A/W）。
M1 时 EC 波形在 75s 为 0 → j_cd=0；非零 parity 需 nkuai 85s+ 存点（后续）。
"""
from __future__ import annotations

import numpy as np

from cedes.transport.eccd import driven_current
from cedes.tp1d.sources import SourceSpec, register


@register("eccd")
def eccd(view, cfg, t_s, dt_s: float = 0.0):
    power_W = cfg.power_MW_at(t_s) * 1.0e6
    params = cfg.params

    power_MW_list = [float(x) for x in params.get("power_MW", ()) or ()]
    p_full_MW = max(power_MW_list) if power_MW_list else 20.0
    p_full_MW = max(p_full_MW, 1e-6)
    eta_A_per_W = float(params.get("c_e2_A", 5.1e5)) / (p_full_MW * 1.0e6)

    I_drive = driven_current(power_W, eta_A_per_W)
    centre = float(params.get("rho_dep", 0.2))
    width = float(params.get("width_rho", 0.05))

    shape = np.exp(-0.5 * ((view.rho - centre) / max(width, 1e-3)) ** 2)
    R = view.R0 + view.a * view.rho
    dA = view.dV / (2.0 * np.pi * R)
    dA = np.where(np.abs(view.rho) < 1e-12, 0.0, dA)
    total = float(np.sum(shape * dA))
    if total > 0.0 and I_drive > 0.0:
        j_cd = shape * (I_drive / total)
    else:
        j_cd = np.zeros_like(view.rho)

    return SourceSpec(
        name=cfg.name,
        j_cd=j_cd,
        meta={
            "kind": "current",
            "input": I_drive / 1.0e3,  # kA
            "input_unit": "kA",
            "status": "OK" if cfg.enabled else "OFF",
            "note": f"I_drive={I_drive/1e3:.4g} kA，∫j_cd dA 归一",
        },
    )
