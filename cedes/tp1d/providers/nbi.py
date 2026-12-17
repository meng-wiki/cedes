"""nbi provider — NBI 沉积 + 慢化分流（物理，heating/nbi.py）。

复用 ``deposit`` 后按真实磁面体积重归一（∫q_beam dV = P_abs，与 m7_nbi.py 同
逻辑），P_e/P_i 为慢化电子/离子分量。meta["input"] = P_abs（吸收功率）。

M3b：S_D = beam_rate·d_D/V_total（束粒子回流，0-D 均摊，p_abs/(energy_eV·e)）。
"""
from __future__ import annotations

import numpy as np

from cedes.constants import E_CHARGE
from cedes.heating.nbi import BeamConfig, deposit
from cedes.tp1d.sources import SourceSpec, register


@register("nbi")
def nbi(view, cfg, t_s, dt_s: float = 0.0):
    power_W = cfg.power_MW_at(t_s) * 1.0e6
    p = cfg.params
    if not cfg.enabled or power_W <= 0.0:
        return SourceSpec(
            name=cfg.name,
            meta={
                "kind": "heating",
                "input": 0.0,
                "input_unit": "MW",
                "status": "OFF",
                "note": "NBI 未启用 / 波形 0 W",
            },
        )

    bcfg = BeamConfig(
        power_W=power_W,
        energy_eV=float(p.get("energy_eV", 1.0e6)),
        species=str(p.get("species", "D")),
        R_tan=float(p.get("R_tan", 5.3)),
        Z_tan=float(p.get("Z_tan", 0.4)),
        phi_tan=float(p.get("phi_tan", 9.0e-3)),
        sigma_eff=float(p.get("sigma_eff", 1.2e-20)),
        d_D=float(p.get("d_D", 1.0)),
        d_T=float(p.get("d_T", 0.0)),
        d_H=float(p.get("d_H", 0.0)),
        eta_cd=float(p.get("eta_cd", 0.035)),
        f_back=float(p.get("f_back", 1.0)),
    )
    R = view.R0 + view.a * view.rho
    Z = np.zeros_like(view.rho)
    dep = deposit(bcfg, None, R, Z, view.rho, view.ne, view.te, view.ti, view.zeff, pot=view.pot)
    p_abs = float(bcfg.power_W - dep.shine_through_W)
    energy_eV = float(p.get("energy_eV", 1.0e6))
    d_D = float(p.get("d_D", 1.0))
    beam_rate = p_abs / (energy_eV * E_CHARGE)  # D/s（束粒子回流）
    V_total = float(np.sum(view.dV))
    S_D = np.full(view.rho.shape, beam_rate * d_D / V_total) if V_total > 1.0e-30 else None

    integral = float(np.sum(dep.q_beam * view.dV))
    scale = p_abs / integral if integral > 1e-30 else 0.0
    q_e = dep.q_b_e * scale
    q_i = dep.q_b_i * scale
    return SourceSpec(
        name=cfg.name,
        P_e=q_e,
        P_i=q_i,
        S_D=S_D,
        meta={
            "kind": "heating",
            "input": p_abs / 1.0e6,
            "input_unit": "MW",
            "status": "OK",
            "note": f"P_abs={p_abs/1e6:.4g} MW，∫(P_e+P_i)dV 归一，回流 {beam_rate:.4g} D/s",
        },
    )
