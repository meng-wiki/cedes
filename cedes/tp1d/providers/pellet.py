"""pellet provider — 弹丸加料（物理，fueling/pellet.py；1.5D 沉积落地）。

M1 首版输出 S_D/S_T（D/T 粒子源，1/(m³·s)）与 meta 输入；剖面写回 1.5D 密度
方程由 M2/M3 落地。75s 弹丸未启用 → 零源。
"""
from __future__ import annotations

import numpy as np

from cedes.fueling.pellet import PelletConfig, ablate, injection_path
from cedes.tp1d.sources import SourceSpec, register


@register("pellet")
def pellet(view, cfg, t_s, dt_s: float = 0.0):
    p = cfg.params
    t0 = float(p.get("t0", 350.0))
    t1 = float(p.get("t1", 400.0))
    if not cfg.enabled or not (t0 <= t_s <= t1):
        return SourceSpec(
            name=cfg.name,
            meta={
                "kind": "particle",
                "input": 0.0,
                "input_unit": "1e20_s",
                "status": "OFF",
                "note": "弹丸未启用 / 窗口外",
            },
        )

    pc = PelletConfig(
        r_p0=float(p.get("r_p0_m", 1.99e-3)),
        n_solid=float(p.get("n_solid", 6e28)),
        A_eff=float(p.get("A_eff", 2.55)),
        v_p=float(p.get("v_p", 300.0)),
        C_NGS=float(p.get("C_NGS", 8.75e-10)),
        f_pel=float(p.get("f_pel", 8.0)),
        R_axis=float(p.get("R_axis_m", 6.2)),
        a_minor=float(p.get("a_minor_m", 2.0)),
        R_inj=float(p.get("R_inj_m", 5.6)),
        Z_inj=float(p.get("Z_inj_m", 0.4)),
        d_D=float(p.get("d_D", 0.45)),
        d_T=float(p.get("d_T", 0.55)),
        d_H=float(p.get("d_H", 0.0)),
    )
    path_rho = injection_path(pc)
    dep = ablate(pc, path_rho, view.ne, view.te, view.ti)

    rho_dep = float(dep.rho_dep)
    width = 0.05
    g = np.exp(-0.5 * ((view.rho - rho_dep) / width) ** 2)
    g = g / max(float(np.sum(g)), 1.0)
    S_tot = float(dep.N_ablated) * pc.f_pel  # s⁻¹
    S_D = g * (S_tot * pc.d_D) / np.maximum(view.dV, 1e-30)
    S_T = g * (S_tot * pc.d_T) / np.maximum(view.dV, 1e-30)
    return SourceSpec(
        name=cfg.name,
        S_D=S_D,
        S_T=S_T,
        meta={
            "kind": "particle",
            "input": S_tot / 1.0e20,  # 1e20 s⁻¹
            "input_unit": "1e20_s",
            "status": "OK",
            "note": f"N_ablated={dep.N_ablated:.3g}，ρ_dep={rho_dep:.3g}",
        },
    )
