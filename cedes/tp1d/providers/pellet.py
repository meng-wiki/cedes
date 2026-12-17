"""pellet provider — 弹丸加料（物理，fueling/pellet.py；1.5D 沉积落地）。

M3b 事件亚步模型：dt_s>0 时按 t_ev=t0+k/f_pel 落在 (t_s, t_s+dt_s] 的事件数 n_ev
分摊沉积（S_tot = N_ablated·n_ev/dt_s），TransportStage 切分亚步后每个亚步恰含
1 事件；dt_s≤0 回退连续模型（S_tot = N_ablated·f_pel，向后兼容 M1/M2 账本）。
"""
from __future__ import annotations

import numpy as np

from cedes.fueling.pellet import PelletConfig, ablate, injection_path
from cedes.tp1d.sources import SourceSpec, register


def _event_count(t0: float, f_pel: float, t_s: float, dt_s: float) -> int:
    """弹丸事件数：t_ev = t0 + k/f_pel 落在 (t_s, t_s+dt_s] 的个数（避免边界双计）。"""
    if dt_s <= 0.0 or f_pel <= 0.0:
        return 0
    k_start = int(np.floor((t_s - t0) * f_pel + 1.0e-9)) + 1  # 第一个 t_ev > t_s
    k_end = int(np.floor((t_s + dt_s - t0) * f_pel + 1.0e-9))   # 最后一个 t_ev ≤ t_s+dt_s
    return max(0, k_end - k_start + 1)


@register("pellet")
def pellet(view, cfg, t_s, dt_s: float = 0.0):
    p = cfg.params
    t0 = float(p.get("t0", 350.0))
    t1 = float(p.get("t1", 400.0))
    f_pel = float(p.get("f_pel", 8.0))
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
    # 事件亚步（M3b）：dt_s>0 按亚步内事件数分摊；dt_s≤0 连续模型（向后兼容）
    if dt_s > 0.0:
        n_ev = _event_count(t0, f_pel, t_s, dt_s)
        if n_ev == 0:
            return SourceSpec(
                name=cfg.name,
                meta={
                    "kind": "particle",
                    "input": 0.0,
                    "input_unit": "1e20_s",
                    "status": "INFO",
                    "note": "亚步内无弹丸事件",
                },
            )
        S_tot = float(dep.N_ablated) * n_ev / dt_s  # s⁻¹
        note = f"N_ablated={dep.N_ablated:.3g}，ρ_dep={rho_dep:.3g}，n_ev={n_ev}"
    else:
        S_tot = float(dep.N_ablated) * f_pel  # 连续率 s⁻¹
        note = f"N_ablated={dep.N_ablated:.3g}，ρ_dep={rho_dep:.3g}（连续模型）"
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
            "note": note,
        },
    )
