"""tp1d.geometry — 冻结几何（EqGeom，架构 §2.2）。

F5：``EqGeom`` 由 stage.py 迁入本模块；``EqGeom.from_checkpoint(view)`` 供 M2 求解器
从 SI 视图构造冻结几何（§4.1）。``read_geom`` 的签名保留在 stage.py（M3 活耦合用）。

numpy-only，禁 import cedes.dmod。DINA COMMON → SI 的全部换算仍集中在 stage.py（§3.5）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EqGeom:
    """平衡 → 输运的几何快照（§3.1）。由 stage 从 ptoke1 / m10_equil2 状态提取。"""

    rho: np.ndarray        # 归一化小半径网格 [0,1]，长度 n（= S.n_m.n）
    s_rho: np.ndarray      # dmod cde 扩散网格（difmf3 用）
    Vp: np.ndarray         # V'(ρ)，m³（由 mid2.vi/ha 与 cont13e.rmag 换算）
    g2: np.ndarray         # ⟨g²⟩ = ⟨(∇ρ)²/R²⟩ 几何因子，m⁻²
    R0: float              # 大半径，m
    B0: float              # 真空场，T
    a: float               # 小半径，m
    q: np.ndarray          # q(ρ)
    psi: np.ndarray        # ψ(ρ)（由 difmf3 状态提供）
    time_stamp: float      # 平衡快照时刻（ms），供亚步滞后判断

    @classmethod
    def from_checkpoint(cls, view: Any) -> "EqGeom":
        """从 SI 只读视图（stage.read_view 产物）构造冻结几何（M2，§4.1）。

        M2 首版从 ``view`` 已有的 rho/dV/R0/a/t_s 构造；V'(ρ) 由累计体积对 ρ 数值
        微分求得（轴处 V'(0)=0 正则性）。g2/q/psi/B0/s_rho 依赖 raw checkpoint 字段
        （S.mid3.gra2、S.dfm4.q、S.dfm2.psi8/dm0、S.dfm7.bt0 与 cde 扩散网格），
        TransportView v1 未携带这些数组，由 solver.py（M2b）经 stage 补足并回填。
        """
        rho = np.asarray(view.rho, dtype=np.float64)
        dV = np.asarray(view.dV, dtype=np.float64)
        v_cum = np.cumsum(dV)
        Vp = np.gradient(v_cum, rho)
        Vp[0] = 0.0  # 轴正则性：V'(ρ=0)=0（§4.1）
        return cls(
            rho=rho,
            s_rho=rho.copy(),
            Vp=Vp,
            g2=np.zeros_like(rho),
            R0=float(view.R0),
            B0=0.0,
            a=float(view.a),
            q=np.ones_like(rho),
            psi=rho.copy(),
            time_stamp=float(view.t_s),
        )

    @classmethod
    def from_raw(cls, rho, dV, R0, a, time_stamp, gra2=None, q=None, psi=None,
                 bt0=None, s_rho=None) -> "EqGeom":
        """从原始 checkpoint 数组构造 EqGeom（M2b，P2）。

        Vp 统一走累计体积对 ρ 数值微分（轴 V'(0)=0，恒有 ∫Vp dρ == ΣdV）；
        g2/q/psi/B0 填真值（若提供），否则占位并显式标「M2 未用」——求解器不读
        EqGeom.g2/q/psi/B0（χ/源经 coefficients.py 的 CoeffInput gra2/q/bt0 计算）。
        换算：g2 = gra2(cm⁻²)×1e4 → m⁻²；B0 = bt0(kG)×0.1 → T。
        """
        rho = np.asarray(rho, dtype=np.float64)
        dV = np.asarray(dV, dtype=np.float64)
        v_cum = np.cumsum(dV)
        Vp = np.gradient(v_cum, rho)
        Vp[0] = 0.0
        n = rho.shape[0]
        g2 = np.asarray(gra2, dtype=np.float64) * 1.0e4 if gra2 is not None else np.zeros(n)
        B0 = float(bt0) * 0.1 if bt0 is not None else 0.0
        q_arr = np.asarray(q, dtype=np.float64) if q is not None else np.ones(n)
        psi_arr = np.asarray(psi, dtype=np.float64) if psi is not None else rho.copy()
        s_rho_arr = np.asarray(s_rho, dtype=np.float64) if s_rho is not None else rho.copy()
        return cls(
            rho=rho,
            s_rho=s_rho_arr,
            Vp=Vp,
            g2=g2,
            R0=float(R0),
            B0=B0,
            a=float(a),
            q=q_arr,
            psi=psi_arr,
            time_stamp=float(time_stamp),
        )
