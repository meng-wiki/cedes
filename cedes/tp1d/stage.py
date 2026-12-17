"""tp1d.stage — dmod 保留件与 tp1d 之间的唯一耦合层（adapter）。

架构契约见 docs/transport_architecture.md §3.5 / §5。

本模块是 tp1d/ 内唯一允许 import cedes.dmod 的文件；M3 落地时实现，
当前（M0）只定义接口签名 + 注释，不做实现（零物理改动）。

三个保留件的耦合方向：
  1. 平衡      ptoke1 / m10_equil2        →  EqGeom         （read_geom）
  2. 电流扩散  difmf3                     ←  CurrentHandoff （write_handoff）
  3. 控制器    m8_time_step / m9_driver   ←  dt 建议        （suggest_dt）
状态剖面方向（read_view / write_profiles / write_diag）见 §3.5。

单位换算铁律：与 DINA COMMON 的全部换算集中在本文件（§3.5），
沿用 spec v1.5 §0.1 换算表（ne 剖面 1e19 m⁻³、Te keV、长度 cm、
PNOR=6.25e8、电流 Σaj·spo·ha = kA）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 耦合契约数据类（纯声明；M1/M2 迁至 geometry.py / state.py / ledger.py）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EqGeom:
    """平衡 → 输运的几何快照（§3.1）。由 stage 从 ptoke1 / m10_equil2 状态提取。"""

    rho: np.ndarray        # 归一化小半径网格 [0,1]，长度 n（= S.n_m.n）
    s_rho: np.ndarray      # dmod cde 扩散网格（difmf3 用）
    Vp: np.ndarray         # V'(ρ)，m^3（由 mid2.vi/ha 与 cont13e.rmag 换算）
    g2: np.ndarray         # ⟨g²⟩ = ⟨(∇ρ)²/R²⟩ 几何因子，m^-2
    R0: float              # 大半径，m
    B0: float              # 真空场，T
    a: float               # 小半径，m
    q: np.ndarray          # q(ρ)
    psi: np.ndarray        # ψ(ρ)（由 difmf3 状态提供）
    time_stamp: float      # 平衡快照时刻（s），供亚步滞后判断


@dataclass
class CurrentHandoff:
    """输运 → difmf3 的电流交接（§3.4）。stage 是唯一写者。"""

    sigma: np.ndarray      # S/m（difmf3 电阻率输入，替代其内部 σ 或对齐 sigk）
    j_bs: np.ndarray       # A/m^2 自举电流（Sauter）
    j_ni: np.ndarray       # A/m^2 非感应总驱动 = j_ec + j_nb（含回流修正）
    j_total_kA: float      # ∫j_ni dA [kA]，账本用


# TransportState / TransportView / LedgerReport 由 state.py / ledger.py 定义（M0/M1/M2），
# 此处仅以字符串注解前向引用，避免提前落地数据类。


# ---------------------------------------------------------------------------
# ① 平衡耦合（ptoke1 / m10_equil2）→ EqGeom
# ---------------------------------------------------------------------------


def read_geom(S: Any) -> EqGeom:
    """从平衡保留件状态提取 EqGeom。

    输入 S 为 DINA 状态（DState / COMMON 块聚合，M3 起才实际传入）。
    平衡每步（free_step 内 ptoke1 都跑）重建一次 EqGeom；输运亚步内几何冻结
    （§3.1 刷新策略）。读取字段：mid2.vi/ha、cont13e.rmag、ge7.eu 等 → SI。

    返回：EqGeom（rho/s_rho/Vp/g2/R0/B0/a/q/psi/time_stamp）。
    """
    raise NotImplementedError("M0 骨架：read_geom 于 M0/M3 实现")


# ---------------------------------------------------------------------------
# ② 电流扩散耦合（difmf3）← CurrentHandoff
# ---------------------------------------------------------------------------


def write_handoff(S: Any, h: CurrentHandoff) -> None:
    """把输运给出的电流交接写回 difmf3 现有输入数组（§3.4/§5.2）。

    σ 写 difmf3 电阻率输入（对齐 sigk）；j_bs 写 Sauter 自举通道；
    j_ni 写非感应驱动电流通道（aj_cd / aj0_ech2，归一到 Σaj·spo·ha = kA，
    spec §0.1 约定）。不改 difmf3 内核；输运每步给一次，一步滞后（DINA 原时序）。
    """
    raise NotImplementedError("M0 骨架：write_handoff 于 M3 实现")


# ---------------------------------------------------------------------------
# ③ 控制器耦合（m8_time_step / m9_driver）← dt 建议
# ---------------------------------------------------------------------------


def suggest_dt(S: Any, tp: "TransportState", dt_cur: float) -> float:
    """向控制器输出 dt 建议（§4.3.4）。

    返回 dt_rec = min(dt_cfl, dt_convergence)；m8_time_step 取 min(dt_rec, 其它约束)
    生效，控制器保留最终决定权。事件亚步（弹丸沉积、NBI 启停沿）在 [t, t+dt] 内
    按事件时刻切分（§4.3.3），也由本接口把亚步切分结果带出。
    """
    raise NotImplementedError("M0 骨架：suggest_dt 于 M2/M3 实现")


# ---------------------------------------------------------------------------
# 状态剖面 adapter（§3.5）
# ---------------------------------------------------------------------------


def read_view(S: Any) -> "TransportView":
    """读方向：DINA 状态（en1/en2/ge 字段）→ SI 剖面只读视图（n, ne, Te, Ti…）。"""
    raise NotImplementedError("M0 骨架：read_view 于 M0/M1 实现")


def write_profiles(S: Any, tp: "TransportState") -> None:
    """写方向：推进后剖面 → en1/en2 字段（下一步 ptoke1 自然吃到，无需额外 β/p' 反馈代码）。"""
    raise NotImplementedError("M0 骨架：write_profiles 于 M3 实现")


def write_diag(S: Any, led: "LedgerReport") -> None:
    """诊断写回：账本报告 → 诊断表 / memo。"""
    raise NotImplementedError("M0 骨架：write_diag 于 M1/M3 实现")
