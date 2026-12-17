"""tp1d.state — TransportState / TransportView（SI 剖面）。

架构契约见 docs/transport_architecture.md §3.5。M1 只需 ``TransportView``
（stage.read_view 返回的只读视图，供 providers 消费）；``TransportState`` 为
可写推进状态（M2 求解器落地）。

单位铁律（spec v1.5 §0.1 + §3.5）：
  - 剖面密度 ne/nd/nt/nh  m⁻³（dmod en1.pne × 1e19）
  - 温度 te/ti            eV（dmod en2.te0 已是 eV × 1.0，_enit_nb.py:86 佐证）
  - 长度 / 体积           m / m³（dmod cm 换算）
  - 源密度 P_e/P_i        W/m³（dmod "MW/cm³×PNOR" 换算，见 stage._POW_SI）
  - 交换系数 dl           W/(m³·eV)（enit_kav:218 的 del，T 用 eV 量纲）
  numpy-only，禁 import cedes.dmod。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from cedes.tp1d.geometry import EqGeom


@dataclass(frozen=True)
class TransportView:
    """DINA 状态 → SI 剖面的只读视图（stage.read_view 产出，providers 唯一输入）。

    场说明（数组长度 n = S.n_m.n，索引 0 为轴、1..n-1 为有效磁面）：
      rho            归一化小半径 [0,1]
      dV             磁面体积元 m³（= 2π·vi·ha × 1e-6，对齐 source_ledger._vol_mw）
      R0 / a         大半径 / 小半径（m）
      ne/nd/nt/nh    电子 / D / T / H 密度（m⁻³）
      te/ti          电子 / 离子温度（eV）
      zeff           有效电荷
      pot            杂质势（Stix 分流用，无量纲）
      ndop/ndh/nij   开关标量（α 开关 / 欧姆开关 / NBI 开关）
      χ 模型标量（F3，冻结，coefficients.py live 系数移植用）：
        key_t11        χ_e 模型分支选择（0/1/2/3）
        anom_e/anom_i  反常电子 / 离子输运增强因子
        kcchp          χ_i 通道开关（1 时 xii = 0.1·dxe）
        ro_bar/alf_bar Coppi-Tang 修正（x11 外区乘法因子）
      原生源项数组（stage 已换算到 SI）：
        q_ohmic      欧姆加热密度（W/m³）
        q_brems      轫致辐射密度（W/m³，损耗为正号存储）
        q_cyclo      回旋辐射密度（W/m³）
        q_qpr        qpr 辐射密度（W/m³）
        q_ecrh       ECRH 沉积密度（W/m³）
        q_de0/q_dq0  总辅助加热电子 / 离子密度（W/m³）
        q_alpha_e/q_alpha_i  α 自热电子 / 离子密度（W/m³）
        q_beam/q_beam_e/q_beam_i  NBI 束总 / 电子 / 离子密度（W/m³）
        sal_power    3.5e6·sal 聚变功率密度（W/m³，α 输入参考）
        dl           交换系数（W/(m³·eV)）
      标量（SI）：
        emoe_W/emoq_W  emo 电子 / 离子输入（W）
        ech_in_MW       ECRH 发射器表功率总和（MW）
        aux_el_MW/aux_iq_MW  辅助高斯电子 / 离子（MW）
        p_c12_e_MW/p_c12_i_MW c_ener12 电子 / 离子积分（MW）
        w_imp_MW       线辐射（MW）
      粒子（0-D）：
        n_d_s/pd0_p/g_v_s  密度 / 编程密度 / 气阀流量
    """

    t_s: float
    rho: np.ndarray
    dV: np.ndarray
    R0: float
    a: float
    ne: np.ndarray
    nd: np.ndarray
    nt: np.ndarray
    te: np.ndarray
    ti: np.ndarray
    zeff: np.ndarray
    pot: np.ndarray
    ndop: float
    ndh: float
    nij: int
    key_t11: int
    anom_e: float
    anom_i: float
    kcchp: int
    ro_bar: float
    alf_bar: float
    q_ohmic: np.ndarray
    q_brems: np.ndarray
    q_cyclo: np.ndarray
    q_qpr: np.ndarray
    q_ecrh: np.ndarray
    q_de0: np.ndarray
    q_dq0: np.ndarray
    q_alpha_e: np.ndarray
    q_alpha_i: np.ndarray
    q_beam: np.ndarray
    q_beam_e: np.ndarray
    q_beam_i: np.ndarray
    sal_power: np.ndarray
    dl: np.ndarray
    emoe_W: float
    emoq_W: float
    ech_in_MW: float
    aux_el_MW: float
    aux_iq_MW: float
    p_c12_e_MW: float
    p_c12_i_MW: float
    w_imp_MW: float
    n_d_s: float
    pd0_p: float
    g_v_s: float


@dataclass
class TransportState:
    """可写推进状态（M2 求解器，§4.2）。F4 扩展：+geom/+zeff/+诊断字段。"""

    geom: "EqGeom"            # 冻结几何引用（geometry.py，F5）
    rho: np.ndarray           # n 长
    ne: np.ndarray            # m⁻³
    nd: np.ndarray            # m⁻³
    nt: np.ndarray            # m⁻³
    te: np.ndarray            # eV
    ti: np.ndarray            # eV
    zeff: np.ndarray          # 冻结（v1）
    t_s: float = 0.0
    # 诊断
    last_dt: float = 0.0
    n_picard: int = 0
    residual: float = 0.0     # 最后一步最大相对增量
