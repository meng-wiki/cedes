"""tp1d.sources — 源项统一接口（SourceConfig / SourceSpec / SourceSet / Provider / 注册表 / assemble）。

架构契约见 docs/transport_architecture.md §3.2。要点：

- ``SourceConfig``：声明式源配置（源名 / 类型 / 功率波形 / 沉积参数），从 YAML config 解析
  （``load_source_configs``）。任务书里「声明式 SourceSpec 从 config 解析」即此物——
  架构 §3.2 的 ``SourceSpec`` 是「单个源在某一时刻的贡献（数组）」，二者职责不同，
  这里分开命名以避免混淆。

- ``SourceSpec``：单个源在某一时刻的贡献（SI，ρ 网格长度 n），严格照 §3.2：
  ``P_e``/``P_i``（W/m³）、``j_cd``（A/m²）、``S_e``/``S_D``/``S_T``（1/(m³·s)）、
  ``meta``（账本「输入 vs 积分」比对直接消费）。

- ``Provider``：统一签名 ``(view, cfg, t_s) -> SourceSpec``，纯函数、不写全局状态。

- ``SourceSet``：``assemble()`` 输出，求解器与账本的唯一来源（合并剖面 + 逐源列表）。

- 单位铁律：SourceSpec 一律 SI；与 DINA COMMON 的换算只在 stage.py（§3.5）。
  numpy-only，禁 import cedes.dmod。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

import numpy as np

# --------------------------------------------------------------------------- #
# 声明式源配置（从 YAML config 解析）
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SourceConfig:
    """单个源的声明式配置（源名 / 类型 / 功率波形 / 沉积参数）。

    字段：
      name       注册名，与 spec 各节一一对应（如 "NBI 慢化"）
      kind       provider 注册键（"nbi" / "ech" / "eccd" / "pellet" / "gas" /
                 "alpha" / "ohmic" / "brems" / "cyclotron" / "qpr" / "line" /
                 "exchange" / "aux"）
      enabled    是否参与 assemble
      power_t_s  功率波形时间节点（s），可为空（固有源）
      power_MW   功率波形节点值（MW），与 power_t_s 等长
      params     沉积 / 模型参数（透传给 provider）
    """

    name: str
    kind: str
    enabled: bool = True
    power_t_s: tuple[float, ...] = ()
    power_MW: tuple[float, ...] = ()
    params: dict = field(default_factory=dict)

    def power_MW_at(self, t_s: float) -> float:
        """分段线性功率波形在时刻 ``t_s``（s）的值；无波形时返回 params["power_MW"] 或 0。"""
        if self.power_t_s and self.power_MW and len(self.power_t_s) >= 2:
            return float(np.interp(t_s, self.power_t_s, self.power_MW))
        return float(self.params.get("power_MW", 0.0))


# --------------------------------------------------------------------------- #
# 单源贡献（SI）
# --------------------------------------------------------------------------- #


@dataclass
class SourceSpec:
    """单个源在某一时刻的贡献（SI，ρ 网格长度 n）——照架构 §3.2。

    ``meta`` 键约定：
      "kind"       "heating" | "loss" | "exchange" | "particle" | "current"
      "input"      输入参考（能量 MW；粒子 1e20 s⁻¹ 注入率 / 1e20 m⁻³ 密度目标）——账本「输入 vs 积分」比对
      "input_unit" "MW" | "1e20_s" | "1e20_m-3"
      "status"     默认状态覆盖："OK" | "INFO" | "OFF"（source_ledger 同语义）
      "note"       账本说明文字
    """

    name: str
    P_e: np.ndarray | None = None
    P_i: np.ndarray | None = None
    j_cd: np.ndarray | None = None
    S_e: np.ndarray | None = None
    S_D: np.ndarray | None = None
    S_T: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Provider 协议 + 注册表
# --------------------------------------------------------------------------- #


class ProviderView(Protocol):  # pragma: no cover - 仅类型注解
    """Provider 的最小只读视图（F1）。

    M2 起 solver 传入「演化视图」（当前 TransportState 的只读视图），包裹类源
    （ohmic/brems/cyclotron/qpr/line/ech/aux/emo_e/emo_i/exchange）据此 live 复算，
    而非读 checkpoint 冻结的 q_* 数组。物理 providers 只依赖这组字段。
    """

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


class Provider(Protocol):  # pragma: no cover - 仅类型注解
    def __call__(self, view: ProviderView, cfg: SourceConfig, t_s: float,
                 dt_s: float = 0.0) -> SourceSpec: ...


REGISTRY: dict[str, Provider] = {}


def register(kind: str):
    """装饰器：把一个 provider 函数注册到 ``REGISTRY[kind]``。"""

    def deco(fn: Provider) -> Provider:
        if kind in REGISTRY:
            raise ValueError(f"provider kind 重复注册: {kind!r}")
        REGISTRY[kind] = fn
        return fn

    return deco


# --------------------------------------------------------------------------- #
# SourceSet（合并）
# --------------------------------------------------------------------------- #


@dataclass
class SourceSet:
    """``assemble()`` 输出：求解器与账本的唯一来源（架构 §3.2 规则 1/2）。"""

    sources: list[SourceSpec]
    P_e: np.ndarray
    P_i: np.ndarray
    j_cd: np.ndarray
    S_e: np.ndarray
    S_D: np.ndarray
    S_T: np.ndarray
    t_s: float = 0.0

    def particle_source_e(self) -> np.ndarray:
        """F8：密度方程电子源 S_e := S_D + S_T（准中性，v1 杂质冻结）。

        providers 不单独输出 S_e；求解器层由本规则合成（§7.4）。
        """
        return self.S_D + self.S_T


def _zeros_like(arr: np.ndarray | None, n: int) -> np.ndarray:
    if arr is not None:
        return np.zeros_like(arr, dtype=np.float64)
    return np.zeros(n, dtype=np.float64)


def _add_channel(dst: np.ndarray, src: np.ndarray | None, label: str,
                 name: str, n: int) -> None:
    """F6：校验通道形状（len==n）与 NaN，然后原地累加。"""
    if src is None:
        return
    arr = np.asarray(src, dtype=np.float64)
    if arr.shape[0] != n:
        raise ValueError(f"source {name!r} 通道 {label} 长度 {arr.shape[0]} != 网格 n={n}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"source {name!r} 通道 {label} 含 NaN/Inf")
    dst += arr


def assemble(configs: list[SourceConfig], view: Any, t_s: float,
             dt_s: float = 0.0) -> SourceSet:
    """按 config 列表装配 SourceSet：逐源调用 provider，合并各通道剖面。

    规则（架构 §3.2 + M2 F1/F6/F7/F8）：
    - provider 是纯函数：``(view, cfg, t_s, dt_s) -> SourceSpec``，不写全局状态；
    - 禁用的 config 跳过；kind 未注册时抛 ``KeyError``（fail-fast，防静默漏源）；
    - ``dt_s``（F7）：事件亚步时间窗，M3 弹丸在 [t, t+dt] 内分摊沉积用，默认 0 向后兼容；
    - ``meta["merge"]``（F2/F6）：True ⇔ 并入求解器合并剖面；False ⇔ 仅账本行
      （ECRH/emo 分量、交换内部转移不并入合并剖面）；
    - 形状校验（F6）：各通道 ``len == n`` 断言 + NaN fail-fast，防静默广播/错位；
    - S_e（F8）：providers 不单独出 S_e，求解器用 ``SourceSet.particle_source_e()``
      按 S_e := S_D + S_T 合成（v1 杂质冻结）。
    """
    n = int(view.rho.shape[0])
    sources: list[SourceSpec] = []
    for cfg in configs:
        if not cfg.enabled:
            continue
        provider = REGISTRY.get(cfg.kind)
        if provider is None:
            raise KeyError(
                f"未注册的源类型 kind={cfg.kind!r}（source {cfg.name!r}）。"
                f" 已注册: {sorted(REGISTRY)}"
            )
        sources.append(provider(view, cfg, t_s, dt_s=dt_s))

    P_e = _zeros_like(sources[0].P_e if sources else None, n)
    P_i = _zeros_like(P_e, n)
    j_cd = _zeros_like(P_e, n)
    S_e = _zeros_like(P_e, n)
    S_D = _zeros_like(P_e, n)
    S_T = _zeros_like(P_e, n)
    for s in sources:
        if not s.meta.get("merge", True):
            continue  # 对账/分量通道（如 ECRH 沉积、emo 分量、交换），不并入合并剖面
        _add_channel(P_e, s.P_e, "P_e", s.name, n)
        _add_channel(P_i, s.P_i, "P_i", s.name, n)
        _add_channel(j_cd, s.j_cd, "j_cd", s.name, n)
        _add_channel(S_e, s.S_e, "S_e", s.name, n)
        _add_channel(S_D, s.S_D, "S_D", s.name, n)
        _add_channel(S_T, s.S_T, "S_T", s.name, n)
    return SourceSet(sources, P_e, P_i, j_cd, S_e, S_D, S_T, t_s)


# --------------------------------------------------------------------------- #
# 从 YAML config 解析 SourceConfig 列表
# --------------------------------------------------------------------------- #


def _cfg_section(cfg: Mapping, *path: str, default=None):
    cur: Any = cfg
    for p in path:
        if not isinstance(cur, Mapping) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _tuple_or_empty(v) -> tuple[float, ...]:
    if v is None:
        return ()
    return tuple(float(x) for x in v)


def load_source_configs(cfg: Mapping) -> list[SourceConfig]:
    """从 ``configs/iter_15MA_full_discharge.yaml`` 结构解析全部源配置。

    固有源（欧姆 / 轫致 / 回旋 / qpr / 线辐射 / 交换 / α / 总辅助）恒启用（dmod 始终
    计算它们，无 config 开关）；波形 / 可开关源（NBI / ECRH / ECCD / 弹丸 / 气喷）
    读对应节。禁用项仍返回（``enabled=False``），供账本如实报告 OFF 通道。
    """
    ech = _cfg_section(cfg, "heating", "ech", "params", default={}) or {}
    ec_cd = _cfg_section(cfg, "heating", "ech", "ec_cd", default={}) or {}
    nbi = _cfg_section(cfg, "heating", "nbi", default={}) or {}
    pel = _cfg_section(cfg, "fueling", "pellet", default={}) or {}
    gas = _cfg_section(cfg, "fueling", "gas", default={}) or {}
    density = _cfg_section(cfg, "transport", "density", default={}) or {}

    # 顺序对齐 source_ledger 账本通道（便于 parity 逐通道比对）。固有源（欧姆 /
    # emo / 总辅助 / alpha / 轫致 / 回旋 / qpr / 线辐射 / 交换）恒启用（dmod 始终
    # 计算，无 config 开关）；可开关源（ECRH / NBI / ECCD / 弹丸 / 气喷）读对应节。
    out: list[SourceConfig] = []
    out.append(SourceConfig("欧姆加热 P_ohm", "ohmic"))
    out.append(SourceConfig(
        "ECRH 沉积", "ech",
        power_t_s=_tuple_or_empty(ech.get("power_t_s")),
        power_MW=_tuple_or_empty(ech.get("power_MW")),
        params=dict(ech),
    ))
    out.append(SourceConfig("emo 电子沉积", "emo_e"))
    out.append(SourceConfig("emo 离子沉积", "emo_i"))
    out.append(SourceConfig("总辅助加热 qde0+qdq0", "aux"))
    out.append(SourceConfig("alpha 加热", "alpha"))
    out.append(SourceConfig(
        "NBI 慢化（P_e+P_i 分流和）", "nbi",
        enabled=bool(nbi.get("enabled", False)),
        power_t_s=_tuple_or_empty(nbi.get("power_t_s")),
        power_MW=_tuple_or_empty(nbi.get("power_MW")),
        params=dict(nbi),
    ))
    out.append(SourceConfig("轫致辐射", "brems"))
    out.append(SourceConfig("回旋辐射", "cyclotron"))
    out.append(SourceConfig("qpr 辐射", "qpr"))
    out.append(SourceConfig("线辐射 w_imp", "line"))
    out.append(SourceConfig("电子-离子交换", "exchange"))
    out.append(SourceConfig(
        "ECCD 电流驱动", "eccd",
        enabled=bool(ec_cd.get("enabled", False)),
        power_t_s=_tuple_or_empty(ech.get("power_t_s")),
        power_MW=_tuple_or_empty(ech.get("power_MW")),
        params={**dict(ech), **dict(ec_cd)},
    ))
    out.append(SourceConfig(
        "弹丸加料", "pellet",
        enabled=bool(pel.get("enabled", False)),
        params=dict(pel),
    ))
    out.append(SourceConfig(
        "气喷加料", "gas",
        enabled=bool(gas.get("enabled", True)),
        power_t_s=_tuple_or_empty(gas.get("t_s")),
        params={**dict(gas), "track_tau_s": float(density.get("track_tau_s", 0.0) or 0.0)},
    ))

    return out
