"""tp1d.ledger — 源项账本（从 SourceSet + TransportView 读，不再读 dmod COMMON）。

复刻 scripts/source_ledger.py 的逐通道语义（input vs integral vs rel_err vs status），
但数据来源是 ``assemble()`` 产出的 ``SourceSet``（架构 §3.2 规则 2：账本只读 sources）
与 ``stage.read_view`` 的 SI 视图。13 能量通道 + 净值与 source_ledger 逐字段对齐，
供 W38 parity 脚本做「新账本 vs 旧账本」机器精度比对。

numpy-only，禁 import cedes.dmod。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LedgerRow:
    channel: str      # 通道名（中文，与 source_ledger 一致）
    kind: str         # "heating" | "loss" | "exchange" | "particle" | "current" | "internal"
    input: float      # 输入功率（MW）或注入率（s^-1）——参考值
    integral: float   # 体积积分值（MW）或源积分
    rel_err: float    # |integral - input| / |input|（input=0 时记 0 或 nan）
    status: str       # OK / WARN / OFF / INFO
    note: str = ""

    def as_dict(self):
        return dict(channel=self.channel, kind=self.kind, input=self.input,
                    integral=self.integral, rel_err=self.rel_err,
                    status=self.status, note=self.note)


def _rel(input_: float, integral: float) -> float:
    if abs(input_) > 0.0:
        return abs(integral - input_) / abs(input_)
    return 0.0 if abs(integral) <= 1e-12 else float("nan")


def _status(rel: float, tol: float, default: str) -> str:
    if default != "OK":
        return default
    if not np.isfinite(rel) or rel > tol:
        return "WARN"
    return "OK"


def _integrate_MW(q_si, dV) -> float:
    """SI 源密度体积积分 → MW（对齐 source_ledger._vol_mw 权重）。"""
    if q_si is None:
        return 0.0
    return float(np.sum(np.asarray(q_si, dtype=np.float64) * np.asarray(dV, dtype=np.float64))) / 1.0e6


def _integrate_rate(S_D, dV) -> float:
    """粒子源密度 S_D [1/(m³·s)] 体积积分 → 注入率 [s⁻¹]（F9：非 MW 语义）。"""
    if S_D is None:
        return 0.0
    return float(np.sum(np.asarray(S_D, dtype=np.float64) * np.asarray(dV, dtype=np.float64)))


def _integrate_kA(j_cd, rho, dV, R0, a) -> float:
    """电流密度环向面积分 → kA（dA = dV/(2πR)，轴处 rho≈0 置零）。"""
    if j_cd is None:
        return 0.0
    R = R0 + a * np.asarray(rho, dtype=np.float64)
    dA = np.asarray(dV, dtype=np.float64) / (2.0 * np.pi * R)
    dA = np.where(np.abs(np.asarray(rho, dtype=np.float64)) < 1e-12, 0.0, dA)
    return float(np.sum(np.asarray(j_cd, dtype=np.float64) * dA)) / 1.0e3


def _spec_integral(spec, view) -> float:
    """按 meta["kind"] 计算单个 SourceSpec 的账本积分值（MW 或 kA）。"""
    kind = spec.meta.get("kind", "heating")
    if kind == "current":
        return _integrate_kA(spec.j_cd, view.rho, view.dV, view.R0, view.a)
    if kind == "exchange":
        return _integrate_MW(spec.P_i, view.dV)          # e→i 转移 = ∫P_i dV
    if kind == "loss":
        if spec.P_e is None:
            return float(spec.meta.get("input", 0.0) or 0.0)   # 标量损耗（线辐射）
        return _integrate_MW(spec.P_e, view.dV)          # P_e 已负号
    if kind == "particle":
        return _integrate_rate(spec.S_D, view.dV)        # ∫S_D dV = 注入率（s⁻¹，F9）
    # heating（含分量/标量）
    if spec.P_e is None and spec.P_i is None:
        # 标量分量（emo_e / emo_i）：积分 == 输入，恒等
        return float(spec.meta.get("input", 0.0) or 0.0)
    return _integrate_MW(spec.P_e, view.dV) + _integrate_MW(spec.P_i, view.dV)


def _spec_input(spec, integral: float) -> float:
    inp = spec.meta.get("input", None)
    if inp is None:
        return integral  # 自洽通道：input == integral
    return float(inp)


def compute_ledger(sourceset, view, tol: float = 1.0e-6) -> list[LedgerRow]:
    """13 能量通道账本（含净值），与 source_ledger.compute_ledger 逐字段对齐。

    ``sourceset`` 是 assemble() 输出；``view`` 是 stage.read_view 的 SI 视图。
    数据全部来自 sourceset.sources（不再读 dmod COMMON）。净值 heat/loss 由
    merge=True 的 heating / loss 源积分累加（ech/emo 分量 merge=False 排除）。
    """
    rows: list[LedgerRow] = []
    heat_sum = 0.0
    loss_sum = 0.0

    for spec in sourceset.sources:
        kind = spec.meta.get("kind", "heating")
        if kind in ("current", "particle"):
            continue  # 非能量通道（ECCD/弹丸/气喷）由 compute_aux_channels 处理
        integral = _spec_integral(spec, view)
        input_ = _spec_input(spec, integral)
        rel = _rel(input_, integral)
        status = _status(rel, tol, spec.meta.get("status", "OK"))
        rows.append(LedgerRow(spec.name, kind, input_, integral, rel, status,
                              spec.meta.get("note", "")))
        if kind == "heating" and spec.meta.get("merge", True):
            heat_sum += integral
        elif kind == "loss":
            loss_sum += integral

    # 净值（信息性）：加热（merge=True 的 heating）之和 + 损耗（loss）之和
    net = heat_sum + loss_sum
    rows.append(LedgerRow("加热-损耗净值", "internal", net, net, 0.0, "INFO",
                          f"加热 {heat_sum:.4g} MW，损耗 {loss_sum:.4g} MW（不含输运）"))
    return rows


def compute_aux_channels(sourceset, view, tol: float = 1.0e-6) -> list[LedgerRow]:
    """非能量通道（ECCD 电流 / 弹丸 / 气喷粒子源），从 SourceSet 读。"""
    rows: list[LedgerRow] = []
    for spec in sourceset.sources:
        kind = spec.meta.get("kind", "heating")
        if kind not in ("current", "particle"):
            continue
        integral = _spec_integral(spec, view)
        input_ = _spec_input(spec, integral)
        rel = _rel(input_, integral)
        status = _status(rel, tol, spec.meta.get("status", "OK"))
        rows.append(LedgerRow(spec.name, kind, input_, integral, rel, status,
                              spec.meta.get("note", "")))
    return rows


def compute_particle_balance(view, tol: float = 1.0e-6) -> list[LedgerRow]:
    """粒子账本（1-D 相）：编程密度跟踪（对齐 source_ledger.compute_particle_balance）。"""
    prog = float(view.pd0_p) * 0.1
    n_d = float(view.n_d_s)
    rel = _rel(prog, n_d)
    status = _status(rel, tol, "OK")
    return [LedgerRow("气喷·编程密度跟踪", "particle", prog, n_d, rel, status,
                      f"n_d_s={n_d:.6g} vs pd0_p×0.1={prog:.6g}（n_dd_read 直接编程）")]


K_BOLTZ = 1.602177e-19  # J/eV（能量方程 u = 1.5·n·k·T）


def compute_boundary_cond(te, ti, chi_e_g2, chi_i_g2, ne, rho, Vp):
    """i=49（最外格点，ρ=1）传导边界损失 P_cond（m3_coupling_spec §7⑤ / W48 ⑥）。

    边界面 j=n-2（格点 n-2 与 Dirichlet 边值 n-1 之间）的热通量：
        P_cond = k·Vp_f·n_f·κ_f·(T[n-2] − T[n-1]) / Δρ
    其中 Vp_f/n_f/κ_f 取面两侧平均（与 solver._face_coeff 同口径），κ=χ⟨g²⟩；
    T[n-1] 为 Dirichlet 边值（100 eV，由 read_view 的 te[-1]/ti[-1] 给出）。
    返回 (P_cond_e_MW, P_cond_i_MW)；正=出流（内部 T[n-2] > 边值）。
    """
    te = np.asarray(te, dtype=np.float64)
    ti = np.asarray(ti, dtype=np.float64)
    chi_e = np.asarray(chi_e_g2, dtype=np.float64)
    chi_i = np.asarray(chi_i_g2, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    Vp = np.asarray(Vp, dtype=np.float64)
    n = len(rho)
    if n < 3:
        return 0.0, 0.0
    j = n - 2
    Vp_f = 0.5 * (Vp[j] + Vp[j + 1])
    n_f = 0.5 * (ne[j] + ne[j + 1])
    kap_e = 0.5 * (chi_e[j] + chi_e[j + 1])
    kap_i = 0.5 * (chi_i[j] + chi_i[j + 1])
    delta = rho[j + 1] - rho[j]
    if delta <= 0.0:
        return 0.0, 0.0
    P_e = K_BOLTZ * Vp_f * n_f * kap_e * (te[j] - te[j + 1]) / delta
    P_i = K_BOLTZ * Vp_f * n_f * kap_i * (ti[j] - ti[j + 1]) / delta
    return P_e / 1.0e6, P_i / 1.0e6


def boundary_cond_row(P_e_MW: float, P_i_MW: float) -> LedgerRow:
    """boundary_cond 账本行（§7⑤）：i=49 传导出流（loss，正=损失）。"""
    total = P_e_MW + P_i_MW
    return LedgerRow("边界传导 P_cond", "loss", total, total, 0.0, "INFO",
                     f"电子 {P_e_MW:.4g} MW，离子 {P_i_MW:.4g} MW（i=49 传导出流）")


def _fmt(x, digits=4):
    return "0" if abs(x) < 1e-12 else f"{x:.{digits}g}"


def render(rows: list[LedgerRow]) -> str:
    lines = [
        "源项账本（体积积分 = 输入功率 / 粒子注入率）",
        "-" * 78,
        f"{'通道':<26}{'输入':>12}{'积分':>12}{'相对误差':>12}  状态",
        "-" * 78,
    ]
    for r in rows:
        rel = "" if not np.isfinite(r.rel_err) else f"{r.rel_err:.3e}"
        lines.append(
            f"{r.channel:<26}{_fmt(r.input):>12}{_fmt(r.integral):>12}{rel:>12}  {r.status}"
            + (f"  # {r.note}" if r.note else ""))
    lines.append("-" * 78)
    bad = [r for r in rows if r.status == "WARN"]
    lines.append(f"闭合判定：{len(rows) - len(bad)}/{len(rows)} 通道 OK"
                 + (f"；{len(bad)} 通道 WARN" if bad else ""))
    return "\n".join(lines)
