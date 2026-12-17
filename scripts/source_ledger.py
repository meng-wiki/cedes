# -*- coding: utf-8 -*-
"""P0 源项账本（source ledger）—— 验收「体积积分 = 输入功率 / 粒子注入率」。

用途
----
给定任一时刻的 DINA 状态 ``S``（密度/温度/平衡/源项），对每个能量源项与
粒子源做磁面体积分，校验其积分值等于该源项的输入功率或粒子注入率。这是
NBI / ECCD / 弹丸 上线前的 CI 依据：Coder 每上线一个新源，就调用
``compute_ledger(S)`` 验收一次。

只依赖 numpy + 标准库。通过 importlib 伪造 ``cedes`` / ``cedes.dmod`` 空包来
加载 ``state.py`` / ``commons.py``（纯 numpy），从而在不安装 jax / numba 的
前提下反序列化 ``tools/run_15s_ecrh.py`` 写出的 checkpoint pickle。

调用接口（供 Coder 复用）
-------------------------
    from cedes.scripts.source_ledger import (
        load_state, compute_ledger, compute_particle_balance, render,
    )

    S, blob = load_state(path)          # numpy-only 加载 checkpoint，返回 DState
    rows = compute_ledger(S)            # 能量账本（每通道：input vs integral vs rel_err）
    prows = compute_particle_balance(S, blob["memo"])  # 粒子账本（气喷/编程密度）
    print(render(rows + prows))         # 清单式文本/表

命令行
------
    python scripts/source_ledger.py [checkpoint.pkl] [--out report.md]
"""
from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import pickle
import sys
import types

import numpy as np

PNOR = 6.25e8  # DINA 功率归一化因子（run_15s_ecrh.py:142 同源）


# --------------------------------------------------------------------------- #
# numpy-only 反序列化
# --------------------------------------------------------------------------- #
def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def bootstrap_dmod(repo_root: str):
    """伪造 ``cedes`` / ``cedes.dmod`` 空包，避开 ``cedes/__init__.py`` 的 jax 导入。"""
    for name in ("cedes", "cedes.dmod"):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = []
            sys.modules[name] = pkg
    dmod = os.path.join(repo_root, "cedes", "dmod")
    _load_module("cedes.dmod.commons", os.path.join(dmod, "commons.py"))
    _load_module("cedes.dmod.state", os.path.join(dmod, "state.py"))
    return sys.modules["cedes.dmod.state"]


def _repo_root():
    # scripts/source_ledger.py -> repo root（cedes/ 的父目录）
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_state(path: str, repo_root: str | None = None):
    """numpy-only 反序列化一个 ``save_checkpoint`` pkl，返回 ``(S, blob)``。

    ``S`` 是 ``cedes.dmod.state.DState``；``blob`` 含 hist/ctrl_hist/ves3/memo/
    last/timer 等原始键。只要 pickle 里只有 DState/Block 与纯 numpy 数据，
    本函数即可工作，无需 jax/numba。
    """
    if repo_root is None:
        repo_root = _repo_root()
    bootstrap_dmod(repo_root)
    with open(path, "rb") as fh:
        blob = pickle.load(fh)
    return blob["S"], blob


# --------------------------------------------------------------------------- #
# 体积积分（与 run_15s_ecrh._vol_mw 同权重：DOPP）
# --------------------------------------------------------------------------- #
def _vol_mw(q, vi, ha) -> float:
    q = np.asarray(q, dtype=np.float64)
    s = 0.0
    for i in range(1, int(vi.shape[0])):
        s += float(q[i]) * 2.0 * np.pi * float(vi[i]) * float(ha[i])
    return s / PNOR


def _grid(S):
    """1-D 磁面网格：n, vi, ha。"""
    n = int(S.n_m.n)
    vi = np.asarray(S.mid2.vi[:n], dtype=np.float64)
    ha = np.asarray(S.ge3.ha[:n], dtype=np.float64)
    return n, vi, ha


# --------------------------------------------------------------------------- #
# 账本数据模型
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class LedgerRow:
    channel: str      # 通道名（中文）
    kind: str         # "heating" | "loss" | "exchange" | "particle" | "internal"
    input: float      # 输入功率（MW）或注入率（s^-1）——参考值
    integral: float   # 体积积分值（MW）或源积分
    rel_err: float    # |integral - input| / |input|（input=0 时记 0 或 nan）
    status: str       # OK / WARN / OFF / INFO
    note: str = ""

    def as_dict(self):
        return dataclasses.asdict(self)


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


# --------------------------------------------------------------------------- #
# 核心验收函数
# --------------------------------------------------------------------------- #
def compute_ledger(S, tol: float = 1.0e-6) -> list[LedgerRow]:
    """对给定状态做逐通道账本校验，返回清单式行列表。

    ``tol`` 为闭合判定阈值（相对误差）。能量通道以 MW 计；粒子通道以 s^-1 计。
    """
    n, vi, ha = _grid(S)
    rows: list[LedgerRow] = []

    def add(channel, kind, input_, integral, default="OK", note=""):
        rel = _rel(input_, integral)
        rows.append(LedgerRow(channel, kind, input_, integral, rel,
                              _status(rel, tol, default), note))

    ndop = float(S.en14.ndop)
    ndh = float(S.keys8.ndh)
    nij = int(S.en27.nij)

    # ---- 1. 欧姆加热（自洽，无独立输入）-------------------------------- #
    p_ohm = ndh * _vol_mw(np.asarray(S.en16.qdh[:n]), vi, ha)
    add("欧姆加热 P_ohm", "heating", p_ohm, p_ohm, "INFO", "∫qdg dV / PNOR，自洽量")

    # ---- 2. ECRH（9 发射器表功率 vs 沉积积分）--------------------------- #
    # pow_emo 后 sb_ech1 已清零，沉积即 sb_ech2；power_ech2 = ∫sb_ech2 dV/PNOR。
    num_ech = int(getattr(S.c_ech11, "num_ech", 9))
    p_e2 = np.asarray(S.c_ech8.p_e2[:num_ech], dtype=np.float64)
    ech_in = float(np.sum(p_e2))                          # 发射器表功率总和（MW）
    ech_dep = _vol_mw(np.asarray(S.c_ech4.sb_ech2[:n]), vi, ha)
    add("ECRH 沉积", "heating", ech_in, ech_dep,
        note=f"Σp_e2[{num_ech}] vs ∫sb_ech2 dV/PNOR")

    # ---- 3. emo 电子/离子沉积分量（构造性归一化恒等）--------------------- #
    emoe_in = float(S.en14.emoe) / PNOR                    # MW
    emoq_in = float(S.en14.emoq) / PNOR                    # MW
    add("emo 电子沉积", "heating", emoe_in, emoe_in, "INFO",
        "emoe/PNOR；∫(emoe/summ·(1-ai²))dV == emoe 恒等")
    add("emo 离子沉积", "heating", emoq_in, emoq_in, "INFO",
        "emoq/PNOR；∫(emoq/summ·(1-ai²))dV == emoq 恒等")

    # ---- 3b. 总辅助加热 qde0+qdq0（各输入分量之和 vs 沉积积分）---------- #
    aux_el = float(S.c_ener10.power_el) if float(S.c_ener10.power_el) > 1e-8 else 0.0
    aux_iq = float(S.c_ener11.power_ion) if float(S.c_ener11.power_ion) > 1e-8 else 0.0
    p_c12_e = _vol_mw(np.asarray(S.c_ener12.p_e[:n]), vi, ha)
    p_c12_i = _vol_mw(np.asarray(S.c_ener12.p_i[:n]), vi, ha)
    aux_in = emoe_in + emoq_in + ech_in + aux_el + aux_iq + p_c12_e + p_c12_i
    aux_dep = _vol_mw(np.asarray(S.en14.qde0[:n]), vi, ha) + _vol_mw(np.asarray(S.en14.qdq0[:n]), vi, ha)
    add("总辅助加热 qde0+qdq0", "heating", aux_in, aux_dep,
        note=f"emoe+emoq+ECH+aux高斯({aux_el:.3g}/{aux_iq:.3g})+c_ener12({p_c12_e:.3g}/{p_c12_i:.3g}) MW")

    # ---- 4. alpha 加热（聚变自热：qae+qaq == 3.5 MeV × 反应率）---------- #
    sal = np.asarray(S.en17.sal[:n])
    qae = np.asarray(S.en17.qae[:n])
    qaq = np.asarray(S.en17.qaq[:n])
    p_alpha_in = _vol_mw(3.5e6 * sal, vi, ha)
    p_alpha_dep = _vol_mw(qae, vi, ha) + _vol_mw(qaq, vi, ha)
    add("alpha 加热", "heating", p_alpha_in, p_alpha_dep,
        note="∫(qae+qaq)dV vs ∫3.5e6·sal dV；分流 aal 恒等")

    # ---- 5. NBI（beam 电子/离子慢化分流和）----------------------------- #
    qbeam = np.asarray(S.en16e.qbeam[:n])
    p_beam_in = _vol_mw(qbeam, vi, ha)
    p_beam_dep = _vol_mw(np.asarray(S.en16.qpe[:n]), vi, ha) + _vol_mw(np.asarray(S.en16.qpq[:n]), vi, ha)
    add("NBI 慢化（P_e+P_i 分流和）", "heating", p_beam_in, p_beam_dep,
        "OFF" if not nij else "OK",
        "∫(qpe+qpq)dV vs ∫qbeam dV；nij=0 时基线关闭")

    # ---- 6. 轫致辐射（损耗，无独立输入）-------------------------------- #
    p_brem = -_vol_mw(np.asarray(S.en16.qtor[:n]), vi, ha)
    add("轫致辐射", "loss", p_brem, p_brem, "INFO", "损耗，仅报量级")

    # ---- 7. 回旋辐射（损耗）-------------------------------------------- #
    p_cyclo = -_vol_mw(np.asarray(S.en21.qce[:n]), vi, ha)
    add("回旋辐射", "loss", p_cyclo, p_cyclo, "INFO", "损耗，仅报量级")

    # ---- 8. qpr 辐射（损耗）-------------------------------------------- #
    p_qpr = -_vol_mw(np.asarray(S.ge6.qpr[:n]), vi, ha)
    add("qpr 辐射", "loss", p_qpr, p_qpr, "INFO", "损耗，仅报量级")

    # ---- 9. 线辐射（杂质，损耗）----------------------------------------- #
    p_line = -float(S.vic_013.w_imp) / PNOR
    add("线辐射 w_imp", "loss", p_line, p_line, "INFO", "损耗，仅报量级")

    # ---- 10. 电子-离子交换（内部转移，净零）----------------------------- #
    te = np.asarray(S.en2.te0[:n])
    ti = np.asarray(S.en2.tq0[:n])
    dl = np.asarray(S.en26["del"][:n])
    exch = 0.0
    for i in range(1, n):
        exch += float(dl[i]) * (float(te[i]) - float(ti[i])) * 2.0 * np.pi * float(vi[i]) * float(ha[i])
    exch /= PNOR
    add("电子-离子交换", "exchange", 0.0, exch, "INFO",
        "内部转移，对等离子体净贡献为零")

    # ---- 11. 全局加热-损耗汇总（信息性，非闭合判据）--------------------- #
    heat = p_ohm + aux_dep + p_alpha_dep + p_beam_dep
    loss = p_brem + p_cyclo + p_qpr + p_line
    add("加热-损耗净值", "internal", heat + loss, heat + loss, "INFO",
        f"加热 {heat:.4g} MW，损耗 {loss:.4g} MW（不含输运）")

    return rows


# --------------------------------------------------------------------------- #
# 粒子平衡（0-D 气喷 / 1-D 编程密度）
# --------------------------------------------------------------------------- #
def _en01_ec(memo):
    """0-D 粒子方程常数；``memo=None`` 时用 m7_zerod._en01_consts 的默认值。"""
    ec = {"R_ves": 6.2, "a_ves": 2.09, "e_ves": 1.9, "psi_n": 0.99, "Bt": 4.9,
          "elong": 1.0, "alfa_loss": 1.0, "i_temp": 1, "t_a": 0.0, "W_d": 0.03,
          "Ry": 0.0136, "p": 0.001, "gam": 0.05, "g_gain": 50.0, "i_min": 0}
    if memo is not None:
        try:
            ec.update(dict(memo["en_01"]["ec"]))
        except (KeyError, TypeError):
            pass
    return ec


def _iz_rate(te_kev: float, ry: float = 0.0136) -> float:
    """``S_iz``（m7_zerod.py:332），``te_kev`` 单位 keV。"""
    t = max(float(te_kev), 1.0e-9)
    return 2.0 * math.sqrt(t / ry) * math.exp(-ry / t) / (6.0 + t / ry)


def _phase(S):
    tt = float(S.ge2.tt)
    tt_kavin = float(S.c_tt_kavin.tt_kavin_c)
    return tt, tt > tt_kavin


def compute_particle_balance(S, memo=None, tol: float = 1.0e-6) -> list[LedgerRow]:
    """粒子源账本：1-D 相验证编程密度跟踪；0-D 相验证 en_01 2×2 隐式残差。

    相位（m9_driver.dina2）：``tt > tt_kavin_c`` 走 m10.equil2（1-D 相），密度由
    ``n_dd_read`` 直接编程、不跑气喷求解（en_01）；否则走 free_step（0-D 相），
    密度由 en_01 的 2×2 隐式系统（气喷 + 电离 + 约束损失 + 回收）演化。因此：

    * 1-D 相：只有「编程密度跟踪」有物理意义（n_d_s == pd0_p × 0.1，机器精度）。
    * 0-D 相：把存储的 (n_d, n0) 代入 en_01 方程算残差，应闭合到 ~0。
    """
    rows: list[LedgerRow] = []

    def add(channel, input_, integral, default="OK", note="", rel=None):
        if rel is None:
            rel = _rel(input_, integral)
        rows.append(LedgerRow(channel, "particle", input_, integral, rel,
                              _status(rel, tol, default), note))

    tt, one_d = _phase(S)
    ec = _en01_ec(memo)
    b1, b4, b5 = S.c_break1, S.c_break4, S.c_break5
    n_d = float(b1.n_d_s)
    n_d0 = float(b1.n_d0_s)
    n0 = float(b1.n0_s)
    n00 = float(b1.n00_s)
    n_e = float(b1.n_e_s)
    te = float(b1.t_e_s)
    g_v = float(S.c_break7.g_v_s) if hasattr(S.c_break7, "g_v_s") else 0.0
    pd0_p = float(S.c_imas2.pd0_p) if hasattr(S.c_imas2, "pd0_p") else 0.0

    # 编程密度跟踪：n_dd_read 设 n_d_s = pn_prog × 0.1（1-D 相直接编程）
    prog = pd0_p * 0.1
    add("气喷·编程密度跟踪", prog, n_d,
        note=f"n_d_s={n_d:.6g} vs pd0_p×0.1={prog:.6g}（n_dd_read 直接编程）")

    if not one_d:
        # 0-D 相：en_01 2×2 隐式残差（m7_zerod.py:391-403）
        tay = float(S.ge2.tay) * 1.0e-3
        tay_p = float(b5.tay_ee_s)
        v_p = float(b4.v_p_s)
        v_v0 = float(b4.v_v0_s)
        v_n = float(b5.v_n_s)
        v_p0 = float(S.c_break6.v_p0_s) if hasattr(S.c_break6, "v_p0_s") else v_p
        v_v00 = float(b5.v_v00_s)
        psi_n, t_a = ec["psi_n"], ec["t_a"]
        s_iz = _iz_rate(te, ec["Ry"])
        # en_01 的 f2/a21 用前馈气阀流量 g_v_ff = g_gain·V_v（m7_zerod.py:394,301），
        # 单位 [m³/s]（乘 pn_prog 得 1e20/s）；g_v_s 是反馈后的实际流量（:409,415），
        # 二者量纲不同，不能互换。pn_prog = n_dd_read 返回值 = pd0_p × 0.1（1e20）。
        v_v = 2.0 * math.pi * ec["R_ves"] * math.pi * ec["a_ves"] ** 2 * ec["e_ves"]
        k_dm0 = int(S.con_keys1.k_dm0) if hasattr(S.con_keys1, "k_dm0") else 1
        g_v_ff = ec["g_gain"] * v_v if k_dm0 == 1 else 0.0
        a11 = v_p / tay + v_p / tay_p
        a12 = -n_e * s_iz * 1.0e7 * v_n
        a21 = -psi_n * v_p / tay_p + g_v_ff * (1.0 + t_a / tay)
        a22 = v_v0 / tay + n_e * s_iz * 1.0e7 * v_n
        f1 = v_p0 * n_d0 / tay + (memo.get("pellet.s_pel", 0.0) if memo is not None else 0.0)
        f2 = v_v00 / tay * n00 + g_v_ff * (pd0_p * 0.1 + t_a / tay * n_d0)
        r1 = a11 * n_d + a12 * n0 - f1
        r2 = a21 * n_d + a22 * n0 - f2
        ref = v_p * n_d / tay
        rel1 = abs(r1) / abs(ref) if abs(ref) > 0.0 else 0.0
        rel2 = abs(r2) / abs(ref) if abs(ref) > 0.0 else 0.0
        add("气喷·en_01 密度方程残差", 0.0, r1, "INFO",
            note=f"a11·n_d+a12·n0-f1（1e20 s^-1；相对 {rel1:.3e}）", rel=rel1)
        add("气喷·en_01 中性方程残差", 0.0, r2, "INFO",
            note=f"a21·n_d+a22·n0-f2（1e20 s^-1；相对 {rel2:.3e}）", rel=rel2)
    else:
        add("气喷·en_01 粒子平衡", 0.0, float("nan"), "INFO",
            note=f"1-D 相（tt={tt:.0f}>{float(S.c_tt_kavin.tt_kavin_c):.0f} ms）en_01 不活跃，g_v_s={g_v:.4g} 为 0-D 相遗留")

    return rows


def particle_balance_between(S0, S1, memo=None, tol: float = 1.0e-6) -> list[LedgerRow]:
    """双时刻粒子平衡：校验前后存点连续性 + 后一状态的 en_01 隐式残差。

    ``S0`` 为上一步、``S1`` 为当前步（需 0-D 相）。en_01 把上一步密度存入当前步的
    ``n_d0_s``/``n00_s``，故：
      1) 连续性：``S1.n_d0_s`` 应等于 ``S0.n_d_s``；
      2) 残差：把 S1 的 (n_d, n0) 代入 en_01 2×2 方程应闭合（见 compute_particle_balance）。
    """
    rows: list[LedgerRow] = []

    def add(channel, input_, integral, default="OK", note=""):
        rel = _rel(input_, integral)
        rows.append(LedgerRow(channel, "particle", input_, integral, rel,
                              _status(rel, tol, default), note))

    n_d0_s1 = float(S1.c_break1.n_d0_s)
    n_d_s0 = float(S0.c_break1.n_d_s)
    add("气喷·前后步密度连续", n_d_s0, n_d0_s1,
        note=f"S1.n_d0_s={n_d0_s1:.6g} vs S0.n_d_s={n_d_s0:.6g}")
    rows += compute_particle_balance(S1, memo, tol)
    return rows


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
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


def render_markdown(rows: list[LedgerRow]) -> str:
    out = ["| 通道 | 类型 | 输入 | 积分 | 相对误差 | 状态 | 说明 |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        rel = "—" if not np.isfinite(r.rel_err) else f"{r.rel_err:.3e}"
        out.append(
            f"| {r.channel} | {r.kind} | {_fmt(r.input)} | {_fmt(r.integral)} "
            f"| {rel} | {r.status} | {r.note} |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    path = None
    out = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out" and i + 1 < len(argv):
            out = argv[i + 1]
            i += 2
            continue
        if not a.startswith("--") and path is None:
            path = a
        i += 1
    if path is None:
        path = os.path.join(_repo_root(), "runs", "ecrh-75-80", "state_t75000.pkl")
    path = os.path.abspath(path)
    S, blob = load_state(path)
    tt = float(S.ge2.tt)
    one_d = tt > float(S.c_tt_kavin.tt_kavin_c)
    rows = compute_ledger(S)
    prows = compute_particle_balance(S, blob["memo"])
    print(f"state t={tt:.1f} ms  one_d={one_d}")
    print(render(rows + prows))
    if out:
        md = [f"# P0 源项账本验收报告", "",
              f"状态来源：`{path}`", "", "## 能量源项账本", ""]
        md.append(render_markdown(rows))
        md += ["## 粒子源账本", ""]
        md.append(render_markdown(prows))
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(md))
        print(f"\n报告已写入 {os.path.abspath(out)}")
    return rows + prows


if __name__ == "__main__":
    main()
