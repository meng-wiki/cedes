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

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from cedes.tp1d.coefficients import CoeffInput, coefficients
from cedes.tp1d.geometry import EqGeom  # noqa: F401  (read_geom 返回类型；F5 迁入 geometry.py)
from cedes.tp1d.state import TransportView


# ---------------------------------------------------------------------------
# DINA COMMON → SI 换算常数（spec v1.5 §0.1 + §3.5；全部集中在本文件）
# ---------------------------------------------------------------------------
PNOR = 6.25e8       # DINA 功率归一化因子（run_15s_ecrh.py:142 同源）
_POW_SI = 1.0e6 / (PNOR / 1.0e6)   # 1600.0：stored "MW/cm³×PNOR" → W/m³
_DV_SI = 1.0e-6      # 2π·vi·ha (cm³) → m³
_LEN_M = 1.0e-2      # cm → m
_DENS_SI = 1.0e19    # 1e19 m⁻³ → m⁻³
_TEMP_EV = 1.0       # eV → eV（te0/tq0 已是 eV，_enit_nb.py:86 te_k = te0[i]*1e-3 佐证）


def _to_power_density(stored: Any, n: int) -> np.ndarray:
    """stored 源密度（"MW/cm³×PNOR"）→ SI W/m³。"""
    return np.asarray(stored[:n], dtype=np.float64) * _POW_SI


def _integrate_MW(q_si: np.ndarray, dV: np.ndarray) -> float:
    """SI 源密度体积积分 → MW（对齐 source_ledger._vol_mw 的权重）。"""
    return float(np.sum(q_si * dV)) / 1.0e6


# ---------------------------------------------------------------------------
# 耦合契约数据类（EqGeom 已迁 geometry.py；CurrentHandoff 保留在 stage 作唯一写者）
# ---------------------------------------------------------------------------


@dataclass
class CurrentHandoff:
    """输运 → difmf3 的电流交接（§3.4）。stage 是唯一写者。

    M3 口径（docs/m3_coupling_spec.md §3.1）：
      - sigma 存归一电导 sigk（coefficients.sigk 直接给，与 legacy 位级同源，非 SI S/m）；
      - j_bs 存 raw ajb（Sauter，dmod 原单位透传，零舍入；轴修正 ajb[1]=0.5·ajb[2] 已含，
        difmf_1 内部 m6_tpl_cal.py:169 再照抄一遍，幂等）；
      - j_ni 存 SI A/m² 电流密度（非感应 = j_ec+j_nb），写回时按 Σaj0·spo·ha = j_total_kA
        归一（与 ip_ech_1 / nbi_calc 同法）；
      - j_total_kA = ∫j_ni dA [kA]（账本电流通道）。
    """

    sigma: np.ndarray      # 归一电导 sigk（无量纲，M3 口径）
    j_bs: np.ndarray       # raw ajb（Sauter，dmod 原单位透传）
    j_ni: np.ndarray       # SI A/m² 非感应总驱动 = j_ec + j_nb（含回流修正）
    j_total_kA: float      # ∫j_ni dA [kA]，账本用


# TransportState / TransportView / LedgerReport 由 state.py / ledger.py 定义（M0/M1/M2），
# 此处仅以字符串注解前向引用，避免提前落地数据类。


# ---------------------------------------------------------------------------
# M3 耦合辅助（S → CoeffInput / qde0·qdq0 重算）
# ---------------------------------------------------------------------------


def build_coeff_input(S: Any, te=None, ti=None) -> CoeffInput:
    """从 dmod 状态 S 构造 CoeffInput（enit_kav 系数计算输入，dmod 原单位）。

    te/ti 可选覆盖（write_profiles / suggest_dt 用推进后剖面）；缺省读 S.en2.te0/tq0。
    """
    n = int(S.n_m.n)
    return CoeffInput(
        n=n, ai=np.asarray(S.ge3.ai[:n], float), ha=np.asarray(S.ge3.ha[:n], float),
        vi=np.asarray(S.mid2.vi[:n], float), spo=np.asarray(S.mid2.spo[:n], float),
        gra1=np.asarray(S.mid3.gra1[:n], float), gra2=np.asarray(S.mid3.gra2[:n], float),
        a_m=np.asarray(S.mid6.a_m[:n], float), r_m=np.asarray(S.mid6.r_m[:n], float),
        bsq=np.asarray(S.mid7.bsq[:n], float), fasp=np.asarray(S.mid7.fasp[:n], float),
        psi=np.asarray(S.dfm2.psi8[:n], float), dm0=np.asarray(S.dfm2.dm0[:n], float),
        q=np.asarray(S.dfm4.q[:n], float), f=np.asarray(S.dfm4.f[:n], float),
        pi=float(S.ge1.pi), bt=float(S.dfm7.bt0), rs=float(S.ge7.rout), eu=float(S.ge7.eu),
        pne=np.asarray(S.en1.pne[:n], float), pd0=np.asarray(S.en1.pd0[:n], float),
        pt0=np.asarray(S.en1.pt0[:n], float), ph0=np.asarray(S.en1.ph0[:n], float),
        te0=np.asarray(S.en2.te0[:n] if te is None else te, float),
        tq0=np.asarray(S.en2.tq0[:n] if ti is None else ti, float),
        zeff=np.asarray(S.ge6.zeff[:n], float), qdg=np.asarray(S.en9.qdg[:n], float),
        key_t11=int(S.en33.key_t11), kcchp=int(S.en33.kcchp),
        anom_e=float(S.en33.anom_e), anom_i=float(S.en33.anom_i),
        ro_bar=float(S.c_ener2.ro_bar), alf_bar=float(S.c_ener2.alf_bar),
        zhib=float(S.en25.zhib), tego=float(S.en25.tego),
    )


def _aux_gauss(power, ro, dl, ai, w, pnor):
    """Gaussian 沉积（m7_enit.py:57-60 同式；pw 由 enit_kav 强制为 2.0）。"""
    q = np.exp(-np.abs((ro - ai) / dl) ** 2.0)
    return q * (power / np.sum(q * w)) * pnor


def recompute_aux_deposition(S: Any):
    """重算 en14.qde0/qdq0（m7_enit.py:94-116 恒等重构，含 ECH/gauss/c_ener12 项）。

    勿读 checkpoint 陈旧 S.en14.qde0（W44 实测陈旧值含 ECH 旧态）；用本函数按
    enit_kav 步首同式重算，返回 (qde0, qdq0)（dmod 原单位，长度 n）。
    """
    n = int(S.n_m.n)
    s = slice(1, n)
    vi = np.asarray(S.mid2.vi[:n], float)
    ha = np.asarray(S.ge3.ha[:n], float)
    ai = np.asarray(S.ge3.ai[:n], float)
    w = 2.0 * np.pi * vi[s] * ha[s]
    summ = float(np.sum((1.0 - ai[s] ** 2) * w))
    qde0 = np.zeros(n)
    qdq0 = np.zeros(n)
    if summ > 0.0:
        qde0[s] = float(S.en14.emoe) / summ * (1.0 - ai[s] ** 2)
        qdq0[s] = float(S.en14.emoq) / summ * (1.0 - ai[s] ** 2)
    i_ech = int(S.c_ech0.i_ech)
    if i_ech == 1:
        qde0[s] += np.asarray(S.c_ech2.sb_ech1[s], float)
        qde0[s] += np.asarray(S.c_ech4.sb_ech2[s], float)
    if i_ech == 2:
        qde0[s] += np.asarray(S.c_ech6.sb_ech[s], float)
    pnor = 6.25e8
    ce10, ce11 = S.c_ener10, S.c_ener11
    if float(ce10.power_el) > 1.0e-8:
        qde0[s] += _aux_gauss(float(ce10.power_el), float(ce10.ro_el),
                              float(ce10.del_el), ai[s], w, pnor)
    if float(ce11.power_ion) > 1.0e-8:
        qdq0[s] += _aux_gauss(float(ce11.power_ion), float(ce11.ro_ion),
                              float(ce11.del_ion), ai[s], w, pnor)
    qde0[s] += np.asarray(S.c_ener12.p_e[s], float)
    qdq0[s] += np.asarray(S.c_ener12.p_i[s], float)
    return qde0, qdq0


# ---------------------------------------------------------------------------
# ① 平衡耦合（ptoke1 / m10_equil2）→ EqGeom
# ---------------------------------------------------------------------------


def read_geom(S: Any) -> EqGeom:
    """从平衡保留件状态提取活几何 EqGeom（m3_coupling_spec §3.3 字段来源）。

    rho=ge3.a[:n]、dV=2π·mid2.vi·ge3.ha×1e-6、R0=cont13e.rmag×1e-2、a=ge7.eu×1e-2、
    gra2=mid3.gra2（活值；缺失/占位→缺省 1.0 cm⁻² + WARN，gate 3 复核）、
    q=dfm4.q、psi=dfm2.psi8、bt0=dfm7.bt0、s_rho=ρ²、time_stamp=tt（ms，§3.3）。
    平衡每步（free_step/equil2 平衡环）重建一次；输运亚步内几何冻结（§3.1）。
    """
    n = int(S.n_m.n)
    rho = np.asarray(S.ge3.a[:n], dtype=np.float64)
    vi = np.asarray(S.mid2.vi[:n], dtype=np.float64)
    ha = np.asarray(S.ge3.ha[:n], dtype=np.float64)
    dV = (2.0 * np.pi * vi * ha) * _DV_SI
    R0 = float(S.cont13e.rmag) * _LEN_M
    a = float(S.ge7.eu) * _LEN_M
    gra2 = np.asarray(S.mid3.gra2[:n], dtype=np.float64)
    if (not np.isfinite(gra2).all()) or (np.abs(gra2) < 1.0e-30).all():
        warnings.warn("read_geom: gra2 剖面缺失/占位，缺省 1.0 cm⁻²（gate 3 复核）",
                      RuntimeWarning)
        gra2 = np.ones(n, dtype=np.float64)
    q = np.asarray(S.dfm4.q[:n], dtype=np.float64)
    psi = np.asarray(S.dfm2.psi8[:n], dtype=np.float64)
    bt0 = float(S.dfm7.bt0)
    s_rho = rho ** 2
    time_stamp = float(S.ge2.tt)  # ms（§3.3）
    return EqGeom.from_raw(
        rho=rho, dV=dV, R0=R0, a=a, time_stamp=time_stamp,
        gra2=gra2, q=q, psi=psi, bt0=bt0, s_rho=s_rho,
    )


# ---------------------------------------------------------------------------
# ② 电流扩散耦合（difmf3）← CurrentHandoff
# ---------------------------------------------------------------------------


def write_handoff(S: Any, h: CurrentHandoff) -> None:
    """把输运给出的电流交接写回 difmf_1 输入数组（m3_coupling_spec §3.1 表）。

    sigma→dfm8.sigk（归一电导，位级透传）；j_bs→dfm8.ajb（raw Sauter 透传，轴修正
    ajb[1]=0.5·ajb[2] 已含、difmf_1 内幂等重做）；j_ni→dfm9.aj0（按 Σaj0·spo·ha =
    j_total_kA 归一，与 ip_ech_1 / nbi_calc 同法）。不改 difmf_1 内核；一步滞后
    （DINA 原时序 K5）。dmod 线 DIFMF_1 内 kuv=0 暂不用 aj0（契约完整性 + cde 预留）。
    """
    n = int(S.n_m.n)
    S.dfm8.sigk[:n] = np.asarray(h.sigma, dtype=np.float64)
    S.dfm8.ajb[:n] = np.asarray(h.j_bs, dtype=np.float64)
    s = slice(1, n)
    spo = np.asarray(S.mid2.spo[:n], dtype=np.float64)
    ha = np.asarray(S.ge3.ha[:n], dtype=np.float64)
    j_ni = np.asarray(h.j_ni, dtype=np.float64)
    tok = float(np.sum(j_ni[s] * spo[s] * ha[s]))
    if abs(tok) > 1.0e-30:
        S.dfm9.aj0[s] = j_ni[s] * (float(h.j_total_kA) / tok)
    else:
        S.dfm9.aj0[:n] = 0.0


# ---------------------------------------------------------------------------
# ③ 控制器耦合（m8_time_step / m9_driver）← dt 建议
# ---------------------------------------------------------------------------


def suggest_dt(S: Any, tp: "TransportState", dt_cur: float) -> float:
    """向控制器输出 dt 建议（§4.3.4）。M3a 接线：委托 solver.suggest_dt。

    系数用推进后剖面（tp.te/tp.ti）经 coefficients() 现算（M3 基线 enit_nb 档），
    χ⟨g²⟩ 取 chi_e/chi_i；m8_time_step 取 min(dt_rec, 其它约束) 生效，控制器保留
    最终决定权。
    """
    from cedes.tp1d import solver  # 局部导入避免 solver→stage 反向依赖
    inp = build_coeff_input(S, te=np.asarray(tp.te, float), ti=np.asarray(tp.ti, float))
    si = coefficients(inp, source="enit_nb").to_si()
    return solver.suggest_dt(
        np.asarray(tp.geom.rho, float), si["chi_e_times_g2"], si["chi_i_times_g2"],
        np.asarray(tp.te, float), np.asarray(tp.ti, float), dt_cur)


# ---------------------------------------------------------------------------
# 状态剖面 adapter（§3.5）
# ---------------------------------------------------------------------------


def read_view(S: Any) -> "TransportView":
    """读方向：DINA 状态（en1/en2/ge 字段）→ SI 剖面只读视图。

    M1 实现：只读、纯换算（不推进、不写回），把 dmod COMMON 的全部源项剖面与
    剖面量换算成 SI 存进 TransportView。字段映射与 units 校准见 tp1d/state.py
    与 W38 parity 脚本（∫q_ohmic·dV == source_ledger 的欧姆 MW，机器精度）。
    """
    n = int(S.n_m.n)
    vi = np.asarray(S.mid2.vi[:n], dtype=np.float64)
    ha = np.asarray(S.ge3.ha[:n], dtype=np.float64)

    # 几何 / 体积（对齐 source_ledger._vol_mw 权重：i=1..n-1，无末端半宽）
    rho = np.asarray(S.ge3.a[:n], dtype=np.float64)
    dV = (2.0 * np.pi * vi * ha) * _DV_SI
    R0 = float(S.cont13e.rmag) * _LEN_M
    a = float(S.ge7.eu) * _LEN_M

    # 剖面（SI）
    pne = np.asarray(S.en1.pne[:n], dtype=np.float64)
    pd0 = np.asarray(S.en1.pd0[:n], dtype=np.float64)
    pt0 = np.asarray(S.en1.pt0[:n], dtype=np.float64)
    ph0 = np.asarray(S.en1.ph0[:n], dtype=np.float64)
    ne = pne * _DENS_SI
    nd = pd0 * _DENS_SI
    nt = pt0 * _DENS_SI
    te = np.asarray(S.en2.te0[:n], dtype=np.float64) * _TEMP_EV
    ti = np.asarray(S.en2.tq0[:n], dtype=np.float64) * _TEMP_EV
    zeff = np.asarray(S.ge6.zeff[:n], dtype=np.float64)
    pot = (2.0 * pd0 + 3.0 * pt0 + 1.0 * ph0) / np.maximum(ne / _DENS_SI, 1e-30)

    # 开关标量
    ndop = float(S.en14.ndop)
    ndh = float(S.keys8.ndh)
    nij = int(S.en27.nij)
    # χ 模型标量（F3，冻结；coefficients.py live 移植 enit_kav 用）
    key_t11 = int(S.en33.key_t11)
    anom_e = float(S.en33.anom_e)
    anom_i = float(S.en33.anom_i)
    kcchp = int(S.en33.kcchp)
    ro_bar = float(S.c_ener2.ro_bar)
    alf_bar = float(S.c_ener2.alf_bar)

    # 原生源项剖面 → SI W/m³
    q_ohmic = _to_power_density(S.en16.qdh, n)
    q_brems = _to_power_density(S.en16.qtor, n)
    q_cyclo = _to_power_density(S.en21.qce, n)
    q_qpr = _to_power_density(S.ge6.qpr, n)
    q_ecrh = _to_power_density(S.c_ech4.sb_ech2, n)
    q_de0 = _to_power_density(S.en14.qde0, n)
    q_dq0 = _to_power_density(S.en14.qdq0, n)
    q_alpha_e = _to_power_density(S.en17.qae, n)
    q_alpha_i = _to_power_density(S.en17.qaq, n)
    q_beam = _to_power_density(S.en16e.qbeam, n)
    q_beam_e = _to_power_density(S.en16.qpe, n)
    q_beam_i = _to_power_density(S.en16.qpq, n)
    sal_power = _to_power_density(np.asarray(S.en17.sal[:n], dtype=np.float64) * 3.5e6, n)
    dl = np.asarray(S.en26["del"][:n], dtype=np.float64) * _POW_SI

    # 标量（SI）
    emoe_W = float(S.en14.emoe) / PNOR * 1.0e6
    emoq_W = float(S.en14.emoq) / PNOR * 1.0e6
    num_ech = int(getattr(S.c_ech11, "num_ech", 9))
    ech_in_MW = float(np.sum(np.asarray(S.c_ech8.p_e2[:num_ech], dtype=np.float64)))
    aux_el_MW = float(S.c_ener10.power_el) if float(S.c_ener10.power_el) > 1e-8 else 0.0
    aux_iq_MW = float(S.c_ener11.power_ion) if float(S.c_ener11.power_ion) > 1e-8 else 0.0
    p_c12_e_MW = _integrate_MW(_to_power_density(S.c_ener12.p_e, n), dV)
    p_c12_i_MW = _integrate_MW(_to_power_density(S.c_ener12.p_i, n), dV)
    w_imp_MW = float(S.vic_013.w_imp) / PNOR

    # 粒子（0-D）
    n_d_s = float(S.c_break1.n_d_s)
    pd0_p = float(getattr(S.c_imas2, "pd0_p", 0.0))
    g_v_s = float(getattr(S.c_break7, "g_v_s", 0.0))

    return TransportView(
        t_s=float(S.ge2.tt) * 1.0e-3,
        rho=rho, dV=dV, R0=R0, a=a,
        ne=ne, nd=nd, nt=nt, te=te, ti=ti, zeff=zeff, pot=pot,
        ndop=ndop, ndh=ndh, nij=nij,
        key_t11=key_t11, anom_e=anom_e, anom_i=anom_i, kcchp=kcchp,
        ro_bar=ro_bar, alf_bar=alf_bar,
        q_ohmic=q_ohmic, q_brems=q_brems, q_cyclo=q_cyclo, q_qpr=q_qpr,
        q_ecrh=q_ecrh, q_de0=q_de0, q_dq0=q_dq0,
        q_alpha_e=q_alpha_e, q_alpha_i=q_alpha_i,
        q_beam=q_beam, q_beam_e=q_beam_e, q_beam_i=q_beam_i,
        sal_power=sal_power, dl=dl,
        emoe_W=emoe_W, emoq_W=emoq_W, ech_in_MW=ech_in_MW,
        aux_el_MW=aux_el_MW, aux_iq_MW=aux_iq_MW,
        p_c12_e_MW=p_c12_e_MW, p_c12_i_MW=p_c12_i_MW, w_imp_MW=w_imp_MW,
        n_d_s=n_d_s, pd0_p=pd0_p, g_v_s=g_v_s,
    )


def write_profiles(S: Any, tp: "TransportState", source: str = "enit") -> None:
    """写方向：推进后剖面 → en1/en2，且 en9.qe0/qq0 写回（m3_coupling_spec §3.2）。

    ① 剖面：tp.te/ti/ne/nd/nt → en2.te0/tq0、en1.pne/pd0/pt0（dmod 原单位，密度 ÷1e19）。
    ② 源总和：qe0/qq0 用 enit 同式（m7_enit.py:255-257）——
        qe0 = ndh·qdh − qtor − qce + qpe·nij + qae + qde0·ndop
        qq0 = qpq·nij + qaq + qdq0·ndop
    qdh/qtor/qce/qae/qaq 由 coefficients() 现算（raw），qde0/qdq0 由 recompute_aux_deposition
    重算（勿读陈旧 S.en14），qpe/qpq 读 S.en16（enit_kav 已写入的束电子/离子分流）。
    ``source`` 缺省 "enit"（T1 对拍 vs enit_kav，qce×1.0）；M3b 活耦合传 "enit_nb"（qce×1.5）。
    """
    n = int(S.n_m.n)
    S.en2.te0[:n] = np.asarray(tp.te, dtype=np.float64)
    S.en2.tq0[:n] = np.asarray(tp.ti, dtype=np.float64)
    S.en1.pne[:n] = np.asarray(tp.ne, dtype=np.float64) / _DENS_SI
    S.en1.pd0[:n] = np.asarray(tp.nd, dtype=np.float64) / _DENS_SI
    S.en1.pt0[:n] = np.asarray(tp.nt, dtype=np.float64) / _DENS_SI

    coeff = coefficients(build_coeff_input(S), source=source)
    ndh = float(S.keys8.ndh)
    nij = int(S.en27.nij)
    ndop = float(S.en14.ndop)
    qde0, qdq0 = recompute_aux_deposition(S)
    qpe = np.asarray(S.en16.qpe[:n], dtype=np.float64)
    qpq = np.asarray(S.en16.qpq[:n], dtype=np.float64)
    s = slice(1, n)
    S.en9.qe0[s] = (ndh * coeff.qdh[s] - coeff.qtor[s] - coeff.qce[s] + qpe[s] * nij
                    + coeff.qae[s] + qde0[s] * ndop)
    S.en9.qq0[s] = qpq[s] * nij + coeff.qaq[s] + qdq0[s] * ndop


def write_diag(S: Any, led: "LedgerReport") -> str:
    """诊断写回：账本报告 → 渲染字符串（M3a 只渲染；dmod 诊断表接线在 M3b）。

    返回 render(led) 的字符串供控制器日志；boundary_cond（i=49 传导 P_cond）行由
    ledger.boundary_cond_row 生成后并入 led（§7⑤），此处一并渲染。
    """
    from cedes.tp1d.ledger import render
    return render(led)
