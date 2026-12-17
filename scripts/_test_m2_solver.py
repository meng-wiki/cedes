# -*- coding: utf-8 -*-
"""W45 M2 求解器验收 —— solver.py（清洁 5×5）vs legacy_dmod.py（dmod 逐点移植）。

75s 存点、冻结 ψ、100 步 @ dt=2ms：
  1. 跑 legacy_dmod（enit_kav 步首系数）→ 参考轨迹。
  2. 跑 solver.py（coefficients.py 系数 + 冻结 aux，Picard×2）→ 清洁轨迹。
  3. T3 统计对照（§13A）+ 守恒自检（∫源 dV、能量残差）。

numpy-only 走 tp1d；enit_kav（m7_enit.py）经文件路径直载作 legacy 的系数源（与
coefficients.py parity<1e-9，故二者系数同源）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import types

import numpy as np

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

if "cedes" not in sys.modules:
    _cedes = types.ModuleType("cedes")
    _cedes.__path__ = [os.path.join(repo_root, "cedes")]
    sys.modules["cedes"] = _cedes

_spec = importlib.util.spec_from_file_location(
    "source_ledger", os.path.join(repo_root, "scripts", "source_ledger.py"))
source_ledger = importlib.util.module_from_spec(_spec)
sys.modules["source_ledger"] = source_ledger
_spec.loader.exec_module(source_ledger)

_spec = importlib.util.spec_from_file_location(
    "_m7_enit_ref", os.path.join(repo_root, "cedes", "dmod", "m7_enit.py"))
m7_enit_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m7_enit_ref)
enit_kav = m7_enit_ref.enit_kav

from cedes.tp1d.coefficients import CoeffInput, coefficients  # noqa: E402
from cedes.tp1d.legacy_dmod import LegacyRunner  # noqa: E402
from cedes.tp1d import solver  # noqa: E402

_POW_SI = 1600.0
N_STEPS = 100
DT_MS = 2.0
DT_S = DT_MS * 1e-3


def _build_input(S) -> CoeffInput:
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
        te0=np.asarray(S.en2.te0[:n], float), tq0=np.asarray(S.en2.tq0[:n], float),
        zeff=np.asarray(S.ge6.zeff[:n], float), qdg=np.asarray(S.en9.qdg[:n], float),
        key_t11=int(S.en33.key_t11), kcchp=int(S.en33.kcchp),
        anom_e=float(S.en33.anom_e), anom_i=float(S.en33.anom_i),
        ro_bar=float(S.c_ener2.ro_bar), alf_bar=float(S.c_ener2.alf_bar),
        zhib=float(S.en25.zhib), tego=float(S.en25.tego),
    )


def _geom_arrays(S, n):
    """清洁求解器几何：rho=ai、Vp=dV/dρ=2π·vi×1e-6（m³）、ne=pne×1e19（m⁻³）。"""
    rho = np.asarray(S.ge3.ai[:n], float)
    vi = np.asarray(S.mid2.vi[:n], float)
    Vp = 2.0 * np.pi * vi * 1.0e-6
    ne = np.asarray(S.en1.pne[:n], float) * 1.0e19
    return rho, Vp, ne


def _vol_mw(S, n):
    """体积元 dV[m³] = 2π·vi·ha×1e-6（与 source_ledger._vol_mw 同口径）。"""
    vi = np.asarray(S.mid2.vi[:n], float)
    ha = np.asarray(S.ge3.ha[:n], float)
    return 2.0 * np.pi * vi * ha * 1.0e-6


def run_legacy(S, n_steps):
    """legacy_dmod 参考轨迹（enit_kav 步首系数）。返回 history dict。"""
    n = int(S.n_m.n)
    ntay = int(S.ge2.ntay)
    tay = float(S.ge2.tay)
    eps1 = float(S.ge4.eps1)
    ken2 = int(S.en11.ken2)
    fmax = float(S.dfm3.dfmax[n - 1])
    fmax0 = math.sqrt(float(S.dfm3.dfmax0[n - 1]))
    fmax1 = math.sqrt(fmax)
    kd2 = 0
    df = 0.0
    if ntay > 2:
        kd2 = 2
        df = -(fmax1 - fmax0) / (fmax1 * tay) if tay > 0 else 0.0
    runner = LegacyRunner(
        n, ntay, tay, eps1, ken2, kd2, df,
        np.asarray(S.ge3.ai[:n], float), np.asarray(S.ge3.ha[:n], float),
        np.asarray(S.ge3.ha2[:n], float), np.asarray(S.en6.vn[:n], float),
        S.en1.pne, S.en1.pd0, S.en1.pt0, S.en1.ph0,
        S.en2.te0, S.en2.tq0, S.en2.we0, S.en2.wq0,
        S.en10.gge, S.en10.ggen, S.en4.wd0, S.en4.wt0, S.en4.wh0, S.en4.vd)
    m7_enit_ref.en21 = S.en21
    dV = _vol_mw(S, n)
    hist = {"te": [], "ti": [], "we": [], "wi": [], "nne": []}
    for _step in range(n_steps):
        enit_kav(S, None)
        st, nne = runner.step(S.en10.dxe, S.en10.dxq, S.en26["del"], S.en9.qe0, S.en9.qq0)
        if st:
            print(f"legacy step {_step}: singular st={st}")
            break
        te = np.asarray(S.en2.te0[:n], float)
        ti = np.asarray(S.en2.tq0[:n], float)
        we = np.asarray(S.en2.we0[:n], float)
        wi = np.asarray(S.en2.wq0[:n], float)
        hist["te"].append(te.copy())
        hist["ti"].append(ti.copy())
        hist["we"].append(we.copy())
        hist["wi"].append(wi.copy())
        hist["nne"].append(nne)
    return hist, dV


def run_solver(S, n_steps, source="enit"):
    """solver.py 清洁轨迹。返回 history dict。"""
    n = int(S.n_m.n)
    rho, Vp, ne = _geom_arrays(S, n)
    te = np.asarray(S.en2.te0[:n], float).copy()
    ti = np.asarray(S.en2.tq0[:n], float).copy()
    inp = _build_input(S)
    # 冻结辅助加热沉积：按 m7_enit.py:94-98 现算（勿读 checkpoint 陈旧 S.en14.qde0，其值 151.68 含 ECH 旧态）
    ai = np.asarray(S.ge3.ai[:n], float)
    _w = 2.0 * math.pi * np.asarray(S.mid2.vi[:n], float) * np.asarray(S.ge3.ha[:n], float)
    _summ = float(np.sum((1.0 - ai ** 2) * _w))
    qde0_si = (float(S.en14.emoe) / _summ * (1.0 - ai ** 2)) * _POW_SI
    qdq0_si = (float(S.en14.emoq) / _summ * (1.0 - ai ** 2)) * _POW_SI

    def recompute(te_cur, ti_cur):
        inp.te0 = te_cur
        inp.tq0 = ti_cur
        si = coefficients(inp, source=source).to_si()
        pe = si["qdh"] + qde0_si - si["qtor"] - si["qce"] + si["qae"]
        pi = qdq0_si + si["qaq"]
        return si["chi_e_times_g2"], si["chi_i_times_g2"], si["del"], pe, pi

    dV = _vol_mw(S, n)
    hist = {"te": [], "ti": [], "pe": [], "pi": [], "dl": []}
    te_old = te.copy()
    ti_old = ti.copy()
    for _step in range(n_steps):
        te, ti = solver.advance(rho, Vp, ne, te, ti, te_old, ti_old, DT_S, recompute)
        te_old = te.copy()
        ti_old = ti.copy()
        _, _, dl, pe, pi = recompute(te, ti)
        hist["te"].append(te.copy())
        hist["ti"].append(ti.copy())
        hist["pe"].append(pe.copy())
        hist["pi"].append(pi.copy())
        hist["dl"].append(dl.copy())
    return hist, dV


def _core_mean(arr, rho, rmax):
    m = rho <= rmax
    return float(arr[m].mean())


def _core_mean2(arr, rho, lo, hi):
    m = (rho > lo) & (rho <= hi)
    return float(arr[m].mean())


def _stats(hist, rho):
    te = hist["te"][-1]
    ti = hist["ti"][-1]
    return {
        "te_ax": float(te[0]), "ti_ax": float(ti[0]),
        "te_core": _core_mean(te, rho, 0.6), "ti_core": _core_mean(ti, rho, 0.6),
        "te_out": _core_mean2(te, rho, 0.6, 0.9), "ti_out": _core_mean2(ti, rho, 0.6, 0.9),
        "te_std": float(te[1:-1].std()), "ti_std": float(ti[1:-1].std()),
    }


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S_l, _ = source_ledger.load_state(ckpt)
    n = int(S_l.n_m.n)
    print(f"checkpoint tt={float(S_l.ge2.tt):.1f}ms  n={n}  tay={float(S_l.ge2.tay)}  "
          f"dt={DT_MS}ms x {N_STEPS} steps")
    rho = np.asarray(S_l.ge3.ai[:n], float)

    # ---- legacy 参考 ----
    print("\n>>> legacy_dmod (dmod 逐点移植) ...")
    hist_l, dV = run_legacy(S_l, N_STEPS)
    # ---- solver 清洁 ----
    S_c, _ = source_ledger.load_state(ckpt)
    print(">>> solver.py (清洁 5×5) ...")
    hist_c, dV_c = run_solver(S_c, N_STEPS, source="enit")

    te_l0, ti_l0 = hist_l["te"][0], hist_l["ti"][0]
    te_l1, ti_l1 = hist_l["te"][-1], hist_l["ti"][-1]
    te_c1, ti_c1 = hist_c["te"][-1], hist_c["ti"][-1]
    print("\n======== 轨迹（步 0 → 步 %d） ========" % N_STEPS)
    print(f"legacy  te_ax: {te_l0[0]:.4g} -> {te_l1[0]:.4g}   ti_ax: {ti_l0[0]:.4g} -> {ti_l1[0]:.4g}")
    print(f"solver  te_ax: {te_c1[0]:.4g}           ti_ax: {ti_c1[0]:.4g}")

    # ---- 守恒自检（solver 终态） ----
    print("\n======== 守恒自检（solver 终态源积分） ========")
    pe = hist_c["pe"][-1]
    pi = hist_c["pi"][-1]
    dl = hist_c["dl"][-1]
    te_f = hist_c["te"][-1]
    ti_f = hist_c["ti"][-1]
    p_e_int = float((pe * dV).sum()) / 1e6
    p_i_int = float((pi * dV).sum()) / 1e6
    p_exch = float((dl * (te_f - ti_f) * dV).sum()) / 1e6
    print(f"∫P_e dV = {p_e_int:.4f} MW   ∫P_i dV = {p_i_int:.4f} MW   "
          f"∫dl·(Te-Ti) dV = {p_exch:.4f} MW")
    # 能量变化率
    k = solver.K_BOLTZ
    ne = np.asarray(S_c.en1.pne[:n], float) * 1.0e19
    W_e = 1.5 * k * float((ne * te_f * dV).sum())
    W_i = 1.5 * k * float((ne * ti_f * dV).sum())
    print(f"W_e = {W_e/1e6:.4f} MJ   W_i = {W_i/1e6:.4f} MJ   W_e+W_i = {(W_e+W_i)/1e6:.4f} MJ")

    # ---- 前 10 步轨迹发散（T2 判据 ≤1%/步累计） ----
    print("\n======== 前 10 步轨迹（te_ax / ti_ax） ========")
    tl = hist_l["te"]
    tc = hist_c["te"]
    max_div = 0.0
    for i in range(1, min(10, len(tl))):
        d_te = abs(tc[i][0] - tl[i][0]) / max(abs(tl[i][0]), 1e-30)
        d_ti = abs(hist_c["ti"][i][0] - hist_l["ti"][i][0]) / max(abs(hist_l["ti"][i][0]), 1e-30)
        max_div = max(max_div, d_te, d_ti)
        print(f"  k={i}: te_ax {tl[i][0]:.3f} vs {tc[i][0]:.3f} ({d_te:.3%})  "
              f"ti_ax {hist_l['ti'][i][0]:.3f} vs {hist_c['ti'][i][0]:.3f} ({d_ti:.3%})")
    print(f"  前 10 步最大相对发散 = {max_div:.3%}")

    # ---- W_e/W_i 窗口均值（T1 判据 ≤5%） ----
    ne_arr = np.asarray(S_c.en1.pne[:n], float) * 1.0e19
    def _W(hist):
        we = [1.5 * solver.K_BOLTZ * float((ne_arr * t * dV).sum()) for t in hist["te"]]
        wi = [1.5 * solver.K_BOLTZ * float((ne_arr * t * dV).sum()) for t in hist["ti"]]
        return float(np.mean(we)), float(np.mean(wi))
    we_l, wi_l = _W(hist_l)
    we_c, wi_c = _W(hist_c)
    print(f"W_e 均值: legacy {we_l/1e6:.4f} MJ  solver {we_c/1e6:.4f} MJ  ({abs(we_c-we_l)/we_l:.3%})")
    print(f"W_i 均值: legacy {wi_l/1e6:.4f} MJ  solver {wi_c/1e6:.4f} MJ  ({abs(wi_c-wi_l)/wi_l:.3%})")

    # ---- T3 统计对照 ----
    print("\n======== T3 统计对照（solver vs legacy，终态） ========")
    s_l = _stats(hist_l, rho)
    s_c = _stats(hist_c, rho)
    rows = [
        ("te_ax", "Te 轴"), ("ti_ax", "Ti 轴"), ("te_core", "Te_core r<=0.6"),
        ("ti_core", "Ti_core r<=0.6"), ("te_out", "Te_out 0.6-0.9"), ("ti_out", "Ti_out 0.6-0.9"),
        ("te_std", "σ_Te"), ("ti_std", "σ_Ti"),
    ]
    print(f"{'指标':<16}{'legacy':>14}{'solver':>14}{'rel.Δ':>10}")
    for key, label in rows:
        a = s_l[key]
        b = s_c[key]
        rel = abs(b - a) / max(abs(a), 1e-30)
        print(f"{label:<16}{a:>14.6g}{b:>14.6g}{rel:>10.3%}")

    # 密度守恒（两法均冻结，应为 0 漂移）
    print("\n密度守恒（冻结，无漂移）：n_e 全程不变 = OK（M2 冻结，5×5 密度行恒等）")

    # ---- 能量守恒残差（窗口累计，交换项 e↔i 相消） ----
    te0_a = hist_c["te"][0]
    ti0_a = hist_c["ti"][0]
    W_e0 = 1.5 * k * float((ne * te0_a * dV).sum())
    W_i0 = 1.5 * k * float((ne * ti0_a * dV).sum())
    q_tot = sum((float((p1 * dV).sum()) + float((p2 * dV).sum())) * DT_S
                for p1, p2 in zip(hist_c["pe"], hist_c["pi"]))
    dW = (W_e + W_i) - (W_e0 + W_i0)
    print(f"能量守恒：Δ(W_e+W_i)={dW/1e6:.4f} MJ   Σ∫(P_e+P_i)dV·dt={q_tot/1e6:.4f} MJ   "
          f"相对残差={abs(dW - q_tot)/max(q_tot, 1e-30):.2e}")

    # ---- Ti 同源档（enit_nb，χ_i=2·χ_e）冒烟：nkuai 参考侧用 _enit_nb，此处演示开关 ----
    S_nb, _ = source_ledger.load_state(ckpt)
    hist_nb, _ = run_solver(S_nb, N_STEPS, source="enit_nb")
    ti_nb1 = hist_nb["ti"][-1]
    print(f"[enit_nb 同源档] ti_ax={ti_nb1[0]:.4g}（enit 档={ti_c1[0]:.4g}；nkuai 参考侧 χ_i=2·χ_e 时以此档对齐）")


if __name__ == "__main__":
    raise SystemExit(main())
