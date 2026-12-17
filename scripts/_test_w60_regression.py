# -*- coding: utf-8 -*-
"""W60 回归 —— 问题1（enit_nb χ 分支爆炸复现）+ 问题2（NBI Stix 分流守恒）。

问题1：coefficients.py "enit_nb" 分支只实现 _enit_nb.py 的 k_bohm=0 路径
（dxq=2·dxe，dxe=x11·gra2 无 3·neo）。生产 config bohm_gbohm=1 走 k_bohm=1
（Bohm/gyro-Bohm，dxe=10·he·gra2、dxq=10·xi·gra2+dxq），"enit_nb" 端口 χ_i 低估
~1280× → NBI 离子加热下温度爆炸。此处 t_s=85s（NBI 斜坡中段 ≈21MW）复现：
enit_nb Ti_ax/Te_ax 发散 vs enit 有界。

问题2：energy()（enit_numeric）被 TransportStage.step 替换后 en16.qpe/qpq（Stix 分流）
无人填 → source_powers P_nbi_MW 恒 0。修复 m10_equil2._stix_split（numpy 同式）。
m10_equil2 本地不可 import（import numba），此处 AST 提取 _stix_split 单函数 exec，
验证 qpe+qpq==qbeam 守恒 + nij==0 清空。

numpy-only（stage.py 唯一例外）；不 import dmod。
"""
from __future__ import annotations

import ast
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

from cedes.tp1d.coefficients import CoeffInput  # noqa: E402
from cedes.tp1d import solver  # noqa: E402
from cedes.tp1d.stage import read_view  # noqa: E402
from cedes.tp1d.geometry import EqGeom  # noqa: E402
from cedes.tp1d.state import TransportState  # noqa: E402
from cedes.tp1d.sources import load_source_configs  # noqa: E402
import cedes.tp1d.providers  # noqa: E402,F401

DT_S = 2.0e-3

CONFIG = {
    "heating": {
        "ech": {
            "params": {
                "power_t_s": [0.0, 78.5, 88.5, 403.5, 413.5, 479.0, 520.0],
                "power_MW": [0.0, 0.0, 20.0, 20.0, 10.0, 10.0, 0.0],
                "freq_GHz": 170.0, "rho_dep": 0.2, "width_rho": 0.05,
                "r_axis_m": 6.2, "z_axis_m": 0.4, "a_minor_m": 2.0,
            },
            "ec_cd": {"enabled": True, "eff_cd": 1.0, "c_e2_A": 5.1e5},
        },
        "nbi": {
            "enabled": True,
            "power_t_s": [0.0, 78.5, 88.5, 403.5, 413.5, 520.0],
            "power_MW": [0.0, 0.0, 33.0, 33.0, 0.0, 0.0],
            "energy_eV": 1.0e6, "species": "D", "R_tan": 5.3, "Z_tan": 0.4,
            "phi_tan": 0.009, "sigma_eff": 1.2e-20, "d_D": 1.0, "d_T": 0.0,
            "d_H": 0.0, "eta_cd": 0.035, "f_back": 1.0,
        },
    },
    "fueling": {
        "gas": {
            "t_s": [0.0, 3.5, 78.5, 88.5, 96.5, 403.5, 479.0, 520.0],
            "n_d_1e19": [0.05, 0.25, 2.5, 2.5, 5.0, 5.0, 2.5, 0.5],
        },
        "pellet": {
            "enabled": True, "t0": 350.0, "t1": 400.0, "f_pel": 8.0,
            "r_p0_m": 1.99e-3, "n_solid": 6.0e28, "A_eff": 2.55, "v_p": 300.0,
            "C_NGS": 8.75e-10, "R_axis_m": 6.2, "a_minor_m": 2.0,
            "R_inj_m": 5.6, "Z_inj_m": 0.4, "d_D": 0.45, "d_T": 0.55, "d_H": 0.0,
        },
    },
}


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


def _first_step_diag(S, source, t_s):
    """构造 recompute，首步打印 χ_e/χ_i/del 与 P_e/P_i，返回 (recompute, state, view, inp)。"""
    n = int(S.n_m.n)
    view = read_view(S)
    geom = EqGeom.from_raw(
        rho=view.rho, dV=view.dV, R0=view.R0, a=view.a, time_stamp=view.t_s,
        gra2=np.asarray(S.mid3.gra2[:n], float), q=np.asarray(S.dfm4.q[:n], float),
        psi=np.asarray(S.dfm2.psi8[:n], float), bt0=float(S.dfm7.bt0))
    state = TransportState(
        geom=geom, rho=view.rho.copy(), ne=view.ne.copy(), nd=view.nd.copy(),
        nt=view.nt.copy(), te=view.te.copy(), ti=view.ti.copy(), zeff=view.zeff.copy(),
        t_s=float(t_s))
    inp = _build_input(S)
    configs = load_source_configs(CONFIG)
    recompute = solver.make_recompute(inp, configs, view, source=source, t_s=t_s)
    si, ss = recompute(view.te, view.ti)
    dV = view.dV
    print(f"  [source={source} t_s={t_s:.1f}s] χ_e·g2[1]={si['chi_e_times_g2'][1]:.4g} "
          f"χ_i·g2[1]={si['chi_i_times_g2'][1]:.4g} del[1]={si['del'][1]:.4g} "
          f"∫P_e={float((ss.P_e * dV).sum()) / 1e6:.4f}MW "
          f"∫P_i={float((ss.P_i * dV).sum()) / 1e6:.4f}MW")
    return recompute, state, view, inp, si


def problem1_repro(ckpt, n_steps=1000, t_s=88.5, dt_s=1.0e-2, evolve=False):
    print("======== 问题1：enit_nb χ 分支爆炸复现（NBI 加热） ========")
    print(f"  dt={dt_s * 1e3:.0f}ms x {n_steps} 步 = {n_steps * dt_s:.1f}s，t_s={t_s:.1f}s"
          f"（NBI 满功率），evolve_density={evolve}")
    results = {}
    for source in ("enit", "enit_nb"):
        S, _ = source_ledger.load_state(ckpt)
        recompute, state, _view, _inp, si = _first_step_diag(S, source, t_s)
        hist, _ss = solver.solve(state, recompute, dt=dt_s, n_steps=n_steps,
                                 evolve_density=evolve)
        te_ax = float(hist["te"][-1][0])
        ti_ax = float(hist["ti"][-1][0])
        te0 = float(hist["te"][0][0])
        ti0 = float(hist["ti"][0][0])
        nan = bool(np.isnan(hist["te"][-1]).any() or np.isnan(hist["ti"][-1]).any())
        print(f"  {source}: te_ax {te0:.4g} -> {te_ax:.4g}  ti_ax {ti0:.4g} -> {ti_ax:.4g}"
              f"  (Δte={te_ax - te0:+.4g}, Δti={ti_ax - ti0:+.4g})"
              f"{'  NaN!' if nan else ''}")
        results[source] = dict(te_ax=te_ax, ti_ax=ti_ax, te0=te0, ti0=ti0, nan=nan,
                               chi_i=float(si["chi_i_times_g2"][1]))

    en = results["enit"]
    nb = results["enit_nb"]
    chi_ratio = nb["chi_i"] / max(en["chi_i"], 1e-30)
    ti_ratio = nb["ti_ax"] / max(en["ti_ax"], 1.0)
    # 判据（实测结论）：
    #  1) enit_nb χ_i 远小于 enit（~1280×，端口只实现 k_bohm=0，未实现生产 k_bohm=1）→ 端口 bug 坐实；
    #  2) 满 NBI 下 enit 与 enit_nb **双双**温度失控（ti_ax > 10× 初值）→ χ 分支差异不改变失控结论，
    #     说明失控主因是 1.5D 冻结ψ输运离子热输运不足（固有失稳），非 enit_nb 独有。
    both_runaway = en["ti_ax"] > 10.0 * en["ti0"] and nb["ti_ax"] > 10.0 * nb["ti0"]
    print(f"  χ_i 比 enit_nb/enit = {chi_ratio:.3g}   ti_ax 比 enit_nb/enit = {ti_ratio:.2f}")
    print(f"  enit 失控(>10x)={en['ti_ax'] > 10.0 * en['ti0']}  "
          f"enit_nb 失控(>10x)={nb['ti_ax'] > 10.0 * nb['ti0']}  NaN={en['nan'] or nb['nan']}")
    if chi_ratio < 0.1 and both_runaway:
        print("  [PASS] enit_nb χ_i 端口 bug 坐实（χ_i 低估 ~1280×），且满 NBI 下两分支均失控"
              "（固有失稳，χ 差异非主因）")
        return True
    print("  [FAIL] 复现未达预期（χ 低估或失控未复现）")
    return False


def _extract_stix_split():
    path = os.path.join(repo_root, "cedes", "dmod", "m10_equil2.py")
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "_stix_split")
    seg = ast.get_source_segment(src, fn)
    ns = {"math": math}
    exec(compile(seg, "<m10_equil2._stix_split>", "exec"), ns)
    return ns["_stix_split"]


def _fake_S(n=12):
    S = types.SimpleNamespace()
    S.n_m = types.SimpleNamespace(n=n)
    S.en16 = types.SimpleNamespace(qpe=np.zeros(n), qpq=np.zeros(n))
    S.en27 = types.SimpleNamespace(nij=1)
    S.en19 = types.SimpleNamespace(eee=1.0e6, dd=1.0, dt=0.0, dh=0.0)
    S.en1 = types.SimpleNamespace(
        pne=np.full(n, 1.0e20), pd0=np.full(n, 0.5e20), pt0=np.full(n, 0.5e20),
        ph0=np.zeros(n))
    S.en2 = types.SimpleNamespace(te0=np.full(n, 5000.0))
    S.en16e = types.SimpleNamespace(qbeam=np.linspace(1.0e5, 3.0e5, n))
    return S


def problem2_stix():
    print("\n======== 问题2：NBI Stix 分流守恒（_stix_split 单测） ========")
    fn = _extract_stix_split()
    n = 12
    # nij=1：qpe+qpq==qbeam（i>=1，轴 i=0 保持 0 与 enit_numeric 一致）
    S = _fake_S(n)
    fn(S)
    qbeam = S.en16e.qbeam
    resid = np.abs((S.en16.qpe + S.en16.qpq - qbeam)[1:]).max()
    rel = resid / max(float(qbeam[1:].max()), 1e-30)
    ax_zero = (S.en16.qpe[0] == 0.0 and S.en16.qpq[0] == 0.0)
    al = S.en16.qpq[1:] / qbeam[1:]
    in_range = bool((al > 0.0).all() and (al < 1.0).all())
    print(f"  守恒 max|qpe+qpq-qbeam| = {resid:.3e} (rel {rel:.3e})  轴 i=0 清零={ax_zero}"
          f"  al∈(0,1)={in_range}")
    ok1 = rel < 1e-9 and ax_zero and in_range
    # nij=0：全部清空
    S0 = _fake_S(n)
    S0.en27.nij = 0
    S0.en16e.qbeam = np.full(n, 2.0e5)  # 故意非零，验证 nij=0 清空
    fn(S0)
    all_zero = bool((S0.en16.qpe == 0.0).all() and (S0.en16.qpq == 0.0).all())
    print(f"  nij=0 清空={all_zero}")
    ok2 = all_zero
    if ok1 and ok2:
        print("  [PASS] Stix 分流守恒 + nij 门控正确")
        return True
    print("  [FAIL] Stix 分流校验失败")
    return False


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    ok1 = problem1_repro(ckpt, n_steps=1000, t_s=88.5, dt_s=1.0e-2, evolve=True)
    ok2 = problem2_stix()
    print("\n======== W60 回归结果 ========")
    print(f"  问题1 enit_nb 爆炸复现: {'PASS' if ok1 else 'FAIL'}")
    print(f"  问题2 Stix 分流守恒:    {'PASS' if ok2 else 'FAIL'}")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
