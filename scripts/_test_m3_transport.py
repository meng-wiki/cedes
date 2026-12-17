# -*- coding: utf-8 -*-
"""W53 M3b 验收 —— TransportStage 一步编排 + 密度演化 + 弹丸事件亚步。

75s 存点、500 步 @ dt=2ms、source=enit_nb（§7② M3 唯一档）：
  1. TransportStage.step 冒烟 500 步：无 NaN、温度/密度合理、ne≈nd+nt。
  2. 密度单测：gas S_D（∫S_D dV == V_total·dn̄/dt，前向差分斜率）、
     alpha S_T（∫S_T dV == -∫pfus/(17.6MeV·e) dV）。
  3. 弹丸事件单测：_event_count 边界不双计、单/双事件、dt_s≤0 回退。
  4. 三 M2 脚本回归（_test_tp1d_coeff / _test_tp1d_parity / _test_m2_solver）由
     run_m3_regression 统一跑，此处只测 M3b 新增能力。

numpy-only 走 tp1d；checkpoint 经 source_ledger 文件路径直载（tp1d 包本身禁 import dmod）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import types

import numpy as np

# 控制台 GBK 下强制 UTF-8 输出，避免 ∫/✓/≈ 等非 GBK 字符报 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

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

import cedes.tp1d.providers  # noqa: E402,F401  注册全部 provider
from cedes.tp1d.stage import TransportStage, read_geom, read_view  # noqa: E402
from cedes.tp1d.state import TransportState  # noqa: E402
from cedes.tp1d.sources import load_source_configs  # noqa: E402
from cedes.constants import E_CHARGE  # noqa: E402
from cedes.transport.sources import alpha_power  # noqa: E402
from cedes.tp1d.providers.gas import gas as gas_provider  # noqa: E402
from cedes.tp1d.providers.alpha import alpha as alpha_provider  # noqa: E402
from cedes.tp1d.providers.pellet import _event_count  # noqa: E402

_FUSION_EV = 17.6e6
DT_S = 2.0e-3
N_STEPS = 500

# 硬编码 config（等价 configs/iter_15MA_full_discharge.yaml 源项节，与 _test_m2_solver.py 同口径）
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


def _m3_cfg():
    """CONFIG + M3b 配置键（§3.4）。"""
    return {
        **CONFIG,
        "transport": {"density": {"model": "evolve", "pellets": "events"}},
        "sawtooth": {"mix": "none"},
        "coupling": {"mode": "one_shot"},
    }


def _find(configs, kind):
    for c in configs:
        if c.kind == kind:
            return c
    raise KeyError(kind)


def smoke_500(S):
    """TransportStage.step 冒烟 500 步（密度演化 + 事件亚步开启）。"""
    view = read_view(S)
    geom = read_geom(S)
    st = TransportState(
        geom=geom, rho=view.rho.copy(), ne=view.ne.copy(), nd=view.nd.copy(),
        nt=view.nt.copy(), te=view.te.copy(), ti=view.ti.copy(),
        zeff=view.zeff.copy(), t_s=float(view.t_s))
    stage = TransportStage(_m3_cfg(), source="enit_nb")
    n = int(S.n_m.n)
    for i in range(N_STEPS):
        stage.step(S, st, dt=DT_S)
        if not (np.isfinite(st.te).all() and np.isfinite(st.ti).all()
                and np.isfinite(st.ne).all() and np.isfinite(st.nd).all()
                and np.isfinite(st.nt).all()):
            print(f"[FAIL] NaN at step {i}")
            return 1
    te_ax, ti_ax = float(st.te[0]), float(st.ti[0])
    ne_ax, nd_ax, nt_ax = float(st.ne[0]), float(st.nd[0]), float(st.nt[0])
    ne_ok = (ne_ax > 1.0e19 and ne_ax < 1.0e20)
    quasineutral = abs(ne_ax - (nd_ax + nt_ax)) / max(ne_ax, 1e-30) < 1e-6
    print(f"smoke 500 步：te_ax={te_ax:.4g} eV  ti_ax={ti_ax:.4g} eV  "
          f"ne_ax={ne_ax:.4g}  nd+nt={nd_ax + nt_ax:.4g}")
    print(f"  no-NaN ok  density(1e19~1e20)={'PASS' if ne_ok else 'FAIL'}  "
          f"ne~nd+nt={'PASS' if quasineutral else 'FAIL'}")
    return 0 if (ne_ok and quasineutral) else 1


def unit_gas(view, configs):
    """gas S_D：∫S_D dV == V_total·dn̄/dt（前向差分斜率，严格跟踪）。"""
    gas_cfg = _find(configs, "gas")
    t_s = 75.0
    dt_s = DT_S
    spec = gas_provider(view, gas_cfg, t_s, dt_s)
    if spec.S_D is None:
        print("[FAIL] gas S_D 为 None（上坡段应注入）")
        return 1
    t_arr = np.asarray(gas_cfg.params["t_s"], dtype=float)
    n_arr = np.asarray(gas_cfg.params["n_d_1e19"], dtype=float)
    n_now = float(np.interp(t_s, t_arr, n_arr)) * 1.0e19
    n_next = float(np.interp(t_s + dt_s, t_arr, n_arr)) * 1.0e19
    dn_dt = (n_next - n_now) / dt_s
    V_total = float(np.sum(view.dV))
    expected = V_total * dn_dt
    got = float(np.sum(spec.S_D * view.dV))
    rel = abs(got - expected) / max(expected, 1e-30)
    ok = rel < 1e-9
    print(f"gas S_D：∫S_D dV={got:.6g}  V_total·dn̄/dt={expected:.6g}  rel={rel:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def unit_alpha(view, configs):
    """alpha S_T：∫S_T dV == -∫pfus/(17.6MeV·e) dV。"""
    alpha_cfg = _find(configs, "alpha")
    spec = alpha_provider(view, alpha_cfg, 75.0, 0.0)
    ratio = (view.nd / 2.0 + view.nt / 3.0) / np.maximum(view.ne, 1.0)
    _qe, _qi, pfus = alpha_power(view.nd, view.nt, view.ti, view.te, ratio)
    S_fus = pfus / (_FUSION_EV * E_CHARGE)
    expected = -float(np.sum(S_fus * view.dV))
    got = float(np.sum(spec.S_T * view.dV))
    rel = abs(got - expected) / max(abs(expected), 1e-30)
    ok = rel < 1e-9
    print(f"alpha S_T：∫S_T dV={got:.6g}  -∫S_fus dV={expected:.6g}  rel={rel:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def unit_pellet():
    """pellet _event_count：边界不双计 + 单/双事件 + dt_s≤0 回退。"""
    t0, f_pel = 350.0, 8.0
    checks = [
        ("单事件 (350, 350.125]", _event_count(t0, f_pel, 350.0, 0.125), 1),
        ("无事件 (350, 350.124]", _event_count(t0, f_pel, 350.0, 0.124), 0),
        ("边界不双计 (350.125, 350.25]", _event_count(t0, f_pel, 350.125, 0.125), 1),
        ("双事件 (350, 350.25]", _event_count(t0, f_pel, 350.0, 0.25), 2),
        ("dt_s≤0 回退", _event_count(t0, f_pel, 350.0, -1.0), 0),
    ]
    fail = 0
    for label, got, want in checks:
        ok = got == want
        fail += 0 if ok else 1
        print(f"pellet {label}：got={got} want={want}  {'PASS' if ok else 'FAIL'}")
    return 1 if fail else 0


def unit_substeps():
    """_substeps：事件边界切分 + 8 亚步上限回退（P6）。"""
    stage = TransportStage(_m3_cfg(), source="enit_nb")
    configs = load_source_configs(CONFIG)
    checks = []
    # 单事件严格在窗内 (350, 350.25]（事件 350.125）→ 2 亚步，边界含 350.125
    subs = stage._substeps(350.0, 0.25, configs)
    checks.append(("单事件切 2 亚步", len(subs) == 2
                   and abs(subs[0][1] + subs[1][1] - 0.25) < 1e-12
                   and abs(subs[0][1] - 0.125) < 1e-12))
    # 无事件窗 (350, 350.124] → 1 亚步
    subs0 = stage._substeps(350.0, 0.124, configs)
    checks.append(("无事件 1 亚步", len(subs0) == 1))
    # 起始边界不双计：窗 (350.125, 350.25]，事件 350.125 在起点不计 → 1 亚步
    subs_s = stage._substeps(350.125, 0.125, configs)
    checks.append(("起点边界不双计", len(subs_s) == 1))
    # 8 亚步上限：2.0 s 窗含 16 事件 > 8 → 回退单步
    subs_big = stage._substeps(350.0, 2.0, configs)
    checks.append(("8 上限回退单步", len(subs_big) == 1))
    fail = 0
    for label, ok in checks:
        fail += 0 if ok else 1
        print(f"_substeps {label}：{'PASS' if ok else 'FAIL'}")
    return 1 if fail else 0


def unit_sawtooth_state():
    """P1：单实例跨步 _last_q0/_last_dm0_axis 保留 → 两步 Δ 跳变触发事件。"""
    stage = TransportStage(_m3_cfg(), source="enit_nb")

    def mk_geom(q0, t_ms=75000.0):
        return types.SimpleNamespace(
            q=np.array([0.0, q0, 1.1, 1.2]),
            rho=np.array([0.0, 0.02, 0.04, 0.06]),
            time_stamp=t_ms)

    def mk_S(dm0, n_dif=0):
        return types.SimpleNamespace(
            halo2e=types.SimpleNamespace(n_dif=n_dif),
            dfm2=types.SimpleNamespace(dm0=np.array([0.0, dm0, 0.1, 0.2])))

    ev1 = stage._detect_event(mk_S(1.0), mk_geom(1.0))     # 首步无参考 → 不触发
    ev2 = stage._detect_event(mk_S(1.0), mk_geom(1.10))    # Δq0=10%>5% → 触发
    ev3 = stage._detect_event(mk_S(1.0), mk_geom(1.10))    # 无跳变 → 不触发
    ok_q0 = (ev1 is False) and (ev2 is True) and (ev3 is False)

    stage2 = TransportStage(_m3_cfg(), source="enit_nb")
    stage2._detect_event(mk_S(1.0), mk_geom(1.0))
    ev_dm0 = stage2._detect_event(mk_S(1.03), mk_geom(1.0))  # Δdm0=3%>2% → 触发
    ok_dm0 = ev_dm0 is True

    ok = ok_q0 and ok_dm0
    print(f"sawtooth 跨步 Δ 触发：q0 跳变={'PASS' if ok_q0 else 'FAIL'}  "
          f"dm0 跳变={'PASS' if ok_dm0 else 'FAIL'}")
    return 0 if ok else 1


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _ = source_ledger.load_state(ckpt)
    view = read_view(S)
    configs = load_source_configs(CONFIG)

    rc = 0
    rc |= smoke_500(S)
    rc |= unit_gas(view, configs)
    rc |= unit_alpha(view, configs)
    rc |= unit_pellet()
    rc |= unit_substeps()
    rc |= unit_sawtooth_state()
    print("RESULT:", "PASS" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
