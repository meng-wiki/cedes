# -*- coding: utf-8 -*-
"""M3a 单位换算单测 —— sigma / j_bs / j_ni 三通道换算 + 1e19/1e20 禁用回归。

在 75s 冻结存点（1-D 相）上校验：
  1. sigma（归一 sigk）：sigk[0]=0、sigk[1:] 有限非负、无量纲；
  2. j_bs（raw ajb）：轴修正 ajb[1]=0.5·ajb[2]、无量纲；
  3. j_ni（归一 aj0）：合成 j_ni 剖面经 write_handoff 归一后 Σaj0·spo·ha == I_cd[kA]（恒等）；
  4. 1e19/1e20 禁用回归：read_view.ne = pne×1e19（非 1e20）；gas input = n_d_1e19×0.1
     且 input_unit="1e20_m-3"（F9 订正，非旧 "1e20_s"/×10）。

numpy-only；走 tp1d（禁 import cedes.dmod 的 jax）。source_ledger 以文件路径直载。
"""
from __future__ import annotations

import importlib.util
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

from cedes.tp1d.coefficients import coefficients              # noqa: E402
from cedes.tp1d.stage import (                                # noqa: E402
    CurrentHandoff, build_coeff_input, read_view, write_handoff)
from cedes.tp1d.sources import assemble, load_source_configs  # noqa: E402
import cedes.tp1d.providers  # noqa: E402,F401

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


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _ = source_ledger.load_state(ckpt)
    n = int(S.n_m.n)
    inp = build_coeff_input(S)
    coeff = coefficients(inp, source="enit")

    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

    print("===== M3a 单位换算单测 =====")

    # 1. sigma（归一 sigk）
    sigk = np.asarray(coeff.sigk, dtype=np.float64)
    check("sigma=sigk 归一（sigk[0]=0、有限、无量纲）",
          float(sigk[0]) == 0.0 and bool(np.isfinite(sigk[1:]).all()) and bool((sigk[1:] >= 0.0).all()),
          f"sigk[1]={sigk[1]:.4f} sigk[10]={sigk[10]:.4f} sigk.max={sigk.max():.4f}")

    # 2. j_bs（raw ajb）
    ajb = np.asarray(coeff.ajb, dtype=np.float64)
    check("j_bs=ajb 轴修正 ajb[1]=0.5·ajb[2]",
          abs(float(ajb[1]) - 0.5 * float(ajb[2])) <= 1e-15 * max(1.0, abs(float(ajb[2]))),
          f"ajb[1]={ajb[1]:.6g}  0.5·ajb[2]={0.5 * ajb[2]:.6g}")

    # 3. j_ni 归一恒等（合成剖面，独立 S 避免污染）
    j_ni = np.sin(np.pi * np.asarray(inp.ai[:n], dtype=np.float64))
    j_total_kA = 123.45
    S2, _ = source_ledger.load_state(ckpt)
    write_handoff(S2, CurrentHandoff(sigma=sigk, j_bs=ajb, j_ni=j_ni, j_total_kA=j_total_kA))
    aj0 = np.asarray(S2.dfm9.aj0[:n], dtype=np.float64)
    spo = np.asarray(S2.mid2.spo[:n], dtype=np.float64)
    ha = np.asarray(S2.ge3.ha[:n], dtype=np.float64)
    tok = float(np.sum(aj0[1:] * spo[1:] * ha[1:]))
    check("j_ni 归一恒等 Σaj0·spo·ha == I_cd[kA]",
          abs(tok - j_total_kA) <= 1e-9 * abs(j_total_kA),
          f"Σaj0·spo·ha={tok:.8g}  I_cd={j_total_kA:.6g}")

    # 4. 1e19/1e20 禁用回归
    view = read_view(S)
    ne_ratio = float(np.asarray(view.ne[1], dtype=np.float64) / float(S.en1.pne[1]))
    check("read_view.ne = pne×1e19（非 1e20）",
          abs(ne_ratio - 1.0e19) / 1.0e19 <= 1e-12, f"ne[1]/pne[1]={ne_ratio:.6e}")

    configs = load_source_configs(CONFIG)
    ss = assemble(configs, view, view.t_s)
    gas_spec = next((sp for sp in ss.sources if sp.name == "气喷加料"), None)
    if gas_spec is not None:
        gas_cfg = CONFIG["fueling"]["gas"]
        n_d_1e19 = float(np.interp(view.t_s,
                                   np.asarray(gas_cfg["t_s"], dtype=float),
                                   np.asarray(gas_cfg["n_d_1e19"], dtype=float)))
        check("gas input = n_d_1e19×0.1（1e20_m-3 口径，非 ×10）",
              abs(float(gas_spec.meta["input"]) - n_d_1e19 * 0.1) <= 1e-12,
              f"input={gas_spec.meta['input']:.6g}  n_d_1e19×0.1={n_d_1e19 * 0.1:.6g}")
        check("gas input_unit=1e20_m-3", gas_spec.meta.get("input_unit") == "1e20_m-3",
              f"input_unit={gas_spec.meta.get('input_unit')!r}")

    print("=" * 56)
    print(f"RESULT: {'PASS' if all(results) else 'FAIL'} —— {sum(results)}/{len(results)} 项通过")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
