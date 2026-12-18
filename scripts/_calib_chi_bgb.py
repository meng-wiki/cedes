# -*- coding: utf-8 -*-
"""W67 χ_BGB 标定放大 F 扫描（一次性，定标后归档）。

t=88.5s（NBI 33MW + alpha 满功率 + ECH 20MW），live 耦合（evolve_density=True、
fixed_dt=False 自适应 dt），扫 F 找 Ti*∈[12,25]keV 的 F 值（锚 Eriksson Ti0=14.8keV）。

用法：python scripts/_calib_chi_bgb.py [F1 F2 F3 ...]
缺省扫 [20, 50, 100, 150, 200, 300, 500]。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import numpy as np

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

from cedes.tp1d.stage import read_view, read_geom, build_coeff_input  # noqa: E402
from cedes.tp1d.state import TransportState  # noqa: E402
from cedes.tp1d.sources import load_source_configs  # noqa: E402
from cedes.tp1d import solver  # noqa: E402

DT_S = 2.0e-3
N_STEPS = 1000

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


def _p_alpha(last_ss, dV):
    """从 SourceSet 取 alpha 源（name='alpha 加热'）的 ∫(P_e+P_i)dV，MW。"""
    for s in last_ss.sources:
        if s.name == "alpha 加热":
            pe = np.zeros_like(dV) if s.P_e is None else np.asarray(s.P_e, float)
            pi = np.zeros_like(dV) if s.P_i is None else np.asarray(s.P_i, float)
            return float(np.sum((pe + pi) * dV)) / 1e6
    return float("nan")


def run_one(S, F):
    view = read_view(S)
    geom = read_geom(S)
    st = TransportState(
        geom=geom, rho=view.rho.copy(), ne=view.ne.copy(), nd=view.nd.copy(),
        nt=view.nt.copy(), te=view.te.copy(), ti=view.ti.copy(),
        zeff=view.zeff.copy(), t_s=88.5)
    configs = load_source_configs(CONFIG)
    ci = build_coeff_input(S)
    ci.chi_bgb_scale = F
    recompute = solver.make_recompute(ci, configs, view, source="enit", t_s=88.5)
    hist, last_ss = solver.solve(st, recompute, dt=DT_S, n_steps=N_STEPS,
                                 fixed_dt=False, evolve_density=True)
    ti0 = float(hist["ti"][0][0])
    ti_ax = float(hist["ti"][-1][0])
    te_ax = float(hist["te"][-1][0])
    # 末 20% 步 Ti 是否仍在爬升（用于判「未收敛」）
    ti_tail = np.array([float(h[0]) for h in hist["ti"][-int(0.2 * N_STEPS):]])
    climb = float(ti_tail[-1] - ti_tail[0]) / max(abs(ti_tail[0]), 1.0)
    p_alpha = _p_alpha(last_ss, view.dV)
    nan = bool(np.isnan(hist["te"][-1]).any() or np.isnan(hist["ti"][-1]).any())
    return dict(F=F, ti0=ti0, ti_ax=ti_ax, te_ax=te_ax, p_alpha=p_alpha,
                climb=climb, nan=nan)


def main():
    args = [float(a) for a in sys.argv[1:]]
    fs = args if args else [20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0]
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    print(f"F 扫描：{fs}  n_steps={N_STEPS}  dt={DT_S*1e3:.0f}ms")
    print(f"{'F':>7} {'Ti0/eV':>10} {'Ti*/eV':>10} {'Ti*/keV':>8} {'Te*/keV':>8} "
          f"{'P_alpha/MW':>10} {'Ti尾爬升':>9} {'NaN':>4}  判定")
    for F in fs:
        S, _ = source_ledger.load_state(ckpt)
        r = run_one(S, F)
        in_range = 12.0e3 <= r["ti_ax"] <= 25.0e3
        te_ok = 10.0e3 <= r["te_ax"] <= 50.0e3
        verdict = ("OK" if (in_range and te_ok and not r["nan"]) else "NO")
        print(f"{r['F']:>7.0f} {r['ti0']:>10.1f} {r['ti_ax']:>10.1f} "
              f"{r['ti_ax']/1e3:>8.2f} {r['te_ax']/1e3:>8.2f} "
              f"{r['p_alpha']:>10.2f} {r['climb']:>+9.3f} {str(r['nan']):>4}  {verdict}")


if __name__ == "__main__":
    main()
