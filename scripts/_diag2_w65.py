# -*- coding: utf-8 -*-
"""W65 诊断2：live 耦合（ECH+NBI+gas）密度是否爆炸 + 离子功率平衡。"""
from __future__ import annotations
import importlib.util, os, sys, types
from dataclasses import replace
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try: _s.reconfigure(encoding="utf-8")
        except Exception: pass

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)
if "cedes" not in sys.modules:
    _m = types.ModuleType("cedes"); _m.__path__ = [os.path.join(repo_root, "cedes")]
    sys.modules["cedes"] = _m
_sp = importlib.util.spec_from_file_location("source_ledger", os.path.join(repo_root, "scripts", "source_ledger.py"))
source_ledger = importlib.util.module_from_spec(_sp); sys.modules["source_ledger"] = source_ledger
_sp.loader.exec_module(source_ledger)

from cedes.tp1d.stage import read_view, read_geom, build_coeff_input
from cedes.tp1d.sources import load_source_configs
from cedes.tp1d.state import TransportState
from cedes.tp1d import solver
from cedes.tp1d.coefficients import coefficients
from cedes.transport.sources import alpha_power, reactivity_bosch_hale

ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
S, _ = source_ledger.load_state(ckpt)
view = read_view(S)
dV = view.dV
V_tot = float(np.sum(dV))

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
    },
}


def run(t_s, label, n_steps=800):
    view2 = read_view(S)
    st = TransportState(
        geom=read_geom(S), rho=view2.rho.copy(), ne=view2.ne.copy(), nd=view2.nd.copy(),
        nt=view2.nt.copy(), te=view2.te.copy(), ti=view2.ti.copy(),
        zeff=view2.zeff.copy(), t_s=t_s)
    configs = load_source_configs(CONFIG)
    ci = build_coeff_input(S)
    rec = solver.make_recompute(ci, configs, view2, source="enit", t_s=t_s)
    hist, _ = solver.solve(st, rec, dt=2.0e-3, n_steps=n_steps, fixed_dt=False, evolve_density=False)
    te = np.asarray(hist["te"]); ti = np.asarray(hist["ti"]); ne = np.asarray(hist["ne"])
    n = te.shape[0]
    print(f"\n=== {label} ({n} 步) ===")
    # 每步离子功率平衡（用 hist 的 pe/pi + 算 alpha/cond）
    ci2 = build_coeff_input(S)
    for j in range(0, n, max(1, n // 8)):
        te_j = te[j]; ti_j = ti[j]; ne_j = ne[j]; nd_j = hist["nd"][j]; nt_j = hist["nt"][j]
        ci2.te0 = te_j.copy(); ci2.tq0 = ti_j.copy()
        # 用当前剖面 + 当前密度算 alpha（Bosch-Hale，与 provider 同源）
        ratio = (nd_j / 2.0 + nt_j / 3.0) / np.maximum(ne_j, 1.0)
        qe, qi, pfus = alpha_power(nd_j, nt_j, ti_j, te_j, ratio)
        P_alpha_i = float(np.sum(qi * dV) / 1e6)
        P_alpha_tot = float(np.sum(pfus * dV) / 1e6)
        dl = np.asarray(coefficients(ci2, source="enit").to_si()["del"], float)
        P_exch = float(np.sum(dl * (te_j - ti_j) * dV) / 1e6)
        ne_tot = float(np.sum(ne_j * dV) / 1e19 / V_tot)  # 体积平均 (1e19)
        print(f"  step {j:4d}: Te_ax={te_j[0]:8.4g}  Ti_ax={ti_j[0]:8.4g}  "
              f"n̄={ne_tot:.4g}e19  P_alpha_i={P_alpha_i:7.4g}MW  P_alpha_tot={P_alpha_tot:7.4g}MW  "
              f"P_exch={P_exch:7.4g}MW")
    return te[-1][0], ti[-1][0]


run(88.5, "live 耦合 t=88.5s（NBI 33MW，密度冻结）", n_steps=2000)
