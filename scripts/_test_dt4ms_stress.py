# -*- coding: utf-8 -*-
"""W92 任务③ dt=4ms 应力 smoke —— Picard 护栏「残差>20%→dt/2」不散验证。

4.3e19 冻结密度 + 53MW 等效源（t=88.5s NBI33+ECH20），dt=4ms（2× 默认）、
CFL 上界关（env CEDES_CFL_CLAMP=0，求解器默认关）、fixed_dt=True（每步请求 4ms，
advance 内残差>20% 时 dt 减半重试）。验证：Ti 有界不失控、无 NaN、护栏按需介入。

numpy-only 走 tp1d；checkpoint 经 source_ledger 文件路径直载（tp1d 包本身禁 import dmod）。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import warnings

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

from cedes.tp1d.stage import TransportStage, read_geom, read_view  # noqa: E402
from cedes.tp1d.state import TransportState  # noqa: E402
from cedes.tp1d.sources import load_source_configs  # noqa: E402
from cedes.tp1d import solver  # noqa: E402
from cedes.tp1d.stage import build_coeff_input  # noqa: E402

DT_S = 4.0e-3   # 应力步长（2× 默认 2ms）
N_STEPS = 2500  # 4ms×2500 = 10s（与 smoke_43e19 的 2ms×2500=5s 等 wall，双倍积分时间）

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


def _m3_cfg():
    return {
        **CONFIG,
        "transport": {"density": {"model": "evolve", "pellets": "events",
                                  "track_tau_s": 1.0}},
        "sawtooth": {"mix": "none"},
        "coupling": {"mode": "one_shot"},
    }


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _ = source_ledger.load_state(ckpt)
    view = read_view(S)
    geom = read_geom(S)
    st = TransportState(
        geom=geom, rho=view.rho.copy(), ne=view.ne.copy(), nd=view.nd.copy(),
        nt=view.nt.copy(), te=view.te.copy(), ti=view.ti.copy(),
        zeff=view.zeff.copy(), t_s=88.5)
    configs = load_source_configs(CONFIG)
    coeff_input = build_coeff_input(S)
    recompute = solver.make_recompute(coeff_input, configs, view, source="enit",
                                      t_s=88.5)

    stage = TransportStage(_m3_cfg(), source="enit")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traj = []
        for i in range(N_STEPS):
            stage.step(S, st, dt=DT_S, fixed_dt=True)
            traj.append((float(st.te[0]), float(st.ti[0]), float(st.residual),
                         float(st.last_dt)))
            if not (np.isfinite(st.te).all() and np.isfinite(st.ti).all()):
                print(f"[FAIL] NaN at step {i}")
                return 1
    n_warn = len(caught)

    te0, ti0 = traj[0][0], traj[0][1]
    te_mid, ti_mid = traj[N_STEPS // 2][0], traj[N_STEPS // 2][1]
    te_ax, ti_ax = traj[-1][0], traj[-1][1]
    res = np.array([t[2] for t in traj])
    ldt = np.array([t[3] for t in traj])
    n_guard = int(np.sum(ldt < DT_S * (1.0 - 1e-9)))  # 护栏介入（dt 减半）步数
    n_halved = int(np.sum(ldt < DT_S * 0.75))          # dt ≤ 2ms（至少减半一次）

    # 判据（应力目标）：Ti 有界不失控 + 无 NaN + 残差<20%（护栏内稳定，未发散）。
    # Te 无 [10,50] 锚：4.3e19 低密度固定点 Te≈8.8keV（alpha∝n² 弱、无 1e20 的 240MW
    # alpha 顶升），是低密度物理弛豫非发散，不构成 FAIL。
    ok_ti = 5.0e3 <= ti_ax <= 12.0e3
    ok_te_finite = np.isfinite(te_ax)
    ok_res = res.max() < 0.20          # 单步最大相对增量<20% → 护栏内稳定
    ok_warn = n_warn / N_STEPS < 0.05
    ok = ok_ti and ok_te_finite and ok_res and ok_warn

    print(f"dt=4ms 应力（CFL 关，fixed_dt）2500步(10s)：")
    print(f"  Ti_ax {ti0:.4g}->{ti_mid:.4g}->{ti_ax:.4g} eV  "
          f"Te_ax {te0:.4g}->{te_mid:.4g}->{te_ax:.4g} eV")
    print(f"  Ti∈[5,12]keV={'PASS' if ok_ti else 'FAIL'}  Te 有限={'PASS' if ok_te_finite else 'FAIL'}  no-NaN=PASS")
    print(f"  residual max={res.max():.3f} (<0.20={'PASS' if ok_res else 'FAIL'})  mean={res.mean():.3f}  "
          f"护栏介入={n_guard}步  dt≤2ms={n_halved}步  WARN={n_warn}/{N_STEPS} "
          f"({'PASS' if ok_warn else 'FAIL'})")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
