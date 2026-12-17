# -*- coding: utf-8 -*-
"""W52 M3a T1 对拍 —— tp1d handoff vs legacy。

冻结 75s 存点（1-D 相，NBI/EC 波形 0）：
  1. legacy：enit_kav(S_ref) → dfm8.sigk / dfm8.ajb / en9.qe0 / en9.qq0；
     读电流 aj0 = c_ech4.aj0_ech2 + c_ener12.aj_cd。
  2. tp1d：coefficients(source="enit") → sigma/j_bs；assemble() → j_cd(=j_ni)；
     write_handoff → dfm8.sigk / dfm8.ajb / dfm9.aj0；write_profiles(source="enit")
     → en9.qe0 / en9.qq0。
  3. T1 表（内部 s=1..n-1）：sigk/ajb/qe0/qq0 <1e-9、aj0 <1e-6。

numpy-only；enit_kav（m7_enit.py）经文件路径直载作 legacy（禁 import cedes.dmod 的 jax）。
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

_spec = importlib.util.spec_from_file_location(
    "_m7_enit_ref", os.path.join(repo_root, "cedes", "dmod", "m7_enit.py"))
m7_enit_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m7_enit_ref)
enit_kav = m7_enit_ref.enit_kav

from cedes.tp1d.coefficients import coefficients               # noqa: E402
from cedes.tp1d.geometry import EqGeom                         # noqa: E402
from cedes.tp1d.ledger import _integrate_kA                    # noqa: E402
from cedes.tp1d.sources import assemble, load_source_configs   # noqa: E402
from cedes.tp1d.stage import (                                # noqa: E402
    CurrentHandoff, build_coeff_input, read_view, write_handoff, write_profiles)
from cedes.tp1d.state import TransportState                    # noqa: E402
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


def _parity(tp, ref, name, tol):
    """内部 s=1..n-1 的 max|Δ| / scale（scale=max|ref|）相对偏差。"""
    a = np.asarray(tp, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    s = slice(1, len(a))
    abs_diff = float(np.abs(a[s] - b[s]).max())
    scale = float(np.abs(b[s]).max())
    rel = abs_diff / max(scale, 1e-30)
    ok = rel < tol
    print(f"  {name:<14} max|Δ|={abs_diff:.3e}  scale={scale:.6g}  rel={rel:.3e}  "
          f"tol={tol:.0e}  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S_ref, _ = source_ledger.load_state(ckpt)
    n = int(S_ref.n_m.n)
    print(f"checkpoint tt={float(S_ref.ge2.tt):.1f}ms  n={n}")

    # ---- legacy 参考（enit_kav 位级） ----
    m7_enit_ref.en21 = S_ref.en21  # 绕过 m7_enit.py:255 的 en21 模块级 NameError
    enit_kav(S_ref, None)
    sigk_ref = np.asarray(S_ref.dfm8.sigk[:n], dtype=np.float64)
    ajb_ref = np.asarray(S_ref.dfm8.ajb[:n], dtype=np.float64)
    qe0_ref = np.asarray(S_ref.en9.qe0[:n], dtype=np.float64)
    qq0_ref = np.asarray(S_ref.en9.qq0[:n], dtype=np.float64)
    aj0_ref = (np.asarray(S_ref.c_ech4.aj0_ech2[:n], dtype=np.float64)
               + np.asarray(S_ref.c_ener12.aj_cd[:n], dtype=np.float64))

    # ---- tp1d handoff ----
    S_tp, _ = source_ledger.load_state(ckpt)
    view = read_view(S_tp)
    geom = EqGeom.from_raw(rho=view.rho, dV=view.dV, R0=view.R0, a=view.a,
                           time_stamp=view.t_s)
    state = TransportState(
        geom=geom, rho=view.rho.copy(), ne=view.ne.copy(), nd=view.nd.copy(),
        nt=view.nt.copy(), te=view.te.copy(), ti=view.ti.copy(),
        zeff=view.zeff.copy(), t_s=float(view.t_s))
    coeff = coefficients(build_coeff_input(S_tp), source="enit")
    configs = load_source_configs(CONFIG)
    ss = assemble(configs, view, view.t_s)
    j_cd = np.asarray(ss.j_cd, dtype=np.float64)
    j_total_kA = _integrate_kA(j_cd, view.rho, view.dV, view.R0, view.a)
    write_handoff(S_tp, CurrentHandoff(
        sigma=np.asarray(coeff.sigk, dtype=np.float64),
        j_bs=np.asarray(coeff.ajb, dtype=np.float64),
        j_ni=j_cd, j_total_kA=j_total_kA))
    write_profiles(S_tp, state, source="enit")

    sigk_tp = np.asarray(S_tp.dfm8.sigk[:n], dtype=np.float64)
    ajb_tp = np.asarray(S_tp.dfm8.ajb[:n], dtype=np.float64)
    aj0_tp = np.asarray(S_tp.dfm9.aj0[:n], dtype=np.float64)
    qe0_tp = np.asarray(S_tp.en9.qe0[:n], dtype=np.float64)
    qq0_tp = np.asarray(S_tp.en9.qq0[:n], dtype=np.float64)

    print("\n======== M3a T1 对拍（tp1d handoff vs enit_kav legacy） ========")
    print(f"  j_total_kA = {j_total_kA:.6g}（75s NBI/EC 波形 0 → 电流 0）")
    results = [
        _parity(sigk_tp, sigk_ref, "sigma(sigk)", 1e-9),
        _parity(ajb_tp, ajb_ref, "j_bs(ajb)", 1e-9),
        _parity(qe0_tp, qe0_ref, "qe0", 1e-9),
        _parity(qq0_tp, qq0_ref, "qq0", 1e-9),
        _parity(aj0_tp, aj0_ref, "j_ni(aj0)", 1e-6),
    ]

    # 活几何字段来源核对（§3.3）
    print("\n======== read_geom 活几何字段来源核对（§3.3） ========")
    from cedes.tp1d.stage import read_geom
    g = read_geom(S_ref)
    print(f"  rho[0:3]={[f'{x:.4f}' for x in g.rho[:3]]}  Vp[0:2]={[f'{x:.4g}' for x in g.Vp[:2]]}  "
          f"R0={g.R0:.6f}  a={g.a:.6f}")
    print(f"  q[1]={g.q[1]:.4f}  psi[1]={g.psi[1]:.4f}  B0={g.B0:.4f}  "
          f"time_stamp={g.time_stamp:.1f}  s_rho[1]={g.s_rho[1]:.4f}")
    print(f"  g2[1]={g.g2[1]:.4g}（gra2×1e4，活值或缺省 1.0）")

    print("\n======== 结论 ========")
    if all(results):
        print("RESULT: PASS —— M3a T1 全通道达标（sigk/ajb/qe0/qq0 <1e-9、aj0 <1e-6）。")
        return 0
    print("RESULT: FAIL —— 存在超差通道。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
