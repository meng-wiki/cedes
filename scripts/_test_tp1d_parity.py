# -*- coding: utf-8 -*-
"""W38 M1 parity —— 新账本（tp1d.ledger，读 SourceSet）vs 旧账本（source_ledger，读 dmod COMMON）。

在 75s 存点（1-D 相，NBI/EC/弹丸波形均为 0）上做逐通道比对，验收：
  1. wrap 通道（欧姆/ECRH/emo/总辅助/轫致/回旋/qpr/线/交换/NBI-OFF）积分
     机器精度一致（|Δ|/|旧| < 1e-9）—— 证明 SourceSet + stage SI 换算正确；
  2. alpha 通道「物理(Bosch-Hale) vs dmod(3.5e6·sal)」的偏差 —— M1 已知发现，
     单独报告、不计 FAIL。

numpy-only：伪造 cedes 包跳过 jax，脚本在 scripts/ 内以文件路径加载 source_ledger。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

# --------------------------------------------------------------------------- #
# 1. 伪造 cedes 包（__path__ 指向真实 cedes/，跳过 __init__.py 的 jax 导入）
# --------------------------------------------------------------------------- #
if "cedes" not in sys.modules:
    _cedes = types.ModuleType("cedes")
    _cedes.__path__ = [os.path.join(repo_root, "cedes")]
    sys.modules["cedes"] = _cedes

# --------------------------------------------------------------------------- #
# 2. 以文件路径加载旧账本（scripts/source_ledger.py，不在包内）
# --------------------------------------------------------------------------- #
_spec = importlib.util.spec_from_file_location(
    "source_ledger", os.path.join(repo_root, "scripts", "source_ledger.py"))
source_ledger = importlib.util.module_from_spec(_spec)
sys.modules["source_ledger"] = source_ledger
_spec.loader.exec_module(source_ledger)

# --------------------------------------------------------------------------- #
# 3. 加载 tp1d（import providers 触发注册）
# --------------------------------------------------------------------------- #
from cedes.tp1d import ledger as new_ledger          # noqa: E402
from cedes.tp1d.sources import assemble, load_source_configs  # noqa: E402
from cedes.tp1d.stage import read_view               # noqa: E402
import cedes.tp1d.providers  # noqa: E402,F401       # 触发 register

# --------------------------------------------------------------------------- #
# 4. 硬编码 config（等价 configs/iter_15MA_full_discharge.yaml 的源项节，免 PyYAML）
# --------------------------------------------------------------------------- #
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


def _rel_diff(new, old):
    if abs(old) > 0.0:
        return abs(new - old) / abs(old)
    return 0.0 if abs(new) <= 1e-12 else float("nan")


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, blob = source_ledger.load_state(ckpt)
    tt = float(S.ge2.tt)
    one_d = tt > float(S.c_tt_kavin.tt_kavin_c)
    print(f"checkpoint t={tt:.1f} ms  one_d={one_d}")

    view = read_view(S)
    configs = load_source_configs(CONFIG)
    sourceset = assemble(configs, view, view.t_s)

    # 旧账本（dmod COMMON）
    old_energy = source_ledger.compute_ledger(S)
    old_particle = source_ledger.compute_particle_balance(S, blob["memo"])
    # 新账本（SourceSet + view）
    new_energy = new_ledger.compute_ledger(sourceset, view)
    new_particle = new_ledger.compute_particle_balance(view)
    new_aux = new_ledger.compute_aux_channels(sourceset, view)

    old_by = {r.channel: r for r in old_energy}
    wrap_tol = 1.0e-9

    print("\n======== 能量通道 parity（新 vs 旧） ========")
    print(f"{'通道':<26}{'旧积分(MW)':>14}{'新积分(MW)':>14}{'|Δ|/|旧|':>12}  判定")
    fails = 0
    alpha_diff = None
    for nr in new_energy:
        orow = old_by.get(nr.channel)
        if orow is None:
            print(f"{nr.channel:<26}{'—':>14}{nr.integral:>14.6g}{'—':>12}  缺旧行")
            continue
        d = _rel_diff(nr.integral, orow.integral)
        is_alpha = nr.channel == "alpha 加热"
        if is_alpha:
            alpha_diff = d
            verdict = f"PHYS-vs-DMOD ({d*100:.3f}%)"
        elif nr.kind == "internal":
            verdict = "INFO(净值)"
        elif d < wrap_tol:
            verdict = "PASS"
        else:
            verdict = "FAIL"
            fails += 1
        print(f"{nr.channel:<26}{orow.integral:>14.6g}{nr.integral:>14.6g}{d:>12.3e}  {verdict}")

    print("\n======== 粒子通道 parity（新 vs 旧） ========")
    old_part = {r.channel: r for r in old_particle}
    for nr in new_particle:
        orow = old_part.get(nr.channel)
        if orow is None:
            print(f"{nr.channel:<26} 缺旧行")
            continue
        d = _rel_diff(nr.integral, orow.integral)
        verdict = "PASS" if d < wrap_tol else "FAIL"
        if d >= wrap_tol:
            fails += 1
        print(f"{nr.channel:<26} 旧={orow.integral:.6g} 新={nr.integral:.6g} "
              f"|Δ|/|旧|={d:.3e}  {verdict}")

    print("\n======== 新增通道（SourceSet 独有，旧账本无） ========")
    for r in new_aux:
        print(f"{r.channel:<26} input={r.input:.6g} integral={r.integral:.6g} "
              f"rel={r.rel_err:.3e} {r.status}")

    print("\n======== 结论 ========")
    if alpha_diff is not None:
        print(f"alpha 通道物理 vs dmod 偏差 = {alpha_diff*100:.4f}%（M1 已知发现，非 bug）")
    if fails == 0:
        print("RESULT: PASS —— wrap 通道全部机器精度一致，SourceSet + SI 换算正确。")
        return 0
    print(f"RESULT: FAIL —— {fails} 个 wrap 通道不一致。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
