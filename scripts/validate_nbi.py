"""P1 NBI 模块账本验收（numpy-only，无需 numba/jax）。

按 docs/source_term_spec.md v1.4 §1.5 的验收区间，对 cedes/heating/nbi.py 的
``deposit`` 做单能档（d_D=d_T=0.5, d_H=0）验收：

1. 局部锚点 f_i(ρ=0) ∈ [0.39, 0.42]（标称 0.41，Te(0)=14.8 keV）
2. 积分分流比 ∫q_b_i dV / ∫(q_b_e+q_b_i) dV（W25 终裁，spec v1.4 §1.5）：
   平顶对照（ne=1e20 均匀 + 平顶 Te 剖面）∈ [0.34, 0.42]（标称 ≈0.38，正式档）；
   基线（爬升段）存点分流比 = 诊断项，不入 gate（警戒 0.20/0.60 仅打印）
3. 功率守恒 ∫(q_b_e+q_b_i) dV = P_in − shine_through，相对误差 < 1e-6
4. 沉积剖面：ρ_dep 位置、shine-through 百分数（合理性）

用法：
    python scripts/validate_nbi.py [state_t75000.pkl]

不依赖 numba/jax：通过伪造一个极小的 jax 模块让 cedes/__init__.py 能导入，
再 import cedes.heating.nbi（纯 numpy 物理模块）。
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np

# (nbi.py:144/163 已改用 np.trapezoid，无需兼容补丁)

# --------------------------------------------------------------------------
# numpy-only 导入：伪造 jax 以满足 cedes/__init__.py:29 的 `import jax`
# --------------------------------------------------------------------------
_FAKE_JAX = types.ModuleType("jax")


class _FakeConfig:
    def update(self, *a, **k):  # noqa: D401 - 吞掉 jax.config.update(...)
        return None


_FAKE_JAX.config = _FakeConfig()
_FAKE_JAX.numpy = types.ModuleType("jax.numpy")
sys.modules.setdefault("jax", _FAKE_JAX)
sys.modules.setdefault("jax.numpy", _FAKE_JAX.numpy)

_REPO = r"C:\Users\mengwq\.dsh\bot\workspace\cedes"
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from cedes.heating.nbi import BeamConfig, deposit, stix_ion_fraction  # noqa: E402


# --------------------------------------------------------------------------
# 基线存点加载（复用 source_ledger 的 numpy-only loader）
# --------------------------------------------------------------------------
def _load_state(path):
    sys.path.insert(0, _REPO + r"\scripts")
    from source_ledger import load_state  # noqa: E402
    return load_state(path)


# --- 验收区间（spec v1.4 §1.5，单能档）---
_FI0 = (0.39, 0.42)
_SPLIT = (0.34, 0.42)      # 平顶 DT 正式档
_SPLIT_SANE = (0.20, 0.60) # 基线诊断警戒带（不入 gate，仅警告）
_POW_TOL = 1e-6

# --- 单位约定 ---
# en1.pne/pd0/pt0/ph0 为 1e19 m^-3（m7_enit.py:23 Coulomb 对数 `sqrt(1e19*pne)`；
# spec v1.3 起 §0.1 已更正为 1e19）。此处按该约定换算。
DENS = 1.0e19  # m^-3 per field unit
KEV2EV = 1.0e3
CM2M = 1.0e-2


def _pass(lo, val, hi):
    return lo <= val <= hi, f"[{lo}, {hi}]"


def main(path):
    S, _blob = _load_state(path)
    n = int(S.n_m.n)

    rho = np.asarray(S.ge3.ai[:n], dtype=np.float64)          # 归一化小半径 [0,1]
    pne = np.asarray(S.en1.pne[:n], dtype=np.float64)
    te0 = np.asarray(S.en2.te0[:n], dtype=np.float64)          # keV
    tq0 = np.asarray(S.en2.tq0[:n], dtype=np.float64)          # keV
    zeff = np.asarray(S.ge6.zeff[:n], dtype=np.float64)

    rmag = float(S.cont13e.rmag) * CM2M                        # m
    a = float(S.ge7.eu) * CM2M                                 # m

    ne = pne * DENS                                             # m^-3
    # 平顶锚点 Te(0)=14.8 keV：保留基线剖面形状，缩放到轴值 14.8 keV
    te_keV = te0 * (14.8 / float(te0[0]))
    te = te_keV * KEV2EV                                       # eV
    ti = tq0 * KEV2EV                                          # eV

    R = rmag + a * rho                                         # m（外中平面大半径）
    Z = np.zeros_like(rho)

    cfg = BeamConfig(
        power_W=33.0e6, energy_eV=1.0e6, species="D",
        R_tan=5.3, Z_tan=0.4, phi_tan=9.0e-3,
        sigma_eff=1.2e-20,
        d_D=0.5, d_T=0.5, d_H=0.0, pot=2.5,          # 平顶 DT（v1.1 修正）
        eta_cd=0.035, f_back=1.0,
    )

    dep = deposit(cfg, None, R, Z, rho, ne, te, ti, zeff)

    # --- 圆柱体积元（与 deposit 内部一致）---
    R_axis = float(R[0])
    # deposit 的 _axis_from_flux_surfaces 用 max(R)-min(R) 推导 a_minor；
    # 因 rho[-1]=0.9964≠1，它略小于 ge7.eu，必须一致否则功率守恒出现 ~0.7% 假残差。
    a_dep = float(np.max(R) - np.min(R))
    dvdrho = 4.0 * math.pi ** 2 * R_axis * a_dep * a_dep * rho
    q_beam = dep.q_beam
    q_b_e = dep.q_b_e
    q_b_i = dep.q_b_i
    p_abs = float(cfg.power_W - dep.shine_through_W)

    # 1) 局部锚点 f_i(0)
    f_i_0 = float(stix_ion_fraction(np.array([14.8]), cfg)[0])

    # 2) 积分分流比（沉积权重平均）
    integ_ion = float(np.trapezoid(q_b_i * dvdrho, rho))
    integ_tot = float(np.trapezoid((q_b_e + q_b_i) * dvdrho, rho))
    split = integ_ion / integ_tot if integ_tot > 0 else float("nan")

    # 3) 功率守恒
    rel_err = abs(integ_tot - p_abs) / p_abs if p_abs > 0 else float("nan")

    # 4) 沉积剖面
    shine_frac = dep.shine_through_W / cfg.power_W
    rho_dep = float(rho[int(np.argmax(q_beam))])

    ok1, rng1 = _pass(_FI0[0], f_i_0, _FI0[1])
    warn2 = not (_SPLIT_SANE[0] <= split <= _SPLIT_SANE[1])
    ok3 = rel_err < _POW_TOL

    print("=" * 68)
    print("P1 NBI 账本验收  (d_D=d_T=0.5, d_H=0, 1 MeV, 33 MW, Te(0)=14.8 keV)")
    print("=" * 68)
    print(f"网格 n={n}  R_axis={R_axis:.4f} m  a={a:.4f} m")
    print(f"ne(axis)={float(ne[0]):.4e} m^-3   Te(axis)={float(te[0]):.2f} eV")
    print()
    print(f"[1] f_i(ρ=0)           = {f_i_0:.6f}   区间 {rng1}   "
          f"{'PASS' if ok1 else 'FAIL'}   (标称 0.41)")
    print(f"[2] 积分分流比 ∫q_i/∫q  = {split:.6f}   （诊断，不入 gate）"
          f"{'  ⚠ 超出警戒带 ' + str(_SPLIT_SANE) if warn2 else ''}")
    print(f"[3] 功率守恒 相对误差   = {rel_err:.3e}   阈值 {_POW_TOL:.0e}   "
          f"{'PASS' if ok3 else 'FAIL'}")
    print(f"    ∫(q_e+q_i)dV = {integ_tot:.6f} W   P_abs = {p_abs:.6f} W")
    print(f"[4] ρ_dep(峰值)        = {rho_dep:.4f}    (spec 0.0-0.2)")
    print(f"    shine-through      = {shine_frac*100:.3f} %   "
          f"({dep.shine_through_W:.1f} W / {cfg.power_W:.1f} W)")
    print("-" * 68)

    # --- 平顶对照（spec v1.4 §1.5 正式档：完整平顶条件）---
    # 验收区间 [0.34,0.42] 与 shine-through<3% 都是平顶条件；基线存点是 ECRH 爬升段
    # (ne=4.34e19、Te 峰值剖面)：沉积偏宽偏外且沉积区 Te 低，分流比偏低属预期。
    # 正式档必须在完整平顶条件下评估：ne=1e20 均匀 + 平顶 Te 剖面（canonical
    # Te(ρ)=14.8·(1−ρ²)^0.56 keV，体积平均 9.5 keV，与平顶目标 ⟨Te⟩ 自洽）。
    ne_ft = np.full(n, 1.0e20)
    te_ft = 14.8 * (1.0 - rho**2) ** 0.56 * KEV2EV   # eV
    dep_ft = deposit(cfg, None, R, Z, rho, ne_ft, te_ft, ti, zeff)
    q_ft = dep_ft.q_beam
    p_abs_ft = float(cfg.power_W - dep_ft.shine_through_W)
    i_ion_ft = float(np.trapezoid(dep_ft.q_b_i * dvdrho, rho))
    i_tot_ft = float(np.trapezoid((dep_ft.q_b_e + dep_ft.q_b_i) * dvdrho, rho))
    split_ft = i_ion_ft / i_tot_ft if i_tot_ft > 0 else float("nan")
    rel_ft = abs(i_tot_ft - p_abs_ft) / p_abs_ft if p_abs_ft > 0 else float("nan")
    ok2_ft, rng2_ft = _pass(_SPLIT[0], split_ft, _SPLIT[1])
    ok3_ft = rel_ft < _POW_TOL
    print("平顶对照 (ne=1.0e20 m^-3 均匀 + 平顶 Te 剖面, spec v1.4 §1.5 正式档):")
    print(f"    shine-through     = {dep_ft.shine_through_W/cfg.power_W*100:.3f} %   "
          f"(spec 限值 < 3 %)")
    print(f"    ρ_dep(峰值)       = {float(rho[int(np.argmax(q_ft))]):.4f}   "
          f"(spec 0.0-0.2)")
    print(f"    积分分流比        = {split_ft:.6f}   正式档 {rng2_ft}   "
          f"{'PASS' if ok2_ft else 'FAIL'}")
    print(f"    功率守恒 相对误差 = {rel_ft:.3e}   阈值 {_POW_TOL:.0e}   "
          f"{'PASS' if ok3_ft else 'FAIL'}")
    print("-" * 68)
    print("小结:", "PASS" if (ok1 and ok3 and ok2_ft and ok3_ft) else "FAIL")
    print()
    return 0 if (ok1 and ok3 and ok2_ft and ok3_ft) else 1


if __name__ == "__main__":
    pkl = sys.argv[1] if len(sys.argv) > 1 else (
        r"C:\Users\mengwq\.dsh\bot\workspace\cedes\runs\ecrh-75-80\state_t75000.pkl")
    sys.exit(main(pkl))
