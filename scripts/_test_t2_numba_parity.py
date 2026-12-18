# -*- coding: utf-8 -*-
"""M3c-1 T2 numba 对拍：legacy_dmod.py（numpy 逐点移植）vs _energy_nb.py（numba 原版）。

§13A T2（m2_solver_spec.md:226）：同源同系数、冻结 75s 存点剖面，
1 步 <1e-9、10 步 <1e-6。本地无 numba，此脚本在 nkuai 跑（PYTHONPATH 须含 .pydeps）。

协议：enit_kav（m7_enit.py，numpy）在 checkpoint 剖面算一次系数，FROZEN 后把同一
dxe/dxq/del/qe0/qq0 喂给 legacy_dmod（numpy energy_loop）与 _energy_nb（numba
energy_loop）各跑 N 步，逐步逐通道（Te/Ti）报 max|Δ| 与 rel。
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

from cedes.tp1d.legacy_dmod import LegacyRunner  # noqa: E402
from cedes.dmod import _energy_nb  # noqa: E402  (numba，仅 nkuai)

N_STEPS = 10


class NumbaRunner(LegacyRunner):
    """LegacyRunner 但 step() 调 _energy_nb（numba）原版；数组/时间项/度量完全相同。"""

    def step(self, dxe, dxq, dl, qe0, qq0):
        _energy_nb.energy_prep(self.n, self.ha, self.vi, self.ggen, self.ten, self.tqn,
                               self.tay, self.dh1, self.dh2, self.vu, self.vi1, self.fz,
                               self.fe, self.fq)
        st, nne = _energy_nb.energy_loop(
            self.n, self.ntay, self.tay, self.eps1, self.ken2, self.kd2, self.df,
            self.ha, self.ha2, self.ai, self.pne, self.pd0, self.pt0, self.ph0,
            self.te0, self.tq0, self.we0, self.wq0, self.vi, self.gge, dxe, dxq,
            self.wu, self.ug, self.vg, qe0, qq0, dl,
            self.wd0, self.wt0, self.wh0, self.vd, self.dh1, self.dh2, self.vu,
            self.vi1, self.fz, self.fe, self.fq, self.gg, self.hg, self.a, self.b,
            self.c, self.AA, self.BB, self.CC, self.TT1, self.ALF, self.U, self.T,
            self.Z, self.W, self.FF)
        self.nne_total += nne
        self.ten[:] = self.te0
        self.tqn[:] = self.tq0
        self.ggen[:] = self.gge
        return st, nne


def _scalars(S):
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
    return dict(n=n, ntay=ntay, tay=tay, eps1=eps1, ken2=ken2, kd2=kd2, df=df)


def _copy_profiles(S, n):
    """深拷贝 runner 所需剖面（float64，隔离 legacy 与 numba）。"""
    return dict(
        ai=np.asarray(S.ge3.ai[:n], float).copy(),
        ha=np.asarray(S.ge3.ha[:n], float).copy(),
        ha2=np.asarray(S.ge3.ha2[:n], float).copy(),
        vi=np.asarray(S.en6.vn[:n], float).copy(),
        pne=np.asarray(S.en1.pne[:n], float).copy(),
        pd0=np.asarray(S.en1.pd0[:n], float).copy(),
        pt0=np.asarray(S.en1.pt0[:n], float).copy(),
        ph0=np.asarray(S.en1.ph0[:n], float).copy(),
        te0=np.asarray(S.en2.te0[:n], float).copy(),
        tq0=np.asarray(S.en2.tq0[:n], float).copy(),
        we0=np.asarray(S.en2.we0[:n], float).copy(),
        wq0=np.asarray(S.en2.wq0[:n], float).copy(),
        gge=np.asarray(S.en10.gge[:n], float).copy(),
        ggen=np.asarray(S.en10.ggen[:n], float).copy(),
        wd0=np.asarray(S.en4.wd0[:n], float).copy(),
        wt0=np.asarray(S.en4.wt0[:n], float).copy(),
        wh0=np.asarray(S.en4.wh0[:n], float).copy(),
        vd=np.asarray(S.en4.vd[:n], float).copy(),
    )


def _make_runner(cls, sc, p):
    return cls(sc["n"], sc["ntay"], sc["tay"], sc["eps1"], sc["ken2"], sc["kd2"], sc["df"],
               p["ai"], p["ha"], p["ha2"], p["vi"], p["pne"], p["pd0"], p["pt0"], p["ph0"],
               p["te0"], p["tq0"], p["we0"], p["wq0"], p["gge"], p["ggen"],
               p["wd0"], p["wt0"], p["wh0"], p["vd"])


def _report_channel(name, a, b, tol):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    denom = np.abs(np.asarray(b, float))
    rel = d.max() / denom.max() if denom.max() > 0 else 0.0
    verdict = "PASS" if d.max() <= tol else "FAIL"
    print(f"  {name:<6} max|Δ|={d.max():.6e}  rel={rel:.6e}  tol={tol:.1e}  {verdict}")
    return d.max()


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _ = source_ledger.load_state(ckpt)
    sc = _scalars(S)
    n = sc["n"]

    # 系数：enit_kav 在 checkpoint 剖面算一次，FROZEN
    m7_enit_ref.en21 = S.en21
    enit_kav(S, None)
    dxe = np.asarray(S.en10.dxe, float).copy()
    dxq = np.asarray(S.en10.dxq, float).copy()
    dl = np.asarray(S.en26["del"], float).copy()
    qe0 = np.asarray(S.en9.qe0, float).copy()
    qq0 = np.asarray(S.en9.qq0, float).copy()

    # 两个 runner，各自独立剖面（同一初值）
    run_np = _make_runner(LegacyRunner, sc, _copy_profiles(S, n))
    run_nb = _make_runner(NumbaRunner, sc, _copy_profiles(S, n))

    print(f"checkpoint tt=75000ms  n={n}  冻结系数跑 {N_STEPS} 步")
    print(f"{'步':>3}  {'Te max|Δ|':>12}  {'Ti max|Δ|':>12}  {'nne_np':>6}  {'nne_nb':>6}")
    fail = False
    for step in range(1, N_STEPS + 1):
        st_np, nne_np = run_np.step(dxe, dxq, dl, qe0, qq0)
        st_nb, nne_nb = run_nb.step(dxe, dxq, dl, qe0, qq0)
        if st_np or st_nb:
            print(f"  step {step}: singular np={st_np} nb={st_nb}")
            fail = True
            break
        dte = np.abs(run_np.te0[:n] - run_nb.te0[:n]).max()
        dti = np.abs(run_np.tq0[:n] - run_nb.tq0[:n]).max()
        print(f"{step:>3}  {dte:>12.6e}  {dti:>12.6e}  {nne_np:>6}  {nne_nb:>6}")
        if step == 1:
            tol = 1.0e-9
        else:
            tol = 1.0e-6
        if step in (1, N_STEPS):
            print(f"  --- step {step} 逐通道（tol={tol:.0e}）---")
            _report_channel("Te", run_np.te0[:n], run_nb.te0[:n], tol)
            _report_channel("Ti", run_np.tq0[:n], run_nb.tq0[:n], tol)
            if dte > tol or dti > tol:
                fail = True

    # 末步逐点 dump（供定位）
    print(f"\n末步逐点（ρ, Te_np, Te_nb, ΔTe）：")
    rho = np.asarray(S.ge3.ai[:n], float)
    for i in range(n):
        print(f"  {rho[i]:.4f}  {run_np.te0[i]:.6f}  {run_nb.te0[i]:.6f}  "
              f"{run_np.te0[i]-run_nb.te0[i]:+.3e}")

    print("\n判定：", "PASS —— T2 numba 对拍闭合（M3c-2 可启动）" if not fail
          else "FAIL —— 见上方差异通道")


if __name__ == "__main__":
    raise SystemExit(main())
