# -*- coding: utf-8 -*-
"""诊断 legacy 单步：真实源项量级 + ΔT + nne。"""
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


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _ = source_ledger.load_state(ckpt)
    n = int(S.n_m.n)
    ntay = int(S.ge2.ntay)
    tay = float(S.ge2.tay)
    eps1 = float(S.ge4.eps1)
    ken2 = int(S.en11.ken2)
    fmax = float(S.dfm3.dfmax[n - 1])
    fmax0 = math.sqrt(float(S.dfm3.dfmax0[n - 1]))
    fmax1 = math.sqrt(fmax)
    kd2 = 2
    df = -(fmax1 - fmax0) / (fmax1 * tay) if tay > 0 else 0.0

    m7_enit_ref.en21 = S.en21
    enit_kav(S, None)

    qe0 = np.asarray(S.en9.qe0[:n], float)
    qq0 = np.asarray(S.en9.qq0[:n], float)
    dxe = np.asarray(S.en10.dxe[:n], float)
    dxq = np.asarray(S.en10.dxq[:n], float)
    dl = np.asarray(S.en26["del"][:n], float)
    print("after enit_kav: qe0[1]=", qe0[1], " qq0[1]=", qq0[1],
          " dxe[1]=", dxe[1], " dxq[1]=", dxq[1], " dl[1]=", dl[1])

    runner = LegacyRunner(
        n, ntay, tay, eps1, ken2, kd2, df,
        np.asarray(S.ge3.ai[:n], float), np.asarray(S.ge3.ha[:n], float),
        np.asarray(S.ge3.ha2[:n], float), np.asarray(S.en6.vn[:n], float),
        S.en1.pne, S.en1.pd0, S.en1.pt0, S.en1.ph0,
        S.en2.te0, S.en2.tq0, S.en2.we0, S.en2.wq0,
        S.en10.gge, S.en10.ggen, S.en4.wd0, S.en4.wt0, S.en4.wh0, S.en4.vd)

    te_before = float(S.en2.te0[1])
    ti_before = float(S.en2.tq0[1])
    st, nne = runner.step(S.en10.dxe, S.en10.dxq, S.en26["del"], S.en9.qe0, S.en9.qq0)
    te_after = float(S.en2.te0[1])
    ti_after = float(S.en2.tq0[1])
    print(f"step1: te[1] {te_before:.4g} -> {te_after:.4g}  (Δ={te_after-te_before:.4g})")
    print(f"       ti[1] {ti_before:.4g} -> {ti_after:.4g}  (Δ={ti_after-ti_before:.4g})")
    print(f"       st={st}  nne={nne}")

    # 解析：时间项 b[1] 与源 FF[1,0]
    ha = np.asarray(S.ge3.ha[:n], float)
    ha2 = np.asarray(S.ge3.ha2[:n], float)
    vi = np.asarray(S.en6.vn[:n], float)
    pne = np.asarray(S.en1.pne[:n], float)
    pd0 = np.asarray(S.en1.pd0[:n], float)
    pt0 = np.asarray(S.en1.pt0[:n], float)
    ph0 = np.asarray(S.en1.ph0[:n], float)
    ggen = np.asarray(S.en10.ggen[:n], float)
    # energy_prep 结果
    dh1 = np.zeros(n + 1); dh2 = np.zeros(n + 1)
    vu = np.zeros(n + 1); vi1 = np.zeros(n + 1); fz = np.zeros(n + 1)
    fe = np.zeros(n + 1); fq = np.zeros(n + 1)
    from cedes.tp1d.legacy_dmod import energy_prep
    energy_prep(n, ha, vi, ggen, np.asarray(S.en2.ten[:n], float),
                np.asarray(S.en2.tqn[:n], float), tay, dh1, dh2, vu, vi1, fz, fe, fq)
    pp = 0.5 * (pd0[1] + pd0[0] + pt0[1] + pt0[0] + ph0[1] + ph0[0])
    gg1 = vi1[1] * pp
    gg2 = vi1[2] * (0.5 * (pd0[2] + pd0[1] + pt0[2] + pt0[1] + ph0[2] + ph0[1]))
    print(f"\n解析 i=1:  dh1={dh1[1]:.4g} dh2={dh2[1]:.4g}  vu[1]={vu[1]:.4g} vu[2]={vu[2]:.4g}")
    print(f"  fz[2]={fz[2]:.6g}  gg[1]={gg1:.4g} gg[2]={gg2:.4g}  pp={pp:.4g}")
    b1 = 1.5 * (dh2[1] * fz[1] * gg1 + dh1[1] * fz[2] * gg2) / tay
    ff1 = fe[1] + qe0[1] * vu[1] * dh2[1] + qe0[2] * vu[2] * dh1[1]
    print(f"  b[1](时间项) = {b1:.6g}   fe[1] = {fe[1]:.6g}")
    print(f"  源项 = qe0[1]*vu[1]*dh2[1] + qe0[2]*vu[2]*dh1[1] = {qe0[1]*vu[1]*dh2[1]:.6g} + {qe0[2]*vu[2]*dh1[1]:.6g}")
    print(f"  FF[1,0] = {ff1:.6g}    ΔT 解析 = 源/b = {(ff1-fe[1])/b1:.4g} eV")


if __name__ == "__main__":
    main()
