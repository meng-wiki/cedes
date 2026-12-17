# -*- coding: utf-8 -*-
"""诊断 coefficients.py 的 qtor/qce/qae 是否与 enit_kav 一致（净源 P_e 核对）。"""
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

from cedes.tp1d.coefficients import CoeffInput, coefficients  # noqa: E402


def _build_input(S):
    n = int(S.n_m.n)
    return CoeffInput(
        n=n, ai=np.asarray(S.ge3.ai[:n], float), ha=np.asarray(S.ge3.ha[:n], float),
        vi=np.asarray(S.mid2.vi[:n], float), spo=np.asarray(S.mid2.spo[:n], float),
        gra1=np.asarray(S.mid3.gra1[:n], float), gra2=np.asarray(S.mid3.gra2[:n], float),
        a_m=np.asarray(S.mid6.a_m[:n], float), r_m=np.asarray(S.mid6.r_m[:n], float),
        bsq=np.asarray(S.mid7.bsq[:n], float), fasp=np.asarray(S.mid7.fasp[:n], float),
        psi=np.asarray(S.dfm2.psi8[:n], float), dm0=np.asarray(S.dfm2.dm0[:n], float),
        q=np.asarray(S.dfm4.q[:n], float), f=np.asarray(S.dfm4.f[:n], float),
        pi=float(S.ge1.pi), bt=float(S.dfm7.bt0), rs=float(S.ge7.rout), eu=float(S.ge7.eu),
        pne=np.asarray(S.en1.pne[:n], float), pd0=np.asarray(S.en1.pd0[:n], float),
        pt0=np.asarray(S.en1.pt0[:n], float), ph0=np.asarray(S.en1.ph0[:n], float),
        te0=np.asarray(S.en2.te0[:n], float), tq0=np.asarray(S.en2.tq0[:n], float),
        zeff=np.asarray(S.ge6.zeff[:n], float), qdg=np.asarray(S.en9.qdg[:n], float),
        key_t11=int(S.en33.key_t11), kcchp=int(S.en33.kcchp),
        anom_e=float(S.en33.anom_e), anom_i=float(S.en33.anom_i),
        ro_bar=float(S.c_ener2.ro_bar), alf_bar=float(S.c_ener2.alf_bar),
        zhib=float(S.en25.zhib), tego=float(S.en25.tego),
    )


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _ = source_ledger.load_state(ckpt)
    n = int(S.n_m.n)
    inp = _build_input(S)
    m7_enit_ref.en21 = S.en21
    enit_kav(S, None)

    mine = coefficients(inp, source="enit")
    si = mine.to_si()
    for name in ("qdh", "qtor", "qce", "qae", "qaq"):
        v = si[name]
        print(f"{name}: si[1]={v[1]:.6g}  si[10]={v[10]:.6g}  ∫dV[MW]={(v*2*np.pi*np.asarray(S.mid2.vi[:n])*np.asarray(S.ge3.ha[:n])*1e-6).sum()/1e6:.4f}")
    # enit_kav 参考（raw）
    print("\nenit_kav raw（×1600 → SI）:")
    qde0 = np.asarray(S.en14.qde0[:n], float)
    print(f"  qde0[1]={qde0[1]:.6g} (raw)  ×1600={qde0[1]*1600:.6g}")
    qe0 = np.asarray(S.en9.qe0[:n], float)
    print(f"  qe0[1]={qe0[1]:.6g} (raw)  ×1600={qe0[1]*1600:.6g}")
    # 我的净源
    qde0_si = qde0 * 1600.0
    pe = si["qdh"] + qde0_si - si["qtor"] - si["qce"] + si["qae"]
    print(f"\n我的 P_e[1] = {pe[1]:.6g}  (应 = qe0[1]×1600 = {qe0[1]*1600:.6g})")
    print(f"我的 P_e[10] = {pe[10]:.6g}  (应 = qe0[10]×1600 = {qe0[10]*1600:.6g})")
    print(f"匹配? {np.allclose(pe, qe0*1600, rtol=1e-6)}")


if __name__ == "__main__":
    main()
