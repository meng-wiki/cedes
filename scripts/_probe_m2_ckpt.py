# -*- coding: utf-8 -*-
"""W45 探针：dump 75s checkpoint 里 M2 求解器所需的全部字段与量级。"""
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


def main():
    ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
    S, _blob = source_ledger.load_state(ckpt)
    n = int(S.n_m.n)
    print(f"n={n}  tt={float(S.ge2.tt):.1f}ms  tay={float(S.ge2.tay):.6g}  ntay={int(S.ge2.ntay)}")

    ai = np.asarray(S.ge3.ai[:n], float)
    ha = np.asarray(S.ge3.ha[:n], float)
    ha2 = np.asarray(S.ge3.ha2[:n], float)
    vi = np.asarray(S.mid2.vi[:n], float)
    vn = np.asarray(S.en6.vn[:n], float)
    gra2 = np.asarray(S.mid3.gra2[:n], float)
    ggen = np.asarray(S.en10.ggen[:n], float)
    gge = np.asarray(S.en10.gge[:n], float)
    print("\n-- grid --")
    print("ai[:5] =", ai[:5], " ai[-5:] =", ai[-5:])
    print("ha[:5] =", ha[:5], " ha[-5:] =", ha[-5:])
    print("ha2[:5] =", ha2[:5])
    print("vi[:5] =", vi[:5], " vi[-5:] =", vi[-5:])
    print("vn[:5] =", vn[:5], "  ratio vn*1e5/vi =", (vn[:5]*1e5/vi[:5]))
    print("gra2[:5] =", gra2[:5], " gra2[-5:] =", gra2[-5:])
    print("ggen[:5] =", ggen[:5], "  gge[:5] =", gge[:5])

    te0 = np.asarray(S.en2.te0[:n], float)
    tq0 = np.asarray(S.en2.tq0[:n], float)
    ten = np.asarray(S.en2.ten[:n], float)
    tqn = np.asarray(S.en2.tqn[:n], float)
    we0 = np.asarray(S.en2.we0[:n], float)
    wq0 = np.asarray(S.en2.wq0[:n], float)
    pne = np.asarray(S.en1.pne[:n], float)
    pd0 = np.asarray(S.en1.pd0[:n], float)
    pt0 = np.asarray(S.en1.pt0[:n], float)
    ph0 = np.asarray(S.en1.ph0[:n], float)
    zeff = np.asarray(S.ge6.zeff[:n], float)
    print("\n-- profiles --")
    print("te0[0..4] =", te0[:5], "  te0[-3:] =", te0[-3:])
    print("tq0[0..4] =", tq0[:5], "  tq0[-3:] =", tq0[-3:])
    print("ten==te0?", np.allclose(ten, te0), " tqn==tq0?", np.allclose(tqn, tq0))
    print("we0[:5] =", we0[:5], "  wq0[:5] =", wq0[:5])
    print("pne[:5] =", pne[:5], "  pne[-3:] =", pne[-3:])
    print("pd0[:5] =", pd0[:5], " pt0[:5] =", pt0[:5], " ph0[:5] =", ph0[:5])
    print("zeff[:5] =", zeff[:5])

    print("\n-- solver scalars --")
    print("eps1 =", float(S.ge4.eps1), " ken2 =", int(S.en11.ken2))
    print("kd2(ntay>2?) ntay=", int(S.ge2.ntay), ">2 -> kd2=2")
    fmax = float(S.dfm3.dfmax[n-1]); fmax0 = float(S.dfm3.dfmax0[n-1])
    print("dfm3.dfmax[n-1] =", fmax, " dfmax0[n-1] =", fmax0,
          " sqrt(fmax)=", np.sqrt(fmax), " sqrt(fmax0)=", np.sqrt(fmax0))
    tay = float(S.ge2.tay)
    df = -(np.sqrt(fmax) - np.sqrt(fmax0))/(np.sqrt(fmax)*tay) if tay > 0 else 0.0
    print("df =", df)

    print("\n-- en4 particle --")
    wd0 = np.asarray(S.en4.wd0[:n], float)
    wt0 = np.asarray(S.en4.wt0[:n], float)
    wh0 = np.asarray(S.en4.wh0[:n], float)
    vd = np.asarray(S.en4.vd[:n], float)
    print("wd0[:5] =", wd0[:5], " sum|wd0| =", np.abs(wd0).sum())
    print("wt0[:5] =", wt0[:5], " sum|wt0| =", np.abs(wt0).sum())
    print("wh0[:5] =", wh0[:5], " sum|wh0| =", np.abs(wh0).sum())
    print("vd[:5] =", vd[:5], " sum|vd| =", np.abs(vd).sum())

    print("\n-- sources --")
    qdg = np.asarray(S.en9.qdg[:n], float)
    qe0 = np.asarray(S.en9.qe0[:n], float)
    qq0 = np.asarray(S.en9.qq0[:n], float)
    dl = np.asarray(S.en26["del"][:n], float)
    qde0 = np.asarray(S.en14.qde0[:n], float)
    qdq0 = np.asarray(S.en14.qdq0[:n], float)
    emoe = float(S.en14.emoe); emoq = float(S.en14.emoq)
    print("emoe =", emoe, " (=MW*PNOR, /6.25e8 =", emoe/6.25e8, "MW)")
    print("emoq =", emoq, " /6.25e8 =", emoq/6.25e8, "MW")
    print("qdg[:5] =", qdg[:5])
    print("qe0[:5] =", qe0[:5], "  qq0[:5] =", qq0[:5])
    print("dl[:5] =", dl[:5])
    print("qde0[:5] =", qde0[:5], "  qdq0[:5] =", qdq0[:5])

    print("\n-- switches --")
    print("key_t11 =", int(S.en33.key_t11), " kcchp =", int(S.en33.kcchp),
          " anom_e =", float(S.en33.anom_e), " anom_i =", float(S.en33.anom_i))
    print("ro_bar =", float(S.c_ener2.ro_bar), " alf_bar =", float(S.c_ener2.alf_bar),
          " zhib =", float(S.en25.zhib), " tego =", float(S.en25.tego))
    print("ndh =", int(S.keys8.ndh), " ndop =", int(S.en14.ndop), " nij =", int(S.en27.nij))

    # 几何常量
    print("\n-- geometry consts --")
    print("eu =", float(S.ge7.eu), "cm  rout =", float(S.ge7.rout), "cm  rmag =",
          float(S.cont13e.rmag), "cm  bt0 =", float(S.dfm7.bt0), "kG")

    # 体积积分（验证 dV 约定）
    dV = 2.0 * np.pi * vi * ha * 1e-6  # read_view 约定：m³
    Vtot = dV.sum()
    print("\n-- volume --")
    print("dV=2π·vi·ha×1e-6  sum =", Vtot, "m³")
    # ∫qe0 dV (MW 校验)
    integ_qe0 = (qe0 * 1600 * dV).sum()
    integ_qq0 = (qq0 * 1600 * dV).sum()
    print("∫qe0·dV =", integ_qe0/1e6, "MW   ∫qq0·dV =", integ_qq0/1e6, "MW")
    print("∫qde0·dV =", (qde0*1600*dV).sum()/1e6, "MW   ∫qdq0·dV =", (qdq0*1600*dV).sum()/1e6, "MW")


if __name__ == "__main__":
    main()
