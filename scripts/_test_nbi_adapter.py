"""Adapter self-test: m7_nbi.nbi_calc against a mock DINA state.

Loads nbi.py and m7_nbi.py directly (bypassing the jax top-level import of the
cedes package) and checks the SI -> DINA conversion end to end:
  (1) power conservation  int(en16e.qbeam dV) = P_abs  (real volume);
  (2) memo['nbi.wpe'] + memo['nbi.wpq'] = P_abs;
  (3) NBCD current profile normalisation  sum(aj_cd * spo * ha) = i_nb_kA.
"""
import importlib.util
import math
import sys
import types

import numpy as np


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mock_state(n=50):
    rho = np.linspace(0.0, 1.0, n)
    ha = np.full(n, 1.0 / (n - 1))
    R_axis_cm, a_cm = 620.0, 200.0          # ITER, cm
    pi = math.pi

    vi = 2.0 * pi * R_axis_cm * a_cm ** 2 * rho          # cm^3 (vol/(2pi drho))
    spo = np.full(n, 2.0 * pi * a_cm)                    # poloidal circumference, cm

    S = types.SimpleNamespace(
        n_m=types.SimpleNamespace(n=n),
        ge3=types.SimpleNamespace(a=rho, ha=ha),
        ge1=types.SimpleNamespace(pi=pi),
        ge6=types.SimpleNamespace(zeff=np.full(n, 1.65)),
        ge7=types.SimpleNamespace(eu=a_cm),
        cont13e=types.SimpleNamespace(rmag=R_axis_cm),
        mid2=types.SimpleNamespace(vi=vi, spo=spo),
        en1=types.SimpleNamespace(
            pne=np.full(n, 11.0),            # 1e19 m^-3 存储（=11.0 → 1.1e20 m^-3 平顶）
            pd0=np.full(n, 0.5),
            pt0=np.full(n, 0.5),
            ph0=np.full(n, 0.0),
        ),
        en2=types.SimpleNamespace(
            te0=14.8 * (1 - rho ** 2),        # keV
            tq0=14.8 * (1 - rho ** 2),
        ),
        en16e=types.SimpleNamespace(qbeam=np.zeros(310)),
        c_ener12=types.SimpleNamespace(aj_cd=np.zeros(310)),
        en27=types.SimpleNamespace(nij=0),
        en19=types.SimpleNamespace(dd=0.0, dt=0.0, dh=0.0, eee=0.0),
    )
    return S, rho, vi, ha, spo, R_axis_cm, a_cm


def main():
    base = r"C:\Users\mengwq\.dsh\bot\workspace\cedes"
    # fake the package namespace so `from cedes.heating.nbi import ...` works
    cedes_pkg = types.ModuleType("cedes")
    cedes_pkg.__path__ = []
    heating_pkg = types.ModuleType("cedes.heating")
    heating_pkg.__path__ = []
    sys.modules["cedes"] = cedes_pkg
    sys.modules["cedes.heating"] = heating_pkg
    nbi = _load("cedes.heating.nbi", base + r"\cedes\heating\nbi.py")
    dmod_pkg = types.ModuleType("cedes.dmod")
    dmod_pkg.__path__ = []
    sys.modules["cedes.dmod"] = dmod_pkg
    m7nbi = _load("cedes.dmod.m7_nbi", base + r"\cedes\dmod\m7_nbi.py")

    S, rho, vi, ha, spo, R_axis_cm, a_cm = _mock_state()
    st = types.SimpleNamespace(memo={"nbi.on": True})
    m7nbi.nbi_calc(S, st)

    pi = math.pi
    dqd = pi * vi * ha
    dqd[-1] *= 0.5
    dv = 2.0 * dqd                                    # cm^3
    qbeam = S.en16e.qbeam[:50]                        # W/cm^3
    P_q = float(np.sum(qbeam * dv))                   # W  (real-volume power)
    P_w = st.memo["nbi.wpe"] + st.memo["nbi.wpq"]

    i_nb_kA = 0.035 * P_q / 1.0e3                     # A -> kA (eta_cd * P_abs)
    tok = float(np.sum(S.c_ener12.aj_cd[1:50] * spo[1:50] * ha[1:50]))

    print("== m7_nbi adapter self-test ==")
    print(f"int(qbeam dV)      = {P_q / 1e6:.4f} MW")
    print(f"wpe + wpq          = {P_w / 1e6:.4f} MW")
    print(f"sum(aj_cd*spo*ha)  = {tok:.3f} kA  (expect {i_nb_kA:.3f})")
    print(f"nij                = {int(S.en27.nij)}")
    print(f"en19.eee           = {float(S.en19.eee):.1f} keV")

    ok = (
        abs(P_q - P_w) / P_q < 1e-9
        and abs(tok - i_nb_kA) / i_nb_kA < 1e-6
        and int(S.en27.nij) == 1
        and abs(float(S.en19.eee) - 1.0e3) < 1.0
    )
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
