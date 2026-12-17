"""ECCD self-test: ip_ech_1 current conservation + c_e2 unit report.

Loads m7_ec_cd.py and m7_inputs.py directly (bypassing the jax top-level import
of the cedes package) and checks, against a mock DINA state:

  (1) ip_ech_1 renormalisation: sum(aj0_ech1 * spo * ha) == tpl_ech1;
  (2) apply_ec_cd wiring: memo['pow_emo.eff_cd'], c_ech14.c_e2[0], c_ech8 box;
  (3) c_e2 unit report: spec's literal 25.5 (A/W) vs the 5.1e5 A that actually
      produces I_EC = 0.51 MA.

P2 deliberately does NOT mock pow_emo1's ``geom.boxd1`` equilibrium mapping —
the current normalisation and the I_EC magnitude are algebraic and do not
depend on the deposition-profile shape. End-to-end (boxd1) verification is the
Tester's ledger job on the DINA tap fixtures (tools/dmod_tests/test_inputs.py).
"""
import importlib.util
import math
import sys
import types

import numpy as np

NPO = 310
BASE = r"C:\Users\mengwq\.dsh\bot\workspace\cedes"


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
        ge1=types.SimpleNamespace(pi=pi),
        ge3=types.SimpleNamespace(ha=ha, ai=rho),
        mid2=types.SimpleNamespace(vi=vi, spo=spo),
        en1=types.SimpleNamespace(pne=np.full(n, 10.0)),  # 1e19 m^-3 存储（=10.0 → 1.0e20 m^-3 平顶）
        en2=types.SimpleNamespace(te0=9.5 * (1.0 - rho ** 2)),  # keV
        c_ech1=types.SimpleNamespace(tpl_ech1=0.0, power_ech1=0.0),
        c_ech2=types.SimpleNamespace(sb_ech1=np.zeros(NPO), aj0_ech1=np.zeros(NPO)),
        c_ech7=types.SimpleNamespace(p_e1=0.0, r_e1=0.0, z_e1=0.0, dr_e1=0.0, dz_e1=0.0),
        c_ech8=types.SimpleNamespace(
            p_e2=np.zeros(NPO), r_e2=np.zeros(NPO), z_e2=np.zeros(NPO),
            dr_e2=np.zeros(NPO), dz_e2=np.zeros(NPO)),
        c_ech14=types.SimpleNamespace(c_e2=np.zeros(NPO)),
    )
    return S, rho


def run_ip_ech_1(S, st, M7, tpl_kA, rho):
    n = S.n_m.n
    S.c_ech7.p_e1 = 20.0e6
    S.c_ech1.tpl_ech1 = tpl_kA
    S.c_ech2.sb_ech1[1:n] = np.exp(-((rho[1:] - 0.2) / 0.05) ** 2)
    M7.ip_ech_1(S, st)
    return float(np.sum(S.c_ech2.aj0_ech1[1:n] * S.mid2.spo[1:n] * S.ge3.ha[1:n]))


def main():
    cedes_pkg = types.ModuleType("cedes"); cedes_pkg.__path__ = []
    dmod_pkg = types.ModuleType("cedes.dmod"); dmod_pkg.__path__ = []
    sys.modules["cedes"] = cedes_pkg
    sys.modules["cedes.dmod"] = dmod_pkg
    _load("cedes.dmod.geom", BASE + r"\cedes\dmod\geom.py")
    M7 = _load("cedes.dmod.m7_inputs", BASE + r"\cedes\dmod\m7_inputs.py")
    ECD = _load("cedes.dmod.m7_ec_cd", BASE + r"\cedes\dmod\m7_ec_cd.py")

    S, rho = _mock_state()
    st = types.SimpleNamespace(memo={})

    print("== ECCD self-test ==")

    # (1) ip_ech_1 renormalisation (algebraic identity, independent of sb shape)
    ok_cons = True
    for tpl_kA in (0.0255, 510.0):
        tok = run_ip_ech_1(S, st, M7, tpl_kA, rho)
        rel = abs(tok - tpl_kA) / tpl_kA
        print(f"tpl_ech1={tpl_kA:g} kA -> sum(aj0_ech1*spo*ha)={tok:.9g} kA  rel={rel:.2e}")
        ok_cons &= rel < 1e-9

    # (2) apply_ec_cd wiring
    ECD.apply_ec_cd(S, st, {"enabled": True, "eff_cd": 1.0, "c_e2_A": 5.1e5},
                    {"power_W": 20e6, "rho_dep": 0.2, "width_rho": 0.05,
                     "r_axis_m": 6.2, "z_axis_m": 0.4, "a_minor_m": 2.0})
    r1 = (6.2 + 0.2 * 2.0) * 100.0
    ok_wire = (
        st.memo["pow_emo.eff_cd"] == 1.0
        and S.c_ech14.c_e2[0] == 5.1e5
        and S.c_ech8.p_e2[0] == 20e6
        and abs(S.c_ech8.r_e2[0] - r1) < 1e-9
        and abs(S.c_ech8.z_e2[0] - 40.0) < 1e-9
        and abs(S.c_ech8.dr_e2[0] - 10.0) < 1e-9
        and S.c_ech8.p_e2[1] == 0.0 and S.c_ech14.c_e2[1] == 0.0
    )
    print(f"apply_ec_cd: eff_cd={st.memo['pow_emo.eff_cd']:g} c_e2[0]={S.c_ech14.c_e2[0]:g} "
          f"p_e2[0]={S.c_ech8.p_e2[0]:g} r_e2={S.c_ech8.r_e2[0]:.1f}cm "
          f"z_e2={S.c_ech8.z_e2[0]:.1f}cm dr_e2={S.c_ech8.dr_e2[0]:.1f}cm "
          f"{'OK' if ok_wire else 'FAIL'}")

    # (3) c_e2 unit report
    print("== c_e2 unit report (source_term_spec.md §3.2/§3.3) ==")
    print("spec literal : c_e2 = 25.5 (A/W)  -> tpl_ech1 = eff_cd*25.5*1e-3 = 0.0255 kA = 25.5 A")
    print("I_EC = 0.51 MA -> c_e2 = 25.5 kA/MW * 20 MW = 510 kA = 5.1e5 A")
    print("ratio = 5.1e5 / 25.5 = 2.0e4")

    ok = ok_cons and ok_wire
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
