"""Adapter self-test: m7_pellet (apply_gas / apply_pellet / pellet_calc) against a mock DINA state.

Loads pellet.py and m7_pellet.py directly (bypassing the jax top-level import
of the cedes package) and checks the SI -> DINA conversion end to end:
  (1) apply_gas writes c_nd_c3.{t_t_c3,pn_d_t_c3,n_t_c3};
  (2) apply_pellet writes st.memo['pellet.*'];
  (3) pellet_calc in-window sets memo['pellet.s_pel'] = f_pel*N_pel/1e20 and
      records rho_dep / N_ablated / t_life; out-of-window sets it to 0.
"""
import importlib.util
import math
import sys
import types

import numpy as np

_BASE = r"C:\Users\mengwq\.dsh\bot\workspace\cedes"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_packages():
    cedes_pkg = types.ModuleType("cedes")
    cedes_pkg.__path__ = []
    fueling_pkg = types.ModuleType("cedes.fueling")
    fueling_pkg.__path__ = []
    dmod_pkg = types.ModuleType("cedes.dmod")
    dmod_pkg.__path__ = []
    sys.modules["cedes"] = cedes_pkg
    sys.modules["cedes.fueling"] = fueling_pkg
    sys.modules["cedes.dmod"] = dmod_pkg


def _mock_state(n=100, tt_ms=375.0 * 1000):
    rho = np.linspace(0.0, 1.0, n)
    S = types.SimpleNamespace(
        n_m=types.SimpleNamespace(n=n),
        ge2=types.SimpleNamespace(tt=tt_ms),
        ge3=types.SimpleNamespace(a=rho),
        en1=types.SimpleNamespace(pne=10.0 * (1.0 - 0.9 * rho ** 2) + 0.1),  # 1e19 m^-3
        en2=types.SimpleNamespace(
            te0=10.0 * (1.0 - 0.95 * rho ** 2) ** 2 + 0.1,   # keV
            tq0=10.0 * (1.0 - 0.95 * rho ** 2) ** 2 + 0.1,
        ),
        c_nd_c3=types.SimpleNamespace(
            t_t_c3=np.zeros(40000), pn_d_t_c3=np.zeros(40000), n_t_c3=0,
        ),
    )
    return S, rho


def main():
    _fake_packages()
    _load("cedes.fueling.pellet", _BASE + r"\cedes\fueling\pellet.py")
    m7p = _load("cedes.dmod.m7_pellet", _BASE + r"\cedes\dmod\m7_pellet.py")

    S, _ = _mock_state()
    st = types.SimpleNamespace(memo={})

    gas = {"t_s": [0.0, 78.5, 108.5, 403.5, 480.0, 600.0],
           "n_d_1e19": [2.5, 2.5, 5.0, 5.0, 2.5, 2.5]}
    m7p.apply_gas(S, gas)
    nt = int(S.c_nd_c3.n_t_c3)
    gas_ok = (nt == 6 and float(S.c_nd_c3.t_t_c3[2]) == 108.5
              and float(S.c_nd_c3.pn_d_t_c3[2]) == 5.0
              and float(S.c_nd_c3.pn_d_t_c3[0]) == 2.5)

    pellet_cfg = {"enabled": True, "t0": 350.0, "t1": 400.0, "f_pel": 8.0,
                  "r_p0_m": 1.99e-3, "n_solid": 6.0e28, "A_eff": 2.55,
                  "v_p": 300.0, "C_NGS": 8.75e-10, "R_axis_m": 6.2,
                  "a_minor_m": 2.0, "R_inj_m": 5.6, "Z_inj_m": 0.4,
                  "d_D": 0.45, "d_T": 0.55, "d_H": 0.0}
    m7p.apply_pellet(st, pellet_cfg)
    apply_ok = (st.memo.get("pellet.on") is True
                and float(st.memo["pellet.t0"]) == 350.0
                and float(st.memo["pellet.f_pel"]) == 8.0)

    m7p.pellet_calc(S, st)   # tt = 375 s, inside window
    N_pel = (4.0 / 3.0) * math.pi * 6.0e28 * (1.99e-3) ** 3
    s_pel = float(st.memo["pellet.s_pel"])
    expect_s = 8.0 * N_pel / 1.0e20
    rho_dep = float(st.memo["pellet.rho_dep"])
    N_abl = float(st.memo["pellet.N_ablated"])
    t_life = float(st.memo["pellet.t_life"])
    calc_ok = (abs(s_pel - expect_s) / expect_s < 1e-12
               and 0.3 <= rho_dep <= 0.9
               and abs(N_abl - N_pel) / N_pel < 1e-6
               and t_life > 0.0)

    # out-of-window
    S2, _ = _mock_state(tt_ms=200.0 * 1000)
    m7p.pellet_calc(S2, st)
    off_ok = float(st.memo["pellet.s_pel"]) == 0.0

    print("== m7_pellet adapter self-test ==")
    print(f"apply_gas: n_t_c3={nt} t[2]={S.c_nd_c3.t_t_c3[2]} pn[2]={S.c_nd_c3.pn_d_t_c3[2]}")
    print(f"apply_pellet: on={st.memo.get('pellet.on')} t0={st.memo.get('pellet.t0')} f={st.memo.get('pellet.f_pel')}")
    print(f"pellet_calc: s_pel={s_pel:.4f} (expect {expect_s:.4f}) rho_dep={rho_dep:.4f}")
    print(f"  N_ablated={N_abl:.3e} (N_pel={N_pel:.3e}) t_life={t_life*1e3:.3f} ms")
    print(f"out-of-window s_pel={st.memo['pellet.s_pel']}")

    ok = gas_ok and apply_ok and calc_ok and off_ok
    print("RESULT:", "PASS" if ok else "FAIL")
    if not gas_ok:
        print("  gas_ok FAIL")
    if not apply_ok:
        print("  apply_ok FAIL")
    if not calc_ok:
        print("  calc_ok FAIL")
    if not off_ok:
        print("  off_ok FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
