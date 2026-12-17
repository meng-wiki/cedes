"""P4 Step-1 offline self-test (numpy-only, no jax/numba/DINA).

Verifies, against mock DINA state, the *full-discharge* wiring of the three
source-term bridges plus the two power waveforms:

  (1) m7_ec_cd.apply_ec_cd + ech_power_calc  — five-phase P_EC(t) → p_e2[0];
  (2) m7_nbi.apply_nbi + nbi_calc             — five-phase P_NBI(t): 33 MW at
      flat-top (power conservation), beam cleared at the 78.5 s / 413.5 s ramps;
  (3) configs/iter_15MA_full_discharge.yaml   — parse + key values (skipped when
      PyYAML is absent in the local sandbox);
  (4) tools/run_full_discharge.py             — source-level argv/FULL_YAML check.

Runs with the bundled numpy-only python; the real en_01 integration (numba/jax)
is the nkuai job (see docs/run_on_nkuai.md).
"""
import importlib.util
import math
import sys
import types

import numpy as np

NPO = 310
BASE = r"C:\Users\mengwq\.dsh\bot\workspace\cedes"

EC_T = [0.0, 78.5, 88.5, 403.5, 413.5, 479.0, 520.0]
EC_MW = [0.0, 0.0, 20.0, 20.0, 10.0, 10.0, 0.0]
NBI_T = [0.0, 78.5, 88.5, 403.5, 413.5, 520.0]
NBI_MW = [0.0, 0.0, 33.0, 33.0, 0.0, 0.0]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mock_state(n=50, tt_ms=88500.0):
    rho = np.linspace(0.0, 1.0, n)
    ha = np.full(n, 1.0 / (n - 1))
    R_axis_cm, a_cm = 620.0, 200.0
    pi = math.pi
    vi = 2.0 * pi * R_axis_cm * a_cm ** 2 * rho
    spo = np.full(n, 2.0 * pi * a_cm)
    S = types.SimpleNamespace(
        n_m=types.SimpleNamespace(n=n),
        ge2=types.SimpleNamespace(tt=tt_ms),          # ms
        ge1=types.SimpleNamespace(pi=pi),
        ge3=types.SimpleNamespace(a=rho, ha=ha, ai=rho),
        ge6=types.SimpleNamespace(zeff=np.full(n, 1.65)),
        ge7=types.SimpleNamespace(eu=a_cm),
        cont13e=types.SimpleNamespace(rmag=R_axis_cm),
        mid2=types.SimpleNamespace(vi=vi, spo=spo),
        en1=types.SimpleNamespace(pne=np.full(n, 11.0), pd0=np.full(n, 0.5),
                                  pt0=np.full(n, 0.5), ph0=np.full(n, 0.0)),
        en2=types.SimpleNamespace(te0=14.8 * (1 - rho ** 2),
                                  tq0=14.8 * (1 - rho ** 2)),
        en16e=types.SimpleNamespace(qbeam=np.zeros(NPO)),
        c_ener12=types.SimpleNamespace(aj_cd=np.zeros(NPO)),
        en27=types.SimpleNamespace(nij=0),
        en19=types.SimpleNamespace(dd=0.0, dt=0.0, dh=0.0, eee=0.0),
        c_ech1=types.SimpleNamespace(tpl_ech1=0.0, power_ech1=0.0),
        c_ech2=types.SimpleNamespace(sb_ech1=np.zeros(NPO), aj0_ech1=np.zeros(NPO)),
        c_ech7=types.SimpleNamespace(p_e1=0.0, r_e1=0.0, z_e1=0.0, dr_e1=0.0, dz_e1=0.0),
        c_ech8=types.SimpleNamespace(
            p_e2=np.zeros(NPO), r_e2=np.zeros(NPO), z_e2=np.zeros(NPO),
            dr_e2=np.zeros(NPO), dz_e2=np.zeros(NPO)),
        c_ech14=types.SimpleNamespace(c_e2=np.zeros(NPO)),
    )
    return S, rho, vi, ha, spo, R_axis_cm, a_cm


def main():
    cedes_pkg = types.ModuleType("cedes"); cedes_pkg.__path__ = []
    heating_pkg = types.ModuleType("cedes.heating"); heating_pkg.__path__ = []
    dmod_pkg = types.ModuleType("cedes.dmod"); dmod_pkg.__path__ = []
    sys.modules["cedes"] = cedes_pkg
    sys.modules["cedes.heating"] = heating_pkg
    sys.modules["cedes.dmod"] = dmod_pkg
    _load("cedes.heating.nbi", BASE + r"\cedes\heating\nbi.py")
    M7N = _load("cedes.dmod.m7_nbi", BASE + r"\cedes\dmod\m7_nbi.py")
    M7E = _load("cedes.dmod.m7_ec_cd", BASE + r"\cedes\dmod\m7_ec_cd.py")

    ok = True
    print("== P4 full-discharge offline self-test ==")

    # (1) ECCD waveform: apply_ec_cd + ech_power_calc
    S, rho, vi, ha, spo, R_axis_cm, a_cm = _mock_state(tt_ms=88500.0)
    st = types.SimpleNamespace(memo={})
    M7E.apply_ec_cd(
        S, st,
        {"enabled": True, "eff_cd": 1.0, "c_e2_A": 5.1e5},
        {"power_t_s": EC_T, "power_MW": EC_MW, "freq_GHz": 170.0,
         "rho_dep": 0.2, "width_rho": 0.05, "r_axis_m": 6.2, "z_axis_m": 0.4,
         "a_minor_m": 2.0},
    )
    ok_ec_wave = (
        st.memo["pow_emo.eff_cd"] == 1.0
        and S.c_ech14.c_e2[0] == 5.1e5
        and st.memo["ech.power_t_s"] == EC_T
        and st.memo["ech.power_p_W"] == [x * 1e6 for x in EC_MW]
        and S.c_ech8.p_e2[0] == 0.0                       # P_EC(0) = 0
        and abs(S.c_ech8.r_e2[0] - 660.0) < 1e-9          # (6.2+0.2*2)*100 cm
        and abs(S.c_ech8.dr_e2[0] - 10.0) < 1e-9
    )
    print(f"apply_ec_cd waveform: eff_cd={st.memo['pow_emo.eff_cd']:g} "
          f"c_e2[0]={S.c_ech14.c_e2[0]:g} p_e2[0]={S.c_ech8.p_e2[0]:g} "
          f"r_e2={S.c_ech8.r_e2[0]:.1f}cm {'OK' if ok_ec_wave else 'FAIL'}")

    # ech_power_calc interpolation at the five-phase knots
    expect = {50.0: 0.0, 78.5: 0.0, 88.5: 20.0, 403.5: 20.0, 413.5: 10.0,
              479.0: 10.0, 520.0: 0.0}
    ok_ec_calc = True
    for t_s, mw in expect.items():
        S.ge2.tt = t_s * 1000.0
        M7E.ech_power_calc(S, st)
        got = float(S.c_ech8.p_e2[0])
        rel = abs(got - mw * 1e6) / (mw * 1e6) if mw else abs(got)
        ok_ec_calc &= rel < 1e-9
    print(f"ech_power_calc knots {list(expect)} MW -> {'OK' if ok_ec_calc else 'FAIL'}")

    # (2) NBI waveform: apply_nbi + nbi_calc
    S, rho, vi, ha, spo, R_axis_cm, a_cm = _mock_state(tt_ms=88500.0)
    st = types.SimpleNamespace(memo={})
    M7N.apply_nbi(st, {
        "enabled": True, "power_t_s": NBI_T, "power_MW": NBI_MW,
        "energy_eV": 1.0e6, "species": "D", "R_tan": 5.3, "Z_tan": 0.4,
        "phi_tan": 0.009, "sigma_eff": 1.2e-20, "d_D": 1.0, "d_T": 0.0,
        "d_H": 0.0, "eta_cd": 0.035, "f_back": 1.0,
    })
    ok_nbi_wave = (
        st.memo["nbi.on"] is True
        and st.memo["nbi.power_t_s"] == NBI_T
        and st.memo["nbi.power_p_W"] == [x * 1e6 for x in NBI_MW]
        and st.memo["nbi.energy_eV"] == 1.0e6
    )
    print(f"apply_nbi waveform: on={st.memo['nbi.on']} energy={st.memo.get('nbi.energy_eV'):g}eV "
          f"{'OK' if ok_nbi_wave else 'FAIL'}")

    # flat-top 88.5 s -> 33 MW, conserved
    S.ge2.tt = 88500.0
    M7N.nbi_calc(S, st)
    pi = math.pi
    dqd = pi * vi * ha
    dqd[-1] *= 0.5
    dv = 2.0 * dqd
    P_q = float(np.sum(S.en16e.qbeam[:50] * dv))
    P_w = st.memo["nbi.wpe"] + st.memo["nbi.wpq"]
    ok_nbi_on = (int(S.en27.nij) == 1 and abs(P_q - P_w) / P_q < 1e-9
                 and abs(P_q / 1e6 - 33.0) / 33.0 < 0.02)  # shine ~2.5%
    print(f"nbi_calc @88.5s: nij={int(S.en27.nij)} P_abs={P_q/1e6:.3f} MW "
          f"wpe+wpq={P_w/1e6:.3f} MW {'OK' if ok_nbi_on else 'FAIL'}")

    # ramp edges 78.5 s and 413.5 s -> beam cleared
    ok_nbi_off = True
    for tt in (78500.0, 413500.0):
        S.ge2.tt = tt
        M7N.nbi_calc(S, st)
        cleared = (int(S.en27.nij) == 0 and float(np.sum(np.abs(S.en16e.qbeam[:50]))) == 0.0
                   and st.memo["nbi.wpe"] == 0.0 and st.memo["nbi.wpq"] == 0.0)
        ok_nbi_off &= cleared
        print(f"nbi_calc @{tt/1000:.1f}s: nij={int(S.en27.nij)} cleared={cleared}")
    print(f"nbi_calc ramp-edge clear: {'OK' if ok_nbi_off else 'FAIL'}")

    # (3) config parse (needs PyYAML)
    ok_cfg = None
    try:
        cfg_mod = _load("cedes.config", BASE + r"\cedes\config.py")
        cfg = cfg_mod.Config.load(BASE + r"\configs\iter_15MA_full_discharge.yaml")
        ec_cd = cfg.get("heating", "ech", "ec_cd", default={}) or {}
        ech_p = cfg.get("heating", "ech", "params", default={}) or {}
        nbi_c = cfg.get("heating", "nbi", default={}) or {}
        gas = cfg.get("fueling", "gas", default={}) or {}
        pel = cfg.get("fueling", "pellet", default={}) or {}
        ok_cfg = (
            float(cfg.get("time", "t_end_ms")) == 520000.0
            and bool(ec_cd.get("enabled")) is True
            and bool(nbi_c.get("enabled")) is True
            and bool(pel.get("enabled")) is True
            and list(nbi_c.get("power_MW")) == NBI_MW
            and list(ech_p.get("power_MW")) == EC_MW
            and len(gas.get("t_s")) == 8 and len(gas.get("n_d_1e19")) == 8
        )
        print(f"config parse: t_end={float(cfg.get('time','t_end_ms')):g} "
              f"ec_cd={bool(ec_cd.get('enabled'))} nbi={bool(nbi_c.get('enabled'))} "
              f"pellet={bool(pel.get('enabled'))} {'OK' if ok_cfg else 'FAIL'}")
    except ImportError:
        print("config parse: SKIP (PyYAML not installed in local sandbox; nkuai has it)")

    # (4) wrapper source check (argv default + FULL_YAML)
    with open(BASE + r"\tools\run_full_discharge.py", encoding="utf-8") as fh:
        src = fh.read()
    ok_wrap = ("iter_15MA_full_discharge.yaml" in src and '"520000"' in src
               and "CEDES_DEPOSITION_YAML" in src)
    print(f"run_full_discharge.py source: FULL_YAML + t_end=520000 + env override "
          f"{'OK' if ok_wrap else 'FAIL'}")

    ok = ok_ec_wave and ok_ec_calc and ok_nbi_wave and ok_nbi_on and ok_nbi_off \
        and (ok_cfg is None or ok_cfg) and ok_wrap
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
