"""S5: ECRH-driven non-inductive current (ECCD + energetic electrons) and the ``ni_source`` step path."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cedes.constants import E_CHARGE
from cedes.transport import ni_current as ni

ROOT = Path(__file__).resolve().parents[1]


def test_eccd_formula_matches_hand_value():
    # plan §7.2: T_e 0.12 keV, n_e 2e18, R 0.7 m, 200 kW, ζ 0.2 → ≈ 10 kA
    I = ni.eccd_current(0.2, 120.0, 2e18, 0.7, 2e5)
    assert I == pytest.approx(0.2 * 0.12 * 2e5 / (32.7 * 0.02 * 0.7), rel=1e-12)
    assert 9e3 < I < 12e3


def test_slowing_down_time_and_density_scaling():
    t1 = ni.slowing_down_time(5e4, 2e18, 100.0)
    t2 = ni.slowing_down_time(5e4, 1e19, 100.0)
    assert 0.02 < t1 < 0.08
    # ∝ 1/(n lnΛ): a bit more than 5× shorter at 5× the density
    assert t1 / t2 == pytest.approx(5.0 * ni.coulomb_log_fast(1e19, 100) / ni.coulomb_log_fast(2e18, 100))
    v, g = ni.fast_speed(5e4)
    assert g == pytest.approx(1.0 + 5e4 * E_CHARGE / (ni.M_E * ni.C_LIGHT ** 2)) and 1.2e8 < v < 1.3e8


def test_confined_fraction_improves_with_current():
    f = [ni.confined_fraction(5e4, ip, 0.4, 1.3) for ip in (5e3, 5e4, 3e5)]
    assert f[0] < f[1] < f[2] <= 1.0
    assert ni.confined_fraction(5e4, 0.0, 0.4, 1.3) == 0.0


def test_resonance_mapping():
    # F = 0.6 T·m: 28 GHz fundamental at 0.600 m, 50 GHz second harmonic at 0.670 m
    rho, n = ni.resonance_rho(0.6, 28.0, 0.70, 0.30, 1.30)
    assert n == 1 and rho == pytest.approx((0.70 - 0.6 / 1.00069) / 0.40, rel=1e-2)
    rho, n = ni.resonance_rho(0.6, 50.0, 0.60, 0.35, 1.30)
    assert n == 2 and rho == pytest.approx((0.6 * 2 / 1.787 - 0.60) / 0.70, rel=1e-2)
    # both 50 GHz harmonics inside [0.30, 1.30]: the one nearer the axis (n=2) is taken unless fixed
    assert ni.resonance_rho(0.6, 50.0, 0.60, 0.30, 1.30)[1] == 2
    assert ni.resonance_rho(0.6, 50.0, 0.60, 0.30, 1.30, harmonics=(1,))[1] == 1
    # 0.6 m (n=1) and 1.2 m (n=2) both outside [0.8, 1.1]
    rho, n = ni.resonance_rho(0.6, 28.0, 0.9, 0.8, 1.1)
    assert n == 0 and np.isnan(rho)


@pytest.mark.parametrize("kind,rho0,width", [("gaussian", 0.3, 0.1), ("parabolic", 0.0, 1.0)])
def test_profiles_conserve_current(kind, rho0, width):
    rho = np.linspace(0.0, 1.0, 65)
    F = np.full_like(rho, 0.6)
    s = ni.source(rho, F, 2e4, kind, rho0, width)
    assert np.sum(s * F) == pytest.approx(2e4, rel=1e-9)
    e = ni.enclosed(rho, 2e4, kind, rho0, width)
    assert e[0] == pytest.approx(0.0, abs=1e-6) and e[-1] == pytest.approx(2e4, rel=1e-9)
    assert np.all(np.diff(e) >= -1e-9)
    if kind == "parabolic":
        # j ∝ 1 − ρ²: half the current inside ρ² = 1 − 1/√2
        assert np.interp(np.sqrt(1 - 1 / np.sqrt(2)), rho, e) == pytest.approx(1e4, rel=2e-3)


def test_parse_sources_drops_zero():
    out = ni.parse_sources([{"I_A": 0.0}, {"I_A": 5e3, "kind": "parabolic"}])
    assert len(out) == 1 and out[0]["kind"] == "parabolic" and out[0]["rho0"] == 0.3


class _Exp:
    """ECRH0 on from 300 ms, ECRH3 from 400 ms."""

    def __init__(self):
        self.t_ms = np.arange(0.0, 1000.0, 1.0)
        on0 = (self.t_ms >= 300).astype(float) * 50
        on3 = (self.t_ms >= 400).astype(float) * 50
        z = np.zeros_like(self.t_ms)
        self.ecrh_uk = np.stack([on0, z, z, on3], axis=1)
        self.ecrh_ua = self.ecrh_uk.copy()


def _rec(**kw):
    d = dict(t_ms=500.0, Ip=1e5, R_A=0.7, R_in=0.3, R_out=1.3, a=0.5, kappa=1.3, te0=200.0, ne0=2e18)
    d.update(kw)
    return SimpleNamespace(**d)


def test_energetic_electron_energy_relaxes_and_decays():
    par = ni.NIParams(k_ee=0.01, W_max_J=1e9)
    m = ni.NIModel(par, _Exp())
    assert np.allclose(m.channel_power_W(350.0), [160e3, 0.0]) and np.allclose(m.channel_power_W(450.0), [160e3, 240e3])
    rec = _rec()
    m.init_steady(500.0, rec)
    W0 = m.st.W_J
    P = par.eta_abs * 400e3
    tau = ni.slowing_down_time(par.E_fast_eV, 2e18 * ni.shape_average(2, 1), 200.0)
    assert W0 == pytest.approx(ni.confined_fraction(par.E_fast_eV, 1e5, 0.5, 1.3) * P * tau, rel=1e-12)
    m.update(500.0, 510.0, rec)
    assert m.st.W_J == pytest.approx(W0, rel=1e-12)
    # P_EC = 0: exponential decay with τ_sd
    m.exp.ecrh_uk[:] = 0.0
    m._on = np.zeros_like(m._on)
    m.update(510.0, 520.0, rec)
    assert m.st.W_J == pytest.approx(W0 * np.exp(-0.01 / tau), rel=1e-12)
    v, _ = ni.fast_speed(par.E_fast_eV)
    assert m.ee_current(rec) == pytest.approx(0.01 * m.st.W_J / (par.E_fast_eV * E_CHARGE) * E_CHARGE * v
                                              / (2 * np.pi * 0.7), rel=1e-12)


def test_components_eccd_sign_and_off():
    m = ni.NIModel(ni.NIParams(k_ee=0.0), _Exp())
    c = m.components(450.0, _rec(), 0.6)
    assert {x["channel"] for x in c} == {0, 3}
    assert all(x["I_A"] > 0 for x in c)
    th = {x["channel"]: x["I_A"] for x in c}
    # same deposition physics apart from power, angle and radius; 10° gives less than 30° per watt
    assert th[0] / 160e3 < th[3] / 240e3 * 2.0
    neg = m.components(450.0, _rec(Ip=-1e5), 0.6)
    assert all(x["I_A"] < 0 for x in neg)
    assert ni.NIModel(ni.NIParams(enabled=False), _Exp()).components(450.0, _rec(), 0.6) == []


def test_params_from_cfg():
    p = ni.NIParams.from_cfg({"zeta": 0.1, "eccd": False, "ee_kind": "gaussian",
                              "channels": [{"index": 0, "freq_ghz": 28, "power_kw": 160, "theta_deg": 10}]})
    assert p.zeta == 0.1 and p.eccd is False and p.ee_kind == "gaussian" and len(p.channels) == 1


def test_step_ni_source_raises_current_from_checkpoint():
    """800 ms checkpoint, 2 ms with and without a 5 kA broad source: more current at lower loop voltage."""
    from cedes.config import Config
    from cedes.run import build_initial_state
    cfg = Config.load(ROOT / "configs/14795.yaml", ["ip_fit=off"])
    from cedes.coupling.step import advance
    state0, b = build_initial_state(cfg)
    ip = {}
    for name, src in (("off", None), ("on", [{"I_A": 5e3, "kind": "parabolic", "rho0": 0.0, "width": 1.0}])):
        c = Config(raw={**cfg.raw, "ni_source": src}, root=cfg.root)
        st = state0
        for _ in range(2):
            st, rec = advance(st, b["tables"], b["solver"], b["exp"], b["ts"], c, b["R_phys"], 1.0)
        ip[name] = rec
    assert ip["on"].i_ni == pytest.approx(5e3) and ip["off"].i_ni == 0.0
    assert ip["on"].Ip > ip["off"].Ip
    assert ip["on"].vloop < ip["off"].vloop


def test_ee_capped_smooth_limit():
    from cedes.transport.ni_current import ee_capped
    assert ee_capped(1.0e5, 5.0e4, 0.0) == 1.0e5
    assert ee_capped(1.0e3, 4.0e5, 0.5) == pytest.approx(1.0e3, rel=1e-9)
    assert ee_capped(1.0e6, 5.0e4, 0.5) == pytest.approx(2.5e4, rel=1e-3)
    x = [ee_capped(i, 5.0e4, 0.5) for i in np.linspace(0.0, 2.0e5, 50)]
    assert np.all(np.diff(x) >= 0.0) and max(x) < 2.5e4
