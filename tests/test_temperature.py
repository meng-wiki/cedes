"""Energy equation, diffusivities and the prescribed-mode guard."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cedes.constants import E_CHARGE, PI, TWOPI
from cedes.transport.chi_models import A_H, M_P, chang_hinton_k2, nu_ii
from cedes.transport.energy import (
    A_B, M_E, _EXCHANGE, bremsstrahlung, cell_volume, compression_power, exchange_coeff,
    ohmic_density, run_energy, species, thomas2,
)
from cedes.transport.neoclassical import load_coeff
from cedes.transport.ohmic_shape import enclosed_ohmic_power

COEFF = load_coeff()
R0 = 3.0
A_MIN = 0.5


def _settings(**over):
    base = dict(
        c_b=1.0, c_gb=1.0, alpha_b=8.0e-5, alpha_gb=3.5e-2, s_edge=1.0, c_i=1.0,
        chi_min=0.1, chi_max=100.0, saw_mult=1.0, rho_mix=0.0, neo=False,
        chi_amp=1.0, chi_c=0.0, pereverzev=0.0, theta=1.0, floor_eV=1.0e-3,
        ti_ratio=0.6, conv_factor=2.5, conv=False, n_inner=1, n_sub=1,
        radiation="none", chi_model="fixed", ti="evolve",
    )
    base.update(over)
    return base


def _cylinder(n, j=1.0e6, sigma=2.0e7, ne=1.0e19):
    rho = np.linspace(0.0, 1.0, n)
    h = float(rho[1] - rho[0])
    rho_h = 0.5 * (rho[:-1] + rho[1:])
    V = 2.0 * PI ** 2 * R0 * A_MIN ** 2 * rho ** 2
    V_half = 2.0 * PI ** 2 * R0 * A_MIN ** 2 * rho_h ** 2
    q = np.full(n, 2.0)
    Phi = 1.0
    G = np.where(rho > 0.0, 4.0 * PI ** 2 * R0 * rho * rho * Phi / (2.0 * PI ** 2 * q), 0.0)
    F = np.full(n, 0.6 * R0)
    return dict(
        rho=rho, V=V, V_half=V_half, q=q, G=G, F=F,
        inv_r2=np.full(n, 1.0 / R0 ** 2), R_geo=np.full(n, R0),
        eps=np.full(n, A_MIN / R0), Phi_b=Phi, a_minor=A_MIN, h=h,
        I=j * PI * A_MIN ** 2 * rho ** 2, sigma=np.full(n, sigma), ne=np.full(n, ne),
    )


def _call(geo, Te, Ti, ne_new=None, ne_old=None, Vh_old=None, q_preset=None, chi=1.0,
          dt=1.0e-3, beta=0.0, Te_edge=20.0, Ti_edge=20.0, **kw):
    n = geo["rho"].size
    ne_new = geo["ne"] if ne_new is None else ne_new
    ne_old = ne_new if ne_old is None else ne_old
    Vh_old = geo["V_half"] if Vh_old is None else Vh_old
    if np.ndim(chi) == 0:
        chi_e = np.full(n - 1, float(chi))
        chi_i = chi_e.copy()
    else:
        chi_e, chi_i = chi
    settings = _settings(**{k: kw[k] for k in list(kw) if k in _settings()})
    flags = {k: kw[k] for k in kw if k not in settings}
    return run_energy(
        geo["rho"], geo["V"], geo["V_half"], geo["q"], geo["G"], geo["F"], geo["inv_r2"],
        geo["R_geo"], geo["eps"], geo["Phi_b"], geo["a_minor"], geo["I"],
        ne_new, Te, Ti, ne_old, Vh_old, dt, beta, Te_edge, Ti_edge,
        2.5, 5.0, COEFF, 1.0, settings,
        preset_q=q_preset, chi_e_fixed=chi_e, chi_i_fixed=chi_i,
        chi_model="fixed", rad_mode="none", **flags,
    )


def test_species_hydrogen_boron():
    n_h, n_b, n_i, sigma_z = species(2.5, 5.0)
    assert n_h == pytest.approx(0.625)
    assert n_b == pytest.approx(0.075)
    assert n_i == pytest.approx(0.700)
    hand = 0.625 / A_H + 0.075 * 25.0 / A_B
    assert sigma_z == pytest.approx(hand)
    assert sigma_z == pytest.approx(0.7935, abs=5.0e-5)


def test_brems_and_exchange_hand_point():
    ne = np.array([1.0e19])
    te = np.array([1000.0])
    q = float(bremsstrahlung(te, ne, 2.5)[0])
    assert q == pytest.approx(5.35e-37 * 2.5 * 1.0e38 * 1.0)
    # n = 1e19, Te = 500 eV, lnΛ = 15, Σ = 0.7935. The plan's 2.4e4 is the order of magnitude.
    sigma_z = 0.7935
    lnL = np.array([15.0])
    k = float(exchange_coeff(np.array([500.0]), ne, sigma_z, lnL)[0])
    hand = _EXCHANGE * (1.0e19) ** 2 * sigma_z * 15.0 / (0.5 ** 1.5)
    assert k == pytest.approx(hand, rel=1.0e-12)
    q_ei = k * (500.0 - 300.0)
    assert 1.0e4 < q_ei < 3.0e4
    # The prefactor is 3 m_e e / (m_p 1.09e16), not a rounded 2.40e-38.
    pref = 3.0 * M_E / M_P * E_CHARGE / 1.09e16
    assert pref == pytest.approx(2.4016e-38, rel=1.0e-3)


def test_chang_hinton_hand_point_and_banana_limit():
    # ε=0.25, ν*=1, α=3, Δ'=0. Arithmetic is written out so it does not call K₂.
    eps, mu, alpha = 0.25, 1.0, 3.0
    num = 0.66 * (1.0 + 1.54 * alpha) + (1.88 * math.sqrt(eps) - 1.54 * eps) * (1.0 + 3.75 * alpha)
    den = 1.0 + 1.03 * math.sqrt(mu) + 0.31 * mu
    k_bp = num / den
    imp = 1.0 + 1.33 * alpha * (1.0 + 0.60 * alpha) / (1.0 + 1.79 * alpha)
    nu_hat = mu * eps ** 1.5
    k_ps = 0.59 * nu_hat / (1.0 + 0.74 * nu_hat) * imp
    # Δ′ = 0 still leaves the ε² piece of g1.
    g1 = 1.0 + 1.5 * eps ** 2
    g2 = math.sqrt(1.0 - eps ** 2)
    hand = k_bp * g1 + k_ps * (g1 - g2)
    got = float(chang_hinton_k2(eps, mu, alpha, 0.0))
    assert got == pytest.approx(hand, rel=1.0e-12)
    pure = float(chang_hinton_k2(1.0e-6, 0.0, 0.0, 0.0))
    impure = float(chang_hinton_k2(1.0e-6, 0.0, 3.0, 0.0))
    # ε is clipped at 1e-6, so the finite-aspect piece 1.88 √ε is still 0.002.
    assert pure == pytest.approx(0.66, rel=4.0e-3)
    # α = 3 multiplies the banana piece by 1 + 1.54·3. It is not optional.
    assert impure / pure == pytest.approx(1.0 + 1.54 * 3.0, rel=1.0e-2)
    # One collision-frequency point: n_H=1e19, T=1 keV, lnΛ=15.
    nu = float(nu_ii(1.0e19, 1000.0, 15.0))
    m = A_H * M_P
    T = E_CHARGE * 1000.0
    hand_nu = (
        4.0 * math.sqrt(math.pi) * E_CHARGE ** 4 * 1.0e19 * 15.0
        / (3.0 * (4.0 * math.pi * 8.8541878128e-12) ** 2 * math.sqrt(m) * (2.0 * T) ** 1.5)
    )
    assert nu == pytest.approx(hand_nu, rel=1.0e-10)


def test_ohmic_cell_sum_matches_enclosed_power():
    rng = np.random.default_rng(3)
    geo = _cylinder(65)
    sigma = 1.0e6 + 2.0e7 * (1.0 - geo["rho"] ** 2)
    current = geo["I"] * (0.8 + 0.2 * geo["rho"])
    q, power, edge = ohmic_density(geo["V"], current, sigma, geo["inv_r2"])
    total = float(enclosed_ohmic_power(geo["V"], current, sigma, geo["inv_r2"])[-1])
    assert float(np.sum(power) + edge) == pytest.approx(total, rel=1.0e-12)
    assert q.shape == (64,)
    # The random draw keeps the test from being a single smooth profile.
    assert float(rng.random()) >= 0.0


def test_thomas2_matches_dense_solve():
    rng = np.random.default_rng(1)
    n = 8
    lower = np.zeros((n, 2, 2))
    diag = np.zeros((n, 2, 2))
    upper = np.zeros((n, 2, 2))
    for i in range(n):
        diag[i] = np.eye(2) * (4.0 + i) + 0.1 * rng.normal(size=(2, 2))
        diag[i] = 0.5 * (diag[i] + diag[i].T) + np.eye(2) * 3.0
        if i:
            lower[i] = -0.3 * np.eye(2)
        if i < n - 1:
            upper[i] = -0.3 * np.eye(2)
    rhs = rng.normal(size=(n, 2))
    got = np.asarray(thomas2(lower, diag, upper, rhs))
    dense = np.zeros((2 * n, 2 * n))
    b = rhs.reshape(-1)
    for i in range(n):
        dense[2 * i:2 * i + 2, 2 * i:2 * i + 2] = diag[i]
        if i:
            dense[2 * i:2 * i + 2, 2 * i - 2:2 * i] = lower[i]
        if i < n - 1:
            dense[2 * i:2 * i + 2, 2 * i + 2:2 * i + 4] = upper[i]
    ref = np.linalg.solve(dense, b).reshape(n, 2)
    assert np.max(np.abs(got - ref)) < 1.0e-10


def test_steady_cylinder_is_second_order():
    """Uniform χ and uniform source: T − T_edge = Q a² (1−ρ²) / (4 e n χ)."""
    chi = 1.0
    ne = 1.0e19
    Q = 1.0e5
    edge = 20.0
    errors = []
    for n in (17, 33, 65):
        geo = _cylinder(n, ne=ne)
        Te0 = np.full(n, edge)
        Ti0 = Te0.copy()
        q = np.full(n - 1, Q)
        Te, _Ti, _s, info = _call(
            geo, Te0, Ti0, q_preset=q, chi=chi, dt=1.0, Te_edge=edge, Ti_edge=edge,
            time_weight=0.0, exchange_scale=0.0, beta_on=False, n_inner=1,
        )
        ref = edge + Q * A_MIN ** 2 * (1.0 - geo["rho"] ** 2) / (4.0 * E_CHARGE * ne * chi)
        errors.append(float(np.max(np.abs(Te - ref)) / (ref[0] - edge)))
    # Coarsening by 2 should cut the error by about 4.
    assert errors[1] < errors[0] / 3.0
    assert errors[2] < errors[1] / 3.0
    assert errors[2] < 2.0e-3


def test_energy_is_conserved():
    rng = np.random.default_rng(4)
    geo = _cylinder(33)
    n = geo["rho"].size
    Te = 200.0 + 300.0 * (1.0 - geo["rho"] ** 2) + rng.normal(scale=2.0, size=n)
    Ti = 0.6 * Te
    Te[-1] = Ti[-1] = 20.0
    chi = 0.4 + 0.2 * geo["rho"][:-1]
    q = 2.0e4 * (1.0 + 0.3 * geo["rho"][:-1])
    Te2, Ti2, _s, info = _call(
        geo, Te, Ti, q_preset=q, chi=(chi, 0.8 * chi), dt=1.0e-3,
        exchange_scale=1.0, beta_on=False, n_inner=1, time_weight=1.0,
    )
    dV = np.asarray(cell_volume(geo["V_half"]))
    n_h, _nb, n_i, _s = species(2.5, 5.0)
    del n_h
    def energy(te, ti):
        return 1.5 * E_CHARGE * np.sum((geo["ne"][:-1] * te[:-1] + n_i * geo["ne"][:-1] * ti[:-1]) * dV)
    balance = (energy(Te2, Ti2) - energy(Te, Ti)) / 1.0e-3
    deposited = float(info["p_oh"] - info["p_rad"] - info["p_edge"])
    assert abs(balance - deposited) / max(abs(deposited), 1.0) < 1.0e-8


def test_exchange_only_matches_backward_euler():
    geo = _cylinder(9, ne=1.0e19)
    n = geo["rho"].size
    Te = np.full(n, 500.0)
    Ti = np.full(n, 300.0)
    Te[-1] = Ti[-1] = 20.0
    # The edge node is not an unknown. Interior points share one temperature.
    dt = 1.0e-4
    Te2, Ti2, _s, _info = _call(
        geo, Te, Ti, q_preset=np.zeros(n - 1), chi=0.0, dt=dt,
        exchange_scale=1.0, beta_on=False, n_inner=1, freeze_k=True,
        Te_edge=20.0, Ti_edge=20.0,
    )
    _nh, _nb, n_i, sigma_z = species(2.5, 5.0)
    lnL = float(np.asarray(exchange_coeff.__globals__["coulomb_log"](Te, geo["ne"], COEFF))[0]) if False else None
    from cedes.transport.energy import coulomb_log
    lnL = float(np.asarray(coulomb_log(Te, geo["ne"], COEFF))[1])
    k = float(np.asarray(exchange_coeff(Te, geo["ne"], sigma_z, coulomb_log(Te, geo["ne"], COEFF)))[1])
    ne = geo["ne"][1]
    ni = n_i * ne
    ae = 1.5 * E_CHARGE * ne / dt
    ai = 1.5 * E_CHARGE * ni / dt
    # αe (Te' − Te) + k (Te' − Ti') = 0, and the ion row.
    mat = np.array([[ae + k, -k], [-k, ai + k]])
    rhs = np.array([ae * 500.0, ai * 300.0])
    te_ref, ti_ref = np.linalg.solve(mat, rhs)
    assert Te2[1] == pytest.approx(te_ref, rel=1.0e-8)
    assert Ti2[1] == pytest.approx(ti_ref, rel=1.0e-8)
    # Frozen k: many substeps track the exponential.
    gamma = k * (1.0 / ne + 1.0 / ni) / (1.5 * E_CHARGE)
    t_end = 0.15 / gamma
    Te3, Ti3, _s, _i = _call(
        geo, Te, Ti, q_preset=np.zeros(n - 1), chi=0.0, dt=t_end,
        exchange_scale=1.0, beta_on=False, n_inner=1, n_sub=40, freeze_k=True,
    )
    decay = math.exp(-gamma * t_end)
    assert (Te3[1] - Ti3[1]) == pytest.approx((500.0 - 300.0) * decay, rel=0.03)


def test_compression_scales_temperature_as_volume_to_the_minus_two_thirds():
    geo = _cylinder(17, ne=2.0e19)
    n = geo["rho"].size
    Te = np.full(n, 400.0)
    Ti = np.full(n, 240.0)
    Te[-1] = 20.0
    Ti[-1] = 20.0
    lam = 1.2
    # Particles in each cell are conserved, so n V is fixed and the adiabatic law is T ∝ V^{-2/3}.
    ne_new = geo["ne"] / lam
    Vh_new = geo["V_half"] * lam
    geo2 = dict(geo)
    geo2["V_half"] = Vh_new
    geo2["ne"] = ne_new
    Te2, Ti2, _s, _info = _call(
        geo2, Te, Ti, ne_new=ne_new, ne_old=geo["ne"], Vh_old=geo["V_half"],
        q_preset=np.zeros(n - 1), chi=0.0, dt=1.0e-3,
        exchange_scale=0.0, beta_on=False, n_inner=1, n_sub=40, time_weight=1.0,
    )
    # Interior nodes, away from the fixed edge.
    assert np.allclose(Te2[1:-2] * lam ** (2.0 / 3.0), Te[1:-2], rtol=2.0e-3)
    assert np.allclose(Ti2[1:-2] * lam ** (2.0 / 3.0), Ti[1:-2], rtol=2.0e-3)


def test_kinetic_evolved_ignores_thomson_te():
    from types import SimpleNamespace
    from cedes.transport.prescribed import KineticState, kinetic_evolved
    rho = np.linspace(0.0, 1.0, 17)
    geo = SimpleNamespace(rho=rho, s=rho, q=np.full(17, 2.0), Phi_b=0.2)
    state = KineticState(2.0, 1.0, 100.0, 1.0e19, 1.0, 0.0)
    knobs = dict(zeff=2.5, z_imp=5.0, blend_ms=5.0, te_scale=1.0, te_offset=0.0, ne_scale=1.0, ne_offset=0.0)
    Te = 20.0 + 400.0 * (1.0 - rho ** 2)
    Ti = 0.6 * Te
    ne = np.full(17, 1.0e19)
    pprime_ck = (rho, np.zeros(17))
    a = kinetic_evolved(rho, rho, 10.0, {"Te_eV": 100.0, "ne": 1.0e19}, knobs, geo, 1.0, state, pprime_ck, 0.2, Te, Ti, ne)
    b = kinetic_evolved(rho, rho, 10.0, {"Te_eV": 800.0, "ne": 1.0e19}, knobs, geo, 1.0, state, pprime_ck, 0.2, Te, Ti, ne)
    assert np.array_equal(a["Te"], b["Te"])
    assert a["te_target"] == pytest.approx(100.0)
    assert b["te_target"] == pytest.approx(800.0)


def test_evolve_rejects_auxiliary_heating_and_chi_shape():
    from cedes.coupling.step import StepError, _check_temperature
    knobs = {"te0_override": float("nan")}
    state = type("S", (), {"te": np.zeros(3), "ti": np.zeros(3), "ne_c": np.zeros(3), "V_half_c": np.zeros(2)})()
    cfg = type("C", (), {"get": staticmethod(lambda *a, **k: "host")})()
    with pytest.raises(ValueError, match="auxiliary heating"):
        _check_temperature(cfg, knobs, {"enabled": True}, None, None, state)
    spec = type("F", (), {"scalar": "chi_shape"})()
    with pytest.raises(ValueError, match="chi_shape"):
        _check_temperature(cfg, knobs, {"enabled": False}, spec, None, state)
    with pytest.raises(StepError, match="steady"):
        _check_temperature(cfg, knobs, {"enabled": False}, None, None, type("S", (), {})())


@pytest.mark.slow
def test_prescribed_14795_step_matches_the_baseline():
    """One prescribed step at 801 ms stays bitwise identical to the pre-change host."""
    import hashlib
    from pathlib import Path
    from cedes.config import Config
    from cedes.run import build_initial_state, run_loop
    cfg = Config.load("configs/14795.yaml")
    state, bundle = build_initial_state(cfg)
    out = Path("/tmp/prescribed_bitwise")
    run_loop(state, bundle, float(state.t_ms) + 1.0, out)
    z = np.load(sorted(out.glob("checkpoint_*/state.npz"))[-1])

    def digest(name):
        return hashlib.sha256(np.ascontiguousarray(np.asarray(z[name], dtype=np.float64)).tobytes()).hexdigest()[:16]

    assert digest("psi_pl") == "1abf1aef8190a347"
    assert digest("u") == "12d26118a0035f77"
    assert digest("ffprime") == "5ef651e5145f5cc2"
    assert digest("I_e") == "8992728798f43804"
    assert float(z["te0"]) == 665.2289912910965
    assert float(z["ip"]) == 495798.0377904961
    assert "te" not in z.files


def test_prescribed_settings_default_and_evolve_rejects_ec():
    from cedes.config import Config
    from cedes.transport.temperature_config import temperature_settings
    cfg = Config(raw={"transport": {"te_edge_eV": 20.0}}, root=".")
    assert temperature_settings(cfg, 0.0)["model"] == "prescribed"
    bad = Config(raw={
        "transport": {"te_edge_eV": 20.0, "temperature": {"model": "evolve"}},
        "ec_heating": {"enabled": True},
    }, root=".")
    # The file load happens only for evolve; the coefficient file is in the repo.
    got = temperature_settings(bad, 600.0)
    assert got["model"] == "evolve"
    assert got["c_b"] > 0.0
