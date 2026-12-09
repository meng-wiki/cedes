"""S3: seed plasma current in the circuits and the phase-B 0D plasma."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cedes.config import Config
from cedes.constants import E_CHARGE, MU0
from cedes.startup import zerod as zd
from cedes.startup.seed_current import SeedShape, seed_centre, seed_weights, self_inductance
from cedes.startup.sensors import global_k_sensor
from cedes.startup.vacuum import KNOWN, N_CIRC, conductor_resistance, integrate, run_phase_a

ROOT = Path(__file__).resolve().parents[1]
SHOTS = (14793, 14794, 14795)


@pytest.fixture(scope="module")
def machine_tables():
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    m = load_machine(ROOT / "data/exl50u/machine/tokamak_config.dat", ROOT / "data/exl50u/machine/gridrange.flat")
    return m, build_tables(m, cache_dir=ROOT / "data/exl50u/tables_cache")


def _exp(shot=14795):
    from cedes.io.experiment import load_experiment, load_turns
    turns = load_turns(ROOT / "data/exl50u/machine/pf_turns.dat")
    return load_experiment(ROOT / f"data/exl50u/exp/{shot}.csv", turns)


def test_spitzer_and_coulomb_log():
    # NRL: η∥ = 5.2e-5 Z lnΛ / T^1.5; at 1 keV, Z = 1, lnΛ = 15 it is 2.47e-8 Ω·m.
    te, ne = 1000.0, 1e19
    lnL = float(zd.coulomb_log(te, ne))
    assert lnL == pytest.approx(24.0 - np.log(np.sqrt(1e13) / 1000.0))
    assert float(zd.spitzer_eta(te, ne, 1.0)) == pytest.approx(5.2e-5 * lnL / 1000.0 ** 1.5)
    assert float(zd.spitzer_eta(te, ne, 2.5)) == pytest.approx(2.5 * float(zd.spitzer_eta(te, ne, 1.0)))


def test_voronov_rate():
    assert float(zd.ionisation_rate(13.6)) == pytest.approx(2.91e-14 * np.exp(-1.0) / 1.232)
    r = zd.ionisation_rate(np.array([5.0, 20.0, 100.0]))
    assert np.all(np.diff(r) > 0) and 1e-14 < r[1] < 1e-13


def test_ipb98_scaling_exponents():
    base = zd.tau_e_ipb98(1e5, 1.0, 1e5, 1e19, 0.8, 0.4, 1.5)
    assert zd.tau_e_ipb98(2e5, 1.0, 1e5, 1e19, 0.8, 0.4, 1.5) / base == pytest.approx(2 ** 0.93)
    assert zd.tau_e_ipb98(1e5, 1.0, 2e5, 1e19, 0.8, 0.4, 1.5) / base == pytest.approx(2 ** -0.69)


def test_zerod_conserves_particles_and_energy_without_sources():
    par = zd.ZeroDParams(tau_p_ms=0.0, h_factor=0.0, f_rad=0.0, eta_abs=0.0, ne_seed=1e16, te_seed_eV=50.0)
    t = np.linspace(0.0, 20.0, 201)
    V_p, V_v = 2.0, 20.0
    n0 = zd.neutral_density(1e-3)
    r = zd.run_zerod(par, t, np.zeros_like(t), np.full_like(t, 0.6), np.zeros_like(t), 1.0, V_p, V_v, n0, 0.0)
    N = r.ne * V_p + r.n0 * V_v
    assert np.allclose(N, N[0], rtol=1e-4)
    W = 1.5 * (1 + par.ti_over_te) * E_CHARGE * r.ne * r.te_eV * V_p + E_CHARGE * par.E_iz_eV * r.ne * V_p
    assert np.allclose(W, W[0], rtol=1e-3)
    assert r.ne[-1] > 2 * r.ne[0]


def test_seed_shape_and_inductance(machine_tables):
    from cedes.equilibrium.static import solver_for
    _, tables = machine_tables
    w = seed_weights(tables, SeedShape(0.6, 0.0, 0.12))
    assert w.sum() == pytest.approx(1.0) and np.all(w >= 0)
    L = self_inductance(tables.to_jax(), solver_for(tables.to_jax()), SeedShape(0.6, 0.0, 0.12))
    a = 2.0 * 0.12
    L_ring = MU0 * 0.6 * (np.log(8 * 0.6 / a) - 2.0 + 0.25)
    assert 0.6 * L_ring < L < 1.6 * L_ring


def test_seed_centre_waits_for_valid_rp():
    t = np.arange(0.0, 20.0, 1.0)
    rp = np.where(t < 10, 0.0, 0.62)
    exp = SimpleNamespace(t_ms=t, Rp=rp, Z=np.zeros_like(t))
    R0, Z0 = seed_centre(exp, t, default=(0.6, 0.0), hold_ms=3.0)
    assert np.all(R0[t < 13] == 0.6) and np.all(R0[t >= 13] == pytest.approx(0.62))
    rp2 = rp.copy()
    rp2[t >= 16] = 1.2
    R2, _ = seed_centre(SimpleNamespace(t_ms=t, Rp=rp2, Z=np.zeros_like(t)), t)
    assert np.all(R2[t >= 16] == pytest.approx(0.62))


def test_coupled_circuits_reduce_to_phase_a_and_are_linear(machine_tables):
    _, tables = machine_tables
    e = _exp()
    R_e = conductor_resistance(tables.R_e, e.turns, N_CIRC)
    s = global_k_sensor(180, 0.1)
    z = zd.coupled_circuits(tables, e, R_e, s, 400.0, 520.0, 1.0, 1e9)
    t = z.t_ms
    series = e.coils_series(include_vs=True)
    Ik = np.column_stack([np.interp(t, e.t_ms, series[:, j]) for j in range(series.shape[1])])
    ref = integrate(tables.M_ee, R_e, Ik, 1e-3, KNOWN)
    assert np.allclose(z.I_e, ref)
    ramp = np.clip(t - 500.0, 0.0, None) * 2e3
    a = zd.coupled_circuits(tables, e, R_e, s, 400.0, 520.0, 1.0, 500.0, Ip_override=ramp)
    b = zd.coupled_circuits(tables, e, R_e, s, 400.0, 520.0, 1.0, 500.0, Ip_override=2 * ramp)
    assert np.allclose(b.I_e - ref, 2 * (a.I_e - ref), atol=1e-6)
    # A rising co-current plasma drives the vessel current the other way.
    assert (a.I_pass[-1] - ref[-1, N_CIRC:]).sum() < 0


def test_linear_sign_follows_ip_exp(monkeypatch):
    """Ip_override leaves sign_ip at +1. The linear driver must replace it with IP_EXP's sign."""
    t = np.linspace(400.0, 520.0, 121)

    def fake(tables, experiment, R_e, sensor, t0, t1, dt, t_bd, Ip_override=None, **kw):
        n = int(round((t1 - t0) / dt)) + 1
        tt = t0 + dt * np.arange(n)
        Ip = np.zeros(n) if Ip_override is None else np.asarray(Ip_override, dtype=np.float64)
        return zd.PhaseBResult(tt, np.zeros((n, 1)), Ip, np.full(n, 0.6), np.zeros(n), 0.2 * Ip - 500.0,
                               {"sign_ip": 1.0, "iterations": [], "t_bd_ms": float(t_bd)})

    monkeypatch.setattr(zd, "coupled_circuits", fake)
    exp = SimpleNamespace(t_ms=t, Ip=np.full(t.shape, -8.0e4))
    pb = zd.coupled_circuits_linear(None, exp, None, None, 400.0, 520.0, 1.0, 500.0, 520.0, 0.0,
                                    {"smooth_ms": 3.0, "subtract_pickup": True})
    i0, i1 = pb.at(500.0), pb.at(520.0)
    assert pb.Ip[i0] == pytest.approx(0.0)
    assert pb.Ip[i1] == pytest.approx(pb.meta["I_target_A"])
    assert np.max(np.abs(np.diff(pb.Ip[i0:i1 + 1], n=2))) < 1e-6
    assert abs(pb.meta["I_bar_exp_A"] - pb.meta["I_target_A"] - pb.pickup[i1]) < 1.0
    assert pb.meta["sign_ip"] == -1.0
    assert pb.meta["sign_ip"] * pb.meta["I_target_A"] > 0.0


def test_linear_breakdown_on_a_shot(machine_tables):
    _, tables = machine_tables
    e = _exp(14795)
    R_e = conductor_resistance(tables.R_e, e.turns, N_CIRC)
    s = global_k_sensor(180, 0.1)
    pb = zd.coupled_circuits_linear(
        tables, e, R_e, s, 400.0, 520.0, 1.0, 500.0, 520.0, 0.0,
        {"quantity": "IP_EXP", "smooth_ms": 3.0, "subtract_pickup": True}, kind="disk", radius=0.25)
    i0, i1 = pb.at(500.0), pb.at(520.0)
    assert pb.Ip[i0] == pytest.approx(0.0)
    assert pb.Ip[i1] == pytest.approx(pb.meta["I_target_A"])
    assert np.max(np.abs(np.diff(pb.Ip[i0:i1 + 1], n=2))) < 1e-4
    assert abs(pb.meta["I_bar_exp_A"] - pb.meta["I_target_A"] - pb.pickup[i1]) < 1.0
    ip = np.asarray(e.Ip)
    sign = float(np.sign(ip[int(np.argmax(np.abs(ip)))]) or 1.0)
    assert pb.meta["sign_ip"] == sign and sign * pb.meta["I_target_A"] > 0.0
    assert pb.meta["ip_mode"] == "linear"


@pytest.mark.parametrize("shot", SHOTS)
def test_phase_b_regression(shot):
    from cedes.startup.__main__ import run
    out = run(Config.load(ROOT / f"configs/{shot}.yaml", ["startup.phase_b.ip.mode=measured"]))
    b = out["summary"]["phase_b"]
    pb = out["phase_b"]
    assert b["ip_mode"] == "measured"
    assert b["t_bd_ms"] == pytest.approx(302.5, abs=1.0)
    assert b["iterations"][-1] < 1.0
    assert 50e3 < b["ip_plasma_A"] < 75e3
    # Synthetic Ip reproduces IP_EXP wherever the plasma current is positive.
    ip = np.interp(pb.t_ms, out["experiment"].t_ms, out["experiment"].Ip)
    m = pb.Ip > 0
    assert np.max(np.abs(pb.Ip[m] + pb.pickup[m] - ip[m])) < 1.0
    assert b["passive_sum_A"] < b["passive_sum_no_plasma_A"]
    best = min(b["zerod"], key=lambda r: abs(np.log(r["ne_over_ts"])))
    assert 0.5 < best["ne_over_ts"] < 2.0
