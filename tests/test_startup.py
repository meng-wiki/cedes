"""Phase A circuit, synthetic Ip sensor, Ip cleaning and the 0D breakdown criteria."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cedes.io.experiment import (
    IpAccessError, clean_ip, ip_offset_check, load_experiment, load_turns, without_ip,
)
from cedes.startup import breakdown as bd
from cedes.startup import sensors as sn
from cedes.startup.vacuum import (
    N_CIRC, conductor_resistance, ec_resonance_R, integrate, parallel_resistance,
    run_phase_a, slowest_time_constant,
)

ROOT = Path(__file__).resolve().parents[1]
SHOTS = (14793, 14794, 14795)


@pytest.fixture(scope="module")
def machine_tables():
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    m = load_machine(ROOT / "data/exl50u/machine/tokamak_config.dat", ROOT / "data/exl50u/machine/gridrange.flat")
    return m, build_tables(m, cache_dir=ROOT / "data/exl50u/tables_cache")


def _exp(shot=14795, **kw):
    turns = load_turns(ROOT / "data/exl50u/machine/pf_turns.dat")
    return load_experiment(ROOT / f"data/exl50u/exp/{shot}.csv", turns, **kw)


@pytest.fixture(scope="module")
def phase_a(machine_tables):
    _, tables = machine_tables
    return {s: (run_phase_a(tables, _exp(s), tables.R_e, 0.0, 520.0, 1.0), _exp(s)) for s in SHOTS}


# ---------------------------------------------------------------- circuit


def test_rl_loop_matches_implicit_euler_and_analytic():
    # One measured coil ramping at a [A/s], one shorted loop: L İ + R I = -M a.
    L, R, M, a, dt = 2e-6, 1e-3, 1e-6, 1e5, 1e-4
    t = dt * np.arange(400)
    I_e = integrate(np.array([[1e-5, M], [M, L]]), np.array([0.0, R]), (a * t)[:, None], dt, known=(0,))
    rec = np.zeros(t.size)
    for n in range(1, t.size):
        rec[n] = (L * rec[n - 1] - M * a * dt) / (L + R * dt)
    np.testing.assert_allclose(I_e[:, 1], rec, rtol=1e-12, atol=1e-12)
    exact = -(M * a / R) * (1.0 - np.exp(-t * R / L))
    assert np.max(np.abs(I_e[:, 1] - exact)) < 0.03 * M * a / R
    np.testing.assert_array_equal(I_e[:, 0], a * t)


def test_free_decay_from_initial_current():
    L, R, dt = 1e-6, 1e-3, 1e-4
    I_e = integrate(np.array([[1.0, 0.0], [0.0, L]]), np.array([0.0, R]), np.zeros((50, 1)), dt,
                    known=(0,), I_u0=np.array([5.0]))
    np.testing.assert_allclose(I_e[:, 1], 5.0 * (L / (L + R * dt)) ** np.arange(50), rtol=1e-12)


def test_phase_a_is_linear_in_the_coil_currents(machine_tables):
    _, tables = machine_tables
    exp = _exp()
    r1 = run_phase_a(tables, exp, tables.R_e, 0.0, 400.0, 1.0)
    I0 = exp.I_coil.copy()
    vs0 = exp.vs_current.copy()
    exp.I_coil = 2.0 * I0
    exp.vs_current = 2.0 * vs0
    r2 = run_phase_a(tables, exp, tables.R_e, 0.0, 400.0, 1.0)
    np.testing.assert_allclose(r2.I_pass, 2.0 * r1.I_pass, rtol=1e-9, atol=1e-6)
    exp.I_coil = np.ones_like(I0) * 1e3
    exp.vs_current = np.ones_like(vs0)
    r3 = run_phase_a(tables, exp, tables.R_e, 0.0, 100.0, 1.0)
    assert np.max(np.abs(r3.I_pass)) == 0.0


def test_coils_series_matches_coils_at():
    exp = _exp()
    s = exp.coils_series(include_vs=True)
    i = int(np.argmin(np.abs(exp.t_ms - 300.0)))
    np.testing.assert_allclose(s[i, :11], exp.coils_at(exp.t_ms[i]))
    assert s[i, 11] == pytest.approx(exp.vs_current[i] * 4.0)
    assert np.all(s[:, 3] == 0.0) and np.all(s[:, 4] == 0.0)


def test_vessel_resistance_and_time_constant(machine_tables):
    _, tables = machine_tables
    turns = load_turns(ROOT / "data/exl50u/machine/pf_turns.dat")
    R_e = conductor_resistance(tables.R_e, turns)
    assert parallel_resistance(R_e[N_CIRC:]) == pytest.approx(21.0e-6, rel=0.01)
    assert 0.018 < slowest_time_constant(tables.M_ee, R_e, tuple(range(N_CIRC))) < 0.03
    R2 = conductor_resistance(tables.R_e, turns, r_scale=2.0)
    np.testing.assert_allclose(R2[N_CIRC:], 2.0 * R_e[N_CIRC:])
    np.testing.assert_array_equal(R2[:N_CIRC], R_e[:N_CIRC])


# ---------------------------------------------------------------- regression


@pytest.mark.parametrize("shot", SHOTS)
def test_pickup_regression(phase_a, machine_tables, shot):
    m, _ = machine_tables
    res, exp = phase_a[shot]
    sensor, rep = sn.calibrate(res, exp, m.passives)
    assert sensor.kind == "global_k"
    assert 0.134 < rep["global_k"] < 0.142
    assert rep["global_k_r2"] >= 0.85
    w = sn.pre_breakdown_window(res.t_ms)
    peak = np.max(np.abs(res.passive_sum[w]))
    assert 95e3 < peak < 112e3


# ---------------------------------------------------------------- sensor


def test_sensor_with_zero_plasma_current_reads_pickup():
    rng = np.random.default_rng(0)
    I_pass = rng.normal(size=(20, 180)) * 1e3
    s = sn.global_k_sensor(180, 0.14)
    np.testing.assert_allclose(s.synth(np.zeros(20), I_pass), 0.14 * I_pass.sum(axis=1))
    mask = sn.mask_from_indices(180, [1, 5, 7])
    ms = sn.mask_sensor(mask)
    np.testing.assert_allclose(ms.synth(np.zeros(20), I_pass), I_pass[:, [1, 5, 7]].sum(axis=1))
    np.testing.assert_allclose(ms.plasma_current(ms.synth(3.0, I_pass), I_pass), 3.0)


def test_mask_builders(machine_tables):
    m, _ = machine_tables
    groups = sn.passive_groups(m.passives)
    total = sum(groups.values())
    np.testing.assert_array_equal(total, np.ones(len(m.passives)))
    assert groups["inner_column"].sum() > 0 and groups["outer_wall"].sum() > 0
    by_name = sn.mask_from_names(m.passives, ["VES_1", "VES_2"])
    np.testing.assert_array_equal(np.nonzero(by_name)[0], [0, 1])
    with pytest.raises(KeyError):
        sn.mask_from_names(m.passives, ["nope"])
    # A contour around the whole vessel encloses everything; one whose lower
    # edge passes through the first conductor's centre (5 vertical filaments)
    # encloses a fraction of it.
    full = sn.mask_from_contour(m.passives, [0.0, 2.0, 2.0, 0.0], [-2.0, -2.0, 2.0, 2.0])
    np.testing.assert_array_equal(full, 1.0)
    p0 = m.passives[0]
    assert p0.Z_fil.size == 5
    cut = sn.mask_from_contour([p0], [0.0, 2.0, 2.0, 0.0], [p0.Z, p0.Z, 2.0, 2.0])
    assert 0.0 < cut[0] < 1.0


def test_calibrate_uses_mask_when_given_and_global_k_otherwise(phase_a, machine_tables):
    m, _ = machine_tables
    res, exp = phase_a[14795]
    s_k, rep_k = sn.calibrate(res, exp, m.passives)
    assert s_k.kind == "global_k" and np.allclose(s_k.weights, rep_k["global_k"])
    s_m, rep_m = sn.calibrate(res, exp, m.passives, {"mask": {"groups": ["outer_wall"]}})
    assert s_m.kind == "mask"
    np.testing.assert_array_equal(s_m.weights, sn.passive_groups(m.passives)["outer_wall"])
    assert set(rep_m["mask"]) >= {"r2", "scale", "r2_scaled"}
    s_i, _ = sn.calibrate(res, exp, m.passives, {"mask": {"indices": [0, 1]}})
    assert s_i.weights.sum() == 2.0
    with pytest.raises(ValueError):
        sn.calibrate(res, exp, m.passives, {"mask": {"bogus": 1}})


def test_scan_ranks_the_true_mask_first():
    rng = np.random.default_rng(1)
    I_pass = rng.normal(size=(200, 6)) * 1e3
    groups = {"a": np.r_[1, 1, 0, 0, 0, 0.0], "b": np.r_[0, 0, 1, 1, 0, 0.0], "c": np.r_[0, 0, 0, 0, 1, 1.0]}
    ip = I_pass @ (groups["a"] + groups["c"])
    best = sn.scan_group_masks(groups, I_pass, ip)[0]
    assert best["groups"] == ["a", "c"] and best["r2"] == pytest.approx(1.0)
    assert best["scale"] == pytest.approx(1.0)


def test_plasma_current_refused_in_predictive_mode(phase_a):
    res, exp = phase_a[14795]
    s = sn.global_k_sensor(res.I_pass.shape[1], 0.14)
    ip = sn.plasma_current(exp, s, res)
    assert ip.shape == res.t_ms.shape
    with pytest.raises(IpAccessError):
        sn.plasma_current(without_ip(exp), s, res)


def test_calibration_refuses_offset_cleaned_shots(phase_a, machine_tables):
    m, _ = machine_tables
    res, _ = phase_a[14795]
    cleaned = _exp(14795, ip_cleaning="zero_pre")
    with pytest.raises(ValueError):
        sn.calibrate(res, cleaned, m.passives)


# ---------------------------------------------------------------- cleaning


def _offset_trace(tail_offset: bool):
    t = np.arange(-1000.0, 2000.0, 1.0)
    ip = np.where((t > 0) & (t < 800), 400e3, 0.0) + 20e3 * ((t < 0) | (tail_offset & (t >= 800)))
    return t, ip


def test_clean_ip_modes():
    t, ip = _offset_trace(tail_offset=False)
    assert ip_offset_check(t, ip)["mode"] == "zero_pre"
    y, mode = clean_ip(t, ip, "auto")
    assert mode == "zero_pre" and np.all(y[t < 0] == 0.0) and np.array_equal(y[t >= 0], ip[t >= 0])
    t, ip = _offset_trace(tail_offset=True)
    chk = ip_offset_check(t, ip)
    assert chk["mode"] == "subtract" and chk["pre"] == pytest.approx(20e3)
    y, mode = clean_ip(t, ip, "auto")
    assert mode == "subtract"
    assert np.max(np.abs(y[t < 0])) < 1e-6 and y[(t > 0) & (t < 800)][0] == pytest.approx(380e3)
    y, mode = clean_ip(t, ip, "none")
    assert mode == "none" and np.array_equal(y, ip)
    with pytest.raises(ValueError):
        clean_ip(t, ip, "bogus")


def test_default_load_keeps_pickup_before_breakdown():
    exp = _exp()
    assert exp.ip_cleaning == "none"
    i = int(np.argmin(np.abs(exp.t_ms - 50.0)))  # t_exp = -450 ms, CS ramp pickup
    assert exp.Ip[i] < -5e3
    z = _exp(ip_cleaning="zero_pre")
    assert z.Ip[i] == 0.0 and z.scalar("Ip", 800.0) == exp.scalar("Ip", 800.0)


# ---------------------------------------------------------------- breakdown


def test_townsend_values():
    assert bd.townsend_E_min(3e-3, 250.0) == pytest.approx(0.27, abs=0.01)
    assert bd.townsend_E_min(1e-3, 1000.0) == pytest.approx(0.07, abs=0.01)
    assert bd.townsend_E_min(3e-4, 250.0) == float("inf")
    e = bd.townsend_E_min(1e-3, 600.0)
    assert bd.townsend_alpha(e, 1e-3) * 600.0 == pytest.approx(1.0)
    assert bd.lloyd_connection_length(0.4, 0.75, 0.01) == pytest.approx(7.5)


def test_ec_resonances():
    F = 0.60
    assert ec_resonance_R(F, 50.0, 1) == pytest.approx(0.336, abs=0.003)
    assert ec_resonance_R(F, 50.0, 2) == pytest.approx(0.672, abs=0.005)
    assert ec_resonance_R(F, 28.0, 1) == pytest.approx(0.60, abs=0.005)
    assert bd.EC_FREQ_GHZ == {0: 28.0, 3: 50.0}


def _diag(**kw):
    base = dict(t_ms=400.0, E_phi=0.1, Bt=1.0, Bp_probe=0.01, E_Bt_over_Bp=10.0, L_c=200.0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_assess_verdicts():
    F = 0.6
    a = bd.assess(_diag(), F, 0.24, 0.27, 1.35, channels_on=[3])
    assert a.ecr and a.verdict == "ecr" and not a.ohmic
    a = bd.assess(_diag(), F, 0.0, 0.27, 1.35)
    assert a.verdict == "fail"
    # Townsend satisfied but E Bt/Bp far below 1 kV/m: still no ohmic breakdown.
    a = bd.assess(_diag(E_phi=1.0, E_Bt_over_Bp=100.0), F, 0.0, 0.27, 1.35, pressures_pa=(3e-3,))
    assert a.townsend["3e-03"]["ok"] and not a.lloyd and a.verdict == "fail"
    a = bd.assess(_diag(E_phi=5.0, E_Bt_over_Bp=2000.0, L_c=1000.0), F, 0.0, 0.27, 1.35)
    assert a.verdict == "ohmic"
    # Resonance of a channel that is off does not count.
    a = bd.assess(_diag(), F, 0.24, 0.27, 1.35, freq_ghz={0: 28.0}, channels_on=[3])
    assert not a.ecr


@pytest.mark.parametrize("shot", SHOTS)
def test_phase_events(shot):
    exp = _exp(shot)
    t_ec = bd.ecrh_on_time(exp)
    assert 295.0 < t_ec < 310.0
    t_cs = bd.cs_swing_time(exp, t_ec)
    assert 495.0 < t_cs < 512.0


def test_breakdown_before_and_after_ecrh(phase_a, machine_tables):
    from cedes.startup.vacuum import toroidal_flux_function, vacuum_diagnostics
    _, tables = machine_tables
    res, exp = phase_a[14795]
    F = toroidal_flux_function(np.mean(exp.TF[(exp.t_ms > 0) & (exp.t_ms < 520)]))
    d = vacuum_diagnostics(tables, res, 290.0, F)
    a = bd.assess(d, F, 0.0, 0.27, 1.35)
    assert a.verdict == "fail" and not a.lloyd
    d = vacuum_diagnostics(tables, res, 400.0, F)
    assert 80e-4 < abs(d.Bp_median) < 140e-4 and d.Bz_mid < 0.0 and 0.2 < d.decay_index < 0.8
    assert 100.0 < d.L_c < 400.0
    a = bd.assess(d, F, 0.24, 0.27, 1.35, channels_on=[3])
    assert a.verdict == "ecr"
    assert not any(v["ok"] for v in a.townsend.values())
