"""S2: vessel materials, resistance multipliers and the two-weight Ip sensor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.io.experiment import load_experiment, load_turns
from cedes.startup import sensors as sn
from cedes.startup import vessel as vs
from cedes.startup.vacuum import run_phase_a

ROOT = Path(__file__).resolve().parents[1]
DEV = (14793, 14794, 14795)
HOLDOUT = (14488, 14636, 14642, 15723)
CAL = vs.Calibration(0.809, 0.822, 0.0717, 0.1542, {}, {}, 0.0)


@pytest.fixture(scope="module")
def machine_tables():
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    m = load_machine(ROOT / "data/exl50u/machine/tokamak_config.dat", ROOT / "data/exl50u/machine/gridrange.flat")
    return m, build_tables(m, cache_dir=ROOT / "data/exl50u/tables_cache")


def _exp(shot):
    turns = load_turns(ROOT / "data/exl50u/machine/pf_turns.dat")
    return load_experiment(ROOT / f"data/exl50u/exp/{shot}.csv", turns)


def test_material_groups(machine_tables):
    m, _ = machine_tables
    rho = vs.resistivity(m.passives)
    g = vs.material_groups(m.passives)
    assert int(g["inconel"].sum()) == 74 and int(g["ss316"].sum()) == 106
    assert np.allclose(rho[g["inconel"] > 0], 1.29e-6, rtol=0.01)
    assert np.allclose(rho[g["ss316"] > 0], 0.79e-6, rtol=0.01)
    R = np.array([p.R for p in m.passives])
    assert R[g["inconel"] > 0].max() < 0.42
    r = vs.r_scale_vector(g, 0.5, 2.0)
    assert np.all(r[g["inconel"] > 0] == 0.5) and np.all(r[g["ss316"] > 0] == 2.0)


def test_fit_weights_recovers_known_sensor():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2)) * 1e5
    k_true = np.array([0.07, 0.15])
    k, r2 = vs.fit_weights([X[:100], X[100:]], [X[:100] @ k_true, X[100:] @ k_true])
    assert np.allclose(k, k_true, rtol=1e-10) and r2 > 0.999999


def test_calibration_recovers_synthetic_multipliers(machine_tables):
    m, tables = machine_tables
    g = vs.material_groups(m.passives)
    win = vs.shot_window(_exp(14795), 14795)
    s_true, k_true = (0.7, 1.25), np.array([0.05, 0.2])
    Ip = vs.passive_currents(tables.M_ee, tables.R_e, win, vs.r_scale_vector(g, *s_true))
    win.ip = vs.group_sums(Ip, g) @ k_true
    cal = vs.calibrate_vessel(tables.M_ee, tables.R_e, [win], g, peak_weight=0.0, grid=6)
    assert abs(cal.s_inc - s_true[0]) < 0.03 and abs(cal.s_ss - s_true[1]) < 0.03
    assert np.allclose([cal.k_in, cal.k_out], k_true, rtol=0.05)
    assert cal.r2[14795] > 0.999


def test_frozen_calibration_on_development_and_holdout_shots(machine_tables):
    m, tables = machine_tables
    g = vs.material_groups(m.passives)
    wins = [vs.shot_window(_exp(s), s) for s in DEV + HOLDOUT]
    out = vs.validate(tables.M_ee, tables.R_e, wins, g, CAL)
    for s in DEV:
        assert out["r2"][s] >= 0.97
    for s in HOLDOUT:
        assert out["r2"][s] >= 0.9
    for s, p in out["peak_A"].items():
        assert 95e3 <= abs(p) <= 145e3, (s, p)


def test_material_sensor_from_config(machine_tables):
    m, tables = machine_tables
    g = vs.material_groups(m.passives)
    e = _exp(14795)
    res = run_phase_a(tables, e, tables.R_e, 0.0, 400.0, 1.0, vs.r_scale_vector(g, 0.809, 0.822))
    s_fix, rep = sn.calibrate(res, e, m.passives, {"material": {"k_in": 0.0717, "k_out": 0.1542}})
    assert s_fix.kind == "material" and not rep["material"]["fitted"]
    assert np.allclose(s_fix.weights, vs.sensor_weights(g, 0.0717, 0.1542))
    assert rep["material"]["r2"] >= 0.97
    s_fit, rep2 = sn.calibrate(res, e, m.passives, {"material": "fit"})
    assert rep2["material"]["fitted"] and rep2["material"]["r2"] >= rep["material"]["r2"] - 1e-9
    # Zero plasma current: the synthetic reading is the pickup.
    assert np.allclose(s_fix.synth(0.0, res.I_pass), res.I_pass @ s_fix.weights)


def test_vessel_block_overrides_r_scale(machine_tables):
    from cedes.startup.__main__ import vessel_r_scale
    m, _ = machine_tables
    r = vessel_r_scale({"vessel": {"s_inc": 0.8, "s_ss": 0.9}, "r_scale": 3.0}, m.passives)
    g = vs.material_groups(m.passives)
    assert np.allclose(r, vs.r_scale_vector(g, 0.8, 0.9))
    assert vessel_r_scale({"r_scale": 1.5}, m.passives) == 1.5
    assert vessel_r_scale({}, m.passives) is None
