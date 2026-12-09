"""Predictive mode never reads the measured Ip; closure model and calibration helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cedes.closure import Closure, _lagged, ecrh_proxy, gyrotrons_on, load_closure, ridge_fit
from cedes.io.experiment import IpAccessError, NoIpExperiment, load_experiment, load_turns, without_ip

ROOT = Path(__file__).resolve().parents[1]


def _exp():
    turns = load_turns(ROOT / "data/exl50u/machine/pf_turns.dat")
    return load_experiment(ROOT / "data/exl50u/exp/14795.csv", turns)


def test_guard_refuses_ip_only():
    exp = _exp()
    g = without_ip(exp)
    assert without_ip(g) is g and isinstance(g, NoIpExperiment)
    with pytest.raises(IpAccessError):
        _ = g.Ip
    with pytest.raises(IpAccessError):
        g.scalar("Ip", 900.0)
    assert g.scalar("Z", 900.0) == exp.scalar("Z", 900.0)
    assert np.array_equal(g.coils_at(900.0), exp.coils_at(900.0))
    with pytest.raises(AttributeError):
        g.Ip = 0.0


def test_ec_power_follows_gyrotron_windows():
    from cedes.closure import EC_CHANNELS, EC_POWER_MW, ec_power
    exp = _exp()
    t = exp.t_ms
    P = ec_power(exp, EC_CHANNELS, EC_POWER_MW, 10.0, 5.0)
    at = lambda tt: P[np.argmin(np.abs(t - tt))]
    # 14795: ECRH3 (240 kW) on 300–1100 ms, ECRH0 (160 kW) on 900–1200 ms.
    assert at(250.0) == 0.0 and at(850.0) == pytest.approx(0.24)
    assert at(1000.0) == pytest.approx(0.40) and at(1150.0) == pytest.approx(0.16)
    assert at(1250.0) == 0.0
    on = gyrotrons_on(exp, (0, 1, 2), 10.0)
    assert on.shape[1] == 3 and on[np.argmin(np.abs(t - 1100.0))].sum() == 2


def test_ecrh_proxy_is_causal():
    exp = _exp()
    t = exp.t_ms
    fut = replace(exp, ecrh_uk=np.where(t[:, None] > 1000.0, 0.0, exp.ecrh_uk))
    for tt in (950.0, 980.0, 999.0):
        assert ecrh_proxy(exp, tt, (0, 3), 10.0, 20.0, (0.16, 0.24), 5.0) == \
            ecrh_proxy(fut, tt, (0, 3), 10.0, 20.0, (0.16, 0.24), 5.0)
    step = _lagged(np.arange(100.0), np.r_[np.zeros(10), np.ones(90)], 20.0)
    assert abs(step[30] - (1.0 - np.exp(-21.0 / 20.0))) < 1e-12


def test_ridge_recovers_and_shrinks():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = 0.9 + 0.2 * X[:, 0] - 0.05 * X[:, 1]
    c0, b = ridge_fit(X, y, 1e-8)
    assert abs(c0 - 0.9) < 1e-6 and np.allclose(b, [0.2, -0.05], atol=1e-6)
    _, b_big = ridge_fit(X, y, 10.0)
    assert np.all(np.abs(b_big) < np.abs(b))
    c0, b = ridge_fit(np.zeros((5, 0)), np.full(5, 1.1), 1.0)
    assert c0 == pytest.approx(1.1) and b.size == 0


def test_closure_roundtrip_and_bounds(tmp_path):
    cl = Closure(scalar="sigma_corr", const=0.8, coef={"ecrh": 0.3, "ne": -0.1}, bounds=(0.5, 1.2),
                 meta={"shot": 14795})
    cl.save(tmp_path / "c.yaml")
    back = load_closure(tmp_path / "c.yaml")
    assert back.to_dict() == cl.to_dict()
    exp = _exp()
    pts = {"ne": 1.0e19, "Te_eV": 700.0}
    # At 900 ms only ECRH3 (0.24 MW) is on.
    assert back.predict(exp, 900.0, pts) == pytest.approx(0.8 + 0.3 * 0.24)
    hi = Closure(const=5.0, bounds=(0.5, 1.2))
    assert hi.predict(exp, 900.0, pts) == 1.2


def test_predictive_step_independent_of_measured_ip(tmp_path):
    """One real step: garbage Ip gives the identical state; interpretive mode hits the guard."""
    from cedes.config import Config
    from cedes.coupling.step import advance
    from cedes.run import build_initial_state

    Closure(scalar="sigma_corr", const=0.95, coef={"ecrh": 0.2}).save(tmp_path / "c.yaml")
    sets = ["mode=predictive", f"closure.params={tmp_path / 'c.yaml'}", "time.t_end_ms=802"]
    cfg = Config.load(ROOT / "configs/14795.yaml", sets)
    state, b = build_initial_state(cfg)
    assert isinstance(b["exp"], NoIpExperiment)
    raw = object.__getattribute__(b["exp"], "_exp")
    junk = replace(raw, Ip=np.full_like(raw.Ip, np.nan))
    s1, r1 = advance(state, b["tables"], b["solver"], raw, b["ts"], cfg, b["R_phys"], 1.0)
    s2, r2 = advance(state, b["tables"], b["solver"], junk, b["ts"], cfg, b["R_phys"], 1.0)
    assert np.isfinite(r1.Ip) and r1.Ip == r2.Ip and np.array_equal(s1.psi_pl, s2.psi_pl)
    assert r1.fit == pytest.approx(0.95 + 0.2 * 0.24) and r1.sigma_scale == pytest.approx(r1.fit)
    cfg_i = Config.load(ROOT / "configs/14795.yaml", ["time.t_end_ms=802"])
    with pytest.raises(IpAccessError):
        advance(state, b["tables"], b["solver"], without_ip(raw), b["ts"], cfg_i, b["R_phys"], 1.0)


def test_predictive_linear_breakdown_needs_a_target():
    from cedes.config import Config
    from cedes.startup import rampup as ru
    cfg = Config.load(ROOT / "configs/14795.yaml", ["mode=predictive"])
    with pytest.raises(ValueError, match="target_A"):
        ru.run(cfg, 530.0, None, verbose=False)


def test_calibration_sign_constraint_and_group_cv():
    from cedes.calibrate import _cv, _fit
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 2))
    y = 1.0 - 0.3 * X[:, 0] + 0.1 * X[:, 1]
    c0, b = _fit(X, y, 1e-8, ["ecrh", "ne"], nonneg=("ecrh",))
    # A negative ECRH response is not allowed: the feature is dropped and the rest refitted.
    assert b[0] == 0.0 and abs(b[1] - 0.1) < 0.05
    groups = np.repeat([0, 1, 2], 40)
    good = _cv(groups, 1.0 + 0.2 * X[:, 1], X, 1e-8, ["ecrh", "ne"])
    bad = _cv(groups, np.where(groups == 2, 3.0, 1.0), X, 1e-8, ["ecrh", "ne"])
    assert good < 1e-6 < bad
