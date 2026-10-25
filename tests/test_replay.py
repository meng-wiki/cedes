"""One-step replay: freezing nothing matches advance; freezing Ip replaces the target."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.step import _prepare, advance


@pytest.fixture(scope="module")
def flat_bundle():
    from pathlib import Path
    from cedes.run import build_initial_state
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root / "configs/14795.yaml", ["ip_fit=off"])
    state, bundle = build_initial_state(cfg)
    return cfg, state, bundle


def test_prepare_coil_currents_match_the_measurement_without_gap(flat_bundle):
    """No gap_fit block: the currents handed to the circuit are the measured ones."""
    cfg, state, b = flat_bundle
    assert cfg.get("gap_fit") is None and cfg.get("contact_remap") is None
    ctx = _prepare(state, b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0)
    measured = np.asarray(b["exp"].coils_at(float(state.t_ms) + 1.0), dtype=np.float64)
    assert np.array_equal(np.asarray(ctx.I_known[:11], dtype=np.float64), measured[:11])


def test_ablation_none_matches_advance(flat_bundle):
    from cedes.startup.replay import replay_advance
    cfg, state, b = flat_bundle
    direct_s, direct_r = advance(state, b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0)
    replay_s, replay_r = replay_advance(
        state, b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0, "none")
    assert replay_r.Ip == direct_r.Ip
    assert np.array_equal(replay_s.psi_pl, direct_s.psi_pl)
    assert np.array_equal(replay_s.u, direct_s.u)
    assert np.array_equal(replay_s.I_e, direct_s.I_e)


def test_pickup_hold_copies_the_target():
    from cedes.startup.rampup import PlasmaIpTarget
    from cedes.startup.replay import _prepare_ablation

    class _Exp:
        def scalar(self, name, t_ms):
            return 1000.0

    exp = PlasmaIpTarget(_Exp())
    exp.offset = 10.0
    _st, held, _cfg, patches = _prepare_ablation("pickup_hold", None, exp, None, 250.0)
    assert patches == []
    assert exp.offset == 10.0
    assert held.offset == 250.0
    assert held.scalar("Ip", 0.0) == 750.0


def test_fit_hold_keeps_the_checkpoint_fraction(flat_bundle):
    import copy
    from unittest.mock import patch
    from cedes.startup.replay import _prepare_ablation
    import cedes.coupling.step as stepmod

    cfg, state, b = flat_bundle
    st = copy.deepcopy(state)
    st.fit_scalar = "eccd"
    st.fit_x = 0.37
    st.fit_err = 0.01
    st.ip = 1.0
    raw = copy.deepcopy(cfg.raw)
    raw["ip_fit"] = {
        "scalar": "eccd", "eccd_profile": "uniform", "sigma_base": 1.0, "ecrh_channels": [],
        "by_scalar": {"eccd": {"tau_ms": 5, "rate_per_ms": 0.02, "min": 0.0, "max": 1.0}},
    }
    cfg_i = Config(raw=raw, root=cfg.root)
    moved = _prepare(st, b["tables"], b["solver"], b["exp"], b["ts"], cfg_i, b["R_phys"], 1.0)
    assert moved.fit_st.x != pytest.approx(0.37)
    held_st, exp, cfg_a, patches = _prepare_ablation("fit_hold", st, b["exp"], cfg_i, None)
    assert len(patches) == 2
    with patch.object(stepmod, patches[0][1], patches[0][2]), patch.object(stepmod, patches[1][1], patches[1][2]):
        held = _prepare(held_st, b["tables"], b["solver"], exp, b["ts"], cfg_a, b["R_phys"], 1.0)
    assert held.fit_st.x == 0.37


def test_rampdown_phase_merges_flattop_then_rampdown():
    from pathlib import Path
    from cedes.startup.replay import phase_config
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root / "configs/14793.yaml")
    step = phase_config(cfg, "step")
    rd = phase_config(cfg, "rampdown")
    assert step.get("solver", "lam_tol") == 0.5
    assert step.get("ip_bc", "end_ms") == 620
    assert "envelope" not in step.get("ip_bc")
    assert rd.get("solver", "lam_tol") == 0.35
    assert rd.get("solver", "ip_range_kA") == [1, 800]
    assert rd.get("ip_bc", "end_ms") == 1416
    assert rd.get("ip_bc", "envelope") == "running_min"
    assert rd.get("vs_pid", "z_ref", "ramp_ms") == 20
    assert rd.get("solver", "outer_accept") == 0.03


def test_replay_row_records_rejected_geometry():
    from types import SimpleNamespace
    from cedes.coupling.step import StepError, _format_lambda_reject
    from cedes.startup.replay import _FIELDS, _row

    assert {"R_in", "area", "diverted", "Ip_1d"} <= set(_FIELDS)
    rec = SimpleNamespace(
        converged=True, outer_res=1e-6, n_outer=2, n_geom_reject=0, lam=0.98, Ip=4.0e5,
        R_out=1.19, Z_A=-0.001, v_vs=12.0, R_in=0.275, s_pol=0.91, Ip_1d=3.9e5, diverted=False,
    )
    row = _row("none", rec)
    assert row["R_in"] == pytest.approx(0.275)
    assert row["area"] == pytest.approx(0.91)
    assert row["diverted"] is False
    assert row["Ip_1d"] == pytest.approx(3.9e5)
    diag = {"lam": 0.330, "R_in": 0.281, "area": 0.88, "diverted": True, "Ip_1d": 1.7e5}
    text = _format_lambda_reject(diag)
    assert "Rmin=0.2810 m" in text and "area=0.8800 m²" in text
    assert "diverted" in text and "Ip_1d=1.700000e+05 A" in text
    assert "left the trusted range" in text
    err = StepError(text, diag=diag)
    fail = _row("none", message=str(err), diag=err.diag)
    assert fail["converged"] is False
    assert fail["R_in"] == pytest.approx(0.281)
    assert fail["area"] == pytest.approx(0.88)
    assert fail["diverted"] is True
    assert fail["Ip_1d"] == pytest.approx(1.7e5)
    # The acceptance window is not part of the message. Callers still compare λ to lam_tol.
    assert "0.35" not in text and "0.65" not in text


def test_ip_hold_replaces_the_target(flat_bundle):
    from cedes.startup.replay import _prepare_ablation
    import cedes.coupling.step as stepmod
    from unittest.mock import patch

    cfg, state, b = flat_bundle
    raw = copy.deepcopy(cfg.raw)
    raw["mode"] = "interpretive"
    raw["ip_bc"] = {"start_ms": 0.0, "end_ms": 1.0e9, "smooth_ms": 0.0, "tau_ms": 0.0, "freeze_fit": False}
    cfg_i = Config(raw=raw, root=cfg.root)
    st, exp, cfg_a, patches = _prepare_ablation("ip_hold", state, b["exp"], cfg_i, None)
    assert len(patches) == 1
    with patch.object(stepmod, patches[0][1], patches[0][2]):
        ctx = _prepare(st, b["tables"], b["solver"], exp, b["ts"], cfg_a, b["R_phys"], 1.0)
    assert ctx.ipbc["i_target"] == abs(state.ip)
    assert ctx.ipbc["i_target_prev"] == abs(state.ip)
