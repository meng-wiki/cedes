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


def test_fit_hold_keeps_the_previous_fraction(flat_bundle):
    """fit_hold leaves x at the previous step, so I_ni is that x times |IP_EXP|."""
    import cedes.coupling.step as stepmod
    from unittest.mock import patch
    from cedes.startup.replay import _prepare_ablation, phase_config

    cfg, state, b = flat_bundle
    scfg = phase_config(cfg, "rampdown")
    st = copy.deepcopy(state)
    st.t_ms = 900.0
    st.fit_scalar = "eccd"
    st.fit_x = 0.25
    st.fit_err = 0.0
    st.ip = 1.0e5
    st.Z_A = 0.012
    bare = _prepare(st, b["tables"], b["solver"], b["exp"], b["ts"], scfg, b["R_phys"], 1.0)
    held_state, exp, cfg_a, patches = _prepare_ablation("fit_hold", copy.deepcopy(st), b["exp"], scfg, None)
    assert len(patches) == 1
    with patch.object(stepmod, patches[0][1], patches[0][2]):
        held = _prepare(held_state, b["tables"], b["solver"], exp, b["ts"], cfg_a, b["R_phys"], 1.0)
    ip_exp = abs(float(b["exp"].scalar("Ip", 901.0)))
    assert held.i_ni == pytest.approx(0.25 * ip_exp)
    assert bare.i_ni != pytest.approx(held.i_ni)


def test_zref_hold_uses_the_committed_axis(flat_bundle):
    import cedes.coupling.step as stepmod
    from unittest.mock import patch
    from cedes.startup.replay import _prepare_ablation, phase_config

    cfg, state, b = flat_bundle
    scfg = phase_config(cfg, "rampdown")
    st = copy.deepcopy(state)
    st.t_ms = 1210.0
    st.Z_A = 0.012
    bare = _prepare(st, b["tables"], b["solver"], b["exp"], b["ts"], scfg, b["R_phys"], 1.0)
    held_state, exp, cfg_a, patches = _prepare_ablation("zref_hold", copy.deepcopy(st), b["exp"], scfg, None)
    assert len(patches) == 1
    with patch.object(stepmod, patches[0][1], patches[0][2]):
        held = _prepare(held_state, b["tables"], b["solver"], exp, b["ts"], cfg_a, b["R_phys"], 1.0)
    assert held.z_ref == pytest.approx(0.012)
    assert bare.z_ref != pytest.approx(held.z_ref)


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
