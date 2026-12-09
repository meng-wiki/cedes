"""S4: C0 initial equilibrium, switch 1, handover and the ramp-up step configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.step import vs_measured
from cedes.startup import initial_eq as ie
from cedes.startup import rampup as ru
from cedes.startup import switching as sw

ROOT = Path(__file__).resolve().parents[1]


def test_ladder_is_geometric_and_ends_on_target():
    lad = ie._ladder(40e3, 100e3, 1.12)
    assert lad[0] == 40e3 and lad[-1] == 100e3
    r = np.asarray(lad[1:-1]) / np.asarray(lad[:-2])
    assert np.allclose(r, 1.12)
    assert ie._ladder(40e3, 30e3, 1.12) == [30e3]


def test_profile_normalisation():
    pr = ie.profile(2.5e5, 1.0, 100.0, 0.6, alpha=2.0)
    ffp = np.asarray(pr.ffprime)
    pp = np.asarray(pr.pprime)
    assert np.mean(ffp) == pytest.approx(2.5e5 / ie.IP_UNIT, rel=1e-12)
    assert ffp[-1] == pytest.approx(0.0, abs=1e-12) and pp[-1] == pytest.approx(0.0, abs=1e-12)
    assert pp[0] == pytest.approx(100.0)
    # larger γ peaks the current: a lower value at mid-radius relative to the axis
    q = np.asarray(ie.profile(2.5e5, 2.0, 100.0, 0.6).ffprime)
    k = len(q) // 2
    assert q[k] / q[0] < ffp[k] / ffp[0]


def test_hold_counter_latches():
    h = sw.HoldCounter(2)
    assert [h.update(x) for x in (True, False, True, True, False)] == [False, False, False, True, True]


def test_switch1_params_cfg_and_fallback():
    p = sw.Switch1Params.from_cfg({"hold": 3, "I_min": 25e3, "lam_bounds": [0.1, 4], "unknown": 1})
    assert p.hold == 3 and isinstance(p.hold, int) and p.lam_bounds == (0.1, 4.0)
    r = p.raised(2)
    assert r.I_min == pytest.approx(25e3 * 1.25 ** 2) and r.area_min == pytest.approx(p.area_min * 1.25 ** 2)
    assert r.pos_tol_m == p.pos_tol_m


def _hist(ip_of_t, t1=900.0, li=0.8, q95=6.0):
    return [{"t_ms": t, "Ip": ip_of_t(t), "li": li, "q95": q95, "n_newton": 4, "lam": 1.0, "halved": False}
            for t in np.arange(700.0, t1 + 1e-9, 1.0)]


def test_switch2_conditions():
    par = sw.Switch2Params()
    flat = _hist(lambda t: 480e3)
    c = sw.switch2_conditions(flat, flat[-1]["t_ms"], 490e3, par, newton_ref=4)
    assert c["all"]
    ramp = _hist(lambda t: 300e3 + 1e3 * (t - 700.0))
    c = sw.switch2_conditions(ramp, ramp[-1]["t_ms"], 520e3, par, newton_ref=4)
    assert c["a_current"] and not c["b_rate"] and not c["all"]
    h = flat[:-1] + [dict(flat[-1], halved=True)]
    assert not sw.switch2_conditions(h, h[-1]["t_ms"], 490e3, par, newton_ref=4)["e_health"]


def test_adaptive_dt():
    class R:
        def __init__(self, t, ip):
            self.t_ms, self.Ip = t, ip
    assert ru.adaptive_dt([R(0, 1e5)]) == 0.25
    assert ru.adaptive_dt([R(0, 1e5), R(1, 1e5)]) == 1.0
    # 2 % of Ip over 1 kA/ms → 2 ms, capped at 1 ms; 40 kA/ms → 0.05 → floor 0.25
    assert ru.adaptive_dt([R(0, 1e5), R(1, 1.01e5)], dt_max=1.0) == 1.0
    assert ru.adaptive_dt([R(0, 1e5), R(1, 1.4e5)]) == 0.25


def test_step_config_merges_without_touching_shot_config():
    cfg = Config.load(ROOT / "configs/14795.yaml")
    sc = ru.step_config(cfg)
    assert sc.get("solver", "lam_tol") == 0.5 and sc.get("solver", "ip_range_kA") == [5, 800]
    assert sc.get("solver", "newton_max_iter") == cfg.get("solver", "newton_max_iter")
    assert cfg.get("solver", "lam_tol", default=None) is None
    assert vs_measured(sc.get("vs_pid"), 519.0) and not vs_measured(sc.get("vs_pid"), 520.0)
    assert not vs_measured(cfg.get("vs_pid"), 520.0)


def test_table_of_is_empty_when_the_first_step_fails():
    class Exp:
        t_ms = np.array([520.0])
        Ip = np.array([7.0e4])

    class Stp:
        rows: list = []
        synth: list = []
        ni_log: list = []

    df = ru.table_of({"ctx": {"experiment": Exp()}, "stepper": Stp()})
    assert len(df) == 0 and "t_ms" not in df.columns


def test_switch1_and_handover_14795():
    # The criteria path as frozen in S4: Gaussian seed, held shot-file rows kept.
    # Switch 1 looks for a static equilibrium on the measured IP_EXP−pickup
    # current; the default linear breakdown ramp is too small in this window.
    cfg = Config.load(
        ROOT / "configs/14795.yaml",
        ["experiment.held_samples=keep", "startup.phase_b.shape=gauss", "startup.phase_b.ip.mode=measured"],
    )
    ctx = ru.prepare(cfg, 518.0)
    pr = ru.find_switch1(ctx, cfg, 500.0, sw.Switch1Params(), ie.C0Params())
    assert pr.meta["trigger"] == "criteria" and 508.0 <= pr.t_ms <= 516.0
    assert all(v for k, v in pr.checks.items() if k[:2] in ("a_", "b_", "c_", "d_"))
    state, _geo, table = ru.handover(ctx, cfg, pr)
    assert table["Ip_rel"] < 1e-6 and table["passive_identical"]
    assert abs(table["R_cur_m"] - table["RP_m"]) < 0.10
    st, recs, _, _kind = ru.step_adaptive(state, ctx, ru.step_config(cfg), 0.5)
    assert state.t_ms + 0.25 - 1e-9 <= st.t_ms <= state.t_ms + 0.5 + 1e-9
    assert abs(recs[-1].Ip - table["Ip_eq_A"]) / table["Ip_eq_A"] < 0.1
