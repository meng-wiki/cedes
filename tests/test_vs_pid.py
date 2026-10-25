"""Vertical-stability voltage law."""

import pytest

from cedes.control.vs_pid import PidState, vs_voltage


@pytest.fixture(scope="module")
def flat_bundle():
    from pathlib import Path
    from cedes.config import Config
    from cedes.run import build_initial_state
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root / "configs/14795.yaml", ["ip_fit=off"])
    state, bundle = build_initial_state(cfg)
    return cfg, state, bundle


CFG = dict(kp=500, ki=0, kd=6, vmax=150, deadband_m=0.001, deriv_tau_s=0.006,
           slew_v_per_ms=8, start_ms=558, sign=1, z_ref_m=0.0)


def test_inactive_before_start():
    v, st = vs_voltage(PidState(), Z_A=0.02, t_ms=500.0, dt_ms=1.0, cfg=CFG)
    assert v == 0.0 and st.fresh


def test_first_step_has_no_derivative_and_no_slew():
    v, st = vs_voltage(PidState(), Z_A=0.01, t_ms=800.0, dt_ms=1.0, cfg=CFG)
    # e = 0 - 0.01 = -0.01, |e| > 1 mm, d = 0, V = sign * kp * e = -5
    assert abs(v - (-5.0)) < 1e-9
    assert st.fresh is False


def test_saturated_error_does_not_wind_the_integrator():
    cfg = dict(CFG, ki=1.0e5, kp=1.0e4, kd=0.0, slew_v_per_ms=1.0e6)
    # Large positive error (Z below the reference): the voltage saturates at +vmax.
    v, st = vs_voltage(PidState(), Z_A=-0.05, t_ms=800.0, dt_ms=1.0, cfg=cfg)
    assert v == pytest.approx(150.0)
    held = st.integral
    v2, st2 = vs_voltage(st, Z_A=-0.05, t_ms=801.0, dt_ms=1.0, cfg=cfg)
    assert v2 == pytest.approx(150.0)
    assert st2.integral == pytest.approx(held)


def test_gain_schedule_scales_with_ip():
    from cedes.control.vs_pid import scale_gains
    cfg = dict(CFG, ki=100.0, gain_schedule={"ip_ref_A": 5.0e5, "min": 0.3})
    low = scale_gains(cfg, 1.0e5)
    assert low["kp"] == pytest.approx(CFG["kp"] * 0.3)
    assert low["ki"] == pytest.approx(100.0 * 0.3)
    full = scale_gains(cfg, 8.0e5)
    assert full["kp"] == pytest.approx(CFG["kp"])


def test_deadband():
    v, _ = vs_voltage(PidState(), Z_A=0.0004, t_ms=800.0, dt_ms=1.0, cfg=CFG)
    assert v == 0.0


def _random_cases():
    import numpy as np
    rng = np.random.default_rng(3)
    for _ in range(200):
        st = PidState(integral=rng.normal(0, 1e-3), error=rng.normal(0, 3e-3),
                      deriv=rng.normal(0, 3e-3), voltage=rng.normal(0, 60.0),
                      fresh=bool(rng.random() < 0.2))
        cfg = dict(kp=1e4, ki=2e5, kd=3e4, vmax=150, deriv_tau_s=0.001,
                   slew_v_per_ms=100, start_ms=558, sign=1, z_ref_m=0.0,
                   deadband_m=0.001 if rng.random() < 0.5 else 0.0)
        t = 800.0 if rng.random() < 0.9 else 500.0
        yield st, cfg, t, float(rng.normal(0, 4e-3))


def test_experiment_z_ref_is_the_backward_mean_and_holds_at_quench():
    import numpy as np
    from cedes.coupling.step import _experiment_z_ref
    t = np.linspace(1100.0, 1400.0, 3001)
    # Z = 0.01*(t-1200): 10 mm per ms, so the ±8 cm clip is easy to hit.
    z = 0.01 * (t - 1200.0)

    class Exp:
        t_ms = t
        Z = z

    base = dict(z_ref_m=0.0, z_ref={"source": "experiment", "from_ms": 1200, "smooth_ms": 10, "clip_m": 0.08})
    before = _experiment_z_ref(base, Exp(), 1190.0, float("nan"), False)
    assert before["z_ref_m"] == 0.0
    # Window ends at 1210 and covers [1205, 1210]. Mean of 0.01*(t-1200) is 0.075.
    got = _experiment_z_ref(base, Exp(), 1210.0, float("nan"), False)
    tt = 1210.0 + np.linspace(-5.0, 0.0, 11)
    assert got["z_ref_m"] == pytest.approx(float(np.mean(np.interp(tt, t, z))))
    assert got["z_ref_m"] == pytest.approx(0.075)
    clipped = _experiment_z_ref(base, Exp(), 1220.0, float("nan"), False)
    assert clipped["z_ref_m"] == pytest.approx(0.08)
    # After the quench the window ends at t_cq, not at the step time.
    held = _experiment_z_ref(base, Exp(), 1300.0, 1210.0, True)
    assert held["z_ref_m"] == pytest.approx(0.075)


def test_centred_z_ref_is_the_symmetric_mean_and_kills_one_period():
    import numpy as np
    from cedes.coupling.step import _experiment_z_ref
    t = np.linspace(1100.0, 1500.0, 40001)
    z = 0.04 * np.sin(2.0 * np.pi * (t - 1200.0) / 30.0)

    class Exp:
        t_ms = t
        Z = z

    cfg = dict(z_ref_m=0.0, z_ref={
        "source": "experiment", "from_ms": 1200, "smooth_ms": 30, "centred": True, "clip_m": 0.05,
    })
    got = _experiment_z_ref(cfg, Exp(), 1300.0, float("nan"), False)
    half = 15.0
    tt = 1300.0 + np.linspace(-half, half, 31)
    hand = float(np.mean(np.interp(tt, t, z)))
    assert got["z_ref_m"] == pytest.approx(hand)
    assert abs(got["z_ref_m"]) < 0.05 * 0.04
    held = _experiment_z_ref(cfg, Exp(), 1400.0, 1300.0, True)
    tt_q = 1300.0 + np.linspace(-30.0, 0.0, 31)
    assert held["z_ref_m"] == pytest.approx(float(np.mean(np.interp(tt_q, t, z))))


def test_z_ref_ramp_is_identity_at_zero_and_smoothstep_at_the_ends():
    import numpy as np
    from cedes.coupling.step import _experiment_z_ref
    t = np.linspace(1100.0, 1500.0, 40001)
    z = 0.04 * np.sin(2.0 * np.pi * (t - 1200.0) / 30.0)

    class Exp:
        t_ms = t
        Z = z

    cfg = dict(z_ref_m=0.0, z_ref={
        "source": "experiment", "from_ms": 1200, "smooth_ms": 30, "centred": True, "clip_m": 0.05,
    })
    zero = dict(cfg)
    zero["z_ref"] = {**cfg["z_ref"], "ramp_ms": 0}
    for t_next in (1200.0, 1210.0, 1220.0, 1300.0):
        bare = _experiment_z_ref(cfg, Exp(), t_next, float("nan"), False)
        off = _experiment_z_ref(zero, Exp(), t_next, float("nan"), False)
        assert off["z_ref_m"] == bare["z_ref_m"]
    ramped = dict(cfg)
    ramped["z_ref"] = {**cfg["z_ref"], "ramp_ms": 20}
    at_start = _experiment_z_ref(ramped, Exp(), 1200.0, float("nan"), False)
    assert at_start["z_ref_m"] == 0.0
    after = _experiment_z_ref(ramped, Exp(), 1220.0, float("nan"), False)
    later = _experiment_z_ref(ramped, Exp(), 1300.0, float("nan"), False)
    bare_after = _experiment_z_ref(cfg, Exp(), 1220.0, float("nan"), False)
    bare_later = _experiment_z_ref(cfg, Exp(), 1300.0, float("nan"), False)
    assert after["z_ref_m"] == bare_after["z_ref_m"]
    assert later["z_ref_m"] == bare_later["z_ref_m"]


def test_both_shots_ramp_the_z_reference_over_20_ms():
    from pathlib import Path
    from cedes.config import Config
    from cedes.startup.replay import phase_config
    root = Path(__file__).resolve().parents[1]
    for shot in ("14794", "14795"):
        cfg = Config.load(root / f"configs/{shot}.yaml")
        assert cfg.get("rampup", "rampdown", "vs_pid", "z_ref", "ramp_ms") == 20
        stepped = phase_config(cfg, "rampdown")
        assert stepped.get("vs_pid", "z_ref", "ramp_ms") == 20


def test_vs_hold_window_matches_newton_outside_and_constrains_z(flat_bundle):
    import copy
    import numpy as np
    from cedes.config import Config
    from cedes.coupling.step import _vs_mode, advance

    cfg, state, b = flat_bundle
    base = dict(kp=1.0, deadband_m=0.0, implicit="hold", hold_ms=[1200, 2000])
    assert _vs_mode({**base, "implicit": "newton"}, cfg, 1300.0) == "newton"
    assert _vs_mode(base, cfg, 1199.0) == "newton"
    assert _vs_mode(base, cfg, 1300.0) == "hold"

    def with_vs(extra):
        raw = copy.deepcopy(cfg.raw)
        raw["vs_pid"] = {**raw.get("vs_pid", {}), **extra}
        return Config(raw=raw, root=cfg.root)

    outside = with_vs({"implicit": "hold", "hold_ms": [9000.0, 9100.0]})
    newton = with_vs({"implicit": "newton"})
    s_out, r_out = advance(state, b["tables"], b["solver"], b["exp"], b["ts"], outside, b["R_phys"], 1.0)
    s_new, r_new = advance(state, b["tables"], b["solver"], b["exp"], b["ts"], newton, b["R_phys"], 1.0)
    assert np.array_equal(s_out.psi_pl, s_new.psi_pl)
    assert np.array_equal(s_out.I_e, s_new.I_e)
    assert r_out.v_vs == r_new.v_vs and r_out.vs_hold is False

    from cedes.coupling.step import _frozen_map, _prepare, _solve_frozen
    z_ref = float(state.Z_A)
    held_cfg = with_vs({
        "implicit": "hold", "hold_ms": [0.0, 1.0e9], "z_ref_m": z_ref, "deadband_m": 0.0,
    })
    ctx = _prepare(state, b["tables"], b["solver"], b["exp"], b["ts"], held_cfg, b["R_phys"], 1.0)
    assert ctx.vs_mode == "hold"
    pre = _frozen_map(ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                      np.asarray(state.s_ff), np.asarray(state.ffprime))
    ev = _solve_frozen(ctx, state, pre, None, False, None)
    assert abs(float(ev["out"].Z_A) - z_ref) < 1.0e-6
    kicked = with_vs({
        "implicit": "newton", "kp": 0.0, "ki": 0.0, "kd": 0.0, "deadband_m": 0.0,
        "kick_v": float(ev["out"].v_vs), "z_ref_m": z_ref,
    })
    ctx_k = _prepare(state, b["tables"], b["solver"], b["exp"], b["ts"], kicked, b["R_phys"], 1.0)
    ev_k = _solve_frozen(ctx_k, state, pre, None, False, None)
    den = np.maximum(np.maximum(np.abs(ev["I_new"]), np.abs(ev_k["I_new"])), 1.0)
    assert np.max(np.abs(ev["I_new"] - ev_k["I_new"]) / den) < 1.0e-6


def test_predictive_mode_refuses_an_experimental_z_reference():
    from cedes.config import Config
    from cedes.coupling.step import _prepare

    class _S:
        t_ms = 1300.0
        sign_ip = 1.0
        ip = 1.0e5
        I_e = None

    cfg = Config(raw={
        "mode": "predictive",
        "vs_pid": {"z_ref": {"source": "experiment", "from_ms": 1200}},
    }, root=".")
    with pytest.raises(ValueError, match="Z_EXP"):
        _prepare(_S(), None, None, None, None, cfg, None, 1.0)


def test_traced_law_matches_vs_voltage():
    import jax.numpy as jnp
    from cedes.control.vs_pid import command, law
    for st, cfg, t, z in _random_cases():
        v_ref, _ = vs_voltage(st, z, t, 1.0, cfg)
        v = float(command(jnp.asarray(z), jnp.asarray(law(st, t, 1.0, cfg))))
        assert abs(v - v_ref) <= 1e-9 * max(1.0, abs(v_ref))
