"""Vertical-stability voltage law."""

import pytest

from cedes.control.vs_pid import PidState, vs_voltage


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


def test_traced_law_matches_vs_voltage():
    import jax.numpy as jnp
    from cedes.control.vs_pid import command, law
    for st, cfg, t, z in _random_cases():
        v_ref, _ = vs_voltage(st, z, t, 1.0, cfg)
        v = float(command(jnp.asarray(z), jnp.asarray(law(st, t, 1.0, cfg))))
        assert abs(v - v_ref) <= 1e-9 * max(1.0, abs(v_ref))
