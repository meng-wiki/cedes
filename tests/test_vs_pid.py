"""Vertical-stability voltage law."""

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


def test_deadband():
    v, _ = vs_voltage(PidState(), Z_A=0.0004, t_ms=800.0, dt_ms=1.0, cfg=CFG)
    assert v == 0.0
