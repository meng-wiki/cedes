"""Numerics of the ramp-down items: Ip boundary, quench time, contact hysteresis, rescue continuity."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.step import (
    StepError,
    _ip_bc_setup,
    first_current_quench,
    ip_boundary,
    keep_previous_contact,
    rescue_continuous,
)


def test_ip_boundary_hard_and_held_gauge():
    a0, a1, delta = 1.0e5, -2.0e4, 3.0e-3
    # Outside the window the gauge is held and the current is a0 + a1 (u_b + δ).
    a0p, a1p, ub1, dnew = ip_boundary(a0, a1, -0.01, delta, None, 1.0)
    assert a0p == pytest.approx(a0 + a1 * delta)
    assert a1p == pytest.approx(a1)
    assert ub1 == pytest.approx(-0.01 + delta)
    assert dnew == pytest.approx(delta)
    # Hard boundary: 2D current is I_t, 1D edge carries I_t, δ is the gauge offset.
    it = 2.0e5
    u_b = -0.02
    a0p, a1p, ub1, dnew = ip_boundary(a0, a1, u_b, delta, it, 1.0)
    assert a0p == pytest.approx(it) and a1p == pytest.approx(0.0)
    assert ub1 == pytest.approx((it - a0) / a1)
    assert dnew == pytest.approx(ub1 - u_b)
    # Soft blend sits between the held gauge and the hard boundary.
    a0p, a1p, ub1, _ = ip_boundary(a0, a1, u_b, delta, it, 0.25)
    assert a0p == pytest.approx(0.75 * (a0 + a1 * delta) + 0.25 * it)
    assert a1p == pytest.approx(0.75 * a1)


def test_ip_bc_rejected_in_predictive_mode():
    cfg = Config(raw={
        "mode": "predictive",
        "ip_bc": {"end_ms": 620, "start_ms": 520},
    }, root=".")

    class _S:
        ip_bc_delta = 0.0

    with pytest.raises(ValueError, match="predictive"):
        _ip_bc_setup(cfg, None, _S(), 540.0, 1.0)


def test_ip_bc_window_smooths_and_freezes():
    t = np.linspace(500.0, 700.0, 401)
    ip = 1.0e5 + 2.0e3 * (t - 500.0)

    class Exp:
        def scalar(self, name, t_ms):
            assert name == "Ip"
            return float(np.interp(t_ms, t, ip))

    class St:
        ip_bc_delta = 0.01

    cfg = Config(raw={"mode": "interpretive", "ip_bc": {
        "start_ms": 520, "end_ms": 620, "smooth_ms": 0, "tau_ms": 0, "freeze_fit": True,
    }}, root=".")
    inside = _ip_bc_setup(cfg, Exp(), St(), 550.0, 1.0)
    assert inside["in_window"] and inside["freeze_fit"]
    assert inside["i_target"] == pytest.approx(abs(Exp().scalar("Ip", 550.0)))
    assert inside["w"] == pytest.approx(1.0) and inside["delta"] == pytest.approx(0.01)
    outside = _ip_bc_setup(cfg, Exp(), St(), 630.0, 1.0)
    assert not outside["in_window"] and outside["i_target"] is None and not outside["freeze_fit"]


def test_quench_looks_forward_past_a_spike():
    t = np.arange(1370.0, 1384.0, 0.5)
    ip = np.full(t.shape, 277.0e3)
    ip[t >= 1376.5] = 277.0e3
    # One sample spikes, then the current falls by more than 30 % within 2 ms.
    ip[np.isclose(t, 1376.5)] = 400.0e3
    ip[t >= 1378.0] = 100.0e3
    found = first_current_quench(t, ip, drop=0.30, window_ms=2.0)
    assert found is not None and found < 1378.0
    flat = np.full(t.shape, 277.0e3)
    assert first_current_quench(t, flat) is None


def test_contact_hysteresis_and_rescue_continuity():
    span = 0.1
    eps = 2.0e-3 * span
    assert keep_previous_contact(1, 4, 0.0, 0.5 * eps, span)
    assert not keep_previous_contact(1, 4, 0.0, 3.0 * eps, span)
    assert not keep_previous_contact(-1, 4, 0.0, 0.0, span)
    assert rescue_continuous(1.0e5, 1.004e5, 1.20, 1.205, 0.25)
    assert not rescue_continuous(1.0e5, 1.02e5, 1.20, 1.205, 0.25)
    assert not rescue_continuous(1.0e5, 1.001e5, 1.20, 1.22, 0.25)
    assert not rescue_continuous(5.57e4, 5.51e4, 1.194, 1.189, 0.25)
    assert not rescue_continuous(4.95e5, 5.60e5, 1.10, 1.10, 0.25)
    with pytest.raises(StepError):
        ip_boundary(1.0, 0.0, 0.0, 0.0, 10.0, 1.0)
