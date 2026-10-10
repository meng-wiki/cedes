"""Ip fitter: configuration, closed loop on a toy circuit, and the NI source."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from cedes.cde.solver import linear_response
from cedes.config import Config
from cedes.coupling.ip_fit import (
    FitState, enclosed_ni, fit_spec, fit_update, gaussian_source, is_off, relative_error,
)


def _cfg(ip_fit, te_shape="ohmic"):
    return Config(raw={"ip_fit": ip_fit, "transport": {"te_shape": te_shape, "chi_shape_c": 0.5}},
                  root=".")


def test_off_switches():
    for v in (None, False, "off", "OFF", {"scalar": "off"}, {"scalar": False}):
        assert is_off(v)
        assert fit_spec(_cfg(v), 800.0) is None
    assert not is_off({"scalar": "sigma_corr"})


def test_spec_defaults_and_errors():
    s = fit_spec(_cfg({"scalar": "chi_shape"}), 800.0)
    assert s.scalar == "chi_shape" and s.sign < 0 and s.x_init == 0.5
    assert fit_spec(_cfg({}), 800.0).scalar == "chi_shape"
    with pytest.raises(ValueError):
        fit_spec(_cfg({"scalar": "zeff"}), 800.0)
    with pytest.raises(ValueError):
        fit_spec(_cfg({"scalar": "chi_shape"}, te_shape="analytic"), 800.0)


@pytest.mark.parametrize("scalar", ["chi_shape", "sigma_corr", "i_ni"])
def test_closed_loop_on_lr_circuit(scalar):
    """L dI/dt = V - R I with dI/dt sensitive to x; Ip must settle on a drifting target."""
    spec = fit_spec(_cfg({"scalar": scalar, "tau_ms": 15.0, "min": -5.0, "max": 5.0}), 0.0)
    S = {"chi_shape": 2.0, "sigma_corr": 7.0, "i_ni": 2.0}[scalar]
    ip, st, dt = 5.0e5, None, 1.0
    x_star = spec.x_init + 0.2 * (1.0 if spec.sign > 0 else -1.0)
    errs = []
    for k in range(400):
        target = 5.0e5 * (1.0 + 0.02 * k / 400)
        st = fit_update(spec, st, relative_error(target, ip, 1.0), dt)
        # x above x_star raises Ip when sign > 0.
        rate = spec.sign * S * (st.x - x_star) + 0.02 / 0.4  # drift of the target, 1/s
        ip = ip * (1.0 + rate * dt * 1e-3)
        errs.append(abs(target - ip) / target)
    assert max(errs[-100:]) < 2e-3
    assert max(errs) < 0.05


def test_update_respects_rate_and_bounds():
    spec = fit_spec(_cfg({"scalar": "sigma_corr", "rate_per_ms": 0.01, "max": 1.05}), 0.0)
    st = FitState(1.0, 0.0)
    for _ in range(20):
        new = fit_update(spec, st, 0.5, 1.0)
        assert new.x - st.x <= 0.01 + 1e-15
        st = new
    assert st.x == 1.05


def test_gaussian_source_totals():
    rho = np.linspace(0.0, 1.0, 65)
    F = np.full_like(rho, -0.9)
    s = gaussian_source(rho, F, 2.0e4, 0.3, 0.15)
    assert abs(np.sum(s * F) - 2.0e4) < 1e-6
    assert abs(enclosed_ni(rho, 2.0e4, 0.3, 0.15)[-1] - 2.0e4) < 1e-6
    assert np.argmax(np.abs(s)) == int(round(0.3 * 64))


def test_ni_source_raises_current_at_fixed_edge_flux():
    n = 65
    rho = jnp.linspace(0.0, 1.0, n)
    C = 1.0e3 * rho
    K_half = 0.5 * (rho[1:] + rho[:-1])
    u_old = jnp.zeros(n)
    F_edge = 1.0
    src = jnp.asarray(gaussian_source(np.asarray(rho), np.ones(n), 1.0, 0.3, 0.15))
    a0, a1, *_ = linear_response(C, K_half, F_edge, rho, u_old, 1e-3, 0.0, jnp.zeros(n))
    b0, b1, *_ = linear_response(C, K_half, F_edge, rho, u_old, 1e-3, 0.0, src)
    assert float(b1) == pytest.approx(float(a1))
    assert float(b0 - a0) > 0.0
