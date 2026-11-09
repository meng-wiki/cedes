"""Plasma current follows the upstream table only when asked. The default is the circuit."""

import inspect

import numpy as np

from cedes.dina import a_dina
from cedes.dina.a_dina import _upstream_tpl_A
from cedes.dina.circuit import flux_residual, step_prescribed_ip


def test_ip_schedule_defaults_to_circuit(monkeypatch):
    seen = {}

    def fake_run(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main(["--end", "0"])
    assert seen["kwargs"]["ip_schedule"] == "circuit"


def test_ip_schedule_upstream_flag(monkeypatch):
    seen = {}

    def fake_run(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main(["--end", "0", "--ip-schedule", "upstream"])
    assert seen["kwargs"]["ip_schedule"] == "upstream"


def test_upstream_tpl_table():
    assert _upstream_tpl_A(1.098) is None
    assert _upstream_tpl_A(1.1000000000000001) == 1000.0
    assert _upstream_tpl_A(1.102) == 3000.0
    assert _upstream_tpl_A(1.1980000000000002) == 99000.0
    assert _upstream_tpl_A(1.2000000000000002) == 101000.0
    assert _upstream_tpl_A(1.2020000000000002) == 101000.0
    assert _upstream_tpl_A(1.2040000000000002) is None
    assert _upstream_tpl_A(1.101) is None


def test_step_prescribed_ip_holds_current_and_conductor_residual():
    rng = np.random.default_rng(0)
    n = 5
    draw = rng.normal(size=(n, n))
    M = draw.T @ draw + np.eye(n)
    resistance = rng.random(n) + 0.1
    voltage = rng.normal(size=n)
    mutual = rng.normal(size=n)
    psi_c_old = rng.normal(size=n)
    current = rng.normal(size=n)
    ip_given = 101000.0
    _i_new, ip_new, _psi_c, _psi_p = step_prescribed_ip(
        M, resistance, current, voltage, 2.0e-3, mutual, 1.0e-5, ip_given, psi_c_old,
    )
    assert ip_new == ip_given
    resid_c, _resid_p = flux_residual(
        M, resistance, _i_new, voltage, 2.0e-3, mutual, 1.0e-5, 1.0e-6,
        ip_new, 0.0, psi_c_old, 0.0,
    )
    assert float(np.max(np.abs(resid_c))) <= 1.0e-9 * float(np.max(np.abs(psi_c_old)))


def test_upstream_seed_none_without_boundary():
    # (e) found is None returns before em, I, trial, or jg are used.
    assert a_dina._upstream_seed(None, None, None, None, None) is None


def test_switch_parameter_defaults_false():
    # (f) the 1.200 s handover keeps eps fixed only when the caller sets switch.
    for fn in (a_dina._one_equil, a_dina.equil_step):
        param = inspect.signature(fn).parameters["switch"]
        assert param.default is False
