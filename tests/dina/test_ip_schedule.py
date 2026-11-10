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


def test_switch_holds_conductor_currents(monkeypatch):
    import types

    step_calls = {"n": 0}
    first_I = {}
    received = []

    def step_prescribed_ip(M, resistance, I, V, dt, Mp, lp, ip, psi_c):
        step_calls["n"] += 1
        i_new = np.asarray(I, dtype=np.float64) + 1.0
        if "I" not in first_I:
            first_I["I"] = np.array(i_new, copy=True)
        return i_new, ip, None, None

    def step_with_plasma(*_args, **_kwargs):
        raise AssertionError("step_with_plasma is not used when ip_fixed is set")

    def flux_residual(*_args, **_kwargs):
        return np.zeros(4), 0.0

    def mutual_plasma(_em, _j, _Ip):
        return np.zeros(4)

    def core_mask(_em, psi, _psi_b, _Ra, _Za, _z_lo, _z_hi):
        return np.zeros(np.shape(psi), dtype=bool)

    def picard(stable_after):
        state = {"n": 0}

        def picard_update(em, I_cond, j_of_rho, rho, Ip, psi, psi_pl, geo, freeze, frac=False):
            state["n"] += 1
            received.append(np.array(I_cond, copy=True))
            if stable_after is None or state["n"] <= stable_after:
                value = float(state["n"])
            else:
                value = float(stable_after)
            if stable_after is None:
                out = np.zeros_like(psi_pl, dtype=np.float64)
                if state["n"] % 2:
                    out[0, 0] = 1.0
                else:
                    out[1, 1] = 1.0
            else:
                out = np.full_like(psi_pl, value, dtype=np.float64)
            return psi, out, geo, None

        picard_update.calls = state
        return picard_update

    monkeypatch.setattr(a_dina, "step_prescribed_ip", step_prescribed_ip)
    monkeypatch.setattr(a_dina, "step_with_plasma", step_with_plasma)
    monkeypatch.setattr(a_dina, "flux_residual", flux_residual)
    monkeypatch.setattr(a_dina, "mutual_plasma", mutual_plasma)
    monkeypatch.setattr(a_dina, "core_mask", core_mask)
    held = picard(5)
    monkeypatch.setattr(a_dina, "picard_update", held)

    def call(switch):
        em = types.SimpleNamespace(
            M=np.eye(4),
            R=np.array([6.0, 7.0]),
            Z=np.array([-0.5, 0.5]),
            inside=np.ones((2, 2), dtype=bool),
        )
        geo = types.SimpleNamespace(
            psi_b=0.0,
            R_axis=6.2,
            Z_axis=0.0,
            z_lo=-1.0,
            z_hi=1.0,
            lim_R=8.0,
            lim_Z=0.2,
            R_geo=6.2,
            a=1.0,
            j=np.zeros((2, 2)),
        )
        psi = np.zeros((2, 2))
        psi_pl = np.zeros((2, 2))
        return a_dina._one_equil(
            em, np.zeros(4), 0.0, np.zeros(4), np.ones(4), 2.0e-3,
            psi, psi_pl, geo, None, None, np.zeros(4), 0.0, 1.0, 0.0, 0.0, None,
            ip_fixed=1.0e5, switch=switch,
        )

    out = call(True)
    assert step_calls["n"] == 1
    assert received
    assert all(np.array_equal(item, received[0]) for item in received)
    assert np.array_equal(out[0], first_I["I"])
    assert np.array_equal(out[0], received[0])

    step_calls["n"] = 0
    first_I.clear()
    received.clear()
    monkeypatch.setattr(a_dina, "picard_update", picard(None))
    try:
        call(False)
    except RuntimeError as exc:
        assert "did not converge" in str(exc)
    else:
        raise AssertionError("switch=False must raise RuntimeError")
    assert step_calls["n"] == 50

    step_calls["n"] = 0
    first_I.clear()
    received.clear()
    moving = picard(10**9)
    monkeypatch.setattr(a_dina, "picard_update", moving)
    try:
        call(True)
    except RuntimeError as exc:
        assert "did not converge" in str(exc)
    else:
        raise AssertionError("unsettled switch must raise RuntimeError")
    assert moving.calls["n"] == 200
    assert step_calls["n"] == 1
