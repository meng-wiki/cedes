"""Save and load a discharge state."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.control.vs_pid import PidState
from cedes.coupling.state import State


def _state():
    z = np.zeros(4)
    return State(
        t_ms=801.0, psi_pl=np.ones((3, 3)), psi_pl_prev=np.full((3, 3), 2.0),
        I_e=np.arange(5.0), Iy=np.arange(4.0), Iy_prev=np.arange(4.0) + 1.0,
        lam=1.01, u=np.linspace(0.0, 1.0, 5), Phi_b=0.2,
        s_ff=np.linspace(0.0, 1.0, 5), ffprime=np.ones(5),
        s_ck=np.linspace(0.0, 1.0, 4), pprime_ck=np.ones(4),
        pid=PidState(0.1, -0.002, 0.0, 3.0, False),
        alpha_te=2.0, beta_te=1.5, te0=700.0, ne0=1e19, r0=1.2, t0_ms=800.0,
        R_A=0.84, Z_A=-0.007, psi_A=0.07, psi_B=0.01, sign_ip=1.0, F_edge=0.6,
        ip=4.8e5, yaml_text="shot: 1", table_hash="abc",
        ip_bc_delta=1.5e-3, lim_idx=4, lim_ok=np.array([True, False, True]),
        saw_until_ms=810.0, t_cq_ms=1416.5,
    )


def test_roundtrip(tmp_path):
    src = _state()
    src.save(tmp_path)
    got = State.load(tmp_path)
    for name in ("psi_pl", "psi_pl_prev", "I_e", "Iy", "Iy_prev", "u", "ffprime", "pprime_ck"):
        a, b = getattr(src, name), getattr(got, name)
        assert np.max(np.abs(a - b)) <= 1e-12 * max(1.0, np.max(np.abs(a)))
    assert abs(got.t_ms - src.t_ms) < 1e-12
    assert abs(got.lam - src.lam) < 1e-12
    assert abs(got.pid.voltage - 3.0) < 1e-12
    assert got.table_hash == "abc"
    assert got.ip_bc_delta == pytest.approx(1.5e-3)
    assert got.lim_idx == 4 and got.lim_ok.tolist() == [True, False, True]
    assert got.saw_until_ms == pytest.approx(810.0)
    assert got.t_cq_ms == pytest.approx(1416.5)


def test_fit_scalar_roundtrip_and_legacy_default(tmp_path):
    src = _state()
    src.fit_scalar = "eccd"
    src.save(tmp_path / "new")
    assert State.load(tmp_path / "new").fit_scalar == "eccd"
    path = src.save(tmp_path / "old")
    z = np.load(path)
    kept = {k: z[k] for k in z.files if k != "fit_scalar"}
    z.close()
    np.savez(path, **kept)
    assert State.load(path.parent).fit_scalar == "sigma_corr"


def test_ff_ck_roundtrip_and_legacy_checkpoint(tmp_path):
    src = _state()
    src.ff_ck = np.linspace(0.2, -0.1, 65)
    src.t_handover_ms = 520.0
    src.save(tmp_path / "new")
    got = State.load(tmp_path / "new")
    assert np.allclose(got.ff_ck, src.ff_ck)
    assert got.t_handover_ms == pytest.approx(520.0)
    path = src.save(tmp_path / "old")
    z = np.load(path)
    kept = {k: z[k] for k in z.files if k not in ("ff_ck", "t_handover_ms")}
    z.close()
    np.savez(path, **kept)
    old = State.load(path.parent)
    assert old.ff_ck is None and np.isnan(old.t_handover_ms)


def test_ip_target_filter_roundtrip_and_legacy_checkpoint(tmp_path):
    src = _state()
    src.ip_tgt = 5.6e4
    src.ip_tgt_dot = -1.2e3
    src.save(tmp_path / "new")
    got = State.load(tmp_path / "new")
    assert got.ip_tgt == pytest.approx(5.6e4)
    assert got.ip_tgt_dot == pytest.approx(-1.2e3)
    path = src.save(tmp_path / "old")
    z = np.load(path)
    kept = {k: z[k] for k in z.files if k not in ("ip_tgt", "ip_tgt_dot")}
    z.close()
    np.savez(path, **kept)
    old = State.load(path.parent)
    assert np.isnan(old.ip_tgt) and np.isnan(old.ip_tgt_dot)


def test_prepare_restarts_when_the_fitted_scalar_changes():
    from types import SimpleNamespace
    from cedes.config import Config
    from cedes.coupling.ip_fit import fit_spec, fit_update
    from cedes.coupling.step import _previous_fit
    spec = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "init": 0.0}}, root="."), 600.0)
    old = SimpleNamespace(fit_scalar="sigma_corr", fit_x=2.4, fit_err=0.1)
    assert _previous_fit(old, spec) is None
    restarted = fit_update(spec, _previous_fit(old, spec), 0.0, 1.0)
    assert restarted.x == pytest.approx(0.0)
    same = SimpleNamespace(fit_scalar="eccd", fit_x=0.2, fit_err=0.0)
    assert _previous_fit(same, spec).x == pytest.approx(0.2)
