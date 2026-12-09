"""S6: synthetic-Ip target, switch-2 blend of the step settings, and the 800 ms acceptance table."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cedes.startup import rampup as ru


def test_blend_config_numeric_and_switching_leaves():
    a = {"solver": {"lam_tol": 0.5, "outer_max_iter": 16, "ip_range_kA": [5, 800], "mode": "x"},
         "only_a": 1, "flag": True}
    b = {"solver": {"lam_tol": 0.2, "outer_max_iter": 8, "ip_range_kA": [50, 800], "mode": "y"},
         "only_b": 2, "flag": False}
    assert ru.blend_config(a, b, 0.0) == a
    assert ru.blend_config(a, b, 1.0)["solver"] == b["solver"]
    h = ru.blend_config(a, b, 0.25)
    assert h["solver"]["lam_tol"] == pytest.approx(0.425)
    assert h["solver"]["outer_max_iter"] == 14 and isinstance(h["solver"]["outer_max_iter"], int)
    assert h["solver"]["ip_range_kA"] == [16, 800]
    assert h["solver"]["mode"] == "x" and h["flag"] is True and "only_a" in h and "only_b" not in h
    h = ru.blend_config(a, b, 0.75)
    assert h["solver"]["mode"] == "y" and h["flag"] is False and "only_b" in h and "only_a" not in h
    assert a["solver"]["lam_tol"] == 0.5


class _Exp:
    def __init__(self):
        self.t_ms = np.array([0.0, 1000.0])
        self.Ip = np.array([0.0, 1e6])
        self.Z = np.array([0.1, 0.1])

    def scalar(self, name, t_ms):
        return float(np.interp(t_ms, self.t_ms, getattr(self, name)))


def test_plasma_ip_target_offsets_only_ip():
    e = _Exp()
    w = ru.PlasmaIpTarget(e)
    w.offset = 2e4
    assert w.scalar("Ip", 500.0) == pytest.approx(5e5 - 2e4)
    assert w.scalar("Z", 500.0) == pytest.approx(0.1)
    assert w.t_ms is e.t_ms


def test_acceptance_table():
    t = np.arange(700.0, 812.0, 0.5)
    e = SimpleNamespace(t_ms=t, Ip=5e5 + 1.5e4 * np.sin(2 * np.pi * t / 20.0))
    te = np.array([780.0, 790.0, 800.0, 810.0])
    efit = {"t_ms": te, "R_in": np.full(4, 0.27), "R_out": np.full(4, 1.30), "kappa": np.full(4, 1.6)}
    df = pd.DataFrame({"t_ms": t, "Ip_synth": np.full_like(t, 5.1e5), "Ip": np.full_like(t, 5.0e5),
                       "R_in": np.full_like(t, 0.30), "R_out": np.full_like(t, 1.27), "kappa": np.full_like(t, 1.5)})
    a = ru.acceptance(df, e, efit)
    # the 20 ms average removes the ±3 % oscillation
    assert a["ip_exp_avg_A"] == pytest.approx(5e5, rel=1e-3)
    assert a["ip_rel_avg"] == pytest.approx(0.02, abs=1e-3)
    s800 = next(r for r in a["shape"] if r["t_ms"] == 800.0)
    assert s800["dRmin"] == pytest.approx(0.03) and s800["dRmax"] == pytest.approx(-0.03)
    assert a["pass"] == {"ip": True, "rmin": True, "rmax": True, "all": True}
    df["R_out"] = 1.24
    assert not ru.acceptance(df, e, efit)["pass"]["rmax"]
    assert np.isnan(ru.acceptance(df, e, {"t_ms": te + 100.0, "R_in": efit["R_in"], "R_out": efit["R_out"],
                                          "kappa": efit["kappa"]})["shape"][1]["efit_Rmin"])


def test_inner_fix_replaces_collapsed_surfaces_only():
    import jax.numpy as jnp
    from cedes.equilibrium.surfaces import _inner_fix
    s = jnp.linspace(0.0, 1.0, 65)
    good = {"q": 1.0 + 0 * s, "inv_r2": 2.0 + 0 * s, "B2": 0.3 + 0 * s, "A": 5.0 + 0 * s, "V": 3.0 * s ** 2,
            "D": 0.5 * s ** 2, "G": 0.2 * s ** 2, "Bp2": 0.01 * s ** 2, "L": 2.5 * s, "eps": 0.6 * s,
            "f_t": 0.9 * jnp.sqrt(s), "R_in": 0.8 - 0.5 * s, "R_out": 0.8 + 0.5 * s}
    out = _inner_fix(good, s, 0.8)
    for k in good:
        assert np.array_equal(np.asarray(out[k]), np.asarray(good[k]))
    bad = dict(good)
    for k in ("q", "L", "A", "D"):
        bad[k] = good[k].at[1:3].set(1e-11)
    out = _inner_fix(bad, s, 0.8)
    for k in good:
        assert np.allclose(np.asarray(out[k])[1:], np.asarray(good[k])[1:], rtol=1e-12, atol=1e-14), k


def test_step_adaptive_halves_then_rescues(monkeypatch):
    from cedes.config import Config
    from cedes.coupling.step import StepError
    calls = []

    def fake_advance(state, tj, solver, exp, ts, scfg, R_phys, dt):
        acc = scfg.get("solver", "outer_accept", default=0.03)
        calls.append((dt, acc))
        if acc < 0.05:
            raise StepError("outer iteration did not converge (residual 6e-02)")
        return state, SimpleNamespace(t_ms=dt)

    monkeypatch.setattr(ru, "advance", fake_advance)
    ctx = {"tj": None, "solver": None, "experiment": None, "ts": None, "R_phys": None}
    cfg = Config(raw={"solver": {"outer_accept": 0.03}}, root=Path("."))
    with pytest.raises(StepError, match="dt=0.250"):
        ru.step_adaptive("s", ctx, cfg, 1.0, 0.25)
    assert [c[0] for c in calls] == [1.0, 0.5, 0.25]
    calls.clear()
    st, recs, halved, kind = ru.step_adaptive("s", ctx, cfg, 1.0, 0.25, rescue_accept=0.1)
    assert halved == "rescued" and kind == "relaxed" and recs[0].t_ms == 0.25
    assert calls[-1] == (0.25, 0.1) and cfg.get("solver", "outer_accept") == 0.03
    calls.clear()
    with pytest.raises(StepError, match="dt=0.250"):
        ru.step_adaptive("s", ctx, cfg, 0.499, 0.25)
    assert [c[0] for c in calls] == [0.499, 0.25]


def test_rescue_hold_runs_after_picard_and_before_the_relaxed_accept(monkeypatch):
    from cedes.config import Config
    from cedes.coupling.step import StepError
    calls = []

    def fake_advance(state, tj, solver, exp, ts, scfg, R_phys, dt):
        hold = str(scfg.get("solver", "rescue_hold", default="") or "")
        calls.append((dt, hold))
        if hold != "zref":
            raise StepError("outer iteration did not converge (residual 6e-02)")
        return state, SimpleNamespace(t_ms=dt)

    monkeypatch.setattr(ru, "advance", fake_advance)
    ctx = {"tj": None, "solver": None, "experiment": None, "ts": None, "R_phys": None}
    cfg = Config(raw={"solver": {"outer_accept": 0.03}}, root=Path("."))
    st, recs, halved, kind = ru.step_adaptive(
        "s", ctx, cfg, 1.0, 0.25, rescue_accept=0.1, rescue_hold="zref")
    assert halved == "rescued" and kind == "zref" and recs[0].t_ms == 0.25
    assert calls == [(1.0, ""), (0.5, ""), (0.25, ""), (0.25, ""), (0.25, "zref")]
    assert cfg.get("solver", "outer_accept") == 0.03


def test_reference_at_window_average():
    from cedes.startup.report import reference_at
    t = np.arange(780.0, 821.0, 1.0)
    df = pd.DataFrame({"t_ms": t, "ip_sim_kA": 480.0 + 10.0 * np.sin(2 * np.pi * t / 20.0),
                       "rmin_sim_m": np.full_like(t, 0.274), "rmax_sim_m": np.linspace(1.2, 1.3, t.size)})
    d = reference_at(df, 800.0)
    assert d["ip_avg_A"] == pytest.approx(4.8e5, rel=2e-3)
    assert d["rmin_m"] == pytest.approx(0.274) and d["rmax_m"] == pytest.approx(1.25)
