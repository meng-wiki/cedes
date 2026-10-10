"""Thomson profile families: recovery of a known shape, the criteria, and the CEDES table."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.transport import ts_profile as tp
from cedes.transport.ts_fit import peaked, table


def _sample(family, p, n=12, sig=0.02):
    rng = np.random.default_rng(0)
    rho = np.linspace(0.05, 0.7, n)
    y = tp.evaluate(family, rho, p)
    return rho, y, np.full(n, sig * max(float(np.max(y)), 1e-6))


def test_power_fit_recovers_a_peaked_profile():
    truth = [0.8, 0.05, 2.5, 1.6]
    x, y, s = _sample("power", truth)
    f = tp.fit("power", x, y, s)
    assert f.chi2_red < 1e-6
    assert tp.evaluate("power", [0.0, 0.4, 1.0], f.p) == pytest.approx(
        tp.evaluate("power", [0.0, 0.4, 1.0], truth), rel=1e-3, abs=1e-4)


def test_polynomial_is_even_and_flat_on_axis():
    x, y, s = _sample("power", [0.8, 0.05, 2.5, 1.6])
    f = tp.fit("poly6", x, y, s, prior=([1.0], [0.02], [0.03]))
    rho = np.linspace(0.0, 1.0, 21)
    prof = tp.evaluate("poly6", rho, f.p)
    assert np.all(prof >= -1e-8)
    assert tp.derivative("poly6", [0.0], f.p)[0] == pytest.approx(0.0, abs=1e-8)


def test_mtanh_fit_is_finite_and_nonnegative():
    x, y, s = _sample("power", [0.8, 0.05, 2.5, 1.6])
    f = tp.fit("mtanh", x, y, s, prior=([1.0], [0.02], [0.03]))
    prof = tp.evaluate("mtanh", np.linspace(0, 1, 41), f.p)
    assert np.all(np.isfinite(prof)) and np.all(prof >= -1e-8)


def test_hollow_profile_is_excluded_and_profiles_are_interpolated(tmp_path):
    def row(t, q, p, y):
        return {"t_ms": t, "q": q, "fits": {"power": {"p": p}},
                "rho": [0.1, 0.2, 0.3], "y": y, "ok": [True, True, True]}

    rows = []
    for t, p, y in ((500.0, [0.05, 0.30, 2.0, 8.0], [0.2, 0.25, 0.3]),
                    (600.0, [0.80, 0.04, 2.4, 1.5], [0.7, 0.6, 0.5]),
                    (800.0, [0.60, 0.03, 2.2, 1.4], [0.55, 0.5, 0.4])):
        rows.append(row(t, "te", p, y))
        rows.append(row(t, "ne", [0.4, 0.1, 2.0, 2.0], [0.35, 0.3, 0.25]))
    assert not peaked(rows[0], "power")
    df = table(rows, "power", "power", smooth=1)
    assert list(df.t_ms) == [500.0, 600.0, 800.0]
    assert df.te_p0.iloc[0] == pytest.approx(df.te_p1.iloc[0])
    assert df.te_p0.iloc[0] == pytest.approx(float(np.median([0.2, 0.25, 0.3])))
    path = tmp_path / "ts_fit_1.csv"
    df.to_csv(path, index=False)
    tab = tp.load_table(str(path))
    te, _, ne, _ = tab.profiles(np.array([0.0]), 700.0)
    te600, _, _, _ = tab.profiles(np.array([0.0]), 600.0)
    te800, _, _, _ = tab.profiles(np.array([0.0]), 800.0)
    assert te[0] == pytest.approx(0.5 * (te600[0] + te800[0]))
    assert te[0] > 100.0 and ne[0] > 1.0e18


def test_profile_mode_rejects_unknown_values():
    from cedes.config import Config
    from cedes.coupling.step import ts_profile_table
    cfg = Config(raw={"transport": {"profiles": "other"}}, root=".")
    with pytest.raises(ValueError):
        ts_profile_table(cfg)
    assert ts_profile_table(Config(raw={}, root=".")) is None
