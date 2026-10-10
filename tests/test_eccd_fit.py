"""ECCD-form Ip fit: uniform current density over the cross-section, fitted amplitude."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.ip_fit import (
    area_fraction, fit_spec, poloidal_area, uniform_enclosed, uniform_source,
)
from cedes.transport.ni_current import NIParams


def _circle(n=65, R0=0.8, a=0.4, kappa=1.6):
    rho = np.linspace(0.0, 1.0, n)
    S = np.pi * kappa * (a * rho) ** 2
    R_geo = np.full(n, R0)
    return rho, 2.0 * np.pi * R_geo * S, R_geo, S


def test_area_fraction_is_rho_squared_for_similar_ellipses():
    rho, V, R, _ = _circle()
    assert np.allclose(area_fraction(V, R), rho ** 2)
    assert poloidal_area(V, R) == pytest.approx(np.pi * 1.6 * 0.16)


def test_uniform_profile_conserves_current():
    rho, V, R, S = _circle()
    F = np.linspace(0.6, 0.55, rho.size)
    I = 4.0e4
    enc = uniform_enclosed(rho, V, R, I)
    assert enc[0] == 0.0 and enc[-1] == pytest.approx(I)
    s = uniform_source(rho, F, V, R, I)
    assert float(np.sum(s * F)) == pytest.approx(I)
    # current density ΔI/ΔS is the same on every control volume
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    dS = np.diff(np.interp(edges, rho, S))
    j = s * F / dS
    assert np.allclose(j, I / S[-1], rtol=1e-6)


def test_gaussian_deposition_conserves_and_peaks():
    rho, V, R, S = _circle()
    F = np.full(rho.size, 0.6)
    I = 5.0e4
    enc = uniform_enclosed(rho, V, R, I, 0.25, 0.1)
    assert enc[0] == 0.0 and enc[-1] == pytest.approx(I)
    s = uniform_source(rho, F, V, R, I, 0.25, 0.1)
    assert float(np.sum(s * F)) == pytest.approx(I)
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    j = s * F / np.diff(np.interp(edges, rho, S))
    assert abs(rho[int(np.argmax(j))] - 0.25) < 0.03
    # half the current inside ρ ≈ 0.25 + small shift from the area weight
    assert 0.2 < float(np.interp(0.5 * I, enc, rho)) < 0.35


def test_fit_spec_eccd_profile_keys():
    cfg = Config(raw={"ip_fit": {"scalar": "eccd", "profile": "gaussian", "rho_dep": 0.2, "width": 0.12}},
                 root=Path("."))
    sp = fit_spec(cfg, 600.0)
    assert sp.profile == "gaussian" and sp.rho0 == 0.2 and sp.width == 0.12
    assert fit_spec(Config(raw={"ip_fit": {"scalar": "eccd"}}, root=Path(".")), 600.0).profile == "uniform"


def test_fit_spec_eccd_defaults():
    cfg = Config(raw={"ip_fit": {"scalar": "eccd", "tau_ms": 5}}, root=Path("."))
    sp = fit_spec(cfg, 600.0)
    assert sp.scalar == "eccd" and sp.lo == 0.0 and sp.hi == 1.0 and sp.x_init == 0.0
    assert sp.sigma_base == 1.0


def test_ecrh_gate():
    from types import SimpleNamespace
    from cedes.coupling.step import _ecrh_on
    t = np.arange(0.0, 100.0, 1.0)
    uk = np.zeros((t.size, 4))
    ua = np.zeros((t.size, 4))
    uk[20:60, 3] = 50.0
    ua[20:60, 3] = 20.0
    e = SimpleNamespace(t_ms=t, ecrh_uk=uk, ecrh_ua=ua)
    assert _ecrh_on(e, 30.0, (0, 3)) and not _ecrh_on(e, 70.0, (0, 3)) and not _ecrh_on(e, 30.0, (0,))


def test_ts_drop_window_bridges_linearly(tmp_path):
    from cedes.transport.ts import load_ts, sample_ts
    rows = ["shot,R_mm,z_mm,time_s,t_dina_ms,Te_keV,ne_1e19m3"]
    for t, te in ((500, 0.1), (520, 0.1), (540, 0.11), (560, 0.12), (580, 0.7), (600, 0.8)):
        rows.append(f"1,800,-20,0,{t},{te},0.3")
    p = tmp_path / "ts.csv"
    p.write_text("\n".join(rows) + "\n")
    s = load_ts(str(p), 1, [530, 570])
    assert np.isnan(s.Te_eV[2]) and np.all(np.isfinite(s.ne))
    assert sample_ts(s, 550.0)["Te_eV"] == pytest.approx(400.0, rel=0.05)
    assert sample_ts(load_ts(str(p), 1), 550.0)["Te_eV"] < 200.0


def test_ni_params_apply_flag():
    assert NIParams.from_cfg({"apply": False}).apply is False
    assert NIParams.from_cfg({}).apply is True


def test_fit_scalar_of_config():
    from cedes.startup.rampup import _fit_scalar
    assert _fit_scalar(Config(raw={"ip_fit": {"scalar": "eccd"}}, root=Path("."))) == "eccd"
    assert _fit_scalar(Config(raw={"ip_fit": "off"}, root=Path("."))) == "off"
