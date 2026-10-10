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


def test_fit_spec_eccd_defaults():
    cfg = Config(raw={"ip_fit": {"scalar": "eccd", "tau_ms": 5}}, root=Path("."))
    sp = fit_spec(cfg, 600.0)
    assert sp.scalar == "eccd" and sp.lo == 0.0 and sp.hi == 1.0 and sp.x_init == 0.0
    assert sp.sigma_base == 1.0


def test_ni_params_apply_flag():
    assert NIParams.from_cfg({"apply": False}).apply is False
    assert NIParams.from_cfg({}).apply is True
