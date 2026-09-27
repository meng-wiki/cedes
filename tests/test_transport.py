"""TS smoothing, core anchor and checkpoint shape fit."""

from __future__ import annotations

import numpy as np

from cedes.transport.prescribed import anchor_core, fit_te_shape, pressure_factor
from cedes.transport.ts import TSSeries, kernel_regress, sample_ts


def test_kernel_exact_on_line():
    t = np.linspace(0.0, 40.0, 21)
    y = 3.0 + 0.2 * t
    val, _ = kernel_regress(t, y, 20.0, tau_ms=12.0, eps=0.1)
    assert abs(val - (3.0 + 0.2 * 20.0)) < 1e-8


def test_kernel_exact_on_constant():
    t = np.linspace(0.0, 30.0, 16)
    val, _ = kernel_regress(t, np.full_like(t, 5.0), 12.0, 12.0, 0.1)
    assert abs(val - 5.0) < 1e-10


def test_anchor_roundtrip():
    te0 = anchor_core(400.0, 20.0, 0.2, 2.0, 1.5)
    frac = (1.0 - 0.2 ** 2.0) ** 1.5
    back = 20.0 + (te0 - 20.0) * frac
    assert abs(back - 400.0) < 1e-8


def test_shape_fit_residual():
    rho = np.linspace(0.0, 1.0, 65)
    te = 20.0 + (800.0 - 20.0) * np.maximum(1.0 - rho ** 2.0, 0.0) ** 1.5
    ne = 0.4 + 0.6 * np.maximum(1.0 - rho ** 2.0, 0.0)
    p = ne * te
    alpha, beta, resid = fit_te_shape(rho, p, ne, 20.0, 800.0)
    assert resid <= 0.05
    assert 1.0 <= alpha <= 6.0 and 1.0 <= beta <= 4.0


def test_sample_modes():
    series = TSSeries(t_ms=np.array([0.0, 10.0, 20.0]), Te_eV=np.array([1.0, 2.0, 3.0]),
                      ne=np.array([4.0, 4.0, 4.0]))
    lin = sample_ts(series, 10.0, mode="linear")
    hold = sample_ts(series, 12.0, mode="hold")
    assert abs(lin["Te_eV"] - 2.0) < 1e-12
    assert hold["Te_eV"] in (1.0, 2.0, 3.0)


def test_sigma_scale_table_is_linear():
    from pathlib import Path
    from cedes.config import Config
    cfg = Config.load(Path(__file__).resolve().parents[1] / "configs" / "14795.yaml")
    table = np.asarray(cfg.get("transport", "sigma_scale"), dtype=np.float64)
    for t_ms in (table[0, 0] - 10.0, *table[:, 0], 0.5 * (table[0, 0] + table[-1, 0]), table[-1, 0] + 10.0):
        assert cfg.at("transport", "sigma_scale", t_ms=float(t_ms)) == float(np.interp(t_ms, table[:, 0], table[:, 1]))


def test_dilution_fractions():
    # ni/ne = (Z - Zeff)/(Z - 1), nz/ne = (Zeff - 1)/(Z (Z - 1))
    factor = pressure_factor(0.6, 2.5, 5.0)
    ni = (5.0 - 2.5) / (5.0 - 1.0)
    nz = (2.5 - 1.0) / (5.0 * 4.0)
    assert abs(ni - 0.625) < 1e-12
    assert abs(nz - 0.075) < 1e-12
    assert abs(factor - (1.0 + 0.6 * (ni + nz))) < 1e-12
