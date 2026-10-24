"""ECCD-form Ip fit: uniform current density over the cross-section, fitted amplitude."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.ip_fit import (
    FitState, area_fraction, fit_spec, fit_update, fitted_ni, poloidal_area, uniform_enclosed, uniform_source,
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
    assert sp.sigma_base == 1.0 and sp.profile == "uniform"


def test_eccd_refuses_a_negative_floor():
    raw = {"ip_fit": {"scalar": "eccd", "min": -0.1, "max": 1.0}}
    with pytest.raises(ValueError, match="min must be"):
        fit_spec(Config(raw=raw, root=Path(".")), 0.0)


def test_by_scalar_overrides_flat_limits():
    raw = {"ip_fit": {
        "scalar": "eccd", "min": 0.3, "max": 4.0, "rate_per_ms": 0.3, "tau_ms": 10,
        "by_scalar": {
            "eccd": {"tau_ms": 5, "rate_per_ms": 0.02, "min": 0.0, "max": 1.0},
            "sigma_corr": {"tau_ms": 5, "rate_per_ms": 0.3, "min": 0.3, "max": 4.0},
        },
    }}
    sp = fit_spec(Config(raw=raw, root=Path(".")), 0.0)
    assert sp.lo == 0.0 and sp.hi == 1.0 and sp.rate_per_ms == pytest.approx(0.02)
    assert sp.ti_ms == pytest.approx(20.0)
    sig = fit_spec(Config(raw={**raw, "ip_fit": {**raw["ip_fit"], "scalar": "sigma_corr"}}, root=Path(".")), 0.0)
    assert sig.lo == pytest.approx(0.3) and sig.hi == pytest.approx(4.0)
    assert sig.rate_per_ms == pytest.approx(0.3)


def test_gauss_profile_conserves_current_on_both_arrays():
    cfg = Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "gauss",
                                 "ni_rho0": 0.25, "ni_width": 0.30}}, root=Path("."))
    sp = fit_spec(cfg, 0.0)
    assert sp.profile == "gauss" and sp.rho0 == pytest.approx(0.25) and sp.width == pytest.approx(0.30)
    rho, V, R, _ = _circle()
    F = np.linspace(0.6, 0.55, rho.size)
    I = 3.0e4
    enc, src = fitted_ni(sp, rho, F, V, R, I)
    assert enc[-1] == pytest.approx(I)
    assert float(np.sum(src * F)) == pytest.approx(I)
    with pytest.raises(ValueError, match="eccd_profile"):
        fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "area"}}, root=Path(".")), 0.0)


def test_ecrh_gate_ramps_down_instead_of_clearing():
    from types import SimpleNamespace
    from cedes.coupling.step import _ecrh_gate
    t = np.arange(0.0, 100.0, 1.0)
    uk = np.zeros((t.size, 4))
    ua = np.zeros((t.size, 4))
    e = SimpleNamespace(t_ms=t, ecrh_uk=uk, ecrh_ua=ua)
    spec = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "ecrh_channels": [0, 3],
                                           "rate_per_ms": 0.02, "max": 1.0}}, root=Path(".")), 0.0)
    gated = _ecrh_gate(spec, e, 70.0)
    assert gated.hi == 0.0 and gated.rate_per_ms == pytest.approx(spec.rate_per_ms)
    st = FitState(0.40, 0.0)
    nxt = fit_update(gated, st, 1.0, 1.0)
    assert nxt.x == pytest.approx(0.40 - spec.rate_per_ms)
    assert nxt.x > 0.0


def test_ecrh_gate():
    from types import SimpleNamespace
    from cedes.coupling.ip_fit import fit_spec
    from cedes.coupling.step import _ecrh_gate, _ecrh_on
    t = np.arange(0.0, 100.0, 1.0)
    uk = np.zeros((t.size, 4))
    ua = np.zeros((t.size, 4))
    uk[20:60, 3] = 50.0
    ua[20:60, 3] = 20.0
    e = SimpleNamespace(t_ms=t, ecrh_uk=uk, ecrh_ua=ua)
    assert _ecrh_on(e, 30.0, (0, 3)) and not _ecrh_on(e, 70.0, (0, 3)) and not _ecrh_on(e, 30.0, (0,))
    eccd = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "ecrh_channels": [0, 3]}}, root=Path(".")), 0.0)
    sig = fit_spec(Config(raw={"ip_fit": {"scalar": "sigma_corr", "ecrh_channels": [0, 3]}}, root=Path(".")), 0.0)
    assert _ecrh_gate(eccd, e, 70.0).hi == 0.0
    held = _ecrh_gate(sig, e, 70.0)
    assert held.lo == sig.lo and held.hi == sig.hi and held.scalar == "sigma_corr"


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


def test_sigma_profile_matches_uniform_when_sigma_is_constant_and_conserves_current():
    from cedes.coupling.ip_fit import sigma_enclosed, sigma_source
    rho, V, R, _ = _circle()
    F = np.linspace(0.6, 0.55, rho.size)
    I = 4.0e4
    sigma = np.full(rho.size, 1.7e6)
    assert np.allclose(sigma_enclosed(rho, V, R, sigma, I), uniform_enclosed(rho, V, R, I), rtol=1e-12, atol=0.0)
    assert np.allclose(sigma_source(rho, F, V, R, sigma, I), uniform_source(rho, F, V, R, I), rtol=1e-12, atol=0.0)
    sigma = np.linspace(3.0, 0.2, rho.size)
    enc, src = sigma_enclosed(rho, V, R, sigma, I), sigma_source(rho, F, V, R, sigma, I)
    assert enc[-1] == pytest.approx(I)
    assert float(np.sum(src * F)) == pytest.approx(I)
    sp = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "sigma"}}, root=Path(".")), 0.0)
    assert sp.profile == "sigma"
    got_enc, got_src = fitted_ni(sp, rho, F, V, R, I, sigma=sigma)
    assert got_enc[-1] == pytest.approx(I) and float(np.sum(got_src * F)) == pytest.approx(I)
    with pytest.raises(ValueError, match="sigma"):
        fitted_ni(sp, rho, F, V, R, I)
    with pytest.raises(ValueError, match="eccd_profile"):
        fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "area"}}, root=Path(".")), 0.0)


def test_current_profile_matches_uniform_on_an_area_shape_and_drops_negative_increments():
    from cedes.coupling.ip_fit import shaped_enclosed, shaped_source
    rho, V, R, _ = _circle()
    F = np.linspace(0.6, 0.55, rho.size)
    I = 4.0e4
    enc_shape = I * area_fraction(V, R)
    assert np.allclose(shaped_enclosed(enc_shape, I), uniform_enclosed(rho, V, R, I), rtol=1e-12, atol=1e-12)
    assert np.allclose(shaped_source(rho, F, enc_shape, I), uniform_source(rho, F, V, R, I), rtol=1e-12, atol=1e-12)
    dipped = enc_shape.copy()
    dipped[25] = dipped[10]
    got = shaped_enclosed(dipped, I)
    assert np.all(np.diff(got) >= -1e-9)
    assert got[-1] == pytest.approx(I)
    sp = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "current"}}, root=Path(".")), 0.0)
    assert sp.profile == "current"
    enc, src = fitted_ni(sp, rho, F, V, R, I, enc_shape=enc_shape)
    assert enc[-1] == pytest.approx(I) and float(np.sum(src * F)) == pytest.approx(I)
    with pytest.raises(ValueError, match="current"):
        fitted_ni(sp, rho, F, V, R, I)


def test_shape_relax_default_matches_the_copied_shape_bitwise():
    rho, V, R, _ = _circle()
    F = np.linspace(0.6, 0.55, rho.size)
    I = 4.0e4
    enc_shape = I * (0.2 + 0.8 * rho ** 4)
    sigma = np.linspace(3.0, 0.2, rho.size)
    sp = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "current"}}, root=Path(".")), 0.0)
    assert sp.shape_relax_ms == 0.0
    plain, plain_src = fitted_ni(sp, rho, F, V, R, I, sigma=sigma, enc_shape=enc_shape)
    with_dt, with_src = fitted_ni(sp, rho, F, V, R, I, sigma=sigma, enc_shape=enc_shape, dt_ms=1.0)
    assert np.array_equal(with_dt, plain) and np.array_equal(with_src, plain_src)
    # The default path is the previous shape, not a reconstructed blend.
    from cedes.coupling.ip_fit import shaped_enclosed, shaped_source
    assert np.array_equal(plain, shaped_enclosed(enc_shape, I))
    assert np.array_equal(plain_src, shaped_source(rho, F, enc_shape, I))


def test_shape_relax_mix_is_monotone_with_endpoint_I_and_dt_none_does_not_mix():
    from cedes.coupling.ip_fit import sigma_enclosed
    rho, V, R, _ = _circle()
    F = np.linspace(0.6, 0.55, rho.size)
    I = 5.0e4
    enc_shape = I * rho ** 6
    sigma = np.linspace(0.2, 3.0, rho.size)
    sp = fit_spec(Config(raw={"ip_fit": {
        "scalar": "eccd", "eccd_profile": "current", "shape_relax_ms": 30,
    }}, root=Path(".")), 0.0)
    assert sp.shape_relax_ms == pytest.approx(30.0)
    held, _ = fitted_ni(sp, rho, F, V, R, I, sigma=sigma, enc_shape=enc_shape, dt_ms=None)
    copied, _ = fitted_ni(
        fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "eccd_profile": "current"}}, root=Path(".")), 0.0),
        rho, F, V, R, I, sigma=sigma, enc_shape=enc_shape, dt_ms=30.0)
    assert np.array_equal(held, copied)
    mixed, src = fitted_ni(sp, rho, F, V, R, I, sigma=sigma, enc_shape=enc_shape, dt_ms=30.0)
    assert mixed[-1] == pytest.approx(I)
    assert mixed[0] == pytest.approx(0.0, abs=1e-8)
    assert np.all(np.diff(mixed) >= -1e-8)
    assert float(np.sum(src * F)) == pytest.approx(I)
    # 30 ms at τ = 30 ms sits strictly between the copied shape and σ ΔS.
    w = 1.0 - np.exp(-1.0)
    target = (1.0 - w) * enc_shape / enc_shape[-1] + w * sigma_enclosed(rho, V, R, sigma, 1.0)
    assert np.allclose(mixed, I * target, rtol=1e-10, atol=1e-6)
    assert not np.allclose(mixed, copied)
    # No conductivity: the copied shape is left alone.
    no_sigma, _ = fitted_ni(sp, rho, F, V, R, I, enc_shape=enc_shape, dt_ms=30.0)
    assert np.array_equal(no_sigma, copied)


def test_14794_and_14795_leave_shape_relax_off():
    from cedes.startup.rampup import step_config
    root = Path(__file__).resolve().parents[1]
    for shot in (14794, 14795):
        cfg = Config.load(root / f"configs/{shot}.yaml")
        eccd = cfg.get("rampup", "step", "ip_fit", "by_scalar", "eccd")
        assert "shape_relax_ms" not in eccd
        assert "filter_ms" not in eccd
        assert eccd["tau_ms"] == 5
        sp = fit_spec(step_config(cfg), 700.0)
        assert sp.scalar == "eccd" and sp.profile == "current"
        assert sp.shape_relax_ms == 0.0
        assert sp.tf_ms == pytest.approx(5.0)
        assert sp.ti_ms == pytest.approx(20.0)
        # Flat-top and ramp-down inherit the same block; they do not turn the key on.
        for phase in ("flattop", "rampdown"):
            over = (cfg.get("rampup", phase) or {}).get("ip_fit")
            assert over is None


def test_empty_ecrh_channels_do_not_gate():
    from types import SimpleNamespace
    from cedes.coupling.step import _ecrh_gate
    t = np.arange(0.0, 100.0, 1.0)
    e = SimpleNamespace(t_ms=t, ecrh_uk=np.zeros((t.size, 4)), ecrh_ua=np.zeros((t.size, 4)))
    spec = fit_spec(Config(raw={"ip_fit": {"scalar": "eccd", "ecrh_channels": [],
                                           "max": 1.0}}, root=Path(".")), 0.0)
    gated = _ecrh_gate(spec, e, 70.0)
    assert gated.hi == spec.hi and gated.ecrh_channels == ()


def test_ni_params_apply_flag():
    assert NIParams.from_cfg({"apply": False}).apply is False
    assert NIParams.from_cfg({}).apply is True
