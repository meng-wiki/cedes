"""Inner-gap coil bias and the contact-flip remap. Both are off unless a shot asks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.ip_fit import (
    FitState, gap_frozen, gap_pattern, gap_spec, gap_update,
)
from cedes.coupling.step import profile_current, remap_profiles


def test_gap_spec_absent():
    cfg = Config(raw={"ip_fit": {"scalar": "eccd"}}, root=".")
    assert gap_spec(cfg, 700.0) is None
    assert gap_spec(Config(raw={"gap_fit": "off"}, root="."), 700.0) is None


def test_gap_pattern_is_a_unit_nullspace_vector():
    rng = np.random.default_rng(3)
    M = rng.normal(size=11)
    dZ = rng.normal(size=11)
    dg = rng.normal(size=11)
    coils = [2, 5, 9]
    p = gap_pattern(M, dZ, dg, coils)
    assert abs(np.dot(M, p)) < 1e-8
    assert abs(np.dot(dZ, p)) < 1e-8
    assert abs(np.linalg.norm(p) - 1.0) < 1e-8
    assert np.dot(dg, p) > 0.0
    idle = [i for i in range(11) if (i + 1) not in coils]
    assert np.all(p[idle] == 0.0)


def test_gap_freeze_latches_at_two_percent_and_releases_at_one_and_a_half():
    assert gap_frozen(0.020, False, 0.02, 0.015) is True
    assert gap_frozen(0.019, False, 0.02, 0.015) is False
    assert gap_frozen(0.016, True, 0.02, 0.015) is True
    assert gap_frozen(0.015, True, 0.02, 0.015) is False
    assert gap_frozen(-0.020, False, 0.02, 0.015) is True
    assert gap_frozen(-0.015, True, 0.02, 0.015) is False


def test_gap_update_holds_the_bias_while_frozen():
    spec = gap_spec(Config(raw={"gap_fit": {
        "coils": [1], "dg_dI": [1e-4] + [0.0] * 10, "dz_dI": [0.0] * 11,
        "window_ms": [0.0, 10.0], "ip_guard": [0.02, 0.015],
    }}, root="."), 1.0)
    pattern = np.zeros(11)
    pattern[0] = 1.0
    st = FitState(x=12.0, e_f=0.0)
    held, cmd = gap_update(spec, st, 0.05, 1.0, pattern, np.ones(11), np.zeros(11), True, True)
    assert cmd is None
    assert held.x == pytest.approx(12.0)


def test_remap_identity_and_expanded_shell():
    rho = np.linspace(0.0, 1.0, 65)
    ff = 0.4 + 0.6 * (1.0 - rho ** 2)
    u = np.linspace(0.2, -0.1, 65)
    u1, ff1 = remap_profiles(u, ff, rho, 1.0)
    assert np.array_equal(u1, u)
    assert np.array_equal(ff1, ff)
    u2, ff2 = remap_profiles(u, ff, rho, 2.0)
    shell = rho * np.sqrt(2.0) > 1.0
    assert np.all(ff2[shell] == 0.0)
    # The axis has no flux bin; FF'(0) still has to be the old axis value.
    assert ff2[0] == pytest.approx(ff[0])
    # Shell FF' is zero, so the whole proxy current is the inner current and matches the original Ip.
    assert profile_current(ff2, rho, 2.0) == pytest.approx(profile_current(ff, rho, 1.0), rel=1e-10)
    assert np.any(~shell)


def test_remap_contraction_keeps_the_current():
    rho = np.linspace(0.0, 1.0, 65)
    ff = np.linspace(1.0, 0.2, 65)
    _u, ff_s = remap_profiles(np.zeros_like(ff), ff, rho, 0.5)
    assert profile_current(ff_s, rho, 0.5) == pytest.approx(profile_current(ff, rho, 1.0), rel=1e-10)


def test_other_shots_do_not_enable_the_new_blocks():
    from cedes.startup.replay import phase_config
    root = Path(__file__).resolve().parents[1]
    for shot in (14794, 14795):
        cfg = Config.load(root / f"configs/{shot}.yaml")
        for phase in ("step", "rampdown"):
            merged = phase_config(cfg, phase)
            assert merged.get("gap_fit") is None
            assert merged.get("contact_remap") is None
            eccd = (merged.get("ip_fit", default={}) or {}).get("by_scalar", {}).get("eccd", {})
            assert "shape_relax_ms" not in eccd
            assert "filter_ms" not in eccd
    # 14793 keeps the round-4 PI: no shape weight, no extra filter key.
    # The coil scan did not justify gap_fit. contact_remap is only on the ramp-down merge.
    cfg = Config.load(root / "configs/14793.yaml")
    own = phase_config(cfg, "step")
    eccd = (own.get("ip_fit", default={}) or {}).get("by_scalar", {}).get("eccd", {})
    assert "shape_relax_ms" not in eccd
    assert "filter_ms" not in eccd
    assert float(eccd.get("tau_ms", 0.0)) == 5.0
    assert own.get("gap_fit") is None
    assert own.get("contact_remap") is None
    rd = phase_config(cfg, "rampdown")
    assert rd.get("gap_fit") is None
    assert rd.get("contact_remap", default=None) is not None
