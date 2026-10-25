"""Warm ray roots match the cold march, and a bad bracket falls back exactly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.equilibrium.profiles import N_S, make_profile
from cedes.equilibrium.surfaces import N_THETA, build_surface_geometry, flux_surfaces

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (14794, "state_600", "runs/r2_h14794"),
    (14794, "state_900", "runs/r2_h14794"),
    (14794, "state_1100", "runs/r2_h14794"),
    (14795, "state_900", "runs/r2_h14795"),
    (14795, "state_1100", "runs/r2_h14795"),
    (14794, "checkpoint_flattop", "runs/r2_h14794"),
)


def _shaped():
    R = np.linspace(0.2, 1.6, 57)
    Z = np.linspace(-1.0, 1.0, 81)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    x = (RR - 0.85) + 0.08 * ((ZZ / 1.6) ** 2)
    psi = 1.0 - (x ** 2 + (ZZ / 1.6) ** 2) / 0.45 ** 2
    return psi, R, Z


def _radii(R_s, Z_s, R_A, Z_A):
    return np.hypot(np.asarray(R_s) - R_A, np.asarray(Z_s) - Z_A)


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def test_warm_matches_cold_and_bad_bracket_falls_back():
    psi, R, Z = _shaped()
    R_A, Z_A = 0.85, 0.0
    R_s, Z_s, _s, _p = flux_surfaces(psi, R, Z, R_A, Z_A, 1.0, 0.0, False)
    r_prev = _radii(R_s, Z_s, R_A, Z_A)
    spec = make_profile([0.0, 1.0], [0.0, 0.0], [1.0, 0.2], 1.0, 5.0)
    cold = build_surface_geometry(psi, R, Z, R_A, Z_A, 1.0, 0.0, False, spec, 1.0)
    warm = build_surface_geometry(
        psi, R, Z, R_A, Z_A, 1.0, 0.0, False, spec, 1.0, r_prev=r_prev, geom_warm=True)
    assert not bool(np.asarray(warm["geom_fallback"]))
    assert np.max(np.abs(np.asarray(warm["R_s"]) - np.asarray(cold["R_s"]))) <= 1e-10
    assert np.max(np.abs(np.asarray(warm["Z_s"]) - np.asarray(cold["Z_s"]))) <= 1e-10

    from cedes.equilibrium.geometry import geometry_arrays
    gc = geometry_arrays(cold, 5.0)
    gw = geometry_arrays(warm, 5.0)
    for key, left in gc.items():
        right = gw[key]
        if np.asarray(left).dtype == bool or np.asarray(right).dtype == bool:
            assert bool(np.asarray(left)) == bool(np.asarray(right)) or np.array_equal(np.asarray(left), np.asarray(right))
            continue
        if not np.issubdtype(np.asarray(left).dtype, np.number):
            continue
        assert _rel(left, right) <= 1e-10, key

    def _close(got, ref):
        # The cold branch inside lax.cond is the same march. A separate trace
        # differs by a few ulps; the root itself is unchanged.
        assert np.max(np.abs(np.asarray(got["R_s"]) - np.asarray(ref["R_s"]))) <= 1e-12
        assert np.max(np.abs(np.asarray(got["Z_s"]) - np.asarray(ref["Z_s"]))) <= 1e-12

    blown = np.array(r_prev) * 1.1
    back = build_surface_geometry(
        psi, R, Z, R_A, Z_A, 1.0, 0.0, False, spec, 1.0, r_prev=blown, geom_warm=True)
    again = build_surface_geometry(
        psi, R, Z, R_A, Z_A, 1.0, 0.0, False, spec, 1.0, r_prev=blown, geom_warm=True)
    assert bool(np.asarray(back["geom_fallback"]))
    assert np.array_equal(np.asarray(back["R_s"]), np.asarray(again["R_s"]))
    _close(back, cold)

    crossed = np.array(r_prev)
    crossed[-1] = crossed[-1] * 0.25
    edge = build_surface_geometry(
        psi, R, Z, R_A, Z_A, 1.0, 0.0, False, spec, 1.0, r_prev=crossed, geom_warm=True)
    assert bool(np.asarray(edge["geom_fallback"]))
    _close(edge, cold)
    assert r_prev.shape == (N_S, N_THETA)


def _resolve(directory: Path) -> Path:
    if directory.exists():
        return directory
    matches = sorted(p for p in directory.parent.glob(directory.name + "*") if p.is_dir())
    if matches:
        return matches[0]
    pytest.skip(f"missing state {directory}")


@pytest.mark.slow
def test_saved_states_warm_within_a_march_step():
    """Neighbor surfaces: the cold radii of each saved equilibrium, shifted by a fraction of δ."""
    from cedes.config import Config
    from cedes.coupling.state import State
    from cedes.coupling.step import _locate_jit
    from cedes.equilibrium.geometry import geometry_arrays
    from cedes.equilibrium.residual import external_flux
    from cedes.startup.rampup import host_context

    by_shot = {}
    for shot, name, folder in CASES:
        path = _resolve(ROOT / folder / name)
        if shot not in by_shot:
            cfg = Config.load(ROOT / f"configs/{shot}.yaml")
            by_shot[shot] = host_context(cfg)
        ctx = by_shot[shot]
        state = State.load(path)
        tables = ctx["tables"]
        psi_ext = external_flux(tables, np.asarray(state.I_e)[:13], np.asarray(state.I_e)[13:])
        psi = np.asarray(state.psi_pl) + np.asarray(psi_ext)
        loc = _locate_jit(psi, tables, float(state.sign_ip))
        has, R_A, Z_A, psi_A, psi_B, diverted, _mask, _pn, _lim = loc
        assert bool(np.asarray(has))
        spec = make_profile(np.asarray(state.s_ff), np.zeros(N_S), np.asarray(state.ffprime), 1.0, float(state.F_edge))
        cold = build_surface_geometry(
            psi, tables.R, tables.Z, float(R_A), float(Z_A), float(psi_A), float(psi_B),
            bool(np.asarray(diverted)), spec, 1.0)
        r_prev = np.asarray(cold["r_rel"])
        near = r_prev + 1.0e-4
        near[0] = 0.0
        warm = build_surface_geometry(
            psi, tables.R, tables.Z, float(R_A), float(Z_A), float(psi_A), float(psi_B),
            bool(np.asarray(diverted)), spec, 1.0, r_prev=near, geom_warm=True)
        assert not bool(np.asarray(warm["geom_fallback"])), name
        assert np.max(np.abs(np.asarray(warm["R_s"]) - np.asarray(cold["R_s"]))) <= 1e-10
        assert np.max(np.abs(np.asarray(warm["Z_s"]) - np.asarray(cold["Z_s"]))) <= 1e-10
        gc = geometry_arrays(cold, float(state.F_edge))
        gw = geometry_arrays(warm, float(state.F_edge))
        for key, left in gc.items():
            if not np.issubdtype(np.asarray(left).dtype, np.floating):
                continue
            assert _rel(left, gw[key]) <= 1e-10, f"{name} {key}"
