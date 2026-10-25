"""Finer limiter-ray recheck. Off unless a shot asks for it, and then only after from_ms."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from jax import vmap

from cedes.config import Config
from cedes.coupling.step import _refine_contact, visibility_spec
from cedes.equilibrium.boundary import _ray_monotonic, lcfs_and_mask, limiter_rays, refine_visible
from cedes.equilibrium.critical import find_critical
from cedes.machine.tables import MachineTables


def _digest(a) -> str:
    x = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(x.tobytes()).hexdigest()[:16]


def _golden():
    R = np.linspace(0.2, 1.6, 33)
    Z = np.linspace(-1.7, 1.7, 41)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    psi = (np.exp(-((RR - 0.7) ** 2 + ZZ ** 2) / 0.18)
           - 0.15 * np.exp(-((RR - 0.85) ** 2 + (ZZ + 1.1) ** 2) / 0.05)
           + 0.02 * RR)
    inside = ((RR - 0.9) ** 2 / 0.7 ** 2 + ZZ ** 2 / 1.6 ** 2) < 1.0
    th = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    samples = np.stack([0.9 + 0.65 * np.cos(th), 1.55 * np.sin(th)], axis=1)
    return psi, R, Z, inside, samples


def _axis(psi, R, Z, inside, sign=1.0):
    has, R_A, Z_A, psi_A, xpts, valid = find_critical(psi, R, Z, inside, sign)
    assert bool(has)
    return float(R_A), float(Z_A), float(psi_A), xpts, valid


def _saddle():
    R = np.linspace(0.30, 1.30, 97)
    Z = np.linspace(-1.70, 1.70, 241)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    notch = -0.9626
    f = (0.48 + 0.52 * np.exp(-(ZZ ** 2) / 0.45)
         - 0.12 * np.exp(-((ZZ - notch) ** 2) / 0.00008))
    psi = f * np.exp(-((RR - 0.80) ** 2) / 0.12)
    inside = (np.abs(RR - 0.80) < 0.45) & (np.abs(ZZ) < 1.62)
    z_wall = np.linspace(-0.9, 0.9, 10)
    samples = np.concatenate([
        np.array([[0.80, -1.50]]),
        np.stack([np.full(10, 0.40), z_wall], axis=1),
        np.stack([np.full(10, 1.20), z_wall], axis=1),
    ], axis=0)
    return psi, R, Z, inside, samples


def test_default_rays_match_the_sixteen_point_path():
    psi, R, Z, inside, samples = _golden()
    R_A, Z_A, psi_A, xpts, valid = _axis(psi, R, Z, inside)
    ok = np.asarray(limiter_rays(psi, R, Z, samples, R_A, Z_A, psi_A, 1.0))
    ok_none = np.asarray(limiter_rays(psi, R, Z, samples, R_A, Z_A, psi_A, 1.0, refine=None))
    assert np.array_equal(ok, ok_none)
    oracle = np.asarray(vmap(lambda r1, z1: _ray_monotonic(
        psi, R, Z, R_A, Z_A, psi_A, 1.0, r1, z1))(samples[:, 0], samples[:, 1]))
    assert np.array_equal(ok, oracle)
    assert int(np.count_nonzero(ok)) == 35
    assert _digest(ok) == "c2f73bc2dd83989b"
    psi_B, diverted, mask, psiN = lcfs_and_mask(
        psi, R, Z, inside, samples, True, R_A, Z_A, psi_A, xpts, valid, 1.0, lim_ok=ok)
    bare = lcfs_and_mask(
        psi, R, Z, inside, samples, True, R_A, Z_A, psi_A, xpts, valid, 1.0)
    assert float(psi_B) == pytest.approx(0.32964042783686337, abs=1e-15)
    assert float(psi_B) == float(bare[0])
    assert bool(diverted) is False and bool(bare[1]) is False
    assert np.array_equal(np.asarray(mask), np.asarray(bare[2]))
    assert np.array_equal(np.asarray(psiN), np.asarray(bare[3]))
    assert _digest(mask) == "076d066946b309b1"
    # Same bytes as lcfs_and_mask at 03dbfa8 on this field. The recorded psiN
    # digest from the diagnosis notes used a different serialisation.
    assert _digest(psiN) == "e613331763c8bf13"


def test_saddle_outside_a_notch_fails_only_the_fine_ray():
    psi, R, Z, inside, samples = _saddle()
    R_A, Z_A, psi_A, xpts, valid = _axis(psi, R, Z, inside)
    ok = np.asarray(limiter_rays(psi, R, Z, samples, R_A, Z_A, psi_A, 1.0))
    assert bool(ok[0])
    refined = np.asarray(limiter_rays(
        psi, R, Z, samples, R_A, Z_A, psi_A, 1.0,
        refine={"top_k": 16, "n_fine": 256, "rounds": 4}))
    assert not bool(refined[0])
    assert np.array_equal(refined[1:], ok[1:])
    psi16, div16, _, _ = lcfs_and_mask(
        psi, R, Z, inside, samples, True, R_A, Z_A, psi_A, xpts, valid, 1.0, lim_ok=ok)
    psi256, div256, _, _ = lcfs_and_mask(
        psi, R, Z, inside, samples, True, R_A, Z_A, psi_A, xpts, valid, 1.0, lim_ok=refined)
    assert float(psi16) == pytest.approx(0.4835037592899421, rel=0, abs=0)
    assert bool(div16) is False
    assert float(psi256) == pytest.approx(0.42692637258443933, abs=1e-15)
    assert bool(div256) is True


def test_refine_drops_a_sample_already_kept_in_the_mask():
    """The frozen contact set can contain a sample the fresh 16-point ray would refuse."""
    psi, R, Z, inside, samples = _saddle()
    kept = np.zeros(samples.shape[0], dtype=bool)
    kept[0] = True
    # The wall samples stay visible; the notch sample is the one keep_previous held.
    fresh = np.asarray(limiter_rays(psi, R, Z, samples, *_axis(psi, R, Z, inside)[:3], 1.0))
    kept = kept | fresh
    z = np.zeros((1,), dtype=np.float64)
    zi = np.zeros((1,), dtype=np.int32)
    tables = MachineTables(
        R=np.asarray(R), Z=np.asarray(Z), RR=z, ZZ=z,
        dR=float(R[1] - R[0]), dZ=float(Z[1] - Z[0]),
        G_circ=z, G_pass=z, G_bnd=z, M_ee=z, R_e=z, M_ey=z,
        inside_limiter=np.asarray(inside, dtype=np.float64),
        limiter_samples=np.asarray(samples),
        limiter_R=np.asarray(samples[:, 0]), limiter_Z=np.asarray(samples[:, 1]),
        bnd_iR=zi, bnd_iZ=zi, int_iR=zi, int_iZ=zi,
        x_search_region=np.asarray(inside, dtype=np.float64),
    ).to_jax()
    refined, row = _refine_contact(
        psi, tables, 1.0, (kept, 0), {"top_k": 16, "n_fine": 256, "rounds": 4})
    assert not bool(refined[0][0])
    assert row["n_rejected"] >= 1
    assert abs(row["Z"]) > 1.2
    assert row["dpsi_B"] > 0.0
    assert int(refined[1]) != 0


def test_monotonic_field_is_unchanged_by_the_recheck():
    R = np.linspace(0.2, 1.6, 33)
    Z = np.linspace(-1.2, 1.2, 41)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    psi = np.exp(-((RR - 0.8) ** 2 + ZZ ** 2) / 0.15)
    inside = (RR - 0.8) ** 2 / 0.5 ** 2 + ZZ ** 2 / 1.0 ** 2 < 1.0
    th = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    samples = np.stack([0.8 + 0.45 * np.cos(th), 0.9 * np.sin(th)], axis=1)
    R_A, Z_A, psi_A, _, _ = _axis(psi, R, Z, inside)
    ok = np.asarray(limiter_rays(psi, R, Z, samples, R_A, Z_A, psi_A, 1.0))
    refined = np.asarray(refine_visible(
        ok, psi, R, Z, samples, R_A, Z_A, psi_A, 1.0, 16, 256, 4))
    assert np.array_equal(np.asarray(refined), ok)


def test_visibility_spec_is_off_without_the_block_and_before_from_ms():
    assert visibility_spec(Config(raw={}, root="."), 700.0) is None
    assert visibility_spec(Config(raw={"equilibrium": {"limiter_visibility": "off"}}, root="."), 700.0) is None
    cfg = Config(raw={"equilibrium": {"limiter_visibility": {
        "from_ms": 630, "top_k": 16, "n_fine": 256, "rounds": 4,
    }}}, root=".")
    assert visibility_spec(cfg, 629.9) is None
    assert visibility_spec(cfg, 630.0) == {"top_k": 16, "n_fine": 256, "rounds": 4}


def test_only_14793_enables_limiter_visibility():
    root = Path(__file__).resolve().parents[1]
    shot = Config.load(root / "configs/14793.yaml")
    block = shot.get("equilibrium", "limiter_visibility")
    assert block["from_ms"] == 630
    assert block["top_k"] == 16 and block["n_fine"] == 256 and block["rounds"] == 4
    assert shot.get("gap_fit") is None
    assert shot.get("rampup", "rampdown", "contact_remap") is not None
    eccd = shot.get("rampup", "step", "ip_fit", "by_scalar", "eccd")
    assert eccd["tau_ms"] == 5
    assert "filter_ms" not in eccd and "shape_relax_ms" not in eccd
    for name in (14794, 14795):
        cfg = Config.load(root / f"configs/{name}.yaml")
        assert cfg.get("equilibrium", "limiter_visibility") is None
        assert cfg.get("gap_fit") is None
