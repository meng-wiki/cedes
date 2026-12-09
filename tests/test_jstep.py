"""Host and JAX step equivalence, plus the jnp ports against their numpy originals.

The discharge-step cases are marked ``slow`` (several compiles). Kernel checks run
with the default suite.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.state import State
from cedes.coupling.step import StepError, advance
from cedes.startup.replay import phase_config

ROOT = Path(__file__).resolve().parents[1]

CASES = (
    (14794, "state_600", "runs/r2_h14794"),
    (14794, "state_900", "runs/r2_h14794"),
    (14794, "state_1100", "runs/r2_h14794"),
    (14795, "state_900", "runs/r2_h14795"),
    (14795, "state_1100", "runs/r2_h14795"),
    (14794, "checkpoint_flattop", "runs/r2_h14794"),
)


def _resolve(directory: Path) -> Path:
    if directory.exists():
        return directory
    matches = sorted(p for p in directory.parent.glob(directory.name + "*") if p.is_dir())
    if matches:
        return matches[0]
    pytest.skip(f"missing state {directory}")


def _phase(cfg: Config, t_ms: float) -> Config:
    rd = float(cfg.get("rampup", "phases", "rampdown_ms", default=1200.0))
    flat = float(cfg.get("rampup", "phases", "flattop_ms", default=800.0))
    if t_ms >= rd - 1e-9:
        return phase_config(cfg, "rampdown")
    if t_ms >= flat - 1e-9:
        return phase_config(cfg, "flattop")
    return phase_config(cfg, "step")


def _with_engine(scfg: Config, engine: str, orth: str | None) -> Config:
    raw = copy.deepcopy(scfg.raw)
    solver = dict(raw.get("solver") or {})
    solver["engine"] = engine
    if orth is not None:
        solver["orth"] = orth
    raw["solver"] = solver
    return Config(raw=raw, root=scfg.root)


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _one(ctx, scfg, state, engine, orth):
    st = copy.deepcopy(state)
    cfg = _with_engine(scfg, engine, orth if engine == "jax" else None)
    return advance(st, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"], cfg, ctx["R_phys"], 1.0)


def _tight(h_s, h_r, j_s, j_r) -> list[str]:
    bad = []
    ip = abs(h_r.Ip - j_r.Ip) / max(abs(h_r.Ip), 1.0)
    lam = abs(h_r.lam - j_r.lam) / max(abs(h_r.lam), 1e-12)
    psi = float(np.max(np.abs(h_s.psi_pl - j_s.psi_pl)) / max(np.max(np.abs(h_s.psi_pl)), 1e-30))
    if ip > 1e-7:
        bad.append(f"Ip {ip:.3e}")
    if lam > 1e-7:
        bad.append(f"lam {lam:.3e}")
    if psi > 1e-7:
        bad.append(f"psi {psi:.3e}")
    for name in ("R_in", "R_out", "R_A", "Z_A"):
        d = abs(getattr(h_r, name) - getattr(j_r, name))
        if d > 1e-6:
            bad.append(f"{name} {d:.3e}")
    for name, attr in (("u", "u"), ("ff", "ffprime"), ("I_e", "I_e")):
        d = _rel(getattr(h_s, attr), getattr(j_s, attr))
        if d > 1e-6:
            bad.append(f"{name} {d:.3e}")
    return bad


def _loose(h_r, j_r) -> list[str]:
    bad = []
    ip = abs(h_r.Ip - j_r.Ip) / max(abs(h_r.Ip), 1.0)
    axis = float(np.hypot(h_r.R_A - j_r.R_A, h_r.Z_A - j_r.Z_A))
    if ip > 2e-4:
        bad.append(f"Ip {ip:.3e}")
    if axis > 1e-4:
        bad.append(f"axis {axis:.3e}")
    return bad


@pytest.fixture(scope="module")
def bundles():
    from cedes.startup.rampup import host_context
    out = {}
    for shot in (14794, 14795):
        cfg = Config.load(ROOT / f"configs/{shot}.yaml")
        out[shot] = (cfg, host_context(cfg))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("orth", ["mgs", "cgs2"])
def test_one_step_matches_the_host(bundles, orth):
    loose_names = []
    for shot, name, folder in CASES:
        cfg, ctx = bundles[shot]
        path = _resolve(ROOT / folder / name)
        state = State.load(path)
        scfg = _phase(cfg, float(state.t_ms))
        try:
            h_s, h_r = _one(ctx, scfg, state, "host", None)
        except StepError as exc:
            pytest.fail(f"{name} host: {exc}")
        try:
            j_s, j_r = _one(ctx, scfg, state, "jax", orth)
        except StepError as exc:
            pytest.fail(f"{name} jax/{orth}: {exc}")
        label = f"{shot}:{name}"
        if int(h_r.n_outer) == int(j_r.n_outer):
            bad = _tight(h_s, h_r, j_s, j_r)
            assert not bad, f"{label} {orth} tight: {bad}"
        else:
            bad = _loose(h_r, j_r)
            assert not bad, f"{label} {orth} loose: {bad}"
            loose_names.append(label)
    assert len(loose_names) <= 1, f"{orth} outer-count mismatches: {loose_names}"


def test_resample_matches_its_numpy_pchip():
    from cedes.equilibrium.profiles import resample, resample_jax
    s = np.linspace(0.0, 1.0, 17)
    y = np.sin(3.0 * s) + 0.1 * s
    dst = np.linspace(0.0, 1.0, 41)
    got = np.asarray(resample_jax(s, y, dst))
    ref = resample(s, y, dst)
    assert np.max(np.abs(got - ref)) <= 1e-12


def test_pchip_matches_scipy():
    from scipy.interpolate import PchipInterpolator
    from cedes.equilibrium.profiles import eval_fc, slopes_fc
    x = np.linspace(0.0, 1.0, 9)
    y = np.cos(2.0 * x)
    dst = np.linspace(0.0, 1.0, 25)
    ref = PchipInterpolator(x, y)(dst)
    got = np.asarray(eval_fc(dst, x, y, slopes_fc(x, y)))
    assert np.max(np.abs(got - ref)) <= 1e-12


def test_shape_of_lcfs_matches_numpy():
    import cedes.coupling.jkernels as jk
    from cedes.equilibrium.globals import shape_of_lcfs
    th = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    R = 0.8 + 0.25 * np.cos(th)
    Z = 0.15 * np.sin(th)
    ref = shape_of_lcfs(R, Z, 0.8, 0.0)
    got = jk.shape_of_lcfs(R, Z, 0.8, 0.0)
    for key in ("a", "kappa", "delta_u", "delta_l", "R_in", "R_out"):
        assert abs(float(got[key]) - float(ref[key])) <= 1e-12


def test_flatten_matches_numpy():
    import cedes.coupling.jkernels as jk
    from cedes.cde.sawtooth import flatten
    rho = np.linspace(0.0, 1.0, 33)
    V = rho ** 2
    f = 1.0 + rho
    ref = flatten(f, V, rho, 0.4)
    got = np.asarray(jk.flatten_profile(f, V, rho, 0.4))
    assert np.max(np.abs(got - ref)) <= 1e-12


def test_shaped_enclosed_matches_numpy():
    import cedes.coupling.jkernels as jk
    from cedes.coupling.ip_fit import shaped_enclosed
    enc = np.linspace(0.0, 2.0, 11)
    ref = shaped_enclosed(enc, 3.0)
    got = np.asarray(jk.shaped_enclosed(enc, 3.0))
    assert np.max(np.abs(got - ref)) <= 1e-12
