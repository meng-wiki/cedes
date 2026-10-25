"""Host and JAX step equivalence, plus the jnp ports against their numpy originals.

The discharge-step cases are marked ``slow`` (several compiles). Kernel checks run
with the default suite.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config, apply_set
from cedes.coupling.state import State
from cedes.coupling.step import StepError, advance
from cedes.startup.replay import phase_config, replay_advance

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


def _apply_sets(scfg: Config, spec: str) -> Config:
    raw = copy.deepcopy(scfg.raw)
    for item in spec.split(","):
        key, _, val = item.partition("=")
        apply_set(raw, key.strip(), val.strip())
    return Config(raw=raw, root=scfg.root)


def _row5(host_s, host_r, other_s, other_r) -> list[str]:
    """7.1 row 5: M1 tight against host tight. Returns the quantities past the gate."""
    bad = []
    ip = abs(host_r.Ip - other_r.Ip) / max(abs(host_r.Ip), 1.0)
    if ip > 4e-4:
        bad.append(f"Ip {ip:.3e}")
    for name in ("R_A", "Z_A"):
        d = abs(getattr(host_r, name) - getattr(other_r, name))
        if d > 2e-4:
            bad.append(f"{name} {d:.3e}")
    if abs(host_r.lam - other_r.lam) > 2e-3:
        bad.append(f"lam {abs(host_r.lam - other_r.lam):.3e}")
    for name in ("R_in", "R_out"):
        d = abs(getattr(host_r, name) - getattr(other_r, name))
        if d > 1e-3:
            bad.append(f"{name} {d:.3e}")
    dff = _rel(host_s.ffprime, other_s.ffprime)
    if dff > 3e-3:
        bad.append(f"ff {dff:.3e}")
    return bad


def _replay(ctx, cfg, state):
    st = copy.deepcopy(state)
    try:
        return replay_advance(
            st, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"],
            cfg, ctx["R_phys"], 1.0, "none")
    except StepError as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="module")
def tight_600(bundles):
    """Host tight, old-JAX tight and M1 tight, one step from state_600.65."""
    cfg, ctx = bundles[14794]
    state = State.load(_resolve(ROOT / "runs/r2_h14794/state_600"))
    scfg = _phase(cfg, float(state.t_ms))
    tight = "solver.tol=1e-10,solver.outer_tol=1e-5,solver.outer_max_iter=60"
    host = _replay(ctx, _apply_sets(scfg, tight), state)
    jax = _replay(ctx, _apply_sets(scfg, "solver.engine=jax," + tight), state)
    m1 = _replay(ctx, _apply_sets(
        scfg, "solver.engine=jax,solver.implicit_ff=on,solver.jax_gmres_restart=16," + tight), state)
    return host, jax, m1


@pytest.mark.slow
def test_old_jax_tight_inside_host_tight_at_state_600(tight_600):
    """Case-1 control: old JAX tight stays inside 7.1 row 5 at 600.65 ms."""
    (h_s, h_r), (j_s, j_r), _m1 = tight_600
    bad = _row5(h_s, h_r, j_s, j_r)
    assert not bad, bad


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="case 1 at state_600.65: M1 tight R_A is 3.33e-4 m from host tight, "
           "past 2e-4 m. implicit_ff stays off and no M1 shot is run",
)
def test_m1_tight_matches_host_tight_at_state_600(tight_600):
    """The state from A3 case 1. Expected to fail until the implicit-FF step matches."""
    (h_s, h_r), _jax, (m_s, m_r) = tight_600
    bad = _row5(h_s, h_r, m_s, m_r)
    assert not bad, bad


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
