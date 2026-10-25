"""Low-dimensional outer update: Broyden, Anderson(m=8), and the reset rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.coupling.jkernels import anderson_init, anderson_step
from cedes.coupling.reduced import (
    broyden_secant,
    broyden_step,
    h_reset_next,
    h_reset_now,
    initial_H,
)

ROOT = Path(__file__).resolve().parents[1]


def _linear(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n)) * 0.15
    b = rng.normal(size=n)
    star = np.linalg.solve(np.eye(n) - A, b)
    return A, b, star


def test_broyden_secant_and_linear_fixed_point():
    n = 4
    H0 = -np.eye(n)
    rng = np.random.default_rng(2)
    y_prev = rng.normal(size=n)
    r_prev = rng.normal(size=n)
    y = y_prev + rng.normal(size=n)
    r = r_prev + rng.normal(size=n) * 0.3
    H1 = np.asarray(broyden_secant(H0, y, r, y_prev, r_prev, True))
    s = y - y_prev
    t = r - r_prev
    assert np.linalg.norm(H1 @ t - s) <= 1e-12

    # One dimension finishes in n+1 steps. In several dimensions this update
    # reaches roundoff by 2n, which is the finite-termination bound here.
    A, b, star = _linear(1, 1)
    y = np.zeros(1)
    H = -np.eye(1)
    y_prev = np.zeros(1)
    r_prev = np.zeros(1)
    has = False
    for _ in range(2):
        gy = A @ y + b
        y, H, r_prev, y_prev = map(np.asarray, broyden_step(H, y, gy, y_prev, r_prev, has, 1.0))
        has = True
    assert np.linalg.norm(y - star) <= 1e-12

    A, b, star = _linear(n, 3)
    y = np.zeros(n)
    H = -np.eye(n)
    y_prev = np.zeros(n)
    r_prev = np.zeros(n)
    has = False
    for _ in range(2 * n):
        gy = A @ y + b
        y, H, r_prev, y_prev = map(np.asarray, broyden_step(H, y, gy, y_prev, r_prev, has, 1.0))
        has = True
    assert np.linalg.norm(y - star) <= 1e-8


def test_anderson_m8_linear_fixed_point():
    n = 6
    A, b, star = _linear(n, 4)
    hist = anderson_init(n, m=8)
    y = np.zeros(n)
    for _ in range(n + 1):
        gy = A @ y + b
        y, hist = anderson_step(hist, y, gy, 1.0, 1.0e30, 1.0e16, m=8)
        y = np.asarray(y)
    assert np.linalg.norm(y - star) <= 1e-8
    assert hist["dF"].shape == (8, n)


def test_reset_rules_and_carried_inverse():
    assert h_reset_now(True, 1.0) is True
    assert h_reset_now(False, 1.0) is False
    assert h_reset_now(False, 0.5) is False
    assert h_reset_now(False, 2.0) is False
    assert h_reset_now(False, 0.49) is True
    assert h_reset_now(False, 2.01) is True
    assert h_reset_next(True, False) is True
    assert h_reset_next(False, True) is True
    assert h_reset_next(False, False) is False

    carried = np.arange(16, dtype=np.float64).reshape(4, 4)
    H, ok = initial_H(4, 0.5, carried, True, False)
    assert ok and np.array_equal(np.asarray(H), carried)
    H, ok = initial_H(4, 0.5, carried, True, True)
    assert not ok and np.allclose(H, -0.5 * np.eye(4))
    H, ok = initial_H(4, 0.5, carried, False, False)
    assert not ok
    H, ok = initial_H(5, 0.5, carried, True, False)
    assert not ok and H.shape == (5, 5)


@pytest.mark.slow
def test_outer_reduce_off_matches_round2_golden():
    golden = ROOT / "runs" / "golden_r2_jax_600.npz"
    if not golden.exists():
        pytest.skip("golden step was not saved")
    import copy

    from cedes.config import Config
    from cedes.coupling.state import State
    from cedes.coupling.step import advance
    from cedes.startup.rampup import host_context
    from cedes.startup.replay import phase_config

    ref = np.load(golden)
    src = Path(r"C:\Users\mengwq\Desktop\cedes\runs\r2_h14794\state_600.65")
    cfg = Config.load(ROOT / "configs/14794.yaml")
    ctx = host_context(cfg)
    state = State.load(src)
    scfg = phase_config(cfg, "step")
    raw = copy.deepcopy(scfg.raw)
    solver = dict(raw.get("solver") or {})
    solver["engine"] = "jax"
    solver["orth"] = "cgs2"
    solver["outer_reduce"] = "off"
    solver["implicit_ff"] = "off"
    solver["geom_warm"] = "off"
    raw["solver"] = solver
    jcfg = Config(raw=raw, root=scfg.root)
    st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"], jcfg, ctx["R_phys"], 1.0)
    assert np.array_equal(np.asarray(st.psi_pl), ref["psi"])
    assert np.array_equal(np.asarray(st.I_e), ref["Ie"])
    assert np.array_equal(np.asarray(st.ffprime), ref["ff"])
    assert np.array_equal(np.asarray(st.u), ref["u"])
    assert rec.Ip == float(ref["Ip"])
    assert rec.lam == float(ref["lam"])
    assert rec.n_outer == int(ref["n_outer"])
    assert rec.n_newton_tot == int(ref["n_newton"])
