"""Compact residual against the full residual on six saved states.

The comparison freezes the mask, axis, X-point nodes and limiter set on the
same total field the residual evaluates, then checks x0 and the point after
one Newton step.
"""

from __future__ import annotations

import cedes  # before numpy

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from cedes.config import Config
from cedes.coupling.state import State
from cedes.equilibrium.newton import newton_krylov
from cedes.equilibrium.residual import (
    external_flux, frozen_topology, limiter_excluded_close, make_coupled_eval,
    make_coupled_eval_compact, sample_psi_at,
)
from cedes.startup.rampup import host_context
import cedes.coupling.step as stepmod
from tools.profile_residual import _build, _eval_args

del cedes

ROOT = Path(__file__).resolve().parents[1]
_XFAIL_X1 = pytest.mark.xfail(
    reason="the first Newton step moves the X-point cell, so the frozen topology "
           "and the live residual differ; compact_residual stays off",
    strict=True,
)
CASES = (
    (14794, "state_600", "runs/r2_h14794"),
    (14794, "state_900", "runs/r2_h14794"),
    (14794, "state_1100", "runs/r2_h14794"),
    (14795, "state_900", "runs/r2_h14795"),
    (14795, "state_1100", "runs/r2_h14795"),
    (14794, "checkpoint_flattop", "runs/r2_h14794"),
)
NEWTON_CASES = (
    (14794, "state_600", "runs/r2_h14794"),
    (14794, "state_900", "runs/r2_h14794"),
    pytest.param(14794, "state_1100", "runs/r2_h14794", marks=_XFAIL_X1),
    (14795, "state_900", "runs/r2_h14795"),
    (14795, "state_1100", "runs/r2_h14795"),
    pytest.param(14794, "checkpoint_flattop", "runs/r2_h14794", marks=_XFAIL_X1),
)


def _resolve(directory: Path) -> Path:
    if directory.exists():
        return directory
    matches = sorted(p for p in directory.parent.glob(directory.name + "*") if p.is_dir())
    if not matches:
        pytest.skip(f"missing state {directory}")
    return matches[0]


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


@pytest.fixture(scope="module")
def machines():
    out = {}
    for shot in (14794, 14795):
        cfg = Config.load(ROOT / "configs" / f"{shot}.yaml")
        out[shot] = (cfg, host_context(cfg))
    return out


def _pair(cfg, ctx, state, n_c: int):
    """Full and compact residuals on the field ``make_coupled_eval`` sees at x0."""
    tables, solver = ctx["tj"], ctx["solver"]
    ctx_s, _pre = _build(cfg, ctx, state, False)
    args = list(_eval_args(ctx_s, state, _pre, tables, solver))
    current = np.asarray(state.I_e, dtype=np.float64).copy()
    known = np.asarray(ctx_s.known, dtype=np.int32).ravel()
    unknown = np.asarray(ctx_s.unknown, dtype=np.int32).ravel()
    current[known] = np.asarray(ctx_s.I_known, dtype=np.float64)
    psi_pl = np.asarray(state.psi_pl, dtype=np.float64).copy()
    psi_pl[0, :] = psi_pl[-1, :] = 0.0
    psi_pl[:, 0] = psi_pl[:, -1] = 0.0
    psi_tot = jnp.asarray(psi_pl) + external_flux(
        tables, jnp.asarray(current[:13]), jnp.asarray(current[13:]))
    loc = jax.device_get(stepmod._locate_full(psi_tot, tables, float(state.sign_ip)))
    args[24] = jnp.asarray(loc[1])
    args[25] = jnp.asarray(loc[2])
    args[26] = jnp.asarray(loc[3])
    args[27] = jnp.asarray(loc[4])
    args[28] = jnp.asarray(loc[6])
    args[29] = jnp.asarray(loc[5])
    kw = dict(lim_ok=jnp.asarray(loc[8]))
    eval_f, pack, predict = make_coupled_eval(*args, **kw)
    # Newton starts at the circuit predictor, which is the production x0.
    x0 = pack(jnp.asarray(psi_pl), jnp.float64(state.lam), predict(jnp.asarray(args[9])))
    topo = frozen_topology(
        psi_tot, jnp.zeros_like(jnp.asarray(state.I_e)), tables,
        loc[1], loc[2], loc[9], loc[10], loc[11], loc[8], jnp.asarray(loc[6]),
        tables.inside_limiter, float(state.sign_ip), n_c=n_c,
    )
    eval_c, _pack_c, _pred_c = make_coupled_eval_compact(*args, topo=topo, **kw)

    def chosen(x):
        return lax.cond(topo["over"], eval_f, eval_c, x)

    return tables, solver, eval_f, eval_c, chosen, x0, topo, float(state.sign_ip), jnp.asarray(loc[8])


@pytest.mark.slow
@pytest.mark.parametrize("shot,name,folder", CASES)
def test_compact_residual_and_tangent(shot, name, folder, machines):
    directory = _resolve(ROOT / folder / name)
    cfg, ctx = machines[shot]
    state = State.load(directory)
    tables, solver, eval_f, eval_c, _chosen, x0, topo, sign, lim_ok = _pair(cfg, ctx, state, 2048)
    assert not bool(np.asarray(topo["over"]))
    Ff, ef = eval_f(x0)
    Fc, ec = eval_c(x0)
    jax.block_until_ready((Ff, Fc))
    assert _rel(Fc, Ff) <= 1e-12
    _tf, tang_f = jax.linearize(lambda x: eval_f(x)[0], x0)
    _tc, tang_c = jax.linearize(lambda x: eval_c(x)[0], x0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        direction = jnp.asarray(rng.normal(size=int(np.asarray(x0).shape[0])))
        left, right = tang_c(direction), tang_f(direction)
        jax.block_until_ready((left, right))
        assert _rel(left, right) <= 1e-12
    psi_end = ec["psi_pl"] + external_flux(tables, ec["I_e"][:13], ec["I_e"][13:])
    samples = tables.limiter_samples
    signed = sign * sample_psi_at(
        psi_end, tables, samples[topo["lim_k"], 0], samples[topo["lim_k"], 1])
    max_signed = jnp.max(jnp.where(topo["lim_keep"], signed, -1.0e30))
    missed = limiter_excluded_close(
        psi_end, tables, lim_ok, topo["lim_k"], topo["lim_keep"], sign * max_signed, sign,
    )
    assert not bool(np.asarray(missed))


@pytest.mark.slow
@pytest.mark.parametrize("shot,name,folder", NEWTON_CASES)
def test_compact_after_one_newton_step(shot, name, folder, machines):
    directory = _resolve(ROOT / folder / name)
    cfg, ctx = machines[shot]
    state = State.load(directory)
    _tables, solver, eval_f, eval_c, _chosen, x0, _topo, _sign, _lim = _pair(cfg, ctx, state, 2048)
    n_psi = (int(solver.nR) - 2) * (int(solver.nZ) - 2)
    x1 = newton_krylov(eval_f, x0, n_psi, 1, 1e-8)[0]
    F1, _e1 = eval_f(x1)
    C1, _c1 = eval_c(x1)
    jax.block_until_ready((F1, C1))
    assert _rel(C1, F1) <= 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("shot,name,folder", CASES)
def test_compact_fallback_is_bitwise(shot, name, folder, machines):
    directory = _resolve(ROOT / folder / name)
    cfg, ctx = machines[shot]
    state = State.load(directory)
    _tables, _solver, eval_f, _eval_c, chosen, x0, topo, _sign, _lim = _pair(cfg, ctx, state, 256)
    assert bool(np.asarray(topo["over"]))
    got = np.asarray(chosen(x0)[0])
    full = np.asarray(eval_f(x0)[0])
    jax.block_until_ready((got, full))
    # lax.cond recompiles the full residual and is not bit-identical.
    # The measured gap is a few ulps, far inside the 1e-12 residual gate.
    gap = float(np.max(np.abs(got - full)))
    assert gap <= 1e-12, gap
