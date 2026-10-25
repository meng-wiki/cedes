"""Implicit FF' agrees with an explicit spec at the same ψ_B, and its tangent matches a difference."""

from __future__ import annotations

import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cedes.cde.solver import dirichlet_u, edge_flux, ffprime_nodes, half_fluxes
from cedes.config import Config
from cedes.coupling.jkernels import ff_blend, ip_boundary
from cedes.coupling.state import State
from cedes.coupling.step import _frozen_map, _prepare
from cedes.equilibrium.profiles import N_S, ProfileSpec, resample_jax
from cedes.equilibrium.residual import make_coupled_eval
from cedes.equilibrium.static import flux_scale
from cedes.startup.rampup import host_context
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


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _phase(cfg: Config, t_ms: float) -> Config:
    rd = float(cfg.get("rampup", "phases", "rampdown_ms", default=1200.0))
    flat = float(cfg.get("rampup", "phases", "flattop_ms", default=800.0))
    if t_ms >= rd - 1e-9:
        return phase_config(cfg, "rampdown")
    if t_ms >= flat - 1e-9:
        return phase_config(cfg, "flattop")
    return phase_config(cfg, "step")


def _bundle(shot, name, folder, cache):
    if shot not in cache:
        cfg = Config.load(ROOT / f"configs/{shot}.yaml")
        cache[shot] = (cfg, host_context(cfg))
    cfg, host = cache[shot]
    state = State.load(_resolve(ROOT / folder / name))
    scfg = _phase(cfg, float(state.t_ms))
    ctx = _prepare(
        state, host["tj"], host["solver"], host["experiment"], host["ts"],
        scfg, host["R_phys"], 1.0)
    pre = _frozen_map(
        ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
        np.asarray(state.s_ff), np.asarray(state.ffprime),
    )
    return ctx, state, pre


def _eval(ctx, state, pre, spec, spec_fn):
    tables = ctx["tables"]
    ipbc = ctx.ipbc or {}
    delta = 0.0 if not ipbc else float(ipbc.get("delta", 0.0))
    in_window = bool(ipbc.get("in_window", False))
    i_target = 0.0 if not in_window or ipbc.get("i_target") is None else float(ipbc["i_target"])
    w_ip = 1.0 if not ipbc else float(ipbc.get("w", 1.0))
    a0, a1, _ub, _d = ip_boundary(pre["a0"], pre["a1"], 0.0, delta, in_window, i_target, w_ip)
    k = np.asarray(ctx.known, dtype=np.int32).ravel()
    u = np.asarray(ctx.unknown, dtype=np.int32).ravel()
    n_y = int(np.asarray(tables.M_ey).shape[1])
    iy = np.asarray(state.Iy, dtype=np.float64).ravel()
    iy_n = np.zeros(n_y, dtype=np.float64)
    iy_n[: min(n_y, iy.size)] = iy[:n_y]
    psi_s = flux_scale(float(spec.Ip_target), pre["R_A"])
    nRi, nZi = int(ctx.solver.nR) - 2, int(ctx.solver.nZ) - 2
    vs = ctx.vs_newton
    eval_fn, pack, predict = make_coupled_eval(
        tables, spec, ctx.solver,
        jnp.asarray(k), jnp.asarray(u), jnp.asarray(tables.M_ee), jnp.asarray(tables.M_ey),
        jnp.asarray(state.I_e), jnp.asarray(ctx.I_known),
        jnp.asarray(iy_n), jnp.asarray(ctx.V_e), jnp.asarray(ctx.R_e),
        float(psi_s), float(ctx.dt_ms) * 1e-3, float(a0), float(a1), float(ctx.sign),
        int(u.size), int(k.size), int(np.asarray(state.I_e).size), 13, n_y, nRi, nZi,
        float(pre["R_A"]), float(pre["Z_A"]), float(pre["psi_A"]), float(pre["psi_B"]),
        jnp.asarray(pre["mask"]), bool(pre["diverted"]), jnp.zeros((4, 3)),
        vs=None if vs is None else (int(vs[0]), float(vs[1]), jnp.asarray(vs[2])),
        lim_ok=jnp.asarray(pre["lim_ok"]), vs_hold=(ctx.vs_mode == "hold"),
        spec_fn=spec_fn,
    )
    x0 = pack(jnp.asarray(state.psi_pl), float(state.lam), predict(jnp.asarray(iy_n)))
    return eval_fn, x0


def _spec_fn(ctx, state, pre, spec):
    """Same FF'(ψ_B) the JAX step puts inside the Newton residual."""
    ipbc = ctx.ipbc or {}
    delta = 0.0 if not ipbc else float(ipbc.get("delta", 0.0))
    in_window = bool(ipbc.get("in_window", False))
    i_target = 0.0 if not in_window or ipbc.get("i_target") is None else float(ipbc["i_target"])
    w_ip = 1.0 if not ipbc else float(ipbc.get("w", 1.0))
    geo = pre["geo"]
    w0 = jnp.asarray(pre["w0"])
    w1 = jnp.asarray(pre["w1"])
    sign = float(ctx.sign)
    s_u = jnp.asarray(spec.s_nodes)
    ff_ck = jnp.asarray(state.ff_ck if state.ff_ck is not None else np.zeros(N_S))
    ff_hold = jnp.asarray(state.ff_fp if getattr(state, "ff_fp_ok", False) and state.ff_fp is not None else np.zeros(N_S))

    def spec_fn(psi_B):
        ub = -sign * psi_B
        _a0, _a1, ub1, _d = ip_boundary(pre["a0"], pre["a1"], ub, delta, in_window, i_target, w_ip)
        uu = dirichlet_u(w0, w1, ub1)
        qh = half_fluxes(jnp.asarray(geo.K_half), uu, float(geo.h))
        qe = edge_flux(
            jnp.asarray(pre["mass"]), jnp.asarray(geo.K_half), uu, jnp.asarray(pre["u_old"]),
            jnp.asarray(pre["a_conv"]), jnp.asarray(pre["s_src"]), float(ctx.dt_ms) * 1e-3, float(geo.h))
        ff = ffprime_nodes(
            jnp.asarray(geo.F), qh, qe, jnp.asarray(geo.V), jnp.asarray(geo.inv_r2),
            jnp.asarray(pre["kin"]["pprime"]), jnp.asarray(geo.s))
        blended = ff_blend(
            ff, jnp.asarray(geo.s), resample_jax(s_u, ff_ck, jnp.asarray(geo.s)),
            float(ctx.w_ff), float(ctx.t_next), float(getattr(state, "t_handover_ms", 0.0) or 0.0),
            bool(getattr(state, "hold_ff", False)), resample_jax(s_u, ff_hold, jnp.asarray(geo.s)),
        )
        return ProfileSpec(
            s_nodes=s_u, pprime=spec.pprime,
            ffprime=resample_jax(jnp.asarray(geo.s), blended, s_u),
            Ip_target=spec.Ip_target, F_edge=spec.F_edge,
        )

    return spec_fn


@pytest.mark.slow
def test_constant_spec_and_fixed_point_and_tangent():
    cache = {}
    rng = np.random.default_rng(7)
    checked = 0
    for shot, name, folder in CASES:
        ctx, state, pre = _bundle(shot, name, folder, cache)
        spec = pre["prof"]
        explicit, x0 = _eval(ctx, state, pre, spec, None)

        def constant(_psi_B, spec=spec):
            return spec

        same, x1 = _eval(ctx, state, pre, spec, constant)
        f0 = np.asarray(explicit(x0)[0])
        f1 = np.asarray(same(x1)[0])
        assert np.array_equal(f0, f1), name

        spec_fn = _spec_fn(ctx, state, pre, spec)
        ff = np.asarray(spec_fn(jnp.asarray(pre["psi_B"])).ffprime)
        matched = ProfileSpec(
            s_nodes=np.asarray(spec.s_nodes), pprime=np.asarray(spec.pprime),
            ffprime=ff, Ip_target=float(spec.Ip_target), F_edge=float(spec.F_edge),
        )
        ex, xe = _eval(ctx, state, pre, matched, None)
        im, xi = _eval(ctx, state, pre, matched, spec_fn)
        fe = np.asarray(ex(xe)[0])
        fi = np.asarray(im(xi)[0])
        assert _rel(fi, fe) <= 1e-10, f"{name} residual {_rel(fi, fe):.3e}"

        direction = rng.normal(size=np.asarray(xi).shape)
        direction = direction / np.linalg.norm(direction)
        direction = jnp.asarray(direction)
        _F, tang = jax.linearize(lambda z: im(z)[0], xi)
        jt = np.asarray(tang(direction))
        eps = 1e-6
        fp = np.asarray(im(xi + eps * direction)[0])
        fm = np.asarray(im(xi - eps * direction)[0])
        fd = (fp - fm) / (2.0 * eps)
        assert _rel(jt, fd) <= 1e-5, f"{name} tangent {_rel(jt, fd):.3e}"
        checked += 1
    assert checked == 6
    _ = copy
