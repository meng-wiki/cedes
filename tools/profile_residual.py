"""Median time of one frozen-map residual and its tangent.

Times are after ``block_until_ready``. ``--compact`` and ``--frac`` rebuild
the residual with those switches. The full-grid residual is always timed.

    python tools/profile_residual.py configs/14794.yaml \\
        --states runs/r2_h14794/state_600.65,runs/r2_h14794/state_900.00 \\
        --reps 200 --out runs/r4/prof_r0.json
"""

from __future__ import annotations

import cedes  # before numpy

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cedes.config import Config
from cedes.coupling.state import State
from cedes.equilibrium.critical import find_critical
from cedes.equilibrium.residual import (
    external_flux, frozen_topology, make_coupled_eval, make_coupled_eval_compact,
)
from cedes.equilibrium.static import flux_scale
from cedes.startup.rampup import host_context
from cedes.startup.replay import phase_config
import cedes.coupling.step as stepmod

del cedes


def _phase(cfg: Config, t_ms: float) -> Config:
    rd = float(cfg.get("rampup", "phases", "rampdown_ms", default=1200.0))
    flat = float(cfg.get("rampup", "phases", "flattop_ms", default=800.0))
    if t_ms >= rd - 1e-9:
        return phase_config(cfg, "rampdown")
    if t_ms >= flat - 1e-9:
        return phase_config(cfg, "flattop")
    return phase_config(cfg, "step")


def _median(fn, reps: int) -> float:
    for _ in range(3):
        jax.block_until_ready(fn())
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def _build(cfg, ctx, state, frac: bool):
    scfg = _phase(cfg, float(state.t_ms))
    if frac:
        raw = dict(scfg.raw)
        solver = dict(raw.get("solver") or {})
        solver["mask_mode"] = "frac"
        raw["solver"] = solver
        scfg = Config(raw=raw, root=scfg.root)
    ctx_s = stepmod._prepare(
        state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"], scfg, ctx["R_phys"], 1.0)
    pre = stepmod._frozen_map(ctx_s, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
                              np.asarray(state.s_ff), np.asarray(state.ffprime))
    return ctx_s, pre


def _eval_args(ctx, state, pre, tables, solver):
    from cedes.coupling.step import ip_boundary
    spec = pre["prof"]
    known = np.asarray(ctx.known, dtype=np.int32).ravel()
    unknown = np.asarray(ctx.unknown, dtype=np.int32).ravel()
    n_y = int(np.asarray(tables.M_ey).shape[1])
    Iy = np.asarray(state.Iy, dtype=np.float64).ravel()
    Iy_n = np.zeros(n_y, dtype=np.float64)
    Iy_n[:min(n_y, Iy.size)] = Iy[:n_y]
    ipbc = getattr(ctx, "ipbc", None)
    delta = 0.0 if ipbc is None else float(ipbc["delta"])
    i_target = None if ipbc is None or not ipbc["in_window"] else ipbc["i_target"]
    w_ip = 1.0 if ipbc is None else float(ipbc["w"])
    a0, a1, _ub, _d = ip_boundary(pre["a0"], pre["a1"], 0.0, delta, i_target, w_ip)
    psi_s = flux_scale(spec.Ip_target, float(pre["R_A"]))
    I_e = np.asarray(state.I_e, dtype=np.float64)
    return (
        tables, spec, solver,
        jnp.asarray(known), jnp.asarray(unknown), jnp.asarray(tables.M_ee), jnp.asarray(tables.M_ey),
        jnp.asarray(I_e), jnp.asarray(ctx.I_known, dtype=np.float64), jnp.asarray(Iy_n),
        jnp.asarray(ctx.V_e), jnp.asarray(ctx.R_e),
        float(psi_s), 1.0e-3, float(a0), float(a1), float(state.sign_ip),
        int(unknown.size), int(known.size), int(I_e.size), 13, n_y, int(solver.nR) - 2, int(solver.nZ) - 2,
        float(pre["R_A"]), float(pre["Z_A"]), float(pre["psi_A"]), float(pre["psi_B"]),
        jnp.asarray(pre["mask"]), jnp.asarray(pre["diverted"]), jnp.zeros((4, 3)),
    )


def _one_state(cfg, ctx, state, reps: int, compact: bool, frac: bool) -> dict:
    tables, solver = ctx["tj"], ctx["solver"]
    ctx_s, pre = _build(cfg, ctx, state, frac)
    args = _eval_args(ctx_s, state, pre, tables, solver)
    kw = dict(lim_ok=jnp.asarray(pre["lim_ok"]))
    if frac and pre.get("cand") is not None:
        kw["cand"] = jnp.asarray(pre["cand"])
        kw["frac"] = True
    eval_fn, pack, predict = make_coupled_eval(*args, **kw)
    psi = jnp.asarray(state.psi_pl)
    lam = jnp.float64(state.lam)
    x0 = pack(psi, lam, predict(jnp.asarray(args[9])))
    jit_eval = jax.jit(lambda x: eval_fn(x)[0])
    _prim, tang = jax.linearize(lambda x: eval_fn(x)[0], x0)
    direction = jnp.ones_like(x0)
    jit_tang = jax.jit(lambda v: tang(v))
    out = {
        "t_ms": float(state.t_ms),
        "eval_s": _median(lambda: jit_eval(x0), reps),
        "tangent_s": _median(lambda: jit_tang(direction), reps),
    }
    if compact:
        psi_ext = external_flux(tables, jnp.asarray(state.I_e)[:13], jnp.asarray(state.I_e)[13:])
        psi_tot = jnp.asarray(state.psi_pl) + psi_ext
        topo = frozen_topology(
            psi_tot, jnp.zeros_like(jnp.asarray(state.I_e)), tables,
            float(pre["R_A"]), float(pre["Z_A"]), jnp.zeros((4, 3)),
            jnp.zeros((4,), dtype=bool), jnp.zeros((4,), dtype=bool),
            jnp.asarray(pre["lim_ok"]), jnp.asarray(pre["mask"]), tables.inside_limiter,
            float(state.sign_ip), mask_mode="frac" if frac else "hard",
        )
        # X flags come from the same total field the mask used. Rebuild with them.
        from cedes.coupling.step import _locate_full
        located = _locate_full(psi_tot, tables, float(state.sign_ip))
        topo = frozen_topology(
            psi_tot, jnp.zeros_like(jnp.asarray(state.I_e)), tables,
            located[1], located[2], located[9], located[10], located[11],
            located[8], jnp.asarray(pre["mask"]), tables.inside_limiter,
            float(state.sign_ip), mask_mode="frac" if frac else "hard",
        )
        kw_c = dict(kw)
        kw_c.pop("cand", None)
        kw_c.pop("frac", None)
        eval_c, _pack_c, _pred_c = make_coupled_eval_compact(*args, topo=topo, **kw_c)
        jit_c = jax.jit(lambda x: eval_c(x)[0])
        _pc, tang_c = jax.linearize(lambda x: eval_c(x)[0], x0)
        jit_tc = jax.jit(lambda v: tang_c(v))
        out["compact_eval_s"] = _median(lambda: jit_c(x0), reps)
        out["compact_tangent_s"] = _median(lambda: jit_tc(direction), reps)
        out["over"] = bool(np.asarray(topo["over"]))
        rel = float(np.linalg.norm(np.asarray(jit_c(x0)) - np.asarray(jit_eval(x0)))
                    / max(np.linalg.norm(np.asarray(jit_eval(x0))), 1e-30))
        out["compact_rel"] = rel

    def time_piece(fn):
        j = jax.jit(fn)
        return _median(j, reps)

    psi_j = jnp.asarray(np.asarray(state.psi_pl) + np.asarray(
        external_flux(tables, jnp.asarray(state.I_e)[:13], jnp.asarray(state.I_e)[13:])))
    out["find_critical_s"] = time_piece(lambda: find_critical(
        psi_j, tables.R, tables.Z, tables.inside_limiter, float(state.sign_ip),
        x_search_region=tables.x_search_region)[0])
    Iy = jnp.asarray(state.Iy)
    Gb = jnp.asarray(tables.G_bnd)
    n_int = (int(solver.nR) - 2) * (int(solver.nZ) - 2)
    iy_i = jnp.zeros((n_int,)).at[:min(n_int, Iy.size)].set(Iy[:n_int])
    out["gbnd_s"] = time_piece(lambda: Gb @ iy_i)
    out["external_flux_s"] = time_piece(lambda: external_flux(
        tables, jnp.asarray(state.I_e)[:13], jnp.asarray(state.I_e)[13:]))
    n = int(x0.size)

    def cgs2(V):
        m = V.shape[0]
        q = V
        for i in range(m):
            v = q[i]
            coeff = q[:i] @ v
            v = v - coeff @ q[:i]
            coeff2 = q[:i] @ v
            v = v - coeff2 @ q[:i]
            q = q.at[i].set(v / jnp.maximum(jnp.linalg.norm(v), 1e-30))
        return q

    for restart in (16, 40):
        basis = jnp.ones((restart + 1, n))
        out[f"cgs2_r{restart}_s"] = time_piece(lambda basis=basis: cgs2(basis))
    # Poisson on a zero interior source, to price the solve itself.
    b_int = jnp.zeros((int(solver.nR) - 2, int(solver.nZ) - 2))
    edges = jnp.zeros((int(solver.nR), int(solver.nZ)))
    out["poisson_s"] = time_piece(lambda: solver.solve_dirichlet(b_int, edges))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--states", required=True)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--frac", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    ctx = host_context(cfg)
    rows = []
    for item in args.states.split(","):
        if not item.strip():
            continue
        state = State.load(item.strip())
        rows.append(_one_state(cfg, ctx, state, args.reps, args.compact, args.frac))
    text = json.dumps({"states": rows, "reps": args.reps, "compact": args.compact, "frac": args.frac}, indent=2)
    print(text)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
