"""Host-step profile and matvec microbenchmarks.

Import ``cedes`` before ``numpy``. Times are taken after ``jax.block_until_ready``.
Only host-level functions are wrapped; nothing inside an already-traced kernel is replaced.

    python tools/profile_step.py configs/14794.yaml --states runs/a/state_600.00,... --out runs/r2/profile_host.json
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
from cedes.equilibrium.boundary import lcfs_and_mask
from cedes.equilibrium.residual import external_flux, make_coupled_eval, plasma_current_density
from cedes.equilibrium.static import flux_scale
from cedes.equilibrium.surfaces import _surface_integrals, build_surface_geometry_jit, flux_newton_counts, flux_surfaces
from cedes.numerics.anderson import Anderson
from cedes.startup.rampup import host_context
from cedes.startup.replay import phase_config
from cedes.transport.ts_interp import ChordProfiles
import cedes.coupling.step as stepmod


def _ready(value):
    try:
        jax.block_until_ready(value)
    except (TypeError, ValueError):
        pass
    return value


class _Bucket:
    def __init__(self):
        self.seconds = 0.0
        self.calls = 0

    def add(self, dt):
        self.seconds += float(dt)
        self.calls += 1


def _wrap(fn, bucket: _Bucket):
    def inner(*args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        _ready(out)
        bucket.add(time.perf_counter() - t0)
        return out
    return inner


def _phase(cfg: Config, t_ms: float) -> Config:
    rd = float(cfg.get("rampup", "phases", "rampdown_ms", default=1200.0))
    flat = float(cfg.get("rampup", "phases", "flattop_ms", default=800.0))
    if t_ms >= rd - 1e-9:
        return phase_config(cfg, "rampdown")
    if t_ms >= flat - 1e-9:
        return phase_config(cfg, "flattop")
    return phase_config(cfg, "step")


def _resolve(path: Path) -> Path:
    if path.exists():
        return path
    matches = sorted(p for p in path.parent.glob(path.name + "*") if p.is_dir())
    if len(matches) == 1:
        return matches[0]
    if matches:
        return matches[0]
    raise FileNotFoundError(path)


def _median(samples: list[float]) -> float:
    if not samples:
        return float("nan")
    s = sorted(samples)
    n = len(s)
    return float(s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def _bench(fn, n: int = 200) -> float:
    for _ in range(3):
        _ready(fn())
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        _ready(fn())
        samples.append(time.perf_counter() - t0)
    return _median(samples)


def _install(buckets: dict[str, _Bucket]):
    """Patch host call sites. Returns a list of (obj, name, original)."""
    saved = []

    def patch(obj, name, label):
        original = getattr(obj, name)
        buckets[label] = _Bucket()
        setattr(obj, name, _wrap(original, buckets[label]))
        saved.append((obj, name, original))

    for name in (
        "_external_flux_jit", "_locate_jit", "_locate_pinned_jit",
        "geometry_from_equilibrium", "kinetic_at", "_sigma_of", "ohmic_shape",
        "fitted_ni", "linear_response_jit", "solve_coupled", "_ffprime_from",
        "_s_channels", "_rho_ts", "_contact_pin", "_rho_channels_prev", "_prepare",
    ):
        patch(stepmod, name, name)
    patch(Anderson, "step", "Anderson.step")
    patch(ChordProfiles, "knots", "ChordProfiles.knots")
    # ``_prepare`` imports sample_ts from this module on each call.
    import cedes.transport.ts as tsmod
    original = tsmod.sample_ts
    buckets["sample_ts"] = _Bucket()
    tsmod.sample_ts = _wrap(original, buckets["sample_ts"])
    saved.append((tsmod, "sample_ts", original))
    return saved


def _restore(saved) -> None:
    for obj, name, original in saved:
        setattr(obj, name, original)


def _eval_at(ctx, state):
    """Frozen-map ``eval_fn`` and a packed Newton vector, matching ``solve_coupled``."""
    pre = stepmod._frozen_map(
        ctx, state, np.asarray(state.psi_pl), np.asarray(state.I_e),
        np.asarray(state.s_ff), np.asarray(state.ffprime),
    )
    ipbc = ctx.ipbc
    delta = 0.0 if ipbc is None else float(ipbc["delta"])
    i_target = None if ipbc is None or not ipbc["in_window"] else ipbc["i_target"]
    w_ip = 1.0 if ipbc is None else float(ipbc["w"])
    a0, a1, _ub, _d = stepmod.ip_boundary(pre["a0"], pre["a1"], 0.0, delta, i_target, w_ip)
    tables = ctx.tables
    k = np.asarray(ctx.known, dtype=np.int32).ravel()
    u = np.asarray(ctx.unknown, dtype=np.int32).ravel()
    n_y = int(np.asarray(tables.M_ey).shape[1])
    iy = np.asarray(state.Iy, dtype=np.float64).ravel()
    iy_n = np.zeros(n_y, dtype=np.float64)
    iy_n[: min(n_y, iy.size)] = iy[:n_y]
    psi_s = flux_scale(pre["prof"].Ip_target, pre["R_A"])
    nRi, nZi = int(ctx.solver.nR) - 2, int(ctx.solver.nZ) - 2
    vs = ctx.vs_newton
    eval_fn, pack, predict = make_coupled_eval(
        tables, pre["prof"], ctx.solver,
        jnp.asarray(k), jnp.asarray(u), jnp.asarray(tables.M_ee), jnp.asarray(tables.M_ey),
        jnp.asarray(state.I_e), jnp.asarray(ctx.I_known),
        jnp.asarray(iy_n), jnp.asarray(ctx.V_e), jnp.asarray(ctx.R_e),
        float(psi_s), float(ctx.dt_ms) * 1e-3, float(a0), float(a1), float(ctx.sign),
        int(u.size), int(k.size), int(np.asarray(state.I_e).size), 13, n_y, nRi, nZi,
        float(pre["R_A"]), float(pre["Z_A"]), float(pre["psi_A"]), float(pre["psi_B"]),
        jnp.asarray(pre["mask"]), jnp.asarray(pre["diverted"]), jnp.zeros((4, 3)),
        vs=None if vs is None else (int(vs[0]), float(vs[1]), jnp.asarray(vs[2])),
        lim_ok=jnp.asarray(pre["lim_ok"]), vs_hold=(ctx.vs_mode == "hold"),
    )
    x0 = pack(jnp.asarray(state.psi_pl), float(state.lam), predict(jnp.asarray(iy_n)))
    psi = np.asarray(state.psi_pl) + np.asarray(
        stepmod._external_flux_jit(tables, np.asarray(state.I_e)[:13], np.asarray(state.I_e)[13:]))
    return eval_fn, x0, pre, psi, iy_n, u, n_y


def _micro(ctx, state) -> dict:
    eval_fn, x0, pre, psi, iy_n, u, n_y = _eval_at(ctx, state)
    tables = ctx.tables
    v = jnp.asarray(iy_n)

    def mv_call():
        return jax.linearize(lambda z: eval_fn(z)[0], x0)[1](jnp.ones_like(x0))

    mv = jax.jit(mv_call)
    primal = jax.jit(lambda: eval_fn(x0)[0])
    g_bnd = jax.jit(lambda: tables.G_bnd @ v)
    m_ey = jax.jit(lambda: tables.M_ey[jnp.asarray(u)][:, :n_y] @ v)
    i_c = jnp.asarray(state.I_e[:13])
    i_p = jnp.asarray(state.I_e[13:])

    def ext_tan():
        _f, tang = jax.linearize(lambda a, b: external_flux(tables, a, b), i_c, i_p)
        return tang(jnp.ones_like(i_c), jnp.ones_like(i_p))

    ext = jax.jit(ext_tan)
    solver = ctx.solver
    psi_j = jnp.asarray(psi)
    span = float(pre["psi_B"]) - float(pre["psi_A"])
    psi_n = jnp.clip((psi_j - float(pre["psi_A"])) / (span if abs(span) > 1e-30 else 1e-30), 0.0, 1.0)
    j = plasma_current_density(
        tables.RR, psi_n, jnp.asarray(pre["mask"]), pre["prof"], jnp.float64(state.lam),
    )
    edges = jnp.zeros_like(psi_j)
    pois = jax.jit(lambda: solver.solve_dirichlet(solver.rhs_from_current(j[1:-1, 1:-1]), edges))
    crit = jax.jit(lambda: find_critical(
        psi_j, tables.R, tables.Z, tables.inside_limiter, float(state.sign_ip),
        x_search_region=tables.x_search_region,
    ))
    has, r_a, z_a, psi_a, xpts, valid, _x_ij = crit()
    _ready((has, r_a, z_a, psi_a))
    lcfs = jax.jit(lambda: lcfs_and_mask(
        psi_j, tables.R, tables.Z, tables.inside_limiter, tables.limiter_samples,
        has, r_a, z_a, psi_a, xpts, valid, float(state.sign_ip),
    ))
    spec = pre["prof"]
    geo_jit = jax.jit(lambda: build_surface_geometry_jit(
        psi_j, tables.R, tables.Z, float(pre["R_A"]), float(pre["Z_A"]),
        float(pre["psi_A"]), float(pre["psi_B"]), bool(pre["diverted"]), spec, jnp.float64(1.0),
    ))
    jphi = jax.jit(lambda: plasma_current_density(
        tables.RR, jnp.clip((psi_j - float(pre["psi_A"])) / (float(pre["psi_B"]) - float(pre["psi_A"]) + 1e-30), 0, 1),
        jnp.asarray(pre["mask"]), spec, jnp.float64(state.lam),
    ))
    flux = jax.jit(lambda: flux_surfaces(
        psi_j, tables.R, tables.Z, float(pre["R_A"]), float(pre["Z_A"]),
        float(pre["psi_A"]), float(pre["psi_B"]), bool(pre["diverted"]),
    ))
    rs, zs, _s, _pn = flux()
    _ready((rs, zs))
    surf = jax.jit(lambda: _surface_integrals(
        psi_j, tables.R, tables.Z, rs, zs, jnp.asarray(pre["geo"].F),
        float(pre["psi_A"]), float(pre["psi_B"]),
    ))
    counts = jax.jit(lambda: flux_newton_counts(
        psi_j, tables.R, tables.Z, float(pre["R_A"]), float(pre["Z_A"]),
        float(pre["psi_A"]), float(pre["psi_B"]), bool(pre["diverted"]),
    ))
    inner, edge = counts()
    _ready((inner, edge))
    inner_n = np.asarray(inner, dtype=np.float64).ravel()
    out = {
        "newton_matvec_s": _bench(mv),
        "eval_fn_s": _bench(primal),
        "geometry_kernel_s": _bench(geo_jit),
        "G_bnd_s": _bench(g_bnd),
        "M_ey_s": _bench(m_ey),
        "external_flux_tangent_s": _bench(ext),
        "poisson_s": _bench(pois),
        "find_critical_s": _bench(crit),
        "lcfs_and_mask_s": _bench(lcfs),
        "plasma_current_density_s": _bench(jphi),
        "flux_surfaces_s": _bench(flux),
        "surface_integrals_s": _bench(surf),
        "flux_newton_iters_max": float(np.max(inner_n)),
        "flux_newton_iters_median": float(np.median(inner_n)),
        "flux_edge_iters_median": float(np.median(np.asarray(edge))),
        "n_mask": int(np.sum(np.asarray(pre["mask"])[1:-1, 1:-1])),
    }
    return out


def _profile_state(cfg, ctx_host, path: Path, repeats: int) -> dict:
    state0 = State.load(path)
    scfg = _phase(cfg, float(state0.t_ms))
    buckets: dict[str, _Bucket] = {}
    saved = _install(buckets)
    walls = []
    try:
        for _ in range(repeats):
            state = State.load(path)
            t0 = time.perf_counter()
            stepmod.advance(state, ctx_host["tj"], ctx_host["solver"], ctx_host["experiment"],
                            ctx_host["ts"], scfg, ctx_host["R_phys"], 1.0)
            walls.append(time.perf_counter() - t0)
    finally:
        _restore(saved)
    per = {}
    for name, bucket in buckets.items():
        per[name] = {
            "seconds_total": bucket.seconds,
            "calls": bucket.calls,
            "seconds_per_step": bucket.seconds / repeats,
            "calls_per_step": bucket.calls / repeats,
        }
    micro_state = State.load(path)
    from cedes.coupling.step import _prepare
    ctx = _prepare(micro_state, ctx_host["tj"], ctx_host["solver"], ctx_host["experiment"],
                   ctx_host["ts"], scfg, ctx_host["R_phys"], 1.0)
    micro = _micro(ctx, micro_state)
    return {
        "state": str(path),
        "t_ms": float(state0.t_ms),
        "step_wall_median_s": _median(walls),
        "step_wall_s": walls,
        "host": per,
        "micro": micro,
    }


def segment_stats(csv_path: Path) -> dict:
    import pandas as pd
    df = pd.read_csv(csv_path)
    conv = df.outer_conv.astype(str).str.lower().isin(("true", "1"))

    def block(mask):
        sub = df[mask]
        if sub.empty:
            return {"n": 0}
        stall = ~conv[mask]
        n_outer = sub.n_outer.to_numpy(dtype=np.float64)
        stall_n = n_outer[stall.to_numpy()]
        return {
            "n": int(len(sub)),
            "n_outer_mean": float(np.mean(n_outer)),
            "n_gmres_tot_mean": float(np.mean(sub.n_gmres_tot)),
            "n_eval_tot_mean": float(np.mean(sub.n_eval_tot)),
            "stall_step_fraction": float(np.mean(stall.to_numpy())),
            "stall_iter_fraction": float(np.sum(stall_n) / max(float(np.sum(n_outer)), 1e-30)),
        }

    t = df.t_ms
    return {
        "520_580": block((t >= 520) & (t < 580)),
        "580_640": block((t > 580) & (t <= 640)),
        "580_800": block((t >= 580) & (t < 800)),
        "800_1200": block((t >= 800) & (t <= 1200)),
        "after_1200": block(t > 1200),
        "all": block(np.ones(len(df), dtype=bool)),
    }


def _model(micro: dict, counts: dict) -> dict:
    """t_step ≈ t_host + n_outer t_map + n_mv t_mv + n_ev t_ev, using the 600 ms kernels."""
    host = micro.get("host_per_step_s", 0.0)
    n_outer = float(counts.get("n_outer_mean", float("nan")))
    n_mv = float(counts.get("n_gmres_tot_mean", float("nan")))
    n_ev = float(counts.get("n_eval_tot_mean", float("nan")))
    t_mv = float(micro["newton_matvec_s"])
    t_ev = float(micro["eval_fn_s"])
    t_map = float(micro["geometry_kernel_s"]) + float(micro["find_critical_s"]) + float(micro["lcfs_and_mask_s"])
    predicted = host + n_outer * t_map + n_mv * t_mv + n_ev * t_ev
    target = 0.329
    return {
        "t_host_s": host, "t_map_s": t_map, "t_mv_s": t_mv, "t_ev_s": t_ev,
        "n_outer": n_outer, "n_mv": n_mv, "n_ev": n_ev,
        "predicted_s": predicted, "measured_s": target,
        "relative_error": (predicted - target) / target,
        "within_15pct": abs(predicted - target) <= 0.15 * target,
        "share": {
            "host": host / predicted if predicted else None,
            "map": (n_outer * t_map) / predicted if predicted else None,
            "matvec": (n_mv * t_mv) / predicted if predicted else None,
            "eval": (n_ev * t_ev) / predicted if predicted else None,
            "G_bnd_of_matvec": micro["G_bnd_s"] / t_mv if t_mv else None,
            "M_ey_of_matvec": micro["M_ey_s"] / t_mv if t_mv else None,
            "poisson_of_matvec": micro["poisson_s"] / t_mv if t_mv else None,
            "flux_of_step": micro["flux_surfaces_s"] / predicted if predicted else None,
        },
    }


def _markdown(report: dict) -> str:
    lines = ["| state | step median s | matvec s | G_bnd s | M_ey s | Poisson s | flux_surfaces s | geom kernel s | n_mask |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["states"]:
        m = row["micro"]
        lines.append(
            f"| {row['t_ms']:.0f} | {row['step_wall_median_s']:.4f} | {m['newton_matvec_s']:.4e} | "
            f"{m['G_bnd_s']:.4e} | {m['M_ey_s']:.4e} | {m['poisson_s']:.4e} | "
            f"{m['flux_surfaces_s']:.4e} | {m['geometry_kernel_s']:.4e} | {m['n_mask']} |"
        )
    if "model" in report:
        md = report["model"]
        lines.append("")
        lines.append(
            f"Cost model at 580–640 ms: predicted {md['predicted_s']:.3f} s/step, "
            f"measured {md['measured_s']:.3f}, relative {md['relative_error']:.3f}, "
            f"within 15%: {md['within_15pct']}."
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--states", required=True, help="comma-separated state directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--csv", default=None, help="rampup.csv used for the 580–640 ms counts")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    ctx = host_context(cfg)
    rows = []
    for item in args.states.split(","):
        path = _resolve(Path(item.strip()))
        print(f"profile {path}", flush=True)
        rows.append(_profile_state(cfg, ctx, path, int(args.repeats)))
    report = {"states": rows}
    if args.csv:
        report["segments"] = segment_stats(Path(args.csv))
        near = next((r for r in rows if abs(r["t_ms"] - 600.0) < 1.0), rows[0])
        host_s = near["host"].get("_prepare", {}).get("seconds_per_step", 0.0)
        micro = dict(near["micro"])
        micro["host_per_step_s"] = host_s
        report["model"] = _model(micro, report["segments"].get("580_640", {}))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(_markdown(report), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    print(_markdown(report), flush=True)


if __name__ == "__main__":
    main()
