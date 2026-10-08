"""vmap and forward-mode derivative through the pure step (``python -m cedes.pure.demo``).

Batch: ``n_batch`` copies of a short window, each with its own closure
constant (predictive) or open-loop VS voltage offset. Derivative: d(loss)/dθ
of the mean squared relative Ip error against the experiment over the
window, by ``jax.jvp`` (forward mode; reverse mode does not pass
``lax.while_loop``), checked against a central finite difference.
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np


def _timed(f, *a):
    t = time.perf_counter()
    out = jax.block_until_ready(f(*a))
    return out, time.perf_counter() - t


def main(argv=None):
    from cedes.config import Config
    from cedes.coupling.step import run_mode
    from cedes.pure import driver as D
    from cedes.run import build_initial_state

    p = argparse.ArgumentParser(prog="cedes.pure.demo")
    p.add_argument("config")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--param", choices=("closure_const", "vs_kick"), default="closure_const")
    p.add_argument("--spread", type=float, default=0.05, help="half range of the batch around the nominal value")
    p.add_argument("--fd", type=float, default=1e-2,
                   help="finite-difference step (smaller steps are dominated by the outer-iteration tolerance)")
    p.add_argument("--out", default=None)
    p.add_argument("--set", dest="sets", action="append", default=[])
    a = p.parse_args(argv)
    cfg = Config.load(a.config, a.sets)
    state, bundle = build_initial_state(cfg)
    model = D.build(cfg, bundle, state)
    params = D.default_params(cfg)
    ps = D.to_pure(state, cfg)
    n = a.steps
    inp = D.inputs(cfg, bundle, float(state.t_ms), n)
    T = np.asarray(state.t_ms) + cfg.dt_ms * np.arange(1, n + 1)
    # The loss is a calibration target, so it may read the measured Ip even in predictive mode;
    # the model itself never does.
    from cedes.io.experiment import NoIpExperiment
    exp = bundle["exp"]
    raw = object.__getattribute__(exp, "_exp") if isinstance(exp, NoIpExperiment) else exp
    ip_exp = jnp.asarray([raw.scalar("Ip", float(t)) for t in T])
    report = {"config": a.config, "mode": run_mode(cfg), "steps": n, "batch": a.batch, "param": a.param,
              "devices": [str(d) for d in jax.devices()]}

    run1 = jax.jit(lambda pr: model.run(pr, ps, inp, n))
    (_, recs), t_c = _timed(run1, params)
    (_, recs), t_1 = _timed(run1, params)
    report["single"] = {"compile_plus_run_s": t_c, "run_s": t_1, "ms_per_step": 1e3 * t_1 / n}

    base = float(params[a.param])
    offs = jnp.linspace(-a.spread, a.spread, a.batch) * (abs(base) if a.param == "closure_const" else 1.0)
    batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (a.batch,) + jnp.shape(x)), params)
    batch = dict(batch, **{a.param: base + offs})
    runb = jax.jit(jax.vmap(lambda pr: model.run(pr, ps, inp, n)))
    (_, rb), t_bc = _timed(runb, batch)
    (_, rb), t_b = _timed(runb, batch)
    ip_b = np.asarray(rb["Ip"])
    report["batch_run"] = {
        "compile_plus_run_s": t_bc, "run_s": t_b, "ms_per_step_per_member": 1e3 * t_b / (n * a.batch),
        "throughput_vs_single": (t_1 * a.batch) / t_b, "values": np.asarray(batch[a.param]).tolist(),
        "Ip_end_kA": (ip_b[:, -1] / 1e3).tolist(), "failed": np.asarray(rb["failed"]).any(axis=1).tolist(),
    }
    # Consistency of one batch member with the single run.
    k0 = int(np.argmin(np.abs(np.asarray(batch[a.param]) - base))) if a.batch % 2 == 1 else None
    if k0 is not None:
        report["batch_run"]["max_dIp_vs_single_A"] = float(np.max(np.abs(ip_b[k0] - np.asarray(recs["Ip"]))))

    def loss(theta):
        pr = dict(params, **{a.param: theta})
        _, r = model.run(pr, ps, inp, n)
        return jnp.mean(((r["Ip"] - ip_exp) / ip_exp) ** 2)

    jvp = jax.jit(lambda th: jax.jvp(loss, (th,), (jnp.ones_like(th),)))
    (l0, dl), t_g = _timed(jvp, jnp.asarray(base))
    (l0, dl), t_g = _timed(jvp, jnp.asarray(base))
    lj = jax.jit(loss)
    lp, _ = _timed(lj, jnp.asarray(base + a.fd))
    lm, _ = _timed(lj, jnp.asarray(base - a.fd))
    fd = (float(lp) - float(lm)) / (2 * a.fd)
    report["derivative"] = {"loss": float(l0), "dloss_dtheta_forward": float(dl), "dloss_dtheta_fd": fd,
                            "rel_diff": abs(float(dl) - fd) / max(abs(fd), 1e-300), "jvp_run_s": t_g,
                            "jvp_cost_vs_run": t_g / t_1}
    txt = json.dumps(report, indent=2)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
