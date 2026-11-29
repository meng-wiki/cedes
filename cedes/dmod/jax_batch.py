"""Batched closed loop: KMC, Picard, separatrix, rays and transport on one device.

``run_shots`` stacks independent discharges and steps them with ``vmap``.
The controller is the traced ``t15_2`` step. The equilibrium step is a
``while_loop`` of Poisson, Green's products and the boundary rays. Neither
call leaves the device between shots, and neither loads ``libdina``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from cedes.dmod.jax_eq import (
    build_static,
    diagnostics,
    equilibrium_step,
    pack_shot,
)
from cedes.dmod.jax_kmc import capture, clip_chopper, make_step, pack_state

jax.config.update("jax_enable_x64", True)


def _diag_vectors(shot, static, gaps, pf_amp):
    """Controller inputs ``c_input1[:15]`` and ``c_input2[:200]``."""
    d = diagnostics(shot, static)
    c1 = jnp.zeros((15,), dtype=jnp.float64)
    c1 = c1.at[0].set(shot["z_cur"] * 1.0e-2)
    c1 = c1.at[1].set(d["zmag_m"])
    c1 = c1.at[2].set(d["kappa"])
    c1 = c1.at[3].set(d["ip_A"])
    c1 = c1.at[5].set(d["rmin_m"])
    c1 = c1.at[6].set(d["rmax_m"])
    c1 = c1.at[7].set(shot["rsep"] * 1.0e-2)
    c1 = c1.at[8].set(d["time_ms"])
    c1 = c1.at[9].set(shot["zsep"])
    c1 = c1.at[10].set(jnp.float64(15.0))
    c1 = c1.at[11].set(jnp.float64(6.0))
    c1 = c1.at[12].set(jnp.float64(1.0))
    c1 = c1.at[13].set(static["ncam_f"])
    c2 = jnp.zeros((200,), dtype=jnp.float64)
    c2 = c2.at[:6].set(gaps)
    c2 = c2.at[6:18].set(pf_amp)
    return c1, c2


def _pf_amp(shot, static):
    turns = jnp.where(jnp.abs(static["pf_turns"]) < 1e-12, jnp.float64(1.0), static["pf_turns"])
    return static["tpl_dir"] * 1.0e3 * shot["pf"] / turns


def make_parts(static, kmc_cap, v_max, n_pf):
    """Controller and equilibrium compiled separately so each batch fits."""
    kmc = make_step(kmc_cap)

    def controls(shot, packed, gaps):
        c1, c2 = _diag_vectors(shot, static, gaps, _pf_amp(shot, static))
        packed, volts = kmc(packed, c1, c2)
        v_turn = clip_chopper(volts, n_pf, v_max)
        v_state = static["tpl_dir"] * v_turn / static["pf_turns"]
        return packed, v_state

    def equil(shot, v_state):
        shot = equilibrium_step(shot, static, v_state)
        return shot, diagnostics(shot, static)

    return controls, equil


def stack_shots(shot, packed, gaps, batch):
    """``batch`` copies of one discharge, each an independent device shot."""
    def tile(x):
        return jnp.stack([x] * batch)
    return jax.tree.map(tile, shot), jax.tree.map(tile, packed), tile(gaps)


def run_shots(S, st, ctrl, *, batch, n_steps, v_max=100.0):
    """Step ``batch`` discharges ``n_steps`` times.

    Returns ``(diagnostics, wall_s, device)``. Diagnostics have a leading
    batch axis and then the step axis.
    """
    import time

    static = build_static(S, st)
    shot0 = pack_shot(S)
    cap = capture(ctrl.kav)
    packed0 = pack_state(cap)
    gaps0 = jnp.asarray(np.asarray(S.cont20.gaps[:6], np.float64) * 1.0e-2)
    n_pf = static["npf"]
    controls, equil = make_parts(static, cap, jnp.float64(v_max), n_pf)
    controls = jax.jit(jax.vmap(controls, in_axes=(0, 0, 0)))
    equil = jax.jit(jax.vmap(equil, in_axes=(0, 0)))
    shot, packed, gaps = stack_shots(shot0, packed0, gaps0, batch)
    rows = []
    t0 = time.perf_counter()
    for _ in range(n_steps):
        packed, v_state = controls(shot, packed, gaps)
        shot, diag = equil(shot, v_state)
        shot, packed, diag = jax.block_until_ready((shot, packed, diag))
        rows.append(diag)
    wall = time.perf_counter() - t0
    out = {k: jnp.stack([r[k] for r in rows], axis=1) for k in rows[0]}
    return out, wall, str(jax.devices()[0])
