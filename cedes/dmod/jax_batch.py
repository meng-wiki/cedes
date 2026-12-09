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


def _host_energy(shot_np, S, st):
    """0-D energy and the parabolic profiles, after the equilibrium passes.

    ``Te``, ``Ti`` and ``n_e`` are what the next step's pressure gradient reads.
    ``S`` and ``st`` are a working copy advanced once per step. This is the
    existing Python port and does not load ``libdina``.
    """
    from cedes.dmod.m9_driver import registry

    n = int(S.n_m.n)
    S.cont13e.rmag = float(shot_np["rmag"])
    S.cont13.zmag = float(shot_np["zmag"])
    S.ge7.eu = float(shot_np["eu"])
    S.ge7.elong = float(shot_np["elong"])
    S.eq23.xleft = float(shot_np["xleft"])
    S.eq23.xright = float(shot_np["xright"])
    S.ge1e.tpl = float(shot_np["tpl"])
    S.mid2.vi[:n] = np.asarray(shot_np["vi"])
    S.ge2.tt = float(shot_np["tt"]) - float(shot_np["tay"])
    S.ge2.ntay = int(round(float(shot_np["ntay"]) - 1.0))
    c3 = np.asarray(shot_np["c3"])
    f = np.asarray(shot_np["f_s"])
    psi = np.asarray(shot_np["psi8"])
    q = np.zeros(n)
    good = np.abs(psi[1:]) > 1.0e-6
    pfi = 2.0 * np.pi * float(S.ge1e.rs0) * c3[1:] * f[1:]
    q[1:] = np.where(good, -pfi / np.where(good, psi[1:], 1.0), q[1:])
    S.dfm4.q[:n] = q
    R = registry(st, None)
    if R["pre_energy"](S, st):
        names = ("en_01", "en_01_min", "into_impu", "den_imp_bal", "den_imp_0d", "to_0d", "en_loss")
        for _ in range(3):
            for name in names:
                R[name](S, st)
        R["into_imp_kav"](S, st)
    return {
        "te0": np.array(S.en2.te0[:n], dtype=np.float64),
        "tq0": np.array(S.en2.tq0[:n], dtype=np.float64),
        "pne": np.array(S.en1.pne[:n], dtype=np.float64),
        "zeff": np.array(S.ge6.zeff[:n], dtype=np.float64),
    }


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
    import copy
    work_S, work_st = copy.deepcopy(S), copy.deepcopy(st)
    for _ in range(n_steps):
        packed, v_state = controls(shot, packed, gaps)
        shot, diag = equil(shot, v_state)
        shot, packed, diag = jax.block_until_ready((shot, packed, diag))
        fields = ("rmag", "zmag", "eu", "elong", "xleft", "xright", "tpl", "vi", "tt", "tay", "ntay", "c3", "f_s", "psi8")
        prof = _host_energy({k: np.asarray(shot[k][0]) for k in fields}, work_S, work_st)
        batch_n = shot["te0"].shape[0]
        for key, val in prof.items():
            shot[key] = jnp.repeat(jnp.asarray(val)[None, :], batch_n, axis=0)
        rows.append(diag)
    wall = time.perf_counter() - t0
    out = {k: jnp.stack([r[k] for r in rows], axis=1) for k in rows[0]}
    return out, wall, str(jax.devices()[0])
