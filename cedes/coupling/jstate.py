"""Fixed-shape state and the static/dynamic split of one free-boundary step.

Checkpoint npz files stay the host ``State`` layout. The commit cache
(``lim_ok_c``, ``rho_ch_c``, ``rout_c``, ``has_c``) is an attribute of the
live object and is not written into the file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.coupling.state import State
from cedes.equilibrium.profiles import N_S

N_THETA = 128


def _register(cls):
    try:
        from jax.tree_util import register_dataclass
        return register_dataclass(cls)
    except Exception:
        return cls


def _opt(value, shape, dtype):
    if value is None:
        return np.zeros(shape, dtype=dtype), np.bool_(False)
    arr = np.asarray(value)
    if arr.shape != shape:
        return np.zeros(shape, dtype=dtype), np.bool_(False)
    return np.asarray(arr, dtype=dtype), np.bool_(True)


@_register
@dataclass(frozen=True)
class JState:
    """``State`` as a fixed pytree. Missing arrays are zeros plus a valid flag."""

    t_ms: np.ndarray
    dt_prev: np.ndarray
    psi_pl: np.ndarray
    psi_pl_prev: np.ndarray
    I_e: np.ndarray
    Iy: np.ndarray
    Iy_prev: np.ndarray
    u: np.ndarray
    s_ff: np.ndarray
    ffprime: np.ndarray
    s_ck: np.ndarray
    pprime_ck: np.ndarray
    pid: np.ndarray
    lam: np.ndarray
    Phi_b: np.ndarray
    alpha_te: np.ndarray
    beta_te: np.ndarray
    te0: np.ndarray
    ne0: np.ndarray
    r0: np.ndarray
    t0_ms: np.ndarray
    R_A: np.ndarray
    Z_A: np.ndarray
    psi_A: np.ndarray
    psi_B: np.ndarray
    sign_ip: np.ndarray
    F_edge: np.ndarray
    ip: np.ndarray
    fit_x: np.ndarray
    fit_err: np.ndarray
    rho_mix: np.ndarray
    ip_bc_delta: np.ndarray
    lim_idx: np.ndarray
    saw_until_ms: np.ndarray
    t_cq_ms: np.ndarray
    t_handover_ms: np.ndarray
    ip_tgt: np.ndarray
    ip_tgt_dot: np.ndarray
    x_prev: np.ndarray
    x_prev_ok: np.ndarray
    ff_fp: np.ndarray
    ff_fp_ok: np.ndarray
    te_shape: np.ndarray
    te_ok: np.ndarray
    ne_shape: np.ndarray
    ne_ok: np.ndarray
    lim_ok: np.ndarray
    lim_ok_ok: np.ndarray
    ff_ck: np.ndarray
    ff_ck_ok: np.ndarray
    lim_ok_c: np.ndarray
    lim_idx_c: np.ndarray
    rho_ch_c: np.ndarray
    rout_c: np.ndarray
    has_c: np.ndarray
    # Inverse Jacobian of the reduced outer map, and the previous flux-surface radii.
    # Both are live-step memory, like the commit cache: a checkpoint loads them as absent.
    H_outer: np.ndarray
    H_ok: np.ndarray
    r_surf: np.ndarray
    r_surf_ok: np.ndarray


def to_jstate(state: State, n_lim: int, n_ch: int, n_red: int = N_S) -> JState:
    """Copy a host state. Cache flags come from attributes, never from the npz."""
    psi = np.asarray(state.psi_pl, dtype=np.float64)
    ie = np.asarray(state.I_e, dtype=np.float64)
    ff = np.asarray(state.ffprime, dtype=np.float64)
    n_prefix = int(psi.size + (ie.size - 11) + ff.size)
    x_prev, x_ok = _opt(state.x_prev, (n_prefix,), np.float64)
    ff_fp, ff_ok = _opt(state.ff_fp, (N_S,), np.float64)
    te, te_ok = _opt(state.te_shape, (N_S,), np.float64)
    ne, ne_ok = _opt(state.ne_shape, (N_S,), np.float64)
    lim, lim_ok = _opt(getattr(state, "lim_ok", None), (n_lim,), np.bool_)
    ff_ck, ck_ok = _opt(state.ff_ck, (N_S,), np.float64)
    has_c = bool(getattr(state, "has_c", False))
    lim_c = np.zeros((n_lim,), dtype=np.bool_)
    if has_c and getattr(state, "lim_ok_c", None) is not None:
        lim_c = np.asarray(state.lim_ok_c, dtype=np.bool_)
    rho_c = np.zeros((n_ch,), dtype=np.float64)
    if has_c and getattr(state, "rho_ch_c", None) is not None:
        rho_c = np.asarray(state.rho_ch_c, dtype=np.float64)
    H = getattr(state, "H_outer", None)
    H_ok = bool(getattr(state, "H_ok", False)) and H is not None and tuple(np.shape(H)) == (n_red, n_red)
    if not H_ok:
        H = np.zeros((n_red, n_red), dtype=np.float64)
    else:
        H = np.asarray(H, dtype=np.float64)
    r_surf = getattr(state, "r_surf", None)
    r_ok = bool(getattr(state, "r_surf_ok", False)) and r_surf is not None and tuple(np.shape(r_surf)) == (N_S, N_THETA)
    if not r_ok:
        r_surf = np.zeros((N_S, N_THETA), dtype=np.float64)
    else:
        r_surf = np.asarray(r_surf, dtype=np.float64)
    f = np.float64

    def s(v):
        return np.asarray(v, dtype=f)

    return JState(
        t_ms=s(state.t_ms), dt_prev=s(state.dt_prev),
        psi_pl=psi, psi_pl_prev=np.asarray(state.psi_pl_prev, dtype=f),
        I_e=ie, Iy=np.asarray(state.Iy, dtype=f), Iy_prev=np.asarray(state.Iy_prev, dtype=f),
        u=np.asarray(state.u, dtype=f), s_ff=np.asarray(state.s_ff, dtype=f), ffprime=ff,
        s_ck=np.asarray(state.s_ck, dtype=f), pprime_ck=np.asarray(state.pprime_ck, dtype=f),
        pid=np.asarray(state.pid.as_array(), dtype=f),
        lam=s(state.lam), Phi_b=s(state.Phi_b),
        alpha_te=s(state.alpha_te), beta_te=s(state.beta_te),
        te0=s(state.te0), ne0=s(state.ne0), r0=s(state.r0), t0_ms=s(state.t0_ms),
        R_A=s(state.R_A), Z_A=s(state.Z_A), psi_A=s(state.psi_A), psi_B=s(state.psi_B),
        sign_ip=s(state.sign_ip), F_edge=s(state.F_edge), ip=s(state.ip),
        fit_x=s(state.fit_x), fit_err=s(state.fit_err), rho_mix=s(state.rho_mix),
        ip_bc_delta=s(state.ip_bc_delta), lim_idx=np.asarray(state.lim_idx, dtype=np.int32),
        saw_until_ms=s(state.saw_until_ms), t_cq_ms=s(state.t_cq_ms),
        t_handover_ms=s(state.t_handover_ms), ip_tgt=s(state.ip_tgt), ip_tgt_dot=s(state.ip_tgt_dot),
        x_prev=x_prev, x_prev_ok=x_ok, ff_fp=ff_fp, ff_fp_ok=ff_ok,
        te_shape=te, te_ok=te_ok, ne_shape=ne, ne_ok=ne_ok,
        lim_ok=lim, lim_ok_ok=lim_ok, ff_ck=ff_ck, ff_ck_ok=ck_ok,
        lim_ok_c=lim_c, lim_idx_c=np.asarray(int(getattr(state, "lim_idx_c", -1)), dtype=np.int32),
        rho_ch_c=rho_c, rout_c=s(float(getattr(state, "rout_c", np.nan))),
        has_c=np.asarray(has_c),
        H_outer=H, H_ok=np.bool_(H_ok), r_surf=r_surf, r_surf_ok=np.bool_(r_ok),
    )


def apply_jstate(template: State, js: JState) -> State:
    """New host ``State``. Strings stay on ``template``. Cache is attached, not saved."""
    from cedes.control.vs_pid import PidState

    def f(x):
        return float(np.asarray(x))

    st = State(
        t_ms=f(js.t_ms), psi_pl=np.asarray(js.psi_pl), psi_pl_prev=np.asarray(js.psi_pl_prev),
        I_e=np.asarray(js.I_e), Iy=np.asarray(js.Iy), Iy_prev=np.asarray(js.Iy_prev),
        lam=f(js.lam), u=np.asarray(js.u), Phi_b=f(js.Phi_b),
        s_ff=np.asarray(js.s_ff), ffprime=np.asarray(js.ffprime),
        s_ck=np.asarray(template.s_ck), pprime_ck=np.asarray(template.pprime_ck),
        pid=PidState.from_array(np.asarray(js.pid)),
        alpha_te=f(js.alpha_te), beta_te=f(js.beta_te), te0=f(js.te0), ne0=f(js.ne0),
        r0=f(template.r0), t0_ms=f(template.t0_ms),
        R_A=f(js.R_A), Z_A=f(js.Z_A), psi_A=f(js.psi_A), psi_B=f(js.psi_B),
        sign_ip=f(template.sign_ip), F_edge=f(template.F_edge), ip=f(js.ip),
        yaml_text=template.yaml_text, table_hash=template.table_hash,
        te_shape=None if not bool(js.te_ok) else np.asarray(js.te_shape),
        ne_shape=None if not bool(js.ne_ok) else np.asarray(js.ne_shape),
        fit_x=f(js.fit_x), fit_err=f(js.fit_err), rho_mix=f(js.rho_mix),
        x_prev=None if not bool(js.x_prev_ok) else np.asarray(js.x_prev),
        dt_prev=f(js.dt_prev),
        ff_fp=None if not bool(js.ff_fp_ok) else np.asarray(js.ff_fp),
        ip_bc_delta=f(js.ip_bc_delta),
        lim_idx=int(np.asarray(js.lim_idx)),
        lim_ok=None if not bool(js.lim_ok_ok) else np.asarray(js.lim_ok),
        saw_until_ms=f(js.saw_until_ms), t_cq_ms=f(js.t_cq_ms),
        fit_scalar=str(getattr(template, "fit_scalar", "") or ""),
        ff_ck=None if not bool(js.ff_ck_ok) else np.asarray(js.ff_ck),
        t_handover_ms=f(js.t_handover_ms),
        ip_tgt=f(js.ip_tgt), ip_tgt_dot=f(js.ip_tgt_dot),
    )
    st.has_c = bool(np.asarray(js.has_c))
    st.H_outer = np.asarray(js.H_outer, dtype=np.float64)
    st.H_ok = bool(np.asarray(js.H_ok))
    st.r_surf = np.asarray(js.r_surf, dtype=np.float64)
    st.r_surf_ok = bool(np.asarray(js.r_surf_ok))
    if st.has_c:
        st.lim_ok_c = np.asarray(js.lim_ok_c, dtype=bool)
        st.lim_idx_c = int(np.asarray(js.lim_idx_c))
        st.rho_ch_c = np.asarray(js.rho_ch_c, dtype=np.float64)
        st.rout_c = f(js.rout_c)
    return st
