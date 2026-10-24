"""Turn a constructed start-up equilibrium into the ``State`` the time step evolves.

The result has the same structure as a state read from a stored equilibrium,
so the step code does not need to know where the start came from.
"""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np

from cedes.cde.solver import init_from_current_jit
from cedes.config import require_alpha, require_beta
from cedes.constants import E_CHARGE
from cedes.control.vs_pid import PidState
from cedes.coupling.state import State
from cedes.equilibrium.geometry import geometry_from_equilibrium
from cedes.equilibrium.profiles import N_S, make_profile, resample
from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
from cedes.transport.prescribed import _shape, anchor_core, pressure_factor, pressure_from_pprime


def state_from_equilibrium(cfg, tables_j, eq, spec, I_e, t_ms: float, F_edge: float,
                           te_ts: float, ne_ts: float, table_hash: str = "") -> tuple[State, object]:
    """``eq`` from ``solve_static`` with ``spec``; ``I_e`` all 193 conductor currents.

    Te0 and ne0 are anchored on the Thomson point (``te_ts``, ``ne_ts``, the
    0D values before the first sample) with the configured analytic shapes.
    The stored p' is the equilibrium's, so the kinetic p' blends in over
    ``transport.blend_ms`` exactly as after a checkpoint.
    """
    from cedes.coupling.step import _rho_ts
    sign = float(np.sign(eq.Ip) or 1.0)
    pprime = np.asarray(spec.pprime) * eq.lam
    ffprime = np.asarray(spec.ffprime) * eq.lam
    s = np.asarray(spec.s_nodes)
    prof = make_profile(s, pprime, ffprime, eq.Ip, F_edge)
    geo = geometry_from_equilibrium(
        jnp.asarray(eq.psi), tables_j.R, tables_j.Z, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B,
        bool(eq.diverted), prof, 1.0,
    )
    F_half = 0.5 * (geo.F[:-1] + geo.F[1:])
    u = np.asarray(init_from_current_jit(
        -sign * eq.psi_B, jnp.asarray(geo.I_half), jnp.asarray(F_half),
        jnp.asarray(geo.K_half), geo.h,
    ))
    alpha = require_alpha(cfg.at("transport", "alpha_te", t_ms=t_ms, default=2.0), "alpha_te")
    beta = require_beta(cfg.at("transport", "beta_te", t_ms=t_ms, default=1.5), "beta_te")
    ne_frac = float(cfg.at("transport", "ne_edge_frac", t_ms=t_ms, default=0.4))
    te_edge = float(cfg.at("transport", "te_edge_eV", t_ms=t_ms, default=20.0))
    rho_ts, inside = _rho_ts(eq.psi, tables_j, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B, eq.mask, geo, cfg)
    te0 = max(float(te_ts), te_edge + 1.0)
    if inside and rho_ts <= 0.9:
        got = anchor_core(max(float(te_ts), te_edge + 1.0), te_edge, rho_ts, alpha, beta)
        if got is not None:
            te0 = got
    f = max(1.0 - rho_ts ** 2.0, 1e-6) if inside else 1.0
    ne0 = float(ne_ts) / max(ne_frac + (1.0 - ne_frac) * f, 1e-6)
    factor = pressure_factor(
        float(cfg.get("transport", "ti_over_te", default=0.6)),
        zeff_of(coeff_from_cfg(cfg)),
        float(cfg.get("transport", "impurity_z", default=5)),
    )
    ne = _shape(geo.rho, ne0, ne_frac * ne0, 2.0, 1.0)
    Te = _shape(geo.rho, te0, te_edge, alpha, beta)
    p0_model = E_CHARGE * factor * ne[0] * Te[0]
    p_eq = pressure_from_pprime(s, pprime, eq.psi_A, eq.psi_B)
    r0 = float(p_eq[0] / max(p0_model, 1.0)) if p0_model > 0 else 1.0
    Iy = np.asarray(eq.Iy, dtype=np.float64)
    state = State(
        t_ms=float(t_ms), psi_pl=np.asarray(eq.psi_pl), psi_pl_prev=np.asarray(eq.psi_pl),
        I_e=np.asarray(I_e, dtype=np.float64).copy(), Iy=Iy, Iy_prev=Iy.copy(), lam=1.0,
        u=u, Phi_b=float(geo.Phi_b), s_ff=np.asarray(geo.s),
        ffprime=resample(s, ffprime, geo.s), s_ck=s, pprime_ck=pprime,
        pid=PidState(), alpha_te=alpha, beta_te=beta, te0=te0, ne0=ne0, r0=r0,
        t0_ms=float(t_ms), R_A=float(eq.R_A), Z_A=float(eq.Z_A),
        psi_A=float(eq.psi_A), psi_B=float(eq.psi_B), sign_ip=sign, F_edge=float(F_edge),
        ip=float(eq.Ip), yaml_text=json.dumps(cfg.raw), table_hash=table_hash,
        ff_ck=resample(s, ffprime, np.linspace(0.0, 1.0, N_S)),
        t_handover_ms=float(t_ms),
    )
    return state, geo

