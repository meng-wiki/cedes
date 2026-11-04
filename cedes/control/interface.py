"""Controller-facing session: ``init``, ``restart``, ``step``.

``init`` builds the machine, the shot file and the flat-top step settings.
``restart`` loads a checkpoint and returns the first observation; it does not
integrate from 0 ms. ``step`` takes the six supply voltages and advances one
flat-top step. Coil currents of CS and PF1–PF10 then come from those voltages.
The vertical coil keeps its own voltage law.

The observation a controller reads is the plasma state now (Ip error against
the target, R_min, R_max, κ) together with the supply voltage and the coil
currents left by the previous step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.config import Config
from cedes.control.drive import N_SUPPLY, expand_supplies
from cedes.startup.rampup import Stepper, _arm_rescue, _merge, host_context, step_config


@dataclass
class Observation:
    """What the controller reads before it returns the next six voltages."""

    t_ms: float
    ip_error_A: float
    Ip_A: float
    Rmin_m: float
    Rmax_m: float
    kappa: float
    # Supply voltage applied on the previous step [V], length 6. Zeros until the first ``step``.
    voltage_V: np.ndarray
    # Per-turn current of CS, PF1–PF10 at this time [A], length 11. This is the current the
    # previous voltage produced (the checkpoint current, before any controlled step).
    I_coil_A: np.ndarray


class Session:
    """One discharge the controller can restart and then step."""

    def __init__(self):
        self.cfg: Config | None = None
        self.ctx: dict | None = None
        self.scfg: Config | None = None
        self.state = None
        self.stepper: Stepper | None = None
        self.target_A = 500.0e3
        self.dt_ms = 1.0
        self.voltage_V = np.zeros(N_SUPPLY)
        self.k_sigma: float | None = None

    def init(self, config, target_A: float = 500.0e3) -> None:
        """Load ``config`` and the flat-top step settings. No time step is taken."""
        self.cfg = config if isinstance(config, Config) else Config.load(config)
        self.target_A = float(target_A)
        self.ctx = host_context(self.cfg)
        base = step_config(self.cfg)
        # Flat-top solver settings from the first controlled step. The 20 ms blend belongs to the
        # current-driven run that wrote the checkpoint.
        extra = self.cfg.get("rampup", "flattop", default={}) or {}
        self.scfg = Config(raw=_merge(base.raw, extra), root=self.cfg.root)
        dt = (self.cfg.get("rampup", "dt", default={}) or {})
        self.dt_ms = float(dt.get("flattop_ms", 1.0))
        self.state = None
        self.stepper = None
        self.voltage_V = np.zeros(N_SUPPLY)
        self.k_sigma = None

    def restart(self, checkpoint) -> Observation:
        """Load a checkpoint. Phase A/B are not repeated. Returns the observation at that time."""
        if self.cfg is None or self.ctx is None or self.scfg is None:
            raise RuntimeError("init before restart")
        from cedes.coupling.state import State
        from cedes.run import _hash_tables
        state = State.load(checkpoint)
        if state.table_hash:
            digest = _hash_tables(self.ctx["tables"])
            if digest != state.table_hash:
                raise SystemExit(f"table hash {digest} does not match checkpoint {state.table_hash}")
        # Hold k_σ at the checkpoint. Leaving the interpretive fit on would pin Ip to the
        # measured curve and the supply voltage would not be what sets Ip. The cap in the
        # shot file is not changed; this session only stops updating the factor.
        scfg = self.scfg
        k = float(state.fit_x)
        if np.isfinite(k):
            # Freeze k_σ. The current multiplier then carries the profile mismatch the fit
            # used to absorb, so this session (not the shot file) allows |λ − 1| up to 0.5.
            scfg = Config(raw=_merge(scfg.raw, {
                "ip_fit": "off",
                "transport": {"sigma_scale": k},
                # k_σ no longer absorbs the profile error, and the six coil currents are now
                # unknowns. The shot file's flattop limits (λ within 0.2, 8 outer iterations)
                # stay as they are; this session gives the outer loop the ramp-up budget.
                "solver": {"lam_tol": 0.5, "outer_max_iter": 16, "outer_newton_iter": 4},
            }), root=self.cfg.root)
            self.k_sigma = k
        self.scfg = scfg
        dt = (self.cfg.get("rampup", "dt", default={}) or {})
        stp = Stepper(self.ctx, scfg, None, None, None)
        _arm_rescue(stp, dt)
        self.state = state
        self.stepper = stp
        self.voltage_V = np.zeros(N_SUPPLY)
        return self._observe(state.ip, None)

    def step(self, voltage) -> Observation:
        """Advance one flat-top step with the six supply voltages. Returns the new observation."""
        if self.state is None or self.stepper is None:
            raise RuntimeError("restart before step")
        coils = expand_supplies(voltage)
        dt_cfg = (self.cfg.get("rampup", "dt", default={}) or {})
        dt_min = float(dt_cfg.get("min_ms", 0.25))
        state, rec = self.stepper.step(self.state, self.dt_ms, dt_min, voltages=coils)
        self.state = state
        self.voltage_V = np.asarray(voltage, dtype=np.float64).reshape(N_SUPPLY).copy()
        return self._observe(rec.Ip, rec)

    def _observe(self, ip_A: float, rec) -> Observation:
        if rec is None:
            shape = _boundary(self.state, self.ctx["tj"])
            rmin, rmax, kappa = shape["Rmin"], shape["Rmax"], shape["kappa"]
        else:
            rmin, rmax, kappa = float(rec.R_in), float(rec.R_out), float(rec.kappa)
        return Observation(
            t_ms=float(self.state.t_ms),
            ip_error_A=float(ip_A) - self.target_A,
            Ip_A=float(ip_A),
            Rmin_m=float(rmin),
            Rmax_m=float(rmax),
            kappa=float(kappa),
            voltage_V=self.voltage_V.copy(),
            I_coil_A=_per_turn(self.state, self.ctx["experiment"].turns),
        )


def _per_turn(state, turns) -> np.ndarray:
    n = np.asarray(turns, dtype=np.float64)
    i = np.asarray(state.I_e, dtype=np.float64)[:11]
    return i / np.maximum(n[:11], 1.0)


def _boundary(state, tables) -> dict:
    """R_min, R_max and κ of the checkpoint, from the stored flux. NaN if the surface is not closed."""
    try:
        import jax.numpy as jnp
        from cedes.coupling.step import _locate_jit
        from cedes.equilibrium.geometry import geometry_from_equilibrium
        from cedes.equilibrium.globals import shape_of_lcfs
        from cedes.equilibrium.profiles import make_profile
        from cedes.equilibrium.residual import external_flux
        n_act = int(np.shape(tables.G_circ)[0])
        psi_ext = np.asarray(external_flux(tables, jnp.asarray(state.I_e[:n_act]), jnp.asarray(state.I_e[n_act:])))
        psi = np.asarray(state.psi_pl) + psi_ext
        loc = _locate_jit(jnp.asarray(psi), tables, float(state.sign_ip))
        has, r_a, z_a, psi_a, psi_b, diverted = loc[:6]
        if not bool(has):
            raise RuntimeError("no axis")
        spec = make_profile(np.asarray(state.s_ff), np.zeros_like(state.ffprime),
                            np.asarray(state.ffprime), 1.0, float(state.F_edge))
        geo = geometry_from_equilibrium(
            jnp.asarray(psi), tables.R, tables.Z, float(r_a), float(z_a),
            float(psi_a), float(psi_b), bool(diverted), spec, 1.0)
        sh = shape_of_lcfs(geo.lcfs_R, geo.lcfs_Z, float(r_a), float(z_a))
        return {"Rmin": float(sh["R_in"]), "Rmax": float(sh["R_out"]), "kappa": float(sh["kappa"])}
    except Exception:
        return {"Rmin": float("nan"), "Rmax": float("nan"), "kappa": float("nan")}
