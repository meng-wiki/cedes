"""Vertical-stability voltage. The first call after a reset has no derivative and no slew."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PidState:
    integral: float = 0.0
    error: float = 0.0
    deriv: float = 0.0
    voltage: float = 0.0
    fresh: bool = True

    def as_array(self):
        import numpy as np
        return np.array([self.integral, self.error, self.deriv, self.voltage, float(self.fresh)])

    @classmethod
    def from_array(cls, a) -> "PidState":
        return cls(float(a[0]), float(a[1]), float(a[2]), float(a[3]), bool(a[4] > 0.5))


def vs_voltage(state: PidState, Z_A: float, t_ms: float, dt_ms: float, cfg: dict) -> tuple[float, PidState]:
    start = float(cfg.get("start_ms", 558.0))
    if t_ms < start:
        return 0.0, PidState()
    z_ref = float(cfg.get("z_ref_m", 0.0))
    dead = float(cfg.get("deadband_m", 0.001))
    e = z_ref - float(Z_A)
    if _soft(cfg):
        # Continuous dead zone: the error is measured from the band edge.
        e = e - min(max(e, -dead), dead)
    elif abs(e) < dead:
        e = 0.0
    kp = float(cfg.get("kp", 500.0))
    ki = float(cfg.get("ki", 0.0))
    kd = float(cfg.get("kd", 6.0))
    sign = 1.0 if float(cfg.get("sign", 1.0)) >= 0 else -1.0
    vmax = float(cfg.get("vmax", 150.0))
    tau_ms = float(cfg.get("deriv_tau_s", 0.006)) * 1.0e3
    slew = float(cfg.get("slew_v_per_ms", 8.0))
    if state.fresh or dt_ms <= 0:
        deriv = 0.0
        fresh = False
        apply_slew = False
    else:
        raw = (e - state.error) / dt_ms
        alpha = dt_ms / (tau_ms + dt_ms)
        deriv = state.deriv + alpha * (raw - state.deriv)
        fresh = False
        apply_slew = True
    integ = state.integral + e * dt_ms * 1.0e-3
    command = sign * (kp * e + ki * integ + kd * deriv)
    command = min(max(command, -vmax), vmax)
    if apply_slew:
        dv = slew * dt_ms
        command = min(max(command, state.voltage - dv), state.voltage + dv)
    # Keep the integrator from winding up past the voltage limit.
    if ki != 0.0:
        integ = min(max(integ, -vmax / abs(ki)), vmax / abs(ki))
    # Optional open-loop test voltage on top of the controller, for step responses.
    kick = cfg.get("kick_v", None)
    extra = 0.0
    if kick is not None:
        from cedes.config import lookup
        extra = lookup(kick, t_ms)
    return command + extra, PidState(integ, e, deriv, command, fresh)


def _soft(cfg: dict) -> bool:
    mode = str(cfg.get("deadband_mode", "hard"))
    if mode not in ("hard", "soft"):
        raise ValueError(f"vs_pid.deadband_mode must be hard or soft, got {mode!r}")
    return mode == "soft"


# Layout of the parameter vector of ``command``.
_P = ("active", "soft", "z_ref", "dead", "kp", "ki", "kd", "sign", "vmax", "alpha", "dt_ms",
      "use_deriv", "slew_lo", "slew_hi", "integral", "error", "deriv", "extra")


def law(state: PidState, t_ms: float, dt_ms: float, cfg: dict):
    """``vs_voltage`` for this step as a vector, so ``command`` can evaluate it on a traced Z_A."""
    import numpy as np
    from cedes.config import lookup
    start = float(cfg.get("start_ms", 558.0))
    tau_ms = float(cfg.get("deriv_tau_s", 0.006)) * 1.0e3
    use_deriv = not (state.fresh or dt_ms <= 0)
    dv = float(cfg.get("slew_v_per_ms", 8.0)) * dt_ms
    kick = cfg.get("kick_v", None)
    vals = {
        "active": float(t_ms >= start),
        "soft": float(_soft(cfg)),
        "z_ref": float(cfg.get("z_ref_m", 0.0)),
        "dead": float(cfg.get("deadband_m", 0.001)),
        "kp": float(cfg.get("kp", 500.0)), "ki": float(cfg.get("ki", 0.0)), "kd": float(cfg.get("kd", 6.0)),
        "sign": 1.0 if float(cfg.get("sign", 1.0)) >= 0 else -1.0,
        "vmax": float(cfg.get("vmax", 150.0)),
        "alpha": dt_ms / (tau_ms + dt_ms) if use_deriv else 0.0,
        "dt_ms": float(dt_ms),
        "use_deriv": float(use_deriv),
        "slew_lo": state.voltage - dv if use_deriv else -np.inf,
        "slew_hi": state.voltage + dv if use_deriv else np.inf,
        "integral": state.integral, "error": state.error, "deriv": state.deriv,
        "extra": 0.0 if kick is None else float(lookup(kick, t_ms)),
    }
    return np.array([vals[k] for k in _P], dtype=np.float64)


def command(Z_A, p):
    """The voltage of ``vs_voltage`` as a jnp function of Z_A; ``p`` comes from ``law``."""
    import jax.numpy as jnp
    q = dict(zip(_P, (p[i] for i in range(len(_P)))))
    e = q["z_ref"] - Z_A
    e = jnp.where(q["soft"] > 0.5, e - jnp.clip(e, -q["dead"], q["dead"]),
                  jnp.where(jnp.abs(e) < q["dead"], 0.0, e))
    dt = jnp.where(q["dt_ms"] > 0, q["dt_ms"], 1.0)
    raw = (e - q["error"]) / dt
    deriv = jnp.where(q["use_deriv"] > 0.5, q["deriv"] + q["alpha"] * (raw - q["deriv"]), 0.0)
    integ = q["integral"] + e * q["dt_ms"] * 1.0e-3
    v = q["sign"] * (q["kp"] * e + q["ki"] * integ + q["kd"] * deriv)
    v = jnp.clip(v, -q["vmax"], q["vmax"])
    v = jnp.clip(v, q["slew_lo"], q["slew_hi"])
    return jnp.where(q["active"] > 0.5, v + q["extra"], 0.0)
