"""Slow fit of one time-dependent scalar so the simulated Ip follows the measured Ip.

The fitted scalar is a diagnostic of physics the model lacks; it is not a
hard constraint. Ip responds to every scalar through the resistive circuit,
so the plant is close to an integrator, dIp/dt ≈ S·Ip·Δx. A velocity-form PI
controller with gain 1/(S τ_fit) and integral time 4 τ_fit gives a closed loop
of roughly τ_fit with no steady offset on a drifting target. The relative
error is low-passed first because Ip carries ~1 % step-to-step noise.

Scalars
    chi_shape   c(t) in χ_e ∝ 1 + c ρ² (needs ``te_shape: ohmic``). Larger c
                peaks Te and lowers Ip.
    sigma_corr  k_σ(t) multiplying the neoclassical conductivity.
    i_ni        I_NI(t)/|Ip_exp|, a Gaussian non-inductive current in the
                current diffusion source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCALARS = ("chi_shape", "sigma_corr", "i_ni")

# Plant gain S [1/s per unit scalar] and its sign, bounds, rate limit per ms.
_DEFAULTS = {
    "chi_shape": dict(gain_per_s=2.0, sign=-1.0, lo=-0.9, hi=6.0, rate_per_ms=0.05),
    "sigma_corr": dict(gain_per_s=7.0, sign=1.0, lo=0.3, hi=3.0, rate_per_ms=0.02),
    "i_ni": dict(gain_per_s=2.0, sign=1.0, lo=0.0, hi=0.4, rate_per_ms=0.01),
}


@dataclass
class FitSpec:
    scalar: str
    kp: float
    ti_ms: float
    tf_ms: float
    sign: float
    lo: float
    hi: float
    rate_per_ms: float
    x_init: float
    sigma_base: float
    rho0: float
    width: float


@dataclass
class FitState:
    x: float
    e_f: float


def is_off(block) -> bool:
    if block in (None, False) or (isinstance(block, str) and block.lower() in ("off", "none", "false")):
        return True
    if isinstance(block, dict):
        return is_off(block.get("scalar", "chi_shape"))
    return False


def fit_spec(cfg, t_ms: float) -> FitSpec | None:
    block = cfg.get("ip_fit", default=None)
    if is_off(block):
        return None
    if not isinstance(block, dict):
        block = {"scalar": str(block)}
    scalar = str(block.get("scalar", "chi_shape"))
    if scalar not in SCALARS:
        raise ValueError(f"ip_fit.scalar must be one of {SCALARS} or off, got {scalar!r}")
    if scalar == "chi_shape" and str(cfg.get("transport", "te_shape", default="analytic")) != "ohmic":
        raise ValueError("ip_fit.scalar: chi_shape needs transport.te_shape: ohmic")
    d = _DEFAULTS[scalar]
    tau = float(block.get("tau_ms", 10.0))
    gain = float(block.get("gain_per_s", d["gain_per_s"]))
    init = {
        "chi_shape": cfg.at("transport", "chi_shape_c", t_ms=t_ms, default=0.0),
        "sigma_corr": 1.0,
        "i_ni": 0.0,
    }[scalar]
    return FitSpec(
        scalar=scalar,
        kp=float(block.get("kp", 1.0 / (gain * tau * 1e-3))),
        ti_ms=float(block.get("ti_ms", 4.0 * tau)),
        tf_ms=float(block.get("filter_ms", 5.0)),
        sign=float(d["sign"]),
        lo=float(block.get("min", d["lo"])),
        hi=float(block.get("max", d["hi"])),
        rate_per_ms=float(block.get("rate_per_ms", d["rate_per_ms"])),
        x_init=float(block.get("init", init)),
        sigma_base=float(block.get("sigma_base", 1.0)),
        rho0=float(block.get("ni_rho0", 0.3)),
        width=float(block.get("ni_width", 0.15)),
    )


def relative_error(ip_exp: float, ip_sim: float, sign_ip: float) -> float:
    """Positive when |Ip_sim| is below the measurement."""
    return float(sign_ip) * (float(ip_exp) - float(ip_sim)) / max(abs(float(ip_exp)), 1.0)


def fit_update(spec: FitSpec, st: FitState | None, err: float, dt_ms: float) -> FitState:
    """One velocity-form PI step with filter, rate limit and bounds."""
    if st is None or not np.isfinite(st.x):
        st = FitState(x=float(np.clip(spec.x_init, spec.lo, spec.hi)), e_f=float(err))
    a = float(dt_ms) / (spec.tf_ms + float(dt_ms)) if spec.tf_ms > 0 else 1.0
    e_f = st.e_f + a * (float(err) - st.e_f)
    dx = spec.sign * spec.kp * ((e_f - st.e_f) + e_f * float(dt_ms) / max(spec.ti_ms, 1e-6))
    lim = spec.rate_per_ms * float(dt_ms)
    dx = float(np.clip(dx, -lim, lim))
    x = float(np.clip(st.x + dx, spec.lo, spec.hi))
    return FitState(x=x, e_f=e_f)


def gaussian_source(rho, F, i_ni: float, rho0: float, width: float) -> np.ndarray:
    """s_j = ΔI_NI,j / F_j on the control volumes of the uniform ρ mesh.

    The deposited current density per unit ρ is Gaussian in ρ and sums to
    ``i_ni``, co-current positive.
    """
    rho = np.asarray(rho, dtype=np.float64)
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    fine = np.linspace(0.0, 1.0, 2001)
    dens = np.exp(-0.5 * ((fine - rho0) / max(width, 1e-3)) ** 2)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(fine))])
    cum = cum / max(cum[-1], 1e-300)
    dI = float(i_ni) * np.diff(np.interp(edges, fine, cum))
    F = np.asarray(F, dtype=np.float64)
    return dI / np.where(np.abs(F) > 1e-8, F, 1e-8)


def enclosed_ni(rho, i_ni: float, rho0: float, width: float) -> np.ndarray:
    """I_NI enclosed by each node."""
    rho = np.asarray(rho, dtype=np.float64)
    fine = np.linspace(0.0, 1.0, 2001)
    dens = np.exp(-0.5 * ((fine - rho0) / max(width, 1e-3)) ** 2)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(fine))])
    return float(i_ni) * np.interp(rho, fine, cum / max(cum[-1], 1e-300))
