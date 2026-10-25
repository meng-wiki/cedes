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
    eccd        I_ECCD(t)/|Ip_exp| in the flux-diffusion source, co-current
                only (x ≥ 0). The profile is ``eccd_profile``: ``uniform``
                (default, j constant on the cross-section), ``gauss``
                (the same ρ Gaussian as ``i_ni``, ``ni_rho0`` / ``ni_width``),
                ``sigma`` (ΔI ∝ σ ΔS, the same shape as the ohmic current),
                or ``current`` (ΔI follows the positive increments of the
                previous step's enclosed current).
                Conductivity is not scaled. ``by_scalar`` holds separate
                limits for ``eccd`` and ``sigma_corr``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCALARS = ("chi_shape", "sigma_corr", "i_ni", "eccd")

# Plant gain S [1/s per unit scalar] and its sign, bounds, rate limit per ms.
_DEFAULTS = {
    "chi_shape": dict(gain_per_s=2.0, sign=-1.0, lo=-0.9, hi=6.0, rate_per_ms=0.05),
    "sigma_corr": dict(gain_per_s=7.0, sign=1.0, lo=0.3, hi=3.0, rate_per_ms=0.02),
    "i_ni": dict(gain_per_s=2.0, sign=1.0, lo=0.0, hi=0.4, rate_per_ms=0.01),
    "eccd": dict(gain_per_s=2.0, sign=1.0, lo=0.0, hi=1.0, rate_per_ms=0.02),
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
    # eccd: gyrotron channels; while none of them is on, the upper bound is 0
    # and x falls at rate_per_ms instead of jumping.
    ecrh_channels: tuple = ()
    # eccd only: "uniform", "gauss", "sigma" (∝ σ ΔS) or "current" (previous I_enc).
    profile: str = "uniform"
    # eccd + current: pull the copied enclosed-current shape toward σ ΔS.
    # 0 leaves the previous shape unchanged.
    shape_relax_ms: float = 0.0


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
    by = block.get("by_scalar") or {}
    if by and not isinstance(by, dict):
        raise ValueError("ip_fit.by_scalar must be a mapping")
    raw_over = by.get(scalar) or {}
    if raw_over and not isinstance(raw_over, dict):
        raise ValueError(f"ip_fit.by_scalar.{scalar} must be a mapping")
    over = dict(raw_over)
    # Per-scalar limits win over the flat keys, so k_σ's [0.3, 4] cannot leak into ECCD.
    merged = {k: v for k, v in block.items() if k != "by_scalar"}
    merged.update(over)
    d = _DEFAULTS[scalar]
    tau = float(merged.get("tau_ms", 10.0))
    gain = float(merged.get("gain_per_s", d["gain_per_s"]))
    init = {
        "chi_shape": cfg.at("transport", "chi_shape_c", t_ms=t_ms, default=0.0),
        "sigma_corr": 1.0,
        "i_ni": 0.0,
        "eccd": 0.0,
    }[scalar]
    lo = float(merged.get("min", d["lo"]))
    hi = float(merged.get("max", d["hi"]))
    if scalar == "eccd" and not (lo >= 0.0 and hi > lo):
        raise ValueError("ip_fit: ECCD can only add current, min must be ≥ 0")
    profile = str(merged.get("eccd_profile", "uniform"))
    if profile not in ("uniform", "gauss", "sigma", "current"):
        raise ValueError(f"ip_fit.eccd_profile must be uniform, gauss, sigma or current, got {profile!r}")
    return FitSpec(
        scalar=scalar,
        kp=float(merged.get("kp", 1.0 / (gain * tau * 1e-3))),
        ti_ms=float(merged.get("ti_ms", 4.0 * tau)),
        tf_ms=float(merged.get("filter_ms", 5.0)),
        sign=float(d["sign"]),
        lo=lo,
        hi=hi,
        rate_per_ms=float(merged.get("rate_per_ms", d["rate_per_ms"])),
        x_init=float(merged.get("init", init)),
        sigma_base=float(merged.get("sigma_base", 1.0)),
        rho0=float(merged.get("ni_rho0", 0.3)),
        width=float(merged.get("ni_width", 0.15)),
        ecrh_channels=tuple(int(c) for c in (merged.get("ecrh_channels") or ())),
        profile=profile,
        shape_relax_ms=float(merged.get("shape_relax_ms", 0.0)),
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
    # A falling upper bound (the ECRH gate sets hi = 0) is approached at the
    # rate limit. Clipping straight to hi would drop tens of kA in one step.
    hi_eff = max(float(spec.hi), float(st.x) - lim)
    x = float(max(min(st.x + dx, hi_eff), float(spec.lo)))
    return FitState(x=x, e_f=e_f)


def shaped_enclosed(enc_shape, I: float) -> np.ndarray:
    """I enclosed by each node when ΔI_j follows the positive increments of ``enc_shape``."""
    y = np.asarray(enc_shape, dtype=np.float64)
    d = np.diff(y, prepend=0.0)
    if np.all(d >= 0.0):
        # Same nodes as scaling the shape; cumsum(diff) would only add roundoff.
        span = float(y[-1] - y[0])
        return float(I) * (y - y[0]) / max(span, 1e-300)
    d = np.maximum(d, 0.0)
    return float(I) * np.cumsum(d) / max(float(np.sum(d)), 1e-300)


def shaped_source(rho, F, enc_shape, I: float) -> np.ndarray:
    enc = shaped_enclosed(enc_shape, I)
    rho = np.asarray(rho, dtype=np.float64)
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    dI = np.diff(np.interp(edges, rho, enc))
    F = np.asarray(F, dtype=np.float64)
    return dI / np.where(np.abs(F) > 1e-8, F, 1e-8)


def fitted_ni(spec: FitSpec, rho, F, V, R_geo, I: float, sigma=None, enc_shape=None, dt_ms=None):
    """Enclosed current and s_j for the fitted non-inductive source.

    Both arrays use one profile: uniform on the cross-section for
    ``eccd`` + ``eccd_profile: uniform``, conductivity-weighted for
    ``sigma``, the previous enclosed-current shape for ``current``,
    otherwise the ρ Gaussian. ``sigma`` is required for the
    conductivity-weighted profile, and ``enc_shape`` for ``current``.

    ``shape_relax_ms`` > 0 mixes the copied current shape toward the
    ohmic (σ ΔS) shape over that time constant. ``dt_ms is None`` does
    not mix, and the default ``shape_relax_ms`` of 0 leaves the copied
    shape unchanged.
    """
    if spec.scalar == "eccd" and spec.profile == "current":
        if enc_shape is None:
            raise ValueError("eccd_profile current needs the enclosed-current shape of the previous step")
        if spec.shape_relax_ms > 0.0 and sigma is not None and dt_ms is not None:
            # A self-copied shape has no restoring force; pull it toward the ohmic (σ ΔS) shape.
            w = 1.0 - np.exp(-float(dt_ms) / spec.shape_relax_ms)
            y = np.asarray(enc_shape, dtype=np.float64)
            enc_shape = ((1.0 - w) * y / max(abs(float(y[-1])), 1e-300)
                         + w * sigma_enclosed(rho, V, R_geo, sigma, 1.0))
        return shaped_enclosed(enc_shape, I), shaped_source(rho, F, enc_shape, I)
    if spec.scalar == "eccd" and spec.profile == "sigma":
        if sigma is None:
            raise ValueError("eccd_profile sigma needs the conductivity of this step")
        return (sigma_enclosed(rho, V, R_geo, sigma, I),
                sigma_source(rho, F, V, R_geo, sigma, I))
    if spec.scalar == "eccd" and spec.profile == "uniform":
        return uniform_enclosed(rho, V, R_geo, I), uniform_source(rho, F, V, R_geo, I)
    return (enclosed_ni(rho, I, spec.rho0, spec.width),
            gaussian_source(rho, F, I, spec.rho0, spec.width))


def sigma_enclosed(rho, V, R_geo, sigma, I: float) -> np.ndarray:
    """I enclosed by each node when ΔI_j ∝ σ_j ΔS_j."""
    f = area_fraction(V, R_geo)
    dS = np.diff(f, prepend=0.0)
    w = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0) * dS
    return float(I) * np.cumsum(w) / max(float(np.sum(w)), 1e-300)


def sigma_source(rho, F, V, R_geo, sigma, I: float) -> np.ndarray:
    """s_j = ΔI_j / F_j for the conductivity-weighted current."""
    enc = sigma_enclosed(rho, V, R_geo, sigma, I)
    rho = np.asarray(rho, dtype=np.float64)
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    dI = np.diff(np.interp(edges, rho, enc))
    F = np.asarray(F, dtype=np.float64)
    return dI / np.where(np.abs(F) > 1e-8, F, 1e-8)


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


def area_fraction(V, R_geo, rho_out=None, rho=None) -> np.ndarray:
    """S(ρ)/S(1): poloidal area enclosed by each surface, normalised.

    S(ρ) = V(ρ) / (2π R_c(ρ)) with the surface's geometric centre for the area
    centroid (Pappus). Evaluated at ``rho_out`` by interpolation when given.
    """
    V = np.asarray(V, dtype=np.float64)
    R = np.maximum(np.asarray(R_geo, dtype=np.float64), 1e-6)
    S = np.maximum.accumulate(np.maximum(V / (2.0 * np.pi * R), 0.0))
    f = S / max(float(S[-1]), 1e-30)
    if rho_out is None:
        return f
    return np.interp(np.asarray(rho_out, dtype=np.float64), np.asarray(rho, dtype=np.float64), f)


def poloidal_area(V, R_geo) -> float:
    return float(np.asarray(V)[-1] / (2.0 * np.pi * max(float(np.asarray(R_geo)[-1]), 1e-6)))


def uniform_enclosed(rho, V, R_geo, I: float) -> np.ndarray:
    """I_ECCD enclosed by each node for a uniform current density over the cross-section."""
    return float(I) * area_fraction(V, R_geo)


def uniform_source(rho, F, V, R_geo, I: float) -> np.ndarray:
    """s_j = ΔI_j / F_j on the control volumes for the uniform current density."""
    rho = np.asarray(rho, dtype=np.float64)
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    dI = float(I) * np.diff(area_fraction(V, R_geo, edges, rho))
    F = np.asarray(F, dtype=np.float64)
    return dI / np.where(np.abs(F) > 1e-8, F, 1e-8)


@dataclass
class GapSpec:
    """Slow coil-current bias that explains the inner-wall flux gap.

    Absent from a shot's config, the block does not exist and nothing is added
    to the measured coil currents. ``coils`` are 1-indexed measurement circuits.
    ``dg_dI`` and ``dz_dI`` are the fixed ∂g_in/∂I_k and ∂Z_A/∂I_k from a
    one-step scan, one entry per measurement coil.
    """

    coils: tuple
    dg_dI: np.ndarray
    dz_dI: np.ndarray
    window_ms: tuple
    efit_rmin_max: float
    tau_ms: float
    filter_ms: float
    rate_frac_per_ms: float
    max_frac: float
    vloop_max_V: float
    ip_freeze: float
    ip_release: float


def gap_spec(cfg, t_ms: float) -> GapSpec | None:
    """``gap_fit`` on the merged step config. Missing block → None.

    ``t_ms`` selects nothing: the window is applied by the caller, so a resume
    inside the window still sees the block.
    """
    del t_ms
    block = cfg.get("gap_fit", default=None)
    if block in (None, False) or (isinstance(block, str) and str(block).lower() in ("off", "none", "false")):
        return None
    if not isinstance(block, dict):
        raise ValueError("gap_fit must be a mapping")
    coils = tuple(int(c) for c in block.get("coils", ()))
    if not coils:
        raise ValueError("gap_fit.coils must name at least one measurement coil")
    dg = np.asarray(block.get("dg_dI", []), dtype=np.float64).ravel()
    dz = np.asarray(block.get("dz_dI", []), dtype=np.float64).ravel()
    if dg.size != 11 or dz.size != 11:
        raise ValueError("gap_fit.dg_dI and dz_dI must each have 11 entries")
    window = block.get("window_ms", [0.0, 0.0])
    guard = block.get("ip_guard", [0.02, 0.015])
    return GapSpec(
        coils=coils,
        dg_dI=dg,
        dz_dI=dz,
        window_ms=(float(window[0]), float(window[1])),
        efit_rmin_max=float(block.get("efit_rmin_max", 0.28)),
        tau_ms=float(block.get("tau_ms", 30.0)),
        filter_ms=float(block.get("filter_ms", 10.0)),
        rate_frac_per_ms=float(block.get("rate_frac_per_ms", 0.002)),
        max_frac=float(block.get("max_frac", 0.05)),
        vloop_max_V=float(block.get("vloop_max_V", 0.05)),
        ip_freeze=float(guard[0]),
        ip_release=float(guard[1]),
    )


def gap_pattern(M_p, dZ_dI, dg_dI, coils) -> np.ndarray:
    """Unit coil pattern with Σ M_pk p_k = 0, Σ (∂Z/∂I_k) p_k = 0, and ∂g_in/∂b maximised.

    Coils outside ``coils`` (1-indexed) stay at zero. The sign is chosen so
    ∂g_in/∂b = dg · p ≥ 0. A zero projection (no direction left in the
    nullspace) returns zeros.
    """
    M = np.asarray(M_p, dtype=np.float64).ravel()
    dZ = np.asarray(dZ_dI, dtype=np.float64).ravel()
    dg = np.asarray(dg_dI, dtype=np.float64).ravel()
    p = np.zeros(M.size, dtype=np.float64)
    idx = [int(c) - 1 for c in coils if 0 <= int(c) - 1 < M.size]
    if not idx:
        return p
    g = dg[idx]
    C = np.vstack([M[idx], dZ[idx]])
    _u, s, vt = np.linalg.svd(C, full_matrices=True)
    tol = 1e-10 * (float(s[0]) if s.size else 1.0)
    rank = int(np.sum(s > tol)) if s.size else 0
    null = vt[rank:].T
    if null.size == 0:
        return p
    v = null @ (null.T @ g)
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-30:
        return p
    p[idx] = v / nrm
    return p


def gap_frozen(rel_avg: float, was_frozen: bool, freeze_at: float, release_at: float) -> bool:
    """Latch the bias when the 10 ms Ip error reaches ``freeze_at``, release at ``release_at``.

    Between the two levels the previous latch is kept, so 2 % freezes and 1.5 % releases.
    """
    a = abs(float(rel_avg))
    if was_frozen:
        return not (a <= float(release_at))
    return a >= float(freeze_at)


def gap_ip_average(hist, t_ms: float, rel: float, window_ms: float = 10.0):
    """Append ``(t_ms, rel)`` and return the mean over the last ``window_ms``."""
    row = np.array([[float(t_ms), float(rel)]], dtype=np.float64)
    if hist is None or np.size(hist) == 0:
        hist = row
    else:
        hist = np.vstack([np.asarray(hist, dtype=np.float64), row])
    keep = hist[:, 0] >= float(t_ms) - float(window_ms) - 1e-9
    hist = hist[keep]
    if hist.shape[0] > 32:
        hist = hist[-32:]
    return float(np.mean(hist[:, 1])), hist


def clip_gap_bias(b_cmd, pattern, bias_prev, I_coil, M_p, dt_ms, rate_frac, max_frac, vloop_max):
    """Per-coil fraction limits, then a uniform scale so |ΔΨ/Δt| stays under ``vloop_max``.

    Returns ``(bias, b_applied, vloop)``. ``b_applied`` is the component along
    the unit pattern, so the PI state tracks the bias that was actually applied.
    """
    p = np.asarray(pattern, dtype=np.float64).ravel()
    I = np.abs(np.asarray(I_coil, dtype=np.float64).ravel()[:p.size])
    prev = np.zeros(p.size, dtype=np.float64) if bias_prev is None else np.asarray(bias_prev, dtype=np.float64).ravel()
    if prev.size != p.size:
        prev = np.zeros(p.size, dtype=np.float64)
    if float(np.linalg.norm(p)) < 1e-30:
        return prev.copy(), float(np.dot(prev, p)), 0.0
    des = float(b_cmd) * p
    lim = float(max_frac) * np.maximum(I, 1.0)
    des = np.clip(des, -lim, lim)
    step = float(rate_frac) * np.maximum(I, 1.0) * float(dt_ms)
    des = np.clip(des, prev - step, prev + step)
    M = np.asarray(M_p, dtype=np.float64).ravel()[:p.size]
    dpsi = float(np.dot(M, des - prev))
    dt_s = max(float(dt_ms) * 1e-3, 1e-9)
    vloop = dpsi / dt_s
    if abs(vloop) > float(vloop_max) > 0.0 and abs(dpsi) > 0.0:
        alpha = (float(vloop_max) * dt_s) / abs(dpsi)
        des = prev + alpha * (des - prev)
        dpsi = float(np.dot(M, des - prev))
        vloop = dpsi / dt_s
    return des, float(np.dot(des, p)), float(vloop)


def gap_update(spec: GapSpec, st, err: float, dt_ms: float, pattern, I_coil, M_p, drive: bool, frozen: bool):
    """One PI step on the bias amplitude. ``drive`` false holds the applied bias.

    The plant gain is ∂g_in/∂b of this step's pattern, so the velocity-form PI
    has the same closed-loop time as ``ip_fit``. Rate, amplitude and loop-voltage
    limits are applied after the PI and the integrator is set to the applied value.
    """
    prev_b = 0.0 if st is None or not np.isfinite(getattr(st, "x", np.nan)) else float(st.x)
    prev_e = 0.0 if st is None else float(st.e_f)
    gain = abs(float(np.dot(np.asarray(spec.dg_dI, dtype=np.float64).ravel(), np.asarray(pattern, dtype=np.float64).ravel())))
    gain = max(gain, 1e-12)
    pi = FitSpec(
        scalar="eccd", kp=1.0 / (gain * spec.tau_ms * 1e-3), ti_ms=4.0 * spec.tau_ms,
        tf_ms=spec.filter_ms, sign=1.0, lo=-1.0e12, hi=1.0e12, rate_per_ms=1.0e12,
        x_init=0.0, sigma_base=1.0, rho0=0.0, width=1.0,
    )
    updated = fit_update(pi, None if st is None else FitState(prev_b, prev_e), float(err), float(dt_ms))
    if not drive or frozen:
        return FitState(x=prev_b, e_f=updated.e_f), None
    return updated, updated.x
