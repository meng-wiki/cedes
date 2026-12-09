"""Te and ne anchored to one Thomson point, and the GS pressure gradient.

The Te shape is either the (α, β) family or a normalised table supplied in
``KineticState.te_shape`` (``te_shape: ohmic``, see ``ohmic_shape``).

Te and ne stay exactly on the Thomson anchor, including during the first few
milliseconds. The checkpoint pressure is blended only into the Grad–Shafranov
source p', so β_p does not jump and the Thomson residual stays at roundoff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.constants import E_CHARGE, PI
from cedes.equilibrium.profiles import resample


@dataclass
class KineticState:
    alpha_te: float
    beta_te: float
    te0: float
    ne0: float
    r0: float
    t0_ms: float
    frozen_te0: bool = False
    frozen_ne0: bool = False
    # Normalised Te shape on the uniform ρ_tor nodes when ``te_shape: ohmic``.
    te_shape: np.ndarray | None = None
    # ne/ne0 on the uniform ρ_tor nodes after a sawtooth crash; None means the (α, β) family.
    ne_shape: np.ndarray | None = None


def dilution(zeff: float, z_imp: float) -> tuple[float, float, float]:
    z = float(z_imp)
    zeff = float(zeff)
    ni = (z - zeff) / (z - 1.0)
    nz = (zeff - 1.0) / (z * (z - 1.0))
    return ni, nz, 1.0 + 0.0  # placeholder replaced below


def pressure_factor(ti_over_te: float, zeff: float, z_imp: float) -> float:
    z = float(z_imp)
    ni = (z - float(zeff)) / (z - 1.0)
    nz = (float(zeff) - 1.0) / (z * (z - 1.0))
    return 1.0 + float(ti_over_te) * (ni + nz)


def _shape(rho, core, edge, alpha, beta):
    rho = np.asarray(rho, dtype=np.float64)
    base = np.maximum(1.0 - np.power(rho, alpha), 0.0)
    return edge + (core - edge) * np.power(base, beta)


def _dshape(rho, core, edge, alpha, beta):
    rho = np.asarray(rho, dtype=np.float64)
    base = np.maximum(1.0 - np.power(rho, alpha), 0.0)
    # d/dρ (1-ρ^α)^β = β (1-ρ^α)^{β-1} (-α ρ^{α-1})
    with np.errstate(divide="ignore", invalid="ignore"):
        deriv = beta * np.power(base, beta - 1.0) * (-alpha * np.power(rho, alpha - 1.0))
    deriv = np.where(base <= 0.0, 0.0, deriv)
    deriv = np.where((rho <= 0.0) & (alpha > 1.0), 0.0, deriv)
    deriv = np.nan_to_num(deriv, nan=0.0, posinf=0.0, neginf=0.0)
    return (core - edge) * deriv


def anchor_core(x_ts, x_edge, rho_ts, alpha, beta):
    denom = (1.0 - rho_ts ** alpha) ** beta
    if abs(denom) < 1e-8:
        return None
    return float(x_edge + (x_ts - x_edge) / denom)


def pressure_from_pprime(s, pprime, psi_A, psi_B):
    """p(s) with p(edge)=0, integrating dp/dψ = p' along s = √ψ_N."""
    s = np.asarray(s, dtype=np.float64)
    pprime = np.asarray(pprime, dtype=np.float64)
    dpds = pprime * (2.0 * s * (psi_B - psi_A))
    p = np.zeros_like(s)
    for i in range(s.size - 2, -1, -1):
        dp = 0.5 * (dpds[i] + dpds[i + 1]) * (s[i + 1] - s[i])
        p[i] = p[i + 1] - dp
    return np.maximum(p, 0.0)


def fit_te_shape(rho, p_ck, ne_shape_over_ne0, te_edge, te0_guess):
    """Gauss–Newton for (α, β) so p_ck / ne matches the Te shape on ρ≤0.95.

    The amplitude is divided out; only the shape is fitted. Bounds α∈[1,6], β∈[1,4].
    """
    rho = np.asarray(rho, dtype=np.float64)
    m = (rho <= 0.95) & (rho >= 0.0)
    x = rho[m]
    target = np.asarray(p_ck, dtype=np.float64)[m] / np.maximum(ne_shape_over_ne0[m], 1e-6)
    target = target / max(target[0], 1e-12)
    def model(a, b):
        te = _shape(x, te0_guess, te_edge, a, b)
        return te / max(te[0], 1e-12)

    def polish(a0, b0):
        a, b = float(a0), float(b0)
        y = model(a, b)
        for _ in range(16):
            base = y
            da = (model(min(a + 1e-3, 6.0), b) - base) / 1e-3
            db = (model(a, min(b + 1e-3, 4.0)) - base) / 1e-3
            J = np.column_stack([da, db])
            step, *_ = np.linalg.lstsq(J, target - base, rcond=None)
            a = float(np.clip(a + step[0], 1.0, 6.0))
            b = float(np.clip(b + step[1], 1.0, 4.0))
            y = model(a, b)
        return a, b, y

    best = None
    for a0, b0 in ((2.0, 1.5), (1.0, 1.0), (4.0, 1.0), (2.0, 3.0), (6.0, 2.0)):
        a, b, y = polish(a0, b0)
        resid = float(np.sqrt(np.mean((target - y) ** 2)) / (np.sqrt(np.mean(target ** 2)) + 1e-12))
        if best is None or resid < best[2]:
            best = (a, b, resid)
    return best


def _gs_pprime(dp, rho, s_nodes, t_ms, geo, sign_ip, state, knobs, pprime_ck):
    """p'(s) for the GS table from dp/dρ, blended in from the checkpoint p' over ``blend_ms``."""
    q = np.asarray(geo.q, dtype=np.float64)
    Phi = max(float(geo.Phi_b), 1e-12)
    grad = np.zeros_like(rho)
    outer = rho > 0
    grad[outer] = -sign_ip * dp[outer] * PI * q[outer] / (rho[outer] * Phi)
    grad[0] = grad[1] if grad.size > 1 else 0.0
    # Checkpoint p' lives on its own s mesh; put both on the geometry s nodes.
    s = np.asarray(s_nodes, dtype=np.float64)
    # grad is tabulated on geo.rho, and geo.s is the matching √ψ_N.
    p_kin = resample(np.asarray(geo.s), grad, s)
    w = min(1.0, max(0.0, (t_ms - state.t0_ms) / max(knobs["blend_ms"], 1e-6)))
    p_ck = resample(pprime_ck[0], pprime_ck[1], s)
    return (1.0 - w) * p_ck + w * p_kin, p_kin, w


def _kinetic_ts_fit(rho, s_nodes, t_ms, ts, knobs, geo, sign_ip, state: KineticState, pprime_ck, rho_ts):
    """``transport.profiles: ts_fit``: Te and ne from the multi-channel Thomson fit table, amplitude included."""
    rho = np.asarray(geo.rho, dtype=np.float64)
    tab = knobs["ts_table"]
    Te, dTe, ne, dne = tab.profiles(rho, t_ms, te_floor_eV=knobs["te_edge"])
    Te = knobs["te_scale"] * Te + knobs["te_offset"]
    dTe = knobs["te_scale"] * dTe
    ne = knobs["ne_scale"] * ne + knobs["ne_offset"]
    dne = knobs["ne_scale"] * dne
    factor = pressure_factor(knobs["ti_over_te"], knobs["zeff"], knobs["z_imp"])
    dp = E_CHARGE * factor * (dne * Te + ne * dTe)
    pprime, p_kin, w = _gs_pprime(dp, rho, s_nodes, t_ms, geo, sign_ip, state, knobs, pprime_ck)
    te0, ne0 = float(Te[0]), float(ne[0])
    state = KineticState(state.alpha_te, state.beta_te, te0, ne0, state.r0, state.t0_ms,
                         True, True, None, state.ne_shape)
    te_at = float(np.interp(rho_ts, rho, Te))
    ne_at = float(np.interp(rho_ts, rho, ne))
    return {
        "Te": Te, "ne": ne, "pprime": pprime, "pprime_kin": p_kin,
        "te0": te0, "ne0": ne0, "rho_ts": rho_ts, "Te_ts": te_at, "ne_ts": ne_at,
        "te_target": knobs["te_scale"] * ts["Te_eV"] + knobs["te_offset"],
        "ne_target": knobs["ne_scale"] * ts["ne"] + knobs["ne_offset"],
        "state": state, "blend": w,
        "p_avg_proxy": float(np.mean(E_CHARGE * factor * ne * Te)),
    }


def _supplied_channel_rho(rho_ch, n_ch: int):
    """ρ_tor mapped on the previous step's surfaces. None keeps ``rho_<shot>.npz``.

    The array is already ρ. It is not mapped again through the equilibrium being solved.
    """
    if rho_ch is None:
        return None
    rho = np.asarray(rho_ch, dtype=np.float64)
    if rho.shape != (n_ch,):
        raise ValueError(f"Thomson ρ has length {rho.size}, the chord has {n_ch} channels")
    return rho


def _kinetic_ts_interp(rho, s_nodes, t_ms, ts, knobs, geo, sign_ip, state: KineticState, pprime_ck, rho_ts):
    """``transport.profiles: ts_interp``: piecewise-linear Te and ne from the Thomson chord.

    ``knobs['rho_ch']`` is ρ_tor of the 15 channels on the previous step's surfaces.
    Without it the chord falls back to ``rho_<shot>.npz``. The mathematical profile is
    0 at ρ = 1. Sauter conductivity is unusable at Te = 0, so the solver then holds Te
    at ``te_edge`` and ne at 10¹⁷ m⁻³ and zeroes the derivative there.
    """
    rho = np.asarray(geo.rho, dtype=np.float64)
    chord = knobs["ts_chord"]
    rho_ch = _supplied_channel_rho(knobs.get("rho_ch"), chord.n_ch)
    Te, dTe = chord.on_rho("te", t_ms, rho, rho_ch)
    ne, dne = chord.on_rho("ne", t_ms, rho, rho_ch)
    Te = knobs["te_scale"] * Te + knobs["te_offset"]
    dTe = knobs["te_scale"] * dTe
    ne = knobs["ne_scale"] * ne + knobs["ne_offset"]
    dne = knobs["ne_scale"] * dne
    te_floor = float(knobs["te_edge"])
    ne_floor = 1.0e17
    dTe = np.where(Te > te_floor, dTe, 0.0)
    dne = np.where(ne > ne_floor, dne, 0.0)
    Te = np.maximum(Te, te_floor)
    ne = np.maximum(ne, ne_floor)
    factor = pressure_factor(knobs["ti_over_te"], knobs["zeff"], knobs["z_imp"])
    dp = E_CHARGE * factor * (dne * Te + ne * dTe)
    pprime, p_kin, w = _gs_pprime(dp, rho, s_nodes, t_ms, geo, sign_ip, state, knobs, pprime_ck)
    te0, ne0 = float(Te[0]), float(ne[0])
    state = KineticState(state.alpha_te, state.beta_te, te0, ne0, state.r0, state.t0_ms,
                         True, True, None, state.ne_shape)
    te_at = float(np.interp(rho_ts, rho, Te))
    ne_at = float(np.interp(rho_ts, rho, ne))
    return {
        "Te": Te, "ne": ne, "pprime": pprime, "pprime_kin": p_kin,
        "te0": te0, "ne0": ne0, "rho_ts": rho_ts, "Te_ts": te_at, "ne_ts": ne_at,
        "te_target": knobs["te_scale"] * ts["Te_eV"] + knobs["te_offset"],
        "ne_target": knobs["ne_scale"] * ts["ne"] + knobs["ne_offset"],
        "state": state, "blend": w,
        "p_avg_proxy": float(np.mean(E_CHARGE * factor * ne * Te)),
    }


def kinetic_at(rho, s_nodes, t_ms, ts, knobs, geo, psi_A, psi_B, sign_ip, state: KineticState,
               pprime_ck, mask_contains_ts: bool, rho_ts: float):
    """Profiles at one time. Returns dict with Te, ne, pprime for the GS table."""
    if knobs.get("ts_chord") is not None:
        return _kinetic_ts_interp(rho, s_nodes, t_ms, ts, knobs, geo, sign_ip, state, pprime_ck, rho_ts)
    if knobs.get("ts_table") is not None:
        return _kinetic_ts_fit(rho, s_nodes, t_ms, ts, knobs, geo, sign_ip, state, pprime_ck, rho_ts)
    te_edge = knobs["te_edge"]
    ne_frac = knobs["ne_edge_frac"]
    alpha_n = knobs["alpha_ne"]
    beta_n = knobs["beta_ne"]
    factor = pressure_factor(knobs["ti_over_te"], knobs["zeff"], knobs["z_imp"])
    te_ts = knobs["te_scale"] * ts["Te_eV"] + knobs["te_offset"]
    ne_ts = knobs["ne_scale"] * ts["ne"] + knobs["ne_offset"]
    use_te = knobs["te0_override"]
    use_ne = knobs["ne0_override"]
    te0, ne0 = state.te0, state.ne0
    anchored_te = False
    anchored_ne = False
    rho = np.asarray(geo.rho, dtype=np.float64)
    shape = state.te_shape if knobs.get("te_shape", "analytic") == "ohmic" else None
    if use_te == use_te:  # not NaN
        te0 = use_te
    elif mask_contains_ts and rho_ts <= 0.9:
        if shape is None:
            got = anchor_core(te_ts, te_edge, rho_ts, state.alpha_te, state.beta_te)
        else:
            f_ts = float(np.interp(rho_ts, rho, shape))
            got = None if f_ts < 1e-8 else float(te_edge + (te_ts - te_edge) / f_ts)
        te0 = state.te0 if got is None else got
        anchored_te = got is not None
    if use_ne == use_ne:
        ne0 = use_ne
    elif mask_contains_ts and rho_ts <= 0.9:
        anchored_ne = True
        ne_edge = ne_frac * max(ne0, 1.0)
        # ne_edge depends on ne0, so solve the anchor analytically.
        # ne = ne_edge + (ne0-ne_edge) f, ne_edge = frac*ne0
        # ne_ts = frac*ne0 + (ne0 - frac*ne0) f = ne0 (frac + (1-frac) f)
        if state.ne_shape is None:
            f = (max(1.0 - rho_ts ** alpha_n, 0.0)) ** beta_n
            denom = ne_frac + (1.0 - ne_frac) * f
        else:
            denom = float(np.interp(rho_ts, rho, state.ne_shape))
        ne0 = ne_ts / max(denom, 1e-8)
    ne_edge = ne_frac * ne0
    if shape is None:
        Te = _shape(rho, te0, te_edge, state.alpha_te, state.beta_te)
        dTe = _dshape(rho, te0, te_edge, state.alpha_te, state.beta_te)
    else:
        from cedes.transport.ohmic_shape import shape_derivative
        Te = te_edge + (te0 - te_edge) * np.asarray(shape)
        dTe = (te0 - te_edge) * shape_derivative(rho, shape)
    if state.ne_shape is None:
        ne = _shape(rho, ne0, ne_edge, alpha_n, beta_n)
        dne = _dshape(rho, ne0, ne_edge, alpha_n, beta_n)
    else:
        from cedes.transport.ohmic_shape import shape_derivative
        ne = ne0 * np.asarray(state.ne_shape)
        dne = ne0 * shape_derivative(rho, state.ne_shape)
    dp = E_CHARGE * factor * (dne * Te + ne * dTe)
    pprime, p_kin, w = _gs_pprime(dp, rho, s_nodes, t_ms, geo, sign_ip, state, knobs, pprime_ck)
    state = KineticState(state.alpha_te, state.beta_te, te0, ne0, state.r0, state.t0_ms,
                         not mask_contains_ts or rho_ts > 0.9,
                         not mask_contains_ts or rho_ts > 0.9, state.te_shape, state.ne_shape)
    if anchored_te:
        te_at_ts = te_ts
    elif shape is None:
        te_at_ts = float(_shape(np.array([rho_ts]), te0, te_edge, state.alpha_te, state.beta_te)[0])
    else:
        te_at_ts = float(np.interp(rho_ts, rho, Te))
    return {
        "Te": Te, "ne": ne, "pprime": pprime, "pprime_kin": p_kin,
        "te0": te0, "ne0": ne0, "rho_ts": rho_ts,
        "Te_ts": te_at_ts,
        "ne_ts": ne_ts if anchored_ne else (
            float(_shape(np.array([rho_ts]), ne0, ne_edge, alpha_n, beta_n)[0]) if state.ne_shape is None
            else float(np.interp(rho_ts, rho, ne))),
        "te_target": te_ts, "ne_target": ne_ts,
        "state": state, "blend": w,
        "p_avg_proxy": float(np.mean(E_CHARGE * factor * ne * Te)),
    }


def kinetic_evolved(rho, s_nodes, t_ms, ts, knobs, geo, sign_ip, state: KineticState,
                    pprime_ck, rho_ts, Te, Ti, ne):
    """Same dictionary as ``kinetic_at``, plus ``Ti``.

    ``ne`` is the density the energy equation used. ``Te`` and ``Ti`` come from
    that equation. ``te_target`` stays the Thomson value and is not used to build ``Te``.
    """
    from cedes.transport.energy import species
    from cedes.transport.ohmic_shape import shape_derivative
    del rho
    rho = np.asarray(geo.rho, dtype=np.float64)
    Te = np.asarray(Te, dtype=np.float64)
    Ti = np.asarray(Ti, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    _n_h, _n_b, n_i, _sigma_z = species(knobs["zeff"], knobs["z_imp"])
    dp = E_CHARGE * (shape_derivative(rho, ne * Te) + n_i * shape_derivative(rho, ne * Ti))
    pprime, p_kin, w = _gs_pprime(dp, rho, s_nodes, t_ms, geo, sign_ip, state, knobs, pprime_ck)
    te0, ne0 = float(Te[0]), float(ne[0])
    te_at = float(np.interp(rho_ts, rho, Te))
    ne_at = float(np.interp(rho_ts, rho, ne))
    te_ts = knobs["te_scale"] * ts["Te_eV"] + knobs["te_offset"]
    ne_ts = knobs["ne_scale"] * ts["ne"] + knobs["ne_offset"]
    state = KineticState(state.alpha_te, state.beta_te, te0, ne0, state.r0, state.t0_ms,
                         True, True, None, state.ne_shape)
    return {
        "Te": Te, "Ti": Ti, "ne": ne, "pprime": pprime, "pprime_kin": p_kin,
        "te0": te0, "ne0": ne0, "rho_ts": rho_ts, "Te_ts": te_at, "ne_ts": ne_at,
        "te_target": te_ts, "ne_target": ne_ts,
        "state": state, "blend": w,
        "p_avg_proxy": float(np.mean(E_CHARGE * (ne * Te + n_i * ne * Ti))),
    }
