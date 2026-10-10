"""0D breakdown criteria and the data events that bound the start-up phases.

Townsend avalanche in hydrogen (Lloyd et al. 1991; de Vries & Gribov 2019)::

    α = A p exp(-B p / E_∥),   α L_c ≥ 1  ⇔  E_∥ ≥ E_min = B p / ln(A p L_c),

with E_∥ ≈ E_φ B_φ/|B|. Lloyd's ohmic condition without pre-ionisation is
E_φ B_φ/B_p ≳ 1 kV/m. ECR breakdown needs EC power and a cyclotron
resonance (B ≈ F/R) inside the limiter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.closure import EC_CHANNELS, EC_POWER_MW, ec_power
from cedes.startup.vacuum import ec_resonance_R

TOWNSEND_A = 3.83     # m⁻¹ Pa⁻¹ (H2)
TOWNSEND_B = 93.8     # V m⁻¹ Pa⁻¹ (H2)
LLOYD_E_BT_BP = 1.0e3  # V/m
# ECRH0 28 GHz, ECRH3 50 GHz (Meng, 2026-10-09).
EC_FREQ_GHZ = {0: 28.0, 3: 50.0}


def townsend_alpha(E_par, p_pa):
    E = np.maximum(np.abs(np.asarray(E_par, dtype=np.float64)), 1e-30)
    p = np.asarray(p_pa, dtype=np.float64)
    return TOWNSEND_A * p * np.exp(-TOWNSEND_B * p / E)


def townsend_E_min(p_pa, L_c) -> float:
    """Smallest E_∥ that gives α L_c = 1; ``inf`` when A p L_c ≤ 1 (no avalanche possible)."""
    arg = TOWNSEND_A * float(p_pa) * float(L_c)
    return float(TOWNSEND_B * p_pa / np.log(arg)) if arg > 1.0 else float("inf")


def lloyd_connection_length(a_eff: float, Bt: float, Bp: float) -> float:
    return 0.25 * float(a_eff) * float(Bt) / max(float(Bp), 1e-12)


@dataclass
class EcResonance:
    channel: int
    freq_ghz: float
    harmonic: int
    R: float
    inside: bool


def ec_resonances(F: float, R_in: float, R_out: float, freq_ghz: dict | None = None,
                  harmonics=(1, 2)) -> list[EcResonance]:
    out = []
    for ch, f in (freq_ghz or EC_FREQ_GHZ).items():
        for n in harmonics:
            R = ec_resonance_R(F, f, n)
            out.append(EcResonance(int(ch), float(f), int(n), R, bool(R_in < R < R_out)))
    return out


@dataclass
class BreakdownAssessment:
    t_ms: float
    p_ec_mw: float
    ecr: bool
    resonances: list
    E_par: float
    L_c: float
    E_Bt_over_Bp: float
    lloyd: bool
    townsend: dict
    ohmic: bool
    verdict: str


def assess(diag, F: float, p_ec_mw: float, R_in: float, R_out: float,
           pressures_pa=(3e-4, 1e-3, 3e-3), freq_ghz: dict | None = None,
           channels_on=None) -> BreakdownAssessment:
    """0D verdict at one time from the vacuum diagnostics (``VacuumDiagnostics``).

    ``ecr`` when EC power is on and a resonance inside the limiter exists;
    ``ohmic`` when α L_c ≥ 1 at some listed pressure and Lloyd's condition
    holds; otherwise ``fail``. ECR takes precedence. Townsend alone is not
    enough: during the CS ramp a few V of loop voltage over L_c ≈ 300 m
    satisfies it at 3 mPa, yet E B_φ/B_p stays ~50–100 V/m, far below the
    ~1 kV/m that drift losses demand without pre-ionisation.
    """
    B = float(np.hypot(diag.Bt, diag.Bp_probe))
    E_par = float(abs(diag.E_phi) * abs(diag.Bt) / max(B, 1e-12))
    res = ec_resonances(F, R_in, R_out, freq_ghz)
    on = None if channels_on is None else {int(c) for c in channels_on}
    ecr = bool(p_ec_mw > 0.0 and any(r.inside and (on is None or r.channel in on) for r in res))
    town = {}
    for p in pressures_pa:
        e_min = townsend_E_min(p, diag.L_c)
        town[f"{p:.0e}"] = {"E_min": e_min, "alpha_Lc": float(townsend_alpha(E_par, p) * diag.L_c),
                            "ok": bool(E_par >= e_min)}
    lloyd = bool(diag.E_Bt_over_Bp >= LLOYD_E_BT_BP)
    ohmic = lloyd and any(v["ok"] for v in town.values())
    verdict = "ecr" if ecr else ("ohmic" if ohmic else "fail")
    return BreakdownAssessment(
        t_ms=float(diag.t_ms), p_ec_mw=float(p_ec_mw), ecr=ecr, resonances=res, E_par=E_par,
        L_c=float(diag.L_c), E_Bt_over_Bp=float(diag.E_Bt_over_Bp), lloyd=lloyd,
        townsend=town, ohmic=ohmic, verdict=verdict,
    )


# ----------------------------------------------------------------------------
# Data events


def ec_power_series(experiment, channels=EC_CHANNELS, power_mw=EC_POWER_MW,
                    threshold_kv: float = 10.0, ua_threshold_kv: float = 5.0) -> np.ndarray:
    return ec_power(experiment, channels, power_mw, threshold_kv, ua_threshold_kv)


def ecrh_on_time(experiment, after_ms: float = 0.0, hold_ms: float = 3.0, **kw) -> float:
    """First CEDES time after ``after_ms`` with EC power on for ``hold_ms``; NaN if never."""
    P = ec_power_series(experiment, **kw)
    return _first_held(experiment.t_ms, P > 0.0, after_ms, hold_ms)


def cs_swing_time(experiment, after_ms: float, rate_a_per_s: float = -1.0e5, smooth_ms: float = 5.0,
                  hold_ms: float = 3.0, search_ms: float = 400.0) -> float:
    """Start of the CS swing-down: after the CS plateau maximum in
    [``after_ms``, ``after_ms + search_ms``], the first time the current per
    turn falls faster than ``rate_a_per_s`` for ``hold_ms``.

    The plateau is not flat (the VS step at ECRH turn-on pulls it down by a
    few kA for ~100 ms), so the search starts at its maximum.
    """
    t = experiment.t_ms
    I = experiment.I_coil[:, 0]
    dt = float(np.median(np.diff(t)))
    n = max(int(round(smooth_ms / dt)), 1)
    Is = np.convolve(I, np.ones(n) / n, mode="same")
    win = (t >= after_ms) & (t <= after_ms + search_ms)
    if not np.any(win):
        return float("nan")
    t_max = float(t[win][np.argmax(Is[win])])
    dIdt = np.gradient(Is, 1e-3 * t)
    return _first_held(t, dIdt < rate_a_per_s, t_max, hold_ms)


def _first_held(t, flag, after_ms: float, hold_ms: float) -> float:
    t = np.asarray(t, dtype=np.float64)
    flag = np.asarray(flag, dtype=bool) & (t >= after_ms)
    dt = float(np.median(np.diff(t)))
    n = max(int(round(hold_ms / dt)), 1)
    run = 0
    for i, f in enumerate(flag):
        run = run + 1 if f else 0
        if run >= n:
            return float(t[i - n + 1])
    return float("nan")
