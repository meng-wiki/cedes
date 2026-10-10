"""Switch 1 (0D seed → free-boundary GS) and switch 2 (ramp-up settings → flat-top settings).

Both switches use only model quantities and programmed signals (IP_REF, ECRH
on/off); in interpretive mode switch 1 may also use the measured RP/Z. Every
condition must hold for a number of consecutive evaluations, both switches
have an earliest and a latest time, switch 1 can fall back, switch 2 latches.

Switch 1 thresholds (frozen on 14795, see ``Switch1Params``). The plan asked
for I_p ≥ max(3 I_crit, 40 kA) and |R − RP| < 5 cm. On EXL-50U the static
solution started from the seed exists only above I_crit ≈ 28–40 kA (the
external vertical field is weak), and from about 15 kA above that the
solution branch grows to fill the vessel and Newton stalls. A factor of 3
therefore never triggers; the factor is 1 with a 30 kA floor and the
position tolerance 10 cm (current centroid against RP). The window with a
solution is only ~2 ms wide, so ±10 % in I_p already leaves it: the
robustness test uses ±5 % (axis shift < 10 cm), and it stands in for the
consecutive-probe hold, which is 1 at the 0.5 ms probe spacing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cedes.startup import initial_eq as ie
from cedes.startup.seed_current import rp_valid


@dataclass
class Switch1Params:
    k_crit: float = 1.0
    I_min: float = 30.0e3
    area_min: float = 0.30
    clear_min: float = 0.10
    newton_max: int = 15
    lam_bounds: tuple = (0.2, 5.0)
    robust_frac: float = 0.05
    robust_shift_m: float = 0.10
    pos_tol_m: float = 0.10
    use_position: bool = True
    hold: int = 1
    probe_from_frac: float = 0.5
    latest_exp_ms: float = 20.0
    latest_Ip: float = 120.0e3
    fallback_factor: float = 1.25
    max_fallback: int = 3
    fallback_ms: float = 2.0
    watch_ms: float = 5.0
    area_fail: float = 0.15

    @classmethod
    def from_cfg(cls, block: dict | None) -> "Switch1Params":
        kw = {}
        for k, v in dict(block or {}).items():
            if k not in cls.__dataclass_fields__:
                continue
            f = cls.__dataclass_fields__[k]
            if f.type in ("bool", bool):
                kw[k] = bool(v)
            elif f.type in ("int", int):
                kw[k] = int(v)
            elif isinstance(v, (list, tuple)):
                kw[k] = tuple(float(x) for x in v)
            else:
                kw[k] = float(v)
        return cls(**kw)

    def raised(self, n: int) -> "Switch1Params":
        """Thresholds after ``n`` fallbacks: I_1 and the closed area are multiplied by ``fallback_factor``."""
        f = self.fallback_factor ** int(n)
        from dataclasses import replace
        return replace(self, I_min=self.I_min * f, k_crit=self.k_crit * f, area_min=self.area_min * f)


@dataclass
class Probe:
    t_ms: float
    Ip: float
    I_crit: float
    result: object | None
    checks: dict
    ok: bool
    meta: dict = field(default_factory=dict)


def probe(tables, solver, I_e, Ip: float, t_ms: float, R0: float, Z0: float, F_edge: float,
          c0: ie.C0Params, sw: Switch1Params, prev=None, rp=None, z=None, rp_ok=False,
          p0: float | None = None, I_crit_guess: float | None = None, sign_ip: float = 1.0) -> Probe:
    """One switch-1 probe: static solve (not committed) and the S1-a…d conditions."""
    ladder = [5e3, 7e3, 10e3, 14e3, 20e3, 28e3, 40e3, 56e3, 80e3]
    if I_crit_guess is not None and np.isfinite(I_crit_guess):
        k = max(0, ladder.index(I_crit_guess) - 1) if I_crit_guess in ladder else 0
        ladder = ladder[k:]
    c_p = ie.initial_cp(Ip)
    I_crit = ie.critical_current(tables, solver, I_e, R0, Z0, c0.gamma, c_p, F_edge, c0, tuple(ladder), sign_ip)
    I_1 = max(sw.k_crit * I_crit, sw.I_min)
    checks = {"a_current": bool(abs(Ip) >= I_1), "I_1": float(I_1)}
    if not checks["a_current"]:
        return Probe(t_ms, Ip, I_crit, None, checks, False)
    res, seen = ie.continuation(tables, solver, I_e, Ip, c0.gamma, c_p, F_edge, c0, start=prev,
                                R0=R0, Z0=Z0, sign_ip=sign_ip)
    reached = res is not None and res.ok and abs(res.Ip - Ip) <= 1e-6 * max(abs(Ip), 1.0)
    if reached and p0 is not None:
        res = ie.set_pressure(tables, solver, I_e, res, p0, F_edge, c0, sign_ip)
    if reached and sw.use_position and rp_ok and rp is not None:
        res = ie.fit_position(tables, solver, I_e, res, float(rp), F_edge, c0, sign_ip)
    checks["solved"] = bool(reached and res.ok)
    if not checks["solved"]:
        return Probe(t_ms, Ip, I_crit, res, checks, False, {"ladder": seen})
    checks["b_area"] = bool(res.area >= sw.area_min)
    checks["b_clear"] = bool(res.axis_clear_m >= sw.clear_min)
    lam = abs(float(res.eq.lam))
    checks["c_newton"] = bool(res.n_newton <= sw.newton_max)
    checks["c_lambda"] = bool(sw.lam_bounds[0] <= lam <= sw.lam_bounds[1])
    shifts = []
    rob_ok = True
    for f in (1.0 - sw.robust_frac, 1.0 + sw.robust_frac):
        q = ie.evaluate(tables, solver, I_e, res.Ip * f, res.gamma, res.c_p, F_edge, res.eq.psi_pl,
                        res.eq.lam, c0, sign_ip)
        d = float(np.hypot(q.eq.R_A - res.eq.R_A, q.eq.Z_A - res.eq.Z_A)) if q.eq.has_axis else np.inf
        shifts.append(d)
        rob_ok = rob_ok and q.ok and d < sw.robust_shift_m
    checks["c_robust"] = bool(rob_ok)
    if sw.use_position:
        checks["d_rp_valid"] = bool(rp_ok)
        checks["d_position"] = bool(rp_ok and rp is not None and abs(res.R_cur - float(rp)) < sw.pos_tol_m)
    ok = all(v for k, v in checks.items() if k[:2] in ("a_", "b_", "c_", "d_"))
    return Probe(t_ms, Ip, I_crit, res, checks, ok,
                 {"ladder": seen, "robust_shift_m": shifts, "R_mid": res.R_mid, "R_cur": res.R_cur, "area": res.area,
                  "gamma": res.gamma, "lam": lam, "n_newton": res.n_newton, "p0_Pa": ie.axis_pressure(res),
                  "pressure_error": res.meta.get("pressure_error", np.nan)})


@dataclass
class HoldCounter:
    """Consecutive-true counter with a latch."""
    need: int
    count: int = 0
    latched: bool = False

    def update(self, ok: bool) -> bool:
        if self.latched:
            return True
        self.count = self.count + 1 if ok else 0
        if self.count >= self.need:
            self.latched = True
        return self.latched


def rp_valid_for(experiment, t_ms: float, hold_ms: float = 3.0, dt_ms: float = 1.0) -> bool:
    """RP/Z valid at ``t_ms`` and for the ``hold_ms`` before it."""
    ts = np.arange(float(t_ms) - hold_ms, float(t_ms) + 1e-9, dt_ms)
    ok = rp_valid(np.interp(ts, experiment.t_ms, experiment.Rp), np.interp(ts, experiment.t_ms, experiment.Z))
    return bool(np.all(ok))


# ---------------------------------------------------------------- switch 2


@dataclass
class Switch2Params:
    ip_frac: float = 0.95
    ip_frac_earliest: float = 0.9
    rate_max_per_s: float = 2.0
    rate_window_ms: float = 40.0
    dli_max: float = 0.02
    q95_rate_max_per_s: float = 2.0
    window_ms: float = 20.0
    newton_margin: int = 2
    lam_change_max: float = 0.05
    hold_ms: float = 20.0
    blend_ms: float = 20.0
    latest_after_plateau_ms: float = 50.0

    @classmethod
    def from_cfg(cls, block: dict | None) -> "Switch2Params":
        return cls(**{k: float(v) if not isinstance(v, int) else v
                      for k, v in dict(block or {}).items() if k in cls.__dataclass_fields__})


def ip_flat(experiment, frac_plateau: float = 0.98) -> tuple[float, float]:
    """IP_REF plateau value and the time it is first reached (programmed, readable in predictive mode)."""
    ref = np.asarray(experiment.ip_ref, dtype=np.float64)
    i_max = int(np.argmax(np.abs(ref)))
    flat = float(ref[i_max])
    j = int(np.argmax(np.abs(ref) >= frac_plateau * abs(flat)))
    return flat, float(experiment.t_ms[j])


def _slope(t, y):
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t.size < 3 or np.ptp(t) <= 0:
        return np.nan
    return float(np.polyfit(t * 1e-3, y, 1)[0])


def switch2_conditions(hist: list[dict], t_ms: float, I_flat: float, sw: Switch2Params,
                       newton_ref: float) -> dict:
    """S2-a…e on the step history (dicts with t_ms, Ip, li, q95, n_newton, lam, halved)."""
    rec = [h for h in hist if h["t_ms"] >= t_ms - sw.rate_window_ms - 1e-9]
    win = [h for h in hist if h["t_ms"] >= t_ms - sw.window_ms - 1e-9]
    Ip = abs(hist[-1]["Ip"])
    c = {"a_current": Ip >= sw.ip_frac * abs(I_flat), "earliest": Ip >= sw.ip_frac_earliest * abs(I_flat)}
    r = _slope([h["t_ms"] for h in rec], [abs(h["Ip"]) for h in rec])
    c["b_rate"] = bool(np.isfinite(r) and abs(r) / max(Ip, 1.0) < sw.rate_max_per_s)
    li = [h["li"] for h in win]
    c["c_li"] = bool(len(li) >= 2 and np.ptp(li) < sw.dli_max)
    rq = _slope([h["t_ms"] for h in win], [h["q95"] for h in win])
    q = abs(hist[-1]["q95"])
    c["d_q95"] = bool(np.isfinite(rq) and abs(rq) / max(q, 1e-3) < sw.q95_rate_max_per_s)
    nn = [h["n_newton"] for h in win]
    lam = [h["lam"] for h in win]
    c["e_health"] = bool(len(nn) >= 2 and np.median(nn) <= newton_ref + sw.newton_margin
                         and not any(h.get("halved", False) for h in win)
                         and (np.ptp(lam) / max(np.mean(np.abs(lam)), 1e-6)) < sw.lam_change_max)
    c["all"] = bool(c["earliest"] and all(c[k] for k in ("a_current", "b_rate", "c_li", "d_q95", "e_health")))
    return c
