"""Phase B in interpretive mode: the plasma as a fixed-shape current in the circuits, plus a 0D plasma.

Circuits. From breakdown on, the plasma current I_p(t) is prescribed as
IP_EXP minus the sensor pickup (``measured``), or as a straight ramp from
``start_A`` at breakdown to a target I_T at the end of the window
(``linear``). The pickup depends on the passive currents, which the plasma
itself induces. Measured mode iterates that to a fixed point. Linear mode
uses the same linearity: the pickup at the window end is P_0 + k I_T, so
I_T = (mean IP_EXP − P_0) / (1 + k). The plasma enters the circuit equation
through the change of its flux linkage with each conductor, M_ep(t) I_p(t),
with M_ep from the seed shape centred on the measured RP/Z once those are valid.

0D plasma. Electron density n_e, temperature T_e (T_i = ``ti_over_te`` T_e)
and the neutral atom density n_0 of the vessel:

    d(n_e V_p)/dt = n_e n_0 S(T_e) V_p − n_e V_p / τ_p
    d(n_0 V_v)/dt = R_rec n_e V_p / τ_p − n_e n_0 S(T_e) V_p
    dW/dt = (1 − f_rad)(P_OH + η_abs P_EC) − e E_iz n_e n_0 S V_p − W / τ_E

with W = 1.5 e n_e T_e (1 + T_i/T_e) V_p, P_OH = R_p I_p², the Spitzer
plasma resistance R_p = 2π R_0 η_∥ / (π a² κ), S the Voronov fit for atomic
hydrogen and τ_E the ITER IPB98(y,2) scaling times ``h_factor``. It only
gives the order of n_e and T_e before the first Thomson sample; in
interpretive mode it does not feed back on I_p. The prefill pressure is not
measured, so it is a list of levels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from cedes.constants import E_CHARGE, TWOPI
from cedes.startup.seed_current import SeedShape, mutual_with_conductors, seed_centre
from cedes.startup.vacuum import KNOWN, N_CIRC, integrate, unknown_index

K_BOLTZ = 1.380649e-23
T_ROOM = 293.0


# ---------------------------------------------------------------- circuits with the seed plasma


@dataclass
class PhaseBResult:
    t_ms: np.ndarray
    I_e: np.ndarray
    Ip: np.ndarray
    R0: np.ndarray
    Z0: np.ndarray
    pickup: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def I_pass(self) -> np.ndarray:
        return self.I_e[:, N_CIRC:]

    def at(self, t_ms: float) -> int:
        return int(np.argmin(np.abs(self.t_ms - float(t_ms))))


def plasma_linkage(tables, R0, Z0, sigma: float, kind: str = "gauss", radius: float = 0.25) -> np.ndarray:
    """M_ep(t) for every sample [H], shape (n_t, n_e); centres repeat, so they are cached."""
    out = np.empty((np.size(R0), np.asarray(tables.M_ey).shape[0]))
    cache: dict = {}
    for i, (r, z) in enumerate(zip(np.round(R0, 4), np.round(Z0, 4))):
        key = (float(r), float(z))
        if key not in cache:
            cache[key] = mutual_with_conductors(tables, SeedShape(key[0], key[1], sigma, kind, radius))
        out[i] = cache[key]
    return out


def coupled_circuits(tables, experiment, R_e, sensor, t0_ms: float, t1_ms: float, dt_ms: float,
                     t_bd_ms: float, sigma: float = 0.12, use_measured_centre: bool = True,
                     n_iter: int = 12, tol_A: float = 1.0, Ip_override=None, kind: str = "gauss",
                     radius: float = 0.25) -> PhaseBResult:
    """Circuits from ``t0_ms`` with the interpretive plasma current switched on at ``t_bd_ms``.

    ``R_e`` single-turn resistances (with the vessel multipliers). Before
    breakdown the plasma current is zero; afterwards it is IP_EXP minus the
    pickup of this run's own passive currents, iterated to a fixed point.
    ``Ip_override`` (A on the run's clock) prescribes I_p instead (tests, predictive runs).
    """
    n = int(round((t1_ms - t0_ms) / dt_ms)) + 1
    t = t0_ms + dt_ms * np.arange(n)
    series = experiment.coils_series(include_vs=True)
    I_known = np.column_stack([np.interp(t, experiment.t_ms, series[:, j]) for j in range(series.shape[1])])
    R0, Z0 = seed_centre(experiment, t, use_measured=use_measured_centre)
    M_ep = plasma_linkage(tables, R0, Z0, sigma, kind, radius)
    u = unknown_index(np.asarray(tables.M_ee).shape[0], KNOWN)
    on = t >= t_bd_ms
    sign = 1.0
    if Ip_override is None:
        ip_meas = np.interp(t, experiment.t_ms, experiment.Ip)
        sign = float(np.sign(ip_meas[np.argmax(np.abs(ip_meas))]) or 1.0)
        Ip = np.zeros(n)
    else:
        Ip = np.where(on, np.asarray(Ip_override, dtype=np.float64), 0.0)
    I_e = None
    hist = []
    for it in range(n_iter if Ip_override is None else 1):
        psi_p = M_ep[:, u] * Ip[:, None]
        drive = -np.diff(psi_p, axis=0)
        I_e = integrate(tables.M_ee, R_e, I_known, dt_ms * 1e-3, KNOWN, drive=drive)
        if Ip_override is not None:
            break
        pick = sensor.pickup(I_e[:, N_CIRC:])
        Ip_new = np.where(on, sign * np.maximum(sign * (ip_meas - pick), 0.0), 0.0)
        change = float(np.max(np.abs(Ip_new - Ip)))
        hist.append(change)
        Ip = Ip_new
        if change < tol_A:
            psi_p = M_ep[:, u] * Ip[:, None]
            I_e = integrate(tables.M_ee, R_e, I_known, dt_ms * 1e-3, KNOWN, drive=-np.diff(psi_p, axis=0))
            break
    pick = sensor.pickup(I_e[:, N_CIRC:])
    return PhaseBResult(t, I_e, Ip, R0, Z0, pick,
                        {"t_bd_ms": float(t_bd_ms), "sigma": float(sigma), "kind": kind, "radius": float(radius),
                         "iterations": hist,
                         "sign_ip": sign, "dt_ms": float(dt_ms)})


def breakdown_target(experiment, t_b_ms: float, smooth_ms: float) -> tuple[float, float]:
    """7-point mean of IP_EXP on a window centred at ``t_b_ms``, and the sign of IP_EXP.

    The sign is taken where |IP_EXP| is largest, the same rule as ``coupled_circuits``.
    """
    tau = float(smooth_ms)
    times = float(t_b_ms) + (np.arange(7, dtype=np.float64) / 6.0 - 0.5) * tau
    ip = np.asarray(experiment.Ip, dtype=np.float64)
    samples = np.interp(times, np.asarray(experiment.t_ms, dtype=np.float64), ip)
    sign = float(np.sign(ip[int(np.argmax(np.abs(ip)))]) or 1.0)
    return float(np.mean(samples)), sign


def linear_ip(t, t_bd, t_b, I0, I_T) -> np.ndarray:
    """Plasma current: 0 before breakdown, then a straight line from I0 to I_T, then I_T."""
    t = np.asarray(t, dtype=np.float64)
    t_bd = float(t_bd)
    t_b = float(t_b)
    span = t_b - t_bd
    if span <= 0.0:
        raise ValueError(f"breakdown window ends at {t_b} ms, not after {t_bd} ms")
    frac = np.clip((t - t_bd) / span, 0.0, 1.0)
    ramp = float(I0) + (float(I_T) - float(I0)) * frac
    return np.where(t < t_bd, 0.0, ramp)


def coupled_circuits_linear(tables, experiment, R_e, sensor, t0_ms: float, t1_ms: float, dt_ms: float,
                            t_bd_ms: float, t_b_ms: float, I0, target_cfg=None, n_iter: int = 12,
                            tol_A: float = 1.0, sigma: float = 0.12, use_measured_centre: bool = True,
                            kind: str = "gauss", radius: float = 0.25) -> PhaseBResult:
    """Phase B with a linear plasma current, and a closed-form I_T.

    ``I0`` is the current at ``t_bd_ms`` [A]. ``None`` means IP_EXP(t_bd) minus
    the pickup of this same ramp (``start: measured``). ``target_cfg['target_A']``
    fixes I_T and does not read IP_EXP. Otherwise I_T is the 3 ms mean of IP_EXP
    at ``t_b_ms`` minus the pickup of the ramp that ends at that I_T:

        P(t_b) = P_0 + k I_T,    I_T = (Ī_exp − P_0) / (1 + k),

    with P_0 the pickup of the I_T = 0 ramp and k from a second ramp at
    ε · 50 kA. The third integration is the result. ``meta['sign_ip']`` is the
    sign of IP_EXP: ``coupled_circuits`` leaves it at +1 when ``Ip_override`` is set.
    """
    target_cfg = dict(target_cfg or {})
    explicit = target_cfg.get("target_A", None)
    smooth = float(target_cfg.get("smooth_ms", 3.0))
    t_key = target_cfg.get("t_ms", None)
    t_eval = float(t_b_ms if t_key is None else t_key)
    subtract = bool(target_cfg.get("subtract_pickup", True))
    quantity = str(target_cfg.get("quantity", "IP_EXP"))
    if explicit is None and quantity != "IP_EXP":
        raise ValueError(f"linear breakdown target quantity must be IP_EXP, got {quantity!r}")
    measured_start = I0 is None

    def drive(I0_A, I_T):
        n = int(round((float(t1_ms) - float(t0_ms)) / float(dt_ms))) + 1
        t = float(t0_ms) + float(dt_ms) * np.arange(n)
        wave = linear_ip(t, t_bd_ms, t_b_ms, I0_A, I_T)
        return coupled_circuits(
            tables, experiment, R_e, sensor, t0_ms, t1_ms, dt_ms, t_bd_ms,
            sigma=sigma, use_measured_centre=use_measured_centre, n_iter=1, tol_A=tol_A,
            Ip_override=wave, kind=kind, radius=radius)

    def wrong_sign(I_T, sign):
        raise RuntimeError(
            f"linear breakdown: I_T={float(I_T):.6g} A does not have the sign of IP_EXP ({float(sign):+.0f})")

    def solve_IT(I0_A, I_bar, sign):
        """Return (result, I_T, k, residual). The result was integrated at that I_T."""
        if not subtract:
            I_T = float(I_bar)
            if float(sign) * I_T <= 0.0:
                wrong_sign(I_T, sign)
            pb = drive(I0_A, I_T)
            P = float(pb.pickup[pb.at(t_b_ms)])
            return pb, I_T, float("nan"), float(I_bar) - I_T - P
        pb0 = drive(I0_A, 0.0)
        P0 = float(pb0.pickup[pb0.at(t_b_ms)])
        I_ref = float(sign) * 50.0e3
        pb1 = drive(I0_A, I_ref)
        k = (float(pb1.pickup[pb1.at(t_b_ms)]) - P0) / I_ref
        if abs(1.0 + k) < 1e-8:
            raise RuntimeError("linear breakdown: pickup gain 1+k is singular")
        I_T = (float(I_bar) - P0) / (1.0 + k)
        if float(sign) * I_T <= 0.0:
            wrong_sign(I_T, sign)
        pb = drive(I0_A, I_T)
        resid = float(I_bar) - I_T - float(pb.pickup[pb.at(t_b_ms)])
        if abs(resid) < 1.0:
            return pb, I_T, float(k), float(resid)
        guess = float(I_T)
        for _ in range(int(n_iter)):
            pb = drive(I0_A, guess)
            resid = float(I_bar) - guess - float(pb.pickup[pb.at(t_b_ms)])
            if abs(resid) < 1.0:
                return pb, guess, float(k), float(resid)
            guess = float(I_bar) - float(pb.pickup[pb.at(t_b_ms)])
            if float(sign) * guess <= 0.0:
                wrong_sign(guess, sign)
        raise RuntimeError(
            f"linear breakdown: |Ī_exp − I_T − pickup| = {abs(resid):.3g} A after {int(n_iter)} iterations")

    def stamp(pb, I_T, I0_A, I_bar, sign, k, resid):
        if float(sign) * float(I_T) <= 0.0:
            wrong_sign(I_T, sign)
        pb.meta.update({
            "ip_mode": "linear",
            "sign_ip": float(sign),
            "I_target_A": float(I_T),
            "I_bar_exp_A": float(I_bar),
            "pickup_tb_A": float(pb.pickup[pb.at(t_b_ms)]),
            "k_pickup": float(k),
            "start_A": float(I0_A),
            "target_residual_A": float(resid),
        })
        return pb

    if explicit is not None:
        I_T = float(explicit)
        sign = float(np.sign(I_T) or 1.0)
        I0_A = 0.0 if measured_start else float(I0)
        if measured_start:
            ip_bd = float(np.interp(float(t_bd_ms), experiment.t_ms, experiment.Ip))
            pb = drive(I0_A, I_T)
            for _ in range(6):
                I0_new = ip_bd - float(pb.pickup[pb.at(t_bd_ms)])
                if abs(I0_new - I0_A) < 1.0:
                    break
                I0_A = I0_new
                pb = drive(I0_A, I_T)
            else:
                raise RuntimeError("linear breakdown: measured start did not converge")
        else:
            pb = drive(I0_A, I_T)
        return stamp(pb, I_T, I0_A, float("nan"), sign, float("nan"), float("nan"))

    I_bar, sign = breakdown_target(experiment, t_eval, smooth)
    if not measured_start:
        pb, I_T, k, resid = solve_IT(float(I0), I_bar, sign)
        return stamp(pb, I_T, float(I0), I_bar, sign, k, resid)

    ip_bd = float(np.interp(float(t_bd_ms), experiment.t_ms, experiment.Ip))
    I0_A = 0.0
    pb, I_T, k, resid = solve_IT(I0_A, I_bar, sign)
    for _ in range(6):
        I0_new = ip_bd - float(pb.pickup[pb.at(t_bd_ms)])
        if abs(I0_new - I0_A) < 1.0:
            break
        I0_A = I0_new
        pb, I_T, k, resid = solve_IT(I0_A, I_bar, sign)
    else:
        raise RuntimeError("linear breakdown: measured start did not converge")
    return stamp(pb, I_T, I0_A, I_bar, sign, k, resid)


# ---------------------------------------------------------------- 0D plasma


def spitzer_eta(te_eV, ne, zeff: float = 2.5) -> np.ndarray:
    """Parallel Spitzer resistivity η = 5.2e-5 Z lnΛ / T_e^1.5 [Ω·m] (NRL formulary)."""
    te = np.maximum(np.asarray(te_eV, dtype=np.float64), 0.5)
    return 5.2e-5 * zeff * coulomb_log(te, ne) / te ** 1.5


def coulomb_log(te_eV, ne) -> np.ndarray:
    """Electron–ion lnΛ (NRL, T_e > 10 eV branch), floored at 5."""
    te = np.maximum(np.asarray(te_eV, dtype=np.float64), 0.5)
    ne_cm = np.maximum(np.asarray(ne, dtype=np.float64), 1e12) * 1e-6
    return np.maximum(24.0 - np.log(np.sqrt(ne_cm) / te), 5.0)


def ionisation_rate(te_eV) -> np.ndarray:
    """⟨σv⟩ for H + e → H⁺ + 2e [m³/s], Voronov (1997): A=2.91e-14, P=0, X=0.232, K=0.39."""
    te = np.maximum(np.asarray(te_eV, dtype=np.float64), 0.3)
    U = 13.6 / te
    return 2.91e-14 * U ** 0.39 * np.exp(-U) / (0.232 + U)


def tau_e_ipb98(Ip_A, B_T, P_W, ne, R, a, kappa, mass: float = 1.0, h: float = 1.0) -> float:
    """IPB98(y,2) energy confinement time [s] (Ip MA, P MW, n 1e19 m⁻³)."""
    Ip = max(abs(float(Ip_A)) * 1e-6, 1e-4)
    P = max(float(P_W) * 1e-6, 1e-4)
    n19 = max(float(ne) * 1e-19, 1e-3)
    eps = float(a) / float(R)
    return h * 0.0562 * Ip ** 0.93 * abs(float(B_T)) ** 0.15 * P ** -0.69 * n19 ** 0.41 \
        * mass ** 0.19 * float(R) ** 1.97 * eps ** 0.58 * float(kappa) ** 0.78


def neutral_density(p_pa: float, atoms_per_molecule: int = 2) -> float:
    return atoms_per_molecule * float(p_pa) / (K_BOLTZ * T_ROOM)


def vessel_volume(tables) -> float:
    """2π ∫ R dA over the grid cells inside the limiter [m³]."""
    m = np.asarray(tables.inside_limiter) > 0.5
    return float(TWOPI * np.sum(np.asarray(tables.RR)[m]) * float(tables.dR) * float(tables.dZ))


@dataclass
class ZeroDParams:
    a_m: float = 0.3
    kappa: float = 1.5
    zeff: float = 2.5
    ti_over_te: float = 0.6
    E_iz_eV: float = 30.0
    tau_p_ms: float = 10.0
    recycling: float = 0.9
    eta_abs: float = 0.5
    f_rad: float = 0.3
    h_factor: float = 1.0
    ne_seed: float = 1.0e15
    te_seed_eV: float = 5.0

    @classmethod
    def from_cfg(cls, block: dict | None) -> "ZeroDParams":
        b = dict(block or {})
        return cls(**{k: float(v) for k, v in b.items() if k in cls.__dataclass_fields__})


@dataclass
class ZeroDResult:
    t_ms: np.ndarray
    ne: np.ndarray
    te_eV: np.ndarray
    n0: np.ndarray
    p_oh: np.ndarray
    p_ec: np.ndarray
    tau_e_s: np.ndarray
    meta: dict = field(default_factory=dict)

    def at(self, t_ms: float) -> dict:
        return {"ne": float(np.interp(t_ms, self.t_ms, self.ne)),
                "te_eV": float(np.interp(t_ms, self.t_ms, self.te_eV)),
                "n0": float(np.interp(t_ms, self.t_ms, self.n0))}


def zerod_rhs(par: ZeroDParams, V_p: float, V_v: float, Ip, R0, P_ec, B_T):
    """Right-hand side in (ln n_e, ln T_e, ln n_0); time in seconds. Returns f(t, y) and a diagnostics hook."""
    fac = 1.5 * (1.0 + par.ti_over_te)

    def parts(t, y):
        ne, te, n0 = np.exp(y)
        S = float(ionisation_rate(te))
        ip = float(Ip(t))
        r0 = float(R0(t))
        eta = float(spitzer_eta(te, ne, par.zeff))
        R_p = TWOPI * r0 * eta / (np.pi * par.a_m ** 2 * par.kappa)
        p_oh = R_p * ip * ip
        p_ec = par.eta_abs * float(P_ec(t))
        p_in = (1.0 - par.f_rad) * (p_oh + p_ec)
        W = fac * E_CHARGE * ne * te * V_p
        tau_e = tau_e_ipb98(ip, B_T, max(p_oh + p_ec, 1.0), ne, r0, par.a_m, par.kappa, h=par.h_factor) \
            if par.h_factor > 0 else np.inf
        tau_p = par.tau_p_ms * 1e-3 if par.tau_p_ms > 0 else np.inf
        iz = ne * n0 * S * V_p
        dNe = iz - ne * V_p / tau_p
        dN0 = par.recycling * ne * V_p / tau_p - iz
        dW = p_in - E_CHARGE * par.E_iz_eV * iz - W / tau_e
        dlne = dNe / (ne * V_p)
        dlnW = dW / max(W, 1e-30)
        return np.array([dlne, dlnW - dlne, dN0 / (n0 * V_v)]), (p_oh, p_ec, tau_e)

    return (lambda t, y: parts(t, y)[0]), parts


def run_zerod(par: ZeroDParams, t_ms, Ip, R0, P_ec_W, B_T: float, V_p: float, V_v: float,
              n0_fill: float, t_bd_ms: float) -> ZeroDResult:
    """Integrate the 0D plasma from ``t_bd_ms`` on the samples ``t_ms`` (BDF, log variables)."""
    t = np.asarray(t_ms, dtype=np.float64)
    ts = t * 1e-3
    Ipf = lambda x: np.interp(x, ts, np.abs(Ip))
    R0f = lambda x: np.interp(x, ts, R0)
    Pf = lambda x: np.interp(x, ts, P_ec_W)
    f, parts = zerod_rhs(par, V_p, V_v, Ipf, R0f, Pf, B_T)
    on = t >= t_bd_ms
    ne = np.zeros_like(t)
    te = np.zeros_like(t)
    n0 = np.full_like(t, n0_fill)
    p_oh = np.zeros_like(t)
    p_ec = np.zeros_like(t)
    tau = np.zeros_like(t)
    if np.any(on):
        i0 = int(np.argmax(on))
        y0 = np.log([par.ne_seed, par.te_seed_eV, n0_fill])
        sol = solve_ivp(f, (ts[i0], ts[-1]), y0, method="BDF", t_eval=ts[i0:], rtol=1e-6, atol=1e-8,
                        max_step=2e-4)
        if not sol.success:
            raise RuntimeError(f"0D integration failed: {sol.message}")
        y = np.exp(sol.y)
        ne[i0:], te[i0:], n0[i0:] = y
        for j, k in enumerate(range(i0, t.size)):
            _, (p_oh[k], p_ec[k], tau[k]) = parts(ts[k], sol.y[:, j])
    return ZeroDResult(t, ne, te, n0, p_oh, p_ec, tau,
                       {"n0_fill": float(n0_fill), "V_p": float(V_p), "V_v": float(V_v), "t_bd_ms": float(t_bd_ms)})


def plasma_volume(R0: float, par: ZeroDParams) -> float:
    return TWOPI * float(R0) * np.pi * par.a_m ** 2 * par.kappa


def toroidal_field(F: float, R: float) -> float:
    return float(F) / float(R)

