"""ECRH-driven non-inductive current for the ramp-up: I_NI = I_ECCD + I_EE (+ bootstrap in the step).

ECCD (closed surfaces, near-Maxwellian), per gyrotron channel:

    I_ECCD = ζ_ch T_e,keV η_abs P_ch / (32.7 n_20 R),     ζ_ch = ζ sin θ_ch / sin 30°,

with T_e, n_e at the deposition radius. Deposition is a Gaussian in ρ at the
EC harmonic (configured per channel, otherwise the one closest to the axis) whose
resonance B = F/R lies between R_in and R_out
(midplane, ρ ≈ |R_res − R_A| / (R_A − R_in) inboard, / (R_out − R_A) outboard); with no resonance inside the plasma the
channel drives no ECCD. ζ is a literature value (0.1–0.3), not fitted.

Energetic electrons (0D stored energy):

    dW/dt = f_conf η_abs P_EC − W / τ_sd,     I_EE = k_EE (W / Ē) e v̄ / (2π R_A),

τ_sd = 2π ε0² m_e² v̄³ / (n_e e⁴ lnΛ) is the energy slowing-down time of an
electron of kinetic energy Ē on the thermal electrons (35 ms at 50 keV and
2·10¹⁸ m⁻³); f_conf = max(0, 1 − ρ_p/a) is the fraction on confined orbits,
with the poloidal gyroradius ρ_p = γ m_e v̄ / (e B_p), B_p = μ0 I_p / (2π a
√((1+κ²)/2)). k_EE combines the fast-electron share of the absorbed power and
the current asymmetry; it is the only calibrated quantity, so W is the stored
energy for η_EE = 1 (an upper bound, ~10 kJ, against ~0.1–1 kJ thermal at
switch 1). The profile is broad, j ∝ 1 − ρ². With ``ee_frac_max`` I_EE is
smoothly limited to that fraction of the plasma Ip (``ee_capped``).

The C0 equilibrium at switch 1 does not contain these profiles, so the sources
are ramped in over ``ramp_ms`` after it. The model sits in the host loop (one step lag): ``NIModel.components`` gives the
``ni_source`` list that ``coupling.step`` adds to the current diffusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cedes.constants import E_CHARGE, MU0

M_E = 9.1093837015e-31
C_LIGHT = 2.99792458e8
EPS0 = 8.8541878128e-12
TWOPI = 2.0 * np.pi
_FINE = np.linspace(0.0, 1.0, 2001)


# ---------------------------------------------------------------- profiles on ρ


def _density(kind: str, rho0: float, width: float) -> np.ndarray:
    """dI/dρ on the fine mesh (unnormalised)."""
    if kind == "gaussian":
        return np.exp(-0.5 * ((_FINE - rho0) / max(width, 1e-3)) ** 2)
    if kind == "parabolic":
        # j ∝ 1 − ρ² with dA ∝ ρ dρ
        return _FINE * np.maximum(1.0 - _FINE ** 2, 0.0)
    raise ValueError(f"ni_source kind must be gaussian or parabolic, got {kind!r}")


def _cumulative(kind: str, rho0: float, width: float) -> np.ndarray:
    d = _density(kind, rho0, width)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(_FINE))])
    return cum / max(cum[-1], 1e-300)


def enclosed(rho, I: float, kind: str = "gaussian", rho0: float = 0.3, width: float = 0.15) -> np.ndarray:
    """Non-inductive current enclosed by each node [A]."""
    return float(I) * np.interp(np.asarray(rho, dtype=np.float64), _FINE, _cumulative(kind, rho0, width))


def source(rho, F, I: float, kind: str = "gaussian", rho0: float = 0.3, width: float = 0.15) -> np.ndarray:
    """s_j = ΔI_j / F_j on the control volumes of the ρ mesh (the current-diffusion source)."""
    rho = np.asarray(rho, dtype=np.float64)
    edges = np.concatenate([[0.0], 0.5 * (rho[1:] + rho[:-1]), [1.0]])
    dI = float(I) * np.diff(np.interp(edges, _FINE, _cumulative(kind, rho0, width)))
    F = np.asarray(F, dtype=np.float64)
    return dI / np.where(np.abs(F) > 1e-8, F, 1e-8)


def parse_sources(block) -> list[dict]:
    """``ni_source``: list of {I_A, kind, rho0, width}; components with I_A = 0 are dropped."""
    out = []
    for c in block or []:
        I = float(c.get("I_A", 0.0))
        if I == 0.0:
            continue
        out.append({"I_A": I, "kind": str(c.get("kind", "gaussian")),
                    "rho0": float(c.get("rho0", 0.3)), "width": float(c.get("width", 0.15))})
    return out


# ---------------------------------------------------------------- physics


def coulomb_log_fast(ne: float, te_eV: float) -> float:
    """ln Λ for fast electrons on thermal electrons (NRL e–e form, T_e > 10 eV)."""
    ne_cc = max(float(ne), 1e10) * 1e-6
    te = max(float(te_eV), 1.0)
    return float(max(23.5 - np.log(np.sqrt(ne_cc) * te ** -1.25)
                     - np.sqrt(1e-5 + (np.log(te) - 2.0) ** 2 / 16.0), 5.0))


def fast_speed(E_eV: float) -> tuple[float, float]:
    """(v, γ) of an electron with kinetic energy ``E_eV``."""
    gamma = 1.0 + float(E_eV) * E_CHARGE / (M_E * C_LIGHT ** 2)
    return C_LIGHT * np.sqrt(1.0 - 1.0 / gamma ** 2), gamma


def slowing_down_time(E_eV: float, ne: float, te_eV: float) -> float:
    """τ_sd = 2π ε0² m_e² v³ / (n_e e⁴ lnΛ) [s]."""
    v, _ = fast_speed(E_eV)
    lnL = coulomb_log_fast(ne, te_eV)
    return float(TWOPI * EPS0 ** 2 * M_E ** 2 * v ** 3 / (max(float(ne), 1e14) * E_CHARGE ** 4 * lnL))


def poloidal_field(Ip: float, a: float, kappa: float) -> float:
    return float(MU0 * abs(Ip) / (TWOPI * max(a, 1e-3) * np.sqrt(0.5 * (1.0 + kappa ** 2))))


def confined_fraction(E_eV: float, Ip: float, a: float, kappa: float) -> float:
    """1 − ρ_p/a, clipped to [0, 1]."""
    v, gamma = fast_speed(E_eV)
    Bp = poloidal_field(Ip, a, kappa)
    if Bp <= 0.0:
        return 0.0
    rho_p = gamma * M_E * v / (E_CHARGE * Bp)
    return float(np.clip(1.0 - rho_p / max(a, 1e-3), 0.0, 1.0))


def eccd_current(zeta: float, te_eV: float, ne: float, R: float, P_W: float) -> float:
    """I = ζ T_keV P / (32.7 n_20 R) [A]."""
    return float(zeta * (te_eV * 1e-3) * P_W / (32.7 * max(ne, 1e14) * 1e-20 * max(R, 1e-3)))


def resonance_rho(F: float, freq_ghz: float, R_A: float, R_in: float, R_out: float,
                  harmonics=(1, 2, 3)) -> tuple[float, int]:
    """(ρ, n) of the harmonic in ``harmonics`` resonant inside [R_in, R_out] closest to the axis; (nan, 0) when none."""
    B1 = TWOPI * float(freq_ghz) * 1e9 * M_E / E_CHARGE
    best = (float("nan"), 0)
    for n in harmonics:
        R_res = abs(float(F)) * n / B1
        if R_in <= R_res <= R_out:
            half = (R_A - R_in) if R_res < R_A else (R_out - R_A)
            rho = float(min(abs(R_res - R_A) / max(half, 1e-3), 1.0))
            if not np.isfinite(best[0]) or rho < best[0]:
                best = (rho, int(n))
    return best


def profile_value(rho: float, core: float, edge: float, alpha: float, beta: float) -> float:
    base = max(1.0 - float(rho) ** float(alpha), 0.0)
    return float(edge + (core - edge) * base ** float(beta))


# ---------------------------------------------------------------- model


@dataclass
class Channel:
    index: int
    freq_ghz: float
    power_kw: float
    theta_deg: float
    harmonic: int = 0


@dataclass
class NIParams:
    enabled: bool = True
    # False: the components are computed and logged but not put into the current diffusion.
    apply: bool = True
    zeta: float = 0.2
    theta_ref_deg: float = 30.0
    eta_abs: float = 0.5
    eccd_width: float = 0.25
    ramp_ms: float = 5.0
    E_fast_eV: float = 50.0e3
    k_ee: float = 0.0
    W_max_J: float = 2.0e4
    ee_frac_max: float = 0.0
    ee_kind: str = "parabolic"
    eccd: bool = True
    channels: list = field(default_factory=lambda: [Channel(0, 28.0, 160.0, 10.0), Channel(3, 50.0, 240.0, 30.0)])
    threshold_kv: float = 10.0
    ua_threshold_kv: float = 5.0
    te_edge_eV: float = 10.0

    @classmethod
    def from_cfg(cls, block: dict | None) -> "NIParams":
        b = dict(block or {})
        kw = {}
        for k, v in b.items():
            if k == "channels":
                kw[k] = [Channel(int(c["index"]), float(c["freq_ghz"]), float(c["power_kw"]),
                                 float(c.get("theta_deg", 0.0)), int(c.get("harmonic", 0))) for c in v]
            elif k in cls.__dataclass_fields__:
                f = cls.__dataclass_fields__[k].type
                kw[k] = bool(v) if f in ("bool", bool) else (str(v) if f in ("str", str) else float(v))
        return cls(**kw)


@dataclass
class NIState:
    W_J: float = 0.0
    t_ms: float = float("nan")


class NIModel:
    """Host-side I_NI: ``update`` advances W_EE over a step; ``components`` returns the ``ni_source`` list."""

    def __init__(self, par: NIParams, experiment):
        self.par = par
        self.exp = experiment
        self.st = NIState()
        self.t_start = float("-inf")
        from cedes.closure import gyrotrons_on
        idx = [c.index for c in par.channels]
        self._on = gyrotrons_on(experiment, idx, par.threshold_kv, par.ua_threshold_kv)

    def channel_power_W(self, t_ms: float) -> np.ndarray:
        """Rated power × on/off per channel at ``t_ms`` [W] (absorption not applied)."""
        on = np.array([np.interp(t_ms, self.exp.t_ms, self._on[:, j]) for j in range(self._on.shape[1])])
        return np.array([c.power_kw * 1e3 for c in self.par.channels]) * (on > 0.5)

    def update(self, t0_ms: float, t1_ms: float, rec, alpha_ne: float = 2.0, beta_ne: float = 1.0) -> None:
        """Exact exponential update of W over [t0, t1] with the source and τ_sd frozen at ``rec``."""
        p = self.par
        dt = max(float(t1_ms) - float(t0_ms), 0.0) * 1e-3
        P = p.eta_abs * float(np.sum(self.channel_power_W(0.5 * (t0_ms + t1_ms))))
        ne = max(float(rec.ne0), 1e16) * shape_average(alpha_ne, beta_ne)
        tau = slowing_down_time(p.E_fast_eV, ne, max(rec.te0, 10.0))
        S = confined_fraction(p.E_fast_eV, rec.Ip, rec.a, rec.kappa) * P
        e = np.exp(-dt / tau)
        self.st.W_J = float(min(self.st.W_J * e + S * tau * (1.0 - e), p.W_max_J))
        self.st.t_ms = float(t1_ms)

    def init_steady(self, t_ms: float, rec, alpha_ne: float = 2.0, beta_ne: float = 1.0) -> None:
        """W at the source/slowing-down balance (ECRH has been on for ~200 ms at switch 1)."""
        p = self.par
        P = p.eta_abs * float(np.sum(self.channel_power_W(t_ms)))
        ne = max(float(rec.ne0), 1e16) * shape_average(alpha_ne, beta_ne)
        tau = slowing_down_time(p.E_fast_eV, ne, max(rec.te0, 10.0))
        self.st.W_J = float(min(confined_fraction(p.E_fast_eV, rec.Ip, rec.a, rec.kappa) * P * tau, p.W_max_J))
        self.st.t_ms = float(t_ms)

    def ee_current(self, rec) -> float:
        if self.par.k_ee <= 0.0:
            return 0.0
        v, _ = fast_speed(self.par.E_fast_eV)
        N = self.st.W_J / (self.par.E_fast_eV * E_CHARGE)
        return float(self.par.k_ee * N * E_CHARGE * v / (TWOPI * max(rec.R_A, 1e-3)))

    def eccd(self, t_ms: float, rec, F: float, alpha_te=2.0, beta_te=1.0, alpha_ne=2.0, beta_ne=1.0) -> list[dict]:
        p = self.par
        if not p.eccd:
            return []
        out = []
        P = self.channel_power_W(t_ms)
        for c, Pc in zip(p.channels, P):
            if Pc <= 0.0:
                continue
            rho, n = resonance_rho(F, c.freq_ghz, rec.R_A, rec.R_in, rec.R_out,
                                   (c.harmonic,) if c.harmonic > 0 else (1, 2, 3))
            if not np.isfinite(rho):
                continue
            te = profile_value(rho, rec.te0, p.te_edge_eV, alpha_te, beta_te)
            ne = profile_value(rho, rec.ne0, 0.1 * rec.ne0, alpha_ne, beta_ne)
            zeta = p.zeta * np.sin(np.radians(c.theta_deg)) / np.sin(np.radians(p.theta_ref_deg))
            I = eccd_current(zeta, te, ne, rec.R_A, p.eta_abs * Pc) * np.sign(rec.Ip or 1.0)
            out.append({"I_A": I, "kind": "gaussian", "rho0": rho, "width": p.eccd_width,
                        "channel": c.index, "harmonic": n})
        return out

    def components(self, t_ms: float, rec, F: float, **shape) -> list[dict]:
        """``ni_source`` entries; after ``t_start`` (switch 1) they are ramped in linearly over ``ramp_ms``."""
        if not self.par.enabled:
            return []
        comps = self.eccd(t_ms, rec, F, **shape)
        I_ee = ee_capped(self.ee_current(rec), rec.Ip, self.par.ee_frac_max) * np.sign(rec.Ip or 1.0)
        if I_ee != 0.0:
            comps.append({"I_A": I_ee, "kind": self.par.ee_kind, "rho0": 0.0, "width": 1.0, "channel": "ee"})
        f = 1.0 if self.par.ramp_ms <= 0.0 else float(np.clip((t_ms - self.t_start) / self.par.ramp_ms, 0.0, 1.0))
        for c in comps:
            c["I_A"] *= f
        return comps


def ee_capped(I_ee: float, Ip: float, frac_max: float, p: float = 4.0) -> float:
    """Smooth min(I_ee, frac_max·|Ip|); ``frac_max`` ≤ 0 leaves I_ee unchanged.

    The fast electrons carry part of Ip, so I_EE cannot exceed it; without the
    cap the steady-state W at switch 1 gives I_EE > Ip at 40–70 kA and a
    negative ohmic current that the step does not survive.
    """
    if frac_max <= 0.0 or I_ee <= 0.0:
        return float(I_ee)
    cap = frac_max * max(abs(float(Ip)), 1.0)
    return float(I_ee * (1.0 + (I_ee / cap) ** p) ** (-1.0 / p))


def shape_average(alpha: float, beta: float) -> float:
    """∫₀¹ (1 − ρ^α)^β 2ρ dρ: the area average of the prescribed shape (edge value neglected)."""
    f = np.maximum(1.0 - _FINE ** float(alpha), 0.0) ** float(beta) * 2.0 * _FINE
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(_FINE)))
