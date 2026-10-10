"""Multi-channel Thomson profiles: shape families, weighted fits, and the fitted tables CEDES reads.

Three families, all functions of the normalised toroidal-flux radius ρ (geo.rho):

power   X = X_e + (X_0 − X_e)(1 − ρ^α)^β                          (X_0, X_e, α, β)
poly    X = Σ_k c_k ρ^{2k}, k = 0..K                                (K+1 coefficients)
mtanh   X = X_e + h·½[1 + tanh((ρ_p − ρ)/w)] + A·max(1 − (ρ/ρ_p)², 0)²
                                                                    (X_e, h, ρ_p, w, A)

Every member has dX/dρ = 0 on the axis (mtanh to within sech²(ρ_p/w)).
Fits are error weighted, with X ≥ 0 on [0, 1] enforced by a penalty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILIES = ("power", "poly4", "poly6", "mtanh")

_GRID = np.linspace(0.0, 1.0, 41)


def _power(rho, p):
    x0, xe, a, b = p
    base = np.maximum(1.0 - np.power(np.clip(rho, 0.0, None), a), 0.0)
    return xe + (x0 - xe) * np.power(base, b)


def _poly(rho, p):
    r2 = np.asarray(rho, dtype=np.float64) ** 2
    return sum(c * r2 ** k for k, c in enumerate(p))


def _mtanh(rho, p):
    xe, h, rp, w, A = p
    rho = np.asarray(rho, dtype=np.float64)
    ped = 0.5 * h * (1.0 + np.tanh((rp - rho) / max(w, 1e-6)))
    core = A * np.maximum(1.0 - (rho / max(rp, 1e-6)) ** 2, 0.0) ** 2
    return xe + ped + core


def evaluate(family: str, rho, p) -> np.ndarray:
    rho = np.asarray(rho, dtype=np.float64)
    if family == "power":
        return _power(rho, p)
    if family.startswith("poly"):
        return _poly(rho, p)
    if family == "mtanh":
        return _mtanh(rho, p)
    raise ValueError(f"unknown profile family {family!r}")


def derivative(family: str, rho, p, h: float = 1e-5) -> np.ndarray:
    """dX/dρ by central differences, one-sided at the ends, 0 on the axis."""
    rho = np.asarray(rho, dtype=np.float64)
    lo = np.clip(rho - h, 0.0, None)
    hi = rho + h
    d = (evaluate(family, hi, p) - evaluate(family, lo, p)) / (hi - lo)
    return np.where(rho <= 0.0, 0.0, d)


def n_params(family: str) -> int:
    return {"power": 4, "poly4": 3, "poly6": 4, "mtanh": 5}[family]


def _starts(family: str, x, y):
    ymax = float(np.max(y))
    if family == "power":
        return [[1.2 * ymax, 0.1 * ymax, a, b] for a, b in ((2.0, 1.0), (2.0, 2.0), (4.0, 1.5), (1.5, 3.0))], \
            ([0.0, 0.0, 2.0, 1.0], [10.0 * ymax, ymax, 12.0, 8.0])
    if family.startswith("poly"):
        k = n_params(family)
        p0 = np.zeros(k)
        p0[0], p0[1] = 1.1 * ymax, -1.0 * ymax
        return [p0], (np.full(k, -np.inf), np.full(k, np.inf))
    if family == "mtanh":
        return [[0.05 * ymax, 0.3 * ymax, rp, 0.08, 0.8 * ymax] for rp in (0.8, 0.9, 0.95)], \
            ([0.0, 0.0, 0.5, 0.02, 0.0], [ymax, 5.0 * ymax, 1.0, 0.4, 10.0 * ymax])
    raise ValueError(family)


@dataclass
class Fit:
    family: str
    p: np.ndarray
    chi2: float
    n: int
    k: int
    ok: bool

    @property
    def dof(self) -> int:
        return max(self.n - self.k, 1)

    @property
    def chi2_red(self) -> float:
        return self.chi2 / self.dof

    @property
    def aic(self) -> float:
        return self.chi2 + 2.0 * self.k

    @property
    def bic(self) -> float:
        return self.chi2 + self.k * np.log(max(self.n, 1))


def fit(family: str, x, y, sig, fixed: dict | None = None, prior=None) -> Fit:
    """Weighted least squares of one family; ``fixed`` = {index: value} holds parameters (shared-shape fits).

    ``prior`` = (x, y, σ) pseudo-points (the edge value) enter the fit but not χ², n or the criteria.
    """
    from scipy.optimize import least_squares

    x, y, sig = (np.asarray(v, dtype=np.float64) for v in (x, y, sig))
    starts, (lo, hi) = _starts(family, x, y)
    xp, yp, sp = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (prior or ([], [], [])))
    fixed = fixed or {}
    free = [i for i in range(n_params(family)) if i not in fixed]
    scale = max(float(np.max(y)), 1e-12)

    def full(q):
        p = np.empty(n_params(family))
        for i, v in fixed.items():
            p[i] = v
        p[free] = q
        return p

    def resid(q):
        p = full(q)
        r = (evaluate(family, x, p) - y) / sig
        rp = (evaluate(family, xp, p) - yp) / sp if xp.size else np.zeros(0)
        neg = np.minimum(evaluate(family, _GRID, p), 0.0) / (1e-3 * scale)
        return np.concatenate([r, rp, neg])

    best = None
    for s in starts:
        q0 = np.clip(np.asarray(s, dtype=np.float64)[free], np.asarray(lo)[free] + 1e-9, np.asarray(hi)[free] - 1e-9)
        try:
            r = least_squares(resid, q0, bounds=(np.asarray(lo)[free], np.asarray(hi)[free]), x_scale="jac",
                              max_nfev=400)
        except ValueError:
            continue
        chi2 = float(np.sum(((evaluate(family, x, full(r.x)) - y) / sig) ** 2))
        if best is None or chi2 < best.chi2:
            best = Fit(family, full(r.x), chi2, int(x.size), len(free), bool(r.success))
    if best is None:
        best = Fit(family, full(np.asarray(starts[0], dtype=np.float64)[free]), np.inf, int(x.size), len(free), False)
    return best


def loo_chi2(family: str, x, y, sig, fixed: dict | None = None, prior=None) -> float:
    """Mean squared normalised error of leave-one-channel-out predictions."""
    x, y, sig = (np.asarray(v, dtype=np.float64) for v in (x, y, sig))
    out = []
    for i in range(x.size):
        m = np.arange(x.size) != i
        if int(np.sum(m)) <= n_params(family) - len(fixed or {}):
            continue
        f = fit(family, x[m], y[m], sig[m], fixed, prior)
        out.append(((evaluate(family, x[i:i + 1], f.p)[0] - y[i]) / sig[i]) ** 2)
    return float(np.mean(out)) if out else float("nan")


def metrics(family: str, p) -> dict:
    """X(0), X(1), peaking X(0)/⟨X⟩ (⟨X⟩ = ∫ X 2ρ dρ) and ρ½ where X − X(1) falls to half its axis value."""
    r = np.linspace(0.0, 1.0, 401)
    x = evaluate(family, r, p)
    avg = float(np.trapezoid(x * 2.0 * r, r))
    d = x - x[-1]
    half = 0.5 * d[0]
    k = np.flatnonzero(d <= half)
    rh = float(r[k[0]]) if k.size and d[0] > 0 else float("nan")
    return {"x0": float(x[0]), "x1": float(x[-1]), "peaking": float(x[0] / avg) if avg > 0 else float("nan"),
            "rho_half": rh}


@dataclass(frozen=True)
class ProfileTable:
    """Fitted Te [eV] and ne [m⁻³] parameters against CEDES time.

    Between table times the profiles (not the parameters) are interpolated linearly; end values are held.
    """
    t_ms: np.ndarray
    family_te: str
    family_ne: str
    p_te: np.ndarray
    p_ne: np.ndarray

    def _bracket(self, t_ms: float):
        t = self.t_ms
        if t_ms <= t[0]:
            return 0, 0, 0.0
        if t_ms >= t[-1]:
            return t.size - 1, t.size - 1, 0.0
        j = int(np.searchsorted(t, t_ms))
        return j - 1, j, float((t_ms - t[j - 1]) / (t[j] - t[j - 1]))

    def _one(self, family, P, rho, t_ms):
        i, j, w = self._bracket(t_ms)
        x = (1.0 - w) * evaluate(family, rho, P[i]) + w * evaluate(family, rho, P[j])
        dx = (1.0 - w) * derivative(family, rho, P[i]) + w * derivative(family, rho, P[j])
        return x, dx

    def profiles(self, rho, t_ms: float, te_floor_eV: float = 10.0, ne_floor: float = 1.0e17):
        """(Te, dTe/dρ, ne, dne/dρ) on ``rho``; Te and ne are held above the floors."""
        te, dte = self._one(self.family_te, self.p_te, rho, t_ms)
        ne, dne = self._one(self.family_ne, self.p_ne, rho, t_ms)
        dte = np.where(te > te_floor_eV, dte, 0.0)
        dne = np.where(ne > ne_floor, dne, 0.0)
        return np.maximum(te, te_floor_eV), dte, np.maximum(ne, ne_floor), dne


def load_table(path: str) -> ProfileTable:
    """CSV written by ``cedes.transport.ts_fit``: t_ms, family_te, family_ne, te_p0.., ne_p0.. (keV, 1e19 m⁻³)."""
    import pandas as pd
    df = pd.read_csv(path).sort_values("t_ms")
    ft, fn = str(df["family_te"].iloc[0]), str(df["family_ne"].iloc[0])
    te = df[[f"te_p{j}" for j in range(n_params(ft))]].to_numpy(dtype=np.float64)
    ne = df[[f"ne_p{j}" for j in range(n_params(fn))]].to_numpy(dtype=np.float64)
    return ProfileTable(df["t_ms"].to_numpy(dtype=np.float64), ft, fn,
                        _rescale(ft, te, 1.0e3), _rescale(fn, ne, 1.0e19))


def _rescale(family: str, P: np.ndarray, k: float) -> np.ndarray:
    """Amplitude parameters × k (power: X_0, X_e; poly: all; mtanh: X_e, h, A)."""
    P = P.copy()
    idx = {"power": [0, 1], "mtanh": [0, 1, 4]}.get(family, list(range(P.shape[1])))
    P[:, idx] *= k
    return P
