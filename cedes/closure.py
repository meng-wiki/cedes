"""Closure for the transport scalar in predictive runs: scalar = f(actuators, kinetic inputs).

Interpretive runs fit the scalar to the measured Ip (``ip_fit``). The closure
replaces that fit with a regularised linear model that never sees Ip:

    x(t) = c0 + c_ecrh·E(t) + c_ne·(n_e,ts/1e19 - n_ref) + c_te·(T_e,ts/keV - T_ref),

clipped to ``bounds``. E(t) is an ECRH proxy: the number of gyrotrons whose
cathode voltage exceeds ``threshold_kv``, passed through a causal first-order
lag ``tau_ms`` (the conductivity follows heating on a confinement time). The
shot file carries voltages only, so the coefficient absorbs the unknown power
per gyrotron. Coefficients come from ridge regression on an interpretive run
(``python -m cedes.calibrate``) and live in a YAML parameter file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

FEATURES = ("ecrh", "ne", "te")


@dataclass
class Closure:
    scalar: str = "sigma_corr"
    const: float = 1.0
    coef: dict = field(default_factory=dict)
    channels: tuple = (0, 1, 2)
    threshold_kv: float = 10.0
    tau_ms: float = 20.0
    ne_ref: float = 1.0
    te_ref: float = 0.7
    bounds: tuple = (0.3, 3.0)
    meta: dict = field(default_factory=dict)

    def features(self, exp, t_ms: float, ts_pt: dict) -> dict:
        return {
            "ecrh": ecrh_proxy(exp, t_ms, self.channels, self.threshold_kv, self.tau_ms),
            "ne": float(ts_pt["ne"]) / 1.0e19 - self.ne_ref,
            "te": float(ts_pt["Te_eV"]) / 1.0e3 - self.te_ref,
        }

    def predict(self, exp, t_ms: float, ts_pt: dict) -> float:
        f = self.features(exp, t_ms, ts_pt)
        x = self.const + sum(float(self.coef.get(k, 0.0)) * f[k] for k in FEATURES)
        return float(np.clip(x, self.bounds[0], self.bounds[1]))

    def to_dict(self) -> dict:
        return {
            "scalar": self.scalar,
            "model": "linear_v1",
            "const": float(self.const),
            "coef": {k: float(self.coef.get(k, 0.0)) for k in FEATURES},
            "ecrh": {"channels": [int(c) for c in self.channels],
                     "threshold_kv": float(self.threshold_kv), "tau_ms": float(self.tau_ms)},
            "ne_ref": float(self.ne_ref),
            "te_ref": float(self.te_ref),
            "bounds": [float(self.bounds[0]), float(self.bounds[1])],
            "calibration": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Closure":
        e = d.get("ecrh", {}) or {}
        return cls(
            scalar=str(d.get("scalar", "sigma_corr")), const=float(d.get("const", 1.0)),
            coef={k: float(v) for k, v in (d.get("coef", {}) or {}).items()},
            channels=tuple(int(c) for c in e.get("channels", (0, 1, 2))),
            threshold_kv=float(e.get("threshold_kv", 10.0)), tau_ms=float(e.get("tau_ms", 20.0)),
            ne_ref=float(d.get("ne_ref", 1.0)), te_ref=float(d.get("te_ref", 0.7)),
            bounds=tuple(float(b) for b in d.get("bounds", (0.3, 3.0))),
            meta=dict(d.get("calibration", {}) or {}),
        )

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True))


@lru_cache(maxsize=8)
def _load(path: str, mtime: float) -> Closure:
    return Closure.from_dict(yaml.safe_load(Path(path).read_text()))


def load_closure(path: Path) -> Closure:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"closure parameter file {p} not found; run python -m cedes.calibrate first")
    return _load(str(p), p.stat().st_mtime)


def gyrotrons_on(exp, channels, threshold_kv: float) -> np.ndarray:
    """Count of gyrotrons with |cathode voltage| above the threshold, on the shot-file clock."""
    uk = np.asarray(exp.ecrh_uk, dtype=np.float64)
    return np.sum(np.abs(uk[:, list(channels)]) > float(threshold_kv), axis=1).astype(np.float64)


def _lagged(t, y, tau_ms: float) -> np.ndarray:
    if tau_ms <= 0.0:
        return np.asarray(y, dtype=np.float64)
    out = np.empty_like(np.asarray(y, dtype=np.float64))
    out[0] = y[0]
    dt = np.diff(np.asarray(t, dtype=np.float64), prepend=t[0])
    a = 1.0 - np.exp(-np.maximum(dt, 0.0) / float(tau_ms))
    for i in range(1, len(out)):
        out[i] = out[i - 1] + a[i] * (y[i] - out[i - 1])
    return out


def ecrh_proxy(exp, t_ms: float, channels, threshold_kv: float, tau_ms: float) -> float:
    """Causal lagged gyrotron count at ``t_ms``; uses only shot-file samples up to ``t_ms``."""
    raw = exp._exp if hasattr(type(exp), "scalar") and hasattr(exp, "_exp") else exp
    cache = raw.__dict__.setdefault("_ecrh_proxy_cache", {})
    key = (tuple(channels), float(threshold_kv), float(tau_ms))
    series = cache.get(key)
    if series is None:
        series = _lagged(exp.t_ms, gyrotrons_on(exp, channels, threshold_kv), tau_ms)
        cache[key] = series
    return float(np.interp(t_ms, exp.t_ms, series))


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float):
    """Intercept unpenalised; features standardised before the penalty. Returns (c0, beta)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.shape[1] == 0:
        return float(np.mean(y)), np.zeros(0)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X - mu) / sd
    A = Z.T @ Z + float(lam) * len(y) * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Z.T @ (y - y.mean()))
    beta = b / sd
    return float(y.mean() - mu @ beta), beta
