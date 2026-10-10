"""Thomson-scattering time series at one (R, Z) point."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TSSeries:
    t_ms: np.ndarray
    Te_eV: np.ndarray
    ne: np.ndarray


def load_ts(path: str, shot: int, te_drop_ms: tuple | None = None) -> TSSeries:
    """Points with Te ≤ 50 eV or no density are dropped; Te inside ``te_drop_ms`` = [lo, hi] is NaN (ne kept)."""
    df = pd.read_csv(path)
    df = df[df["shot"] == int(shot)]
    time_name = next(
        c for c in df.columns
        if c.startswith("t_") and c.endswith("_ms") and "exp" not in c
    )
    t = df[time_name].to_numpy(dtype=np.float64)
    Te = df["Te_keV"].to_numpy(dtype=np.float64) * 1.0e3
    ne = df["ne_1e19m3"].to_numpy(dtype=np.float64) * 1.0e19
    ok = (Te > 50.0) & (ne > 0.0) & np.isfinite(Te) & np.isfinite(ne)
    order = np.argsort(t[ok])
    t, Te, ne = t[ok][order], Te[ok][order], ne[ok][order]
    if te_drop_ms is not None:
        lo, hi = (float(x) for x in te_drop_ms)
        Te = np.where((t >= lo) & (t <= hi), np.nan, Te)
    return TSSeries(t_ms=t, Te_eV=Te, ne=ne)


def _nearest(t, y, tq):
    i = int(np.argmin(np.abs(t - tq)))
    return float(y[i]), 0.0


def _bridge(t, y, tq):
    """Linear between the finite neighbours of ``tq`` (a gap wider than the kernel), end values held."""
    t, y = np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.isfinite(y)
    if not np.any(m):
        return float("nan"), 0.0
    return float(np.interp(tq, t[m], y[m])), 0.0


def kernel_regress(t, y, tq, tau_ms: float, eps: float) -> tuple[float, float]:
    """Locally weighted straight line. Returns the value at tq and a 1σ width."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dt = (t - float(tq)) / max(float(tau_ms), 1e-6)
    # Relative errors are measured against the series' own magnitude so the
    # weights stay O(1) whether y is in eV or in m^-3 (ne ~ 1e19).
    finite = np.isfinite(y)
    scale = float(np.median(np.abs(y[finite]))) if np.any(finite) else 0.0
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    w = np.exp(-0.5 * dt ** 2) / np.maximum(eps * np.abs(y) / scale, 1e-12) ** 2
    w = np.where(np.isfinite(w) & finite, w, 0.0)
    w_max = float(np.max(w)) if w.size else 0.0
    if w_max <= 0.0:
        return _bridge(t, y, tq) if not np.all(finite) else _nearest(t, y, tq)
    w = w / w_max
    keep = w > 1e-3
    if int(np.sum(keep)) < 2:
        return _bridge(t, y, tq) if not np.all(finite) else _nearest(t, y, tq)
    x = t[keep] - float(tq)
    yy = y[keep]
    ww = w[keep]
    X = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(ww)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)
    resid = yy - X @ beta
    # Weighted residual variance, two parameters.
    dof = max(int(ww.size) - 2, 1)
    sigma2 = float(np.sum(ww * resid ** 2) / dof)
    xtw = X.T * ww
    cov = sigma2 * np.linalg.pinv(xtw @ X)
    return float(beta[0]), float(np.sqrt(max(cov[0, 0], 0.0)))


def sample_ts(series: TSSeries, t_ms: float, tau_ms: float = 12.0,
              eps_T: float = 0.10, eps_n: float = 0.15,
              mode: str = "kernel") -> dict:
    mode = str(mode).lower()
    if mode == "hold":
        Te, _ = _nearest(series.t_ms, series.Te_eV, t_ms)
        ne, _ = _nearest(series.t_ms, series.ne, t_ms)
        return {"Te_eV": Te, "ne": ne, "Te_sigma": 0.0, "ne_sigma": 0.0}
    if mode == "linear":
        Te = float(np.interp(t_ms, series.t_ms, series.Te_eV))
        ne = float(np.interp(t_ms, series.t_ms, series.ne))
        return {"Te_eV": Te, "ne": ne, "Te_sigma": 0.0, "ne_sigma": 0.0}
    Te, sT = kernel_regress(series.t_ms, series.Te_eV, t_ms, tau_ms, eps_T)
    ne, sn = kernel_regress(series.t_ms, series.ne, t_ms, tau_ms, eps_n)
    return {"Te_eV": Te, "ne": ne, "Te_sigma": sT, "ne_sigma": sn}
