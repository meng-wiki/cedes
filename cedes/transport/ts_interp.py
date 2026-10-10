"""Te and ne from the 15-channel Thomson chord by linear interpolation in ρ and in time.

No shape fit. At one time the kept channels are knots in ρ_tor; the profile is piecewise
linear between them, held at the innermost knot for ρ below it, and the value at ρ = 1
is the configured edge (default 0). Between Thomson times each channel is linearly
interpolated, and the spatial interpolation is repeated. ρ of each channel comes from
that shot's CEDES equilibrium (``rho_<shot>.npz``: √ψ_N recorded along the chord).

Point rejection, applied per sample before either interpolation:

1. Non-finite value or uncertainty, value ≤ 0, or uncertainty ≤ 0.
2. Relative uncertainty above 0.5.
3. Te above 3 keV (a single-channel spike; the chord is otherwise below 2 keV).
4. √ψ_N > 1: the channel is outside the last closed surface at that time.

Then, on the kept points of one time:

5. A point is an outlier when at least three other kept points lie within Δρ = 0.22
   (the chord's ρ spacing is about 0.05–0.08, so 0.12 sees only one neighbour each side)
   and it lies more than max(4 σ_nb, 50 % of their median) away from that median. σ_nb is
   the median uncertainty of those neighbours, not the point's own uncertainty: a noisy
   spike must not become a knot. At most three points per quantity per time, the worst
   first.
6. Channels that land within Δρ = 0.02 of each other (the two sides of the same surface)
   are replaced by one inverse-variance weighted knot.
7. Te only: if at least three kept points have ρ < 0.35 and three have ρ > 0.45, and the
   inner median is below 80 % of the outer median, the chord is hollow (14795 at
   520–560 ms), or the lowest-ρ third of the kept points is below 80 % of the median of
   the rest (at least four points). The shape is rejected: every kept Te sample at that
   time is replaced by their median, so the profile is flat between the innermost and
   outermost knots and still falls to the edge value at ρ = 1. Time interpolation then
   runs from this flat chord into the next peaked sample. Dropping the time instead
   would hold the later hot core back to switch 1.

8. A kept point with ρ > 0.92 is not a knot when any point lies inside ρ = 0.92. On the
   65-node mesh that point is one cell from the boundary, and connecting it to 0 at
   ρ = 1 puts the whole temperature drop inside one cell. If every kept point has
   ρ > 0.92 the chord is outside the core: the profile is flat at their median, including
   at ρ = 1, so no gradient is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

T_OFFSET_MS = 500.0
REL_ERR_MAX = 0.5
TE_MAX_KEV = 3.0
CLUSTER_DR = 0.02
OUTLIER_DR = 0.22
OUTLIER_SIGMA = 4.0
OUTLIER_FRAC = 0.5
MAX_OUTLIERS = 3
HOLLOW_RHO_IN = 0.35
HOLLOW_RHO_OUT = 0.45
HOLLOW_RATIO = 0.8
EDGE_RHO = 0.92


@dataclass
class RhoMap:
    """√ψ_N of the 15 channels from a CEDES run, and s → ρ_tor on each snapshot."""

    t_ms: np.ndarray
    s_ch: np.ndarray
    s: np.ndarray
    rho: np.ndarray

    @classmethod
    def load(cls, path: str) -> "RhoMap":
        z = np.load(path)
        return cls(z["t_ms"], z["s_ch"], z["s"], z["rho"])

    def at(self, t_ms: float) -> np.ndarray:
        """ρ_tor of each channel. NaN where √ψ_N > 1 (outside the LCFS)."""
        s = np.array([np.interp(t_ms, self.t_ms, self.s_ch[:, j]) for j in range(self.s_ch.shape[1])])
        k = int(np.argmin(np.abs(self.t_ms - t_ms)))
        rho = np.interp(np.clip(s, 0.0, 1.0), self.s[k], self.rho[k])
        return np.where(s <= 1.0, rho, np.nan)


class ChordProfiles:
    """Raw chord plus the equilibrium map. Values are Te in eV and ne in m⁻³."""

    def __init__(self, frame: pd.DataFrame, rho_map: RhoMap, edge_te: float = 0.0, edge_ne: float = 0.0):
        df = frame.sort_values(["time", "channel"])
        self.t_ms = np.unique(np.round(T_OFFSET_MS + 1.0e3 * df["time"].to_numpy(dtype=np.float64), 3))
        n_t, n_ch = len(self.t_ms), int(df["channel"].nunique())
        self.n_ch = n_ch
        self.rho_map = rho_map
        self.edge = {"te": float(edge_te), "ne": float(edge_ne)}
        self.y = {}
        self.sig = {}
        scale = {"te": 1.0e3, "ne": 1.0e19}
        index = {float(t): i for i, t in enumerate(self.t_ms)}
        for q in ("te", "ne"):
            y = np.full((n_t, n_ch), np.nan)
            sig = np.full((n_t, n_ch), np.nan)
            for t_raw, sl in df.groupby("time", sort=False):
                i = index[float(np.round(T_OFFSET_MS + 1.0e3 * float(t_raw), 3))]
                sl = sl.sort_values("channel")
                y[i] = sl[q].to_numpy(dtype=np.float64) * scale[q]
                sig[i] = sl[f"{q}_error"].to_numpy(dtype=np.float64) * scale[q]
            self.y[q], self.sig[q] = y, sig
        self._rho = np.vstack([self.rho_map.at(t) for t in self.t_ms])
        # Frozen before rule 7 rewrites Te, so the relative-error cut is not reapplied to the median.
        self._ok = {"te": self._point_mask("te"), "ne": self._point_mask("ne")}
        self.bad_time = {"te": self._hollow_times(), "ne": np.zeros(n_t, dtype=bool)}
        self._flatten_hollow()

    def _point_mask(self, q: str) -> np.ndarray:
        y, sig = self.y[q], self.sig[q]
        ok = np.isfinite(y) & np.isfinite(sig) & (y > 0) & (sig > 0) & (sig / y <= REL_ERR_MAX)
        if q == "te":
            ok &= y <= TE_MAX_KEV * 1.0e3
        ok &= np.isfinite(self._rho)
        return ok

    def _point_ok(self, q: str) -> np.ndarray:
        return self._ok[q]

    def _hollow_times(self) -> np.ndarray:
        y, ok, rho = self.y["te"], self._point_ok("te"), self._rho
        out = np.zeros(len(self.t_ms), dtype=bool)
        for i in range(len(self.t_ms)):
            m = ok[i]
            inner, outer = m & (rho[i] < HOLLOW_RHO_IN), m & (rho[i] > HOLLOW_RHO_OUT)
            if inner.sum() >= 3 and outer.sum() >= 3:
                out[i] = float(np.median(y[i, inner])) < HOLLOW_RATIO * float(np.median(y[i, outer]))
            if not out[i] and int(m.sum()) >= 4:
                yy = y[i, m][np.argsort(rho[i, m])]
                n_in = max(3, int(yy.size) // 3)
                out[i] = float(np.median(yy[:n_in])) < HOLLOW_RATIO * float(np.median(yy[n_in:]))
        return out

    def _flatten_hollow(self) -> None:
        """Rule 7: a hollow Te chord becomes the median of its kept points."""
        ok = self._point_ok("te")
        y = self.y["te"]
        for i in np.flatnonzero(self.bad_time["te"]):
            m = ok[i]
            if np.any(m):
                y[i, m] = float(np.median(y[i, m]))

    def hollow_times_ms(self, q: str = "te") -> list[float]:
        return [float(t) for t, b in zip(self.t_ms, self.bad_time[q]) if b]

    def _at_channels(self, q: str, t_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """Time-interpolated (value, σ) of each channel. Invalid samples are not knots."""
        y = self.y[q].copy()
        sig = self.sig[q].copy()
        ok = self._point_ok(q)
        y = np.where(ok, y, np.nan)
        sig = np.where(ok, sig, np.nan)
        out_y = np.full(self.n_ch, np.nan)
        out_s = np.full(self.n_ch, np.nan)
        for j in range(self.n_ch):
            m = np.isfinite(y[:, j])
            if int(m.sum()) >= 2:
                out_y[j] = float(np.interp(t_ms, self.t_ms[m], y[m, j]))
                out_s[j] = float(np.interp(t_ms, self.t_ms[m], sig[m, j]))
            elif int(m.sum()) == 1:
                k = int(np.flatnonzero(m)[0])
                if abs(self.t_ms[k] - t_ms) <= 20.0:
                    out_y[j], out_s[j] = float(y[k, j]), float(sig[k, j])
        return out_y, out_s

    def knots(self, q: str, t_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """(ρ, value) after outlier rejection and same-surface averaging, plus the edge knot."""
        y, sig = self._at_channels(q, t_ms)
        rho = self.rho_map.at(t_ms)
        m = np.isfinite(y) & np.isfinite(sig) & (sig > 0) & np.isfinite(rho)
        rho, y, sig = rho[m], y[m], sig[m]
        if rho.size == 0:
            return np.array([0.0, 1.0]), np.array([self.edge[q], self.edge[q]])
        order = np.argsort(rho)
        rho, y, sig = rho[order], y[order], sig[order]
        keep = np.ones(rho.size, dtype=bool)
        dropped = 0
        while dropped < MAX_OUTLIERS and int(keep.sum()) > 4:
            worst, score = None, 0.0
            idx = np.flatnonzero(keep)
            for i in idx:
                nb = keep & (np.abs(rho - rho[i]) <= OUTLIER_DR) & (np.arange(rho.size) != i)
                if int(nb.sum()) < 3:
                    continue
                med = float(np.median(y[nb]))
                lim = max(OUTLIER_SIGMA * float(np.median(sig[nb])), OUTLIER_FRAC * abs(med))
                if abs(y[i] - med) > lim and abs(y[i] - med) > score:
                    worst, score = i, abs(y[i] - med)
            if worst is None:
                break
            keep[worst] = False
            dropped += 1
        rho, y, sig = rho[keep], y[keep], sig[keep]
        knots_r, knots_y = [], []
        i = 0
        while i < rho.size:
            j = i
            while j + 1 < rho.size and rho[j + 1] - rho[i] <= CLUSTER_DR:
                j += 1
            w = 1.0 / sig[i:j + 1] ** 2
            knots_r.append(float(np.sum(w * rho[i:j + 1]) / np.sum(w)))
            knots_y.append(float(np.sum(w * y[i:j + 1]) / np.sum(w)))
            i = j + 1
        kr = np.asarray(knots_r, dtype=np.float64)
        ky = np.asarray(knots_y, dtype=np.float64)
        if kr.size and not np.any(kr <= EDGE_RHO):
            med = float(np.median(ky))
            return np.array([0.0, 1.0]), np.array([med, med])
        if np.any(kr > EDGE_RHO):
            kr, ky = kr[kr <= EDGE_RHO], ky[kr <= EDGE_RHO]
        if kr.size and kr[-1] >= 1.0 - 1.0e-4:
            ky[-1] = self.edge[q]
            kr[-1] = 1.0
        else:
            kr = np.concatenate([kr, [1.0]])
            ky = np.concatenate([ky, [self.edge[q]]])
        return kr, ky

    def on_rho(self, q: str, t_ms: float, rho) -> tuple[np.ndarray, np.ndarray]:
        """Piecewise-linear profile and d/dρ. Inside the innermost knot the value is held and the slope is 0."""
        rho = np.asarray(rho, dtype=np.float64)
        kr, ky = self.knots(q, t_ms)
        y = np.interp(rho, kr, ky)
        y = np.where(rho < kr[0], ky[0], y)
        dkr = np.diff(kr)
        slopes = np.divide(np.diff(ky), dkr, out=np.zeros(dkr.size), where=dkr > 1.0e-12)
        idx = np.clip(np.searchsorted(kr, rho, side="right") - 1, 0, slopes.size - 1)
        d = slopes[idx]
        d = np.where((rho <= kr[0]) | (rho >= kr[-1]), 0.0, d)
        return y, d


def load_chord(raw_csv: str, rho_npz: str, edge_te: float = 0.0, edge_ne: float = 0.0) -> ChordProfiles:
    return ChordProfiles(pd.read_csv(raw_csv), RhoMap.load(rho_npz), edge_te, edge_ne)
