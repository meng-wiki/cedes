"""Fit the 15-channel Thomson Te, ne profiles of a shot against ρ_tor from a CEDES run.

    python -m cedes.transport.ts_fit RAW.csv RUN_DIR --out TABLE_DIR [--json FITS.json]

RAW.csv has columns shot, time [s], channel, r, z [m], ne, ne_error [1e19 m⁻³], te, te_error [keV];
CEDES time = 500 ms + 1000·time. RUN_DIR/profiles.npz must hold ``s_ch`` (√ψ_N at the channels,
``transport.ts.channels``), ``s`` and ``rho`` snapshots, written by ``cedes.startup.rampup``.

For every Thomson time inside the run each family of ``ts_profile.FAMILIES`` is fitted to Te and ne,
with χ²_red, AIC, BIC and the leave-one-channel-out χ². Channels outside the LCFS, with non-positive
values or errors, relative error above 0.5 or Te above 3 keV are dropped; then up to two outliers per
profile (|r|/σ > 4 and > 3× the median, against the power fit). The table for CEDES is the chosen
family per quantity with a 3-point running median of each parameter in time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.transport import ts_profile as tp

T_OFFSET_MS = 500.0
QUANTITIES = (("te", "Te", "keV"), ("ne", "ne", "1e19 m^-3"))
# The chord reaches only ρ ≈ 0.7, so the LCFS value is a prior pseudo-point at ρ = 1: (value, σ).
EDGE_PRIOR = {"te": (0.02, 0.03), "ne": (0.2, 0.2)}


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["t_ms"] = np.round(T_OFFSET_MS + 1.0e3 * df["time"].to_numpy(dtype=np.float64), 3)
    return df


class ChannelMap:
    """√ψ_N of the channels linear in time between snapshots; ρ_tor from the nearest snapshot's s → ρ."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        if "s_ch" not in z.files:
            raise ValueError(f"{npz_path} has no s_ch; set transport.ts.channels and rerun")
        self.t, self.s_ch, self.s, self.rho = z["t_ms"], z["s_ch"], z["s"], z["rho"]

    def covers(self, t_ms: float) -> bool:
        return self.t[0] - 1e-6 <= t_ms <= self.t[-1] + 1e-6

    def at(self, t_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """(ρ_tor, √ψ_N) of every channel; ρ is NaN outside the LCFS."""
        s = np.array([np.interp(t_ms, self.t, self.s_ch[:, j]) for j in range(self.s_ch.shape[1])])
        k = int(np.argmin(np.abs(self.t - t_ms)))
        r = np.interp(np.minimum(s, 1.0), self.s[k], self.rho[k])
        return np.where(s <= 1.0, r, np.nan), s


def clean(x, y, sig, quantity: str):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(sig) & (y > 0) & (sig > 0) & (sig / np.maximum(y, 1e-12) <= 0.5)
    if quantity == "te":
        ok &= y <= 3.0
    if int(np.sum(ok)) >= 6:
        for _ in range(2):
            idx = np.flatnonzero(ok)
            f = tp.fit("power", x[idx], y[idx], sig[idx])
            r = np.abs(tp.evaluate("power", x[idx], f.p) - y[idx]) / sig[idx]
            j = int(np.argmax(r))
            if r[j] > 4.0 and r[j] > 3.0 * np.median(r) and idx.size > 6:
                ok[idx[j]] = False
            else:
                break
    return ok


def fit_shot(raw: pd.DataFrame, cmap: ChannelMap, t_lo: float, t_hi: float, loo: bool = True,
             edge_prior: dict | None = EDGE_PRIOR) -> list[dict]:
    rows = []
    for t in sorted(raw["t_ms"].unique()):
        if t < t_lo or t > t_hi or not cmap.covers(t):
            continue
        d = raw[raw["t_ms"] == t].sort_values("channel")
        rho, s = cmap.at(t)
        for q, _name, _unit in QUANTITIES:
            y = d[q].to_numpy(dtype=np.float64)
            sig = d[f"{q}_error"].to_numpy(dtype=np.float64)
            ok = clean(rho, y, sig, q)
            row = {"t_ms": float(t), "q": q, "rho": rho.tolist(), "s": s.tolist(), "z": d["z"].tolist(),
                   "y": y.tolist(), "sig": sig.tolist(), "ok": ok.tolist(), "n": int(np.sum(ok)), "fits": {}}
            prior = None if not edge_prior else ([1.0], [edge_prior[q][0]], [edge_prior[q][1]])
            if row["n"] >= 6:
                for fam in tp.FAMILIES:
                    f = tp.fit(fam, rho[ok], y[ok], sig[ok], prior=prior)
                    row["fits"][fam] = {"p": f.p.tolist(), "chi2": f.chi2, "k": f.k, "chi2_red": f.chi2_red,
                                        "aic": f.aic, "bic": f.bic,
                                        "loo": tp.loo_chi2(fam, rho[ok], y[ok], sig[ok], prior=prior) if loo else float("nan")}
            rows.append(row)
    return rows


def summary(rows: list[dict]) -> pd.DataFrame:
    """Per quantity and family: Σχ²/Σdof, median χ²_red, ΣAIC, ΣBIC, mean LOO, wins by BIC and LOO."""
    out = []
    for q, _n, _u in QUANTITIES:
        rs = [r for r in rows if r["q"] == q and r["fits"]]
        if not rs:
            continue
        win_bic = {f: 0 for f in tp.FAMILIES}
        win_loo = {f: 0 for f in tp.FAMILIES}
        for r in rs:
            win_bic[min(r["fits"], key=lambda f: r["fits"][f]["bic"])] += 1
            win_loo[min(r["fits"], key=lambda f: r["fits"][f]["loo"])] += 1
        for fam in tp.FAMILIES:
            fs = [r["fits"][fam] for r in rs]
            chi2 = np.array([f["chi2"] for f in fs])
            dof = np.array([max(r["n"] - f["k"], 1) for r, f in zip(rs, fs)])
            out.append({"q": q, "family": fam, "k": fs[0]["k"], "n_profiles": len(rs),
                        "chi2_red_pooled": float(chi2.sum() / dof.sum()),
                        "chi2_red_median": float(np.median([f["chi2_red"] for f in fs])),
                        "aic_sum": float(np.sum([f["aic"] for f in fs])),
                        "bic_sum": float(np.sum([f["bic"] for f in fs])),
                        "loo_mean": float(np.nanmean([f["loo"] for f in fs])),
                        "loo_median": float(np.nanmedian([f["loo"] for f in fs])),
                        "wins_bic": win_bic[fam], "wins_loo": win_loo[fam]})
    return pd.DataFrame(out)


RHO_GRID = np.linspace(0.0, 1.0, 51)


def smooth_profiles(family: str, P: np.ndarray, k: int = 3) -> np.ndarray:
    """k-point running median in time of the profiles (not of the parameters, which trade off, e.g. α
    against β), refitted to the family on a uniform ρ grid."""
    if k <= 1 or P.shape[0] < k:
        return P
    X = np.array([tp.evaluate(family, RHO_GRID, p) for p in P])
    h = k // 2
    out = []
    for i in range(P.shape[0]):
        y = np.median(X[max(i - h, 0):i + h + 1], axis=0)
        sig = np.full_like(y, 0.01 * max(float(np.max(y)), 1e-12))
        out.append(tp.fit(family, RHO_GRID, y, sig).p)
    return np.array(out)


def peaked(row: dict, family: str) -> bool:
    """False when the fit is hollow: X(0) below X(1), or below 80% of the median of the kept points at ρ < 0.4.

    14795 at 520–560 ms has Te rising with ρ (110–140 eV on axis, several hundred eV further out) and the
    power fit sits on a bound; that profile makes dp/dρ change sign and the equilibrium step fails.
    """
    p = row["fits"][family]["p"]
    x0 = float(tp.evaluate(family, [0.0], p)[0])
    x1 = float(tp.evaluate(family, [1.0], p)[0])
    if x0 < x1:
        return False
    rho, y, ok = (np.asarray(row[k]) for k in ("rho", "y", "ok"))
    inner = np.asarray(ok, dtype=bool) & np.isfinite(rho) & (rho < 0.4)
    return not (int(np.sum(inner)) >= 3 and x0 < 0.8 * float(np.median(y[inner])))


def _flat(family: str, value: float) -> list[float]:
    """A ρ-independent profile of the same family (X(0) = X(1) = value)."""
    n = tp.n_params(family)
    if family == "power":
        return [value, value, 2.0, 1.0]
    if family == "mtanh":
        return [value, 0.0, 0.9, 0.1, 0.0]
    return [value] + [0.0] * (n - 1)


def table(rows: list[dict], family_te: str, family_ne: str, smooth: int = 3) -> pd.DataFrame:
    """CEDES table, one row per Thomson time with both quantities fitted (keV, 1e19 m⁻³).

    A hollow fit (see ``peaked``) is replaced by a flat profile at the median of the kept points, so the
    early 14795 Te (520–560 ms) stays at the measured ~0.1 keV instead of being extrapolated from the
    first peaked time.
    """
    by_t: dict = {}
    for r in rows:
        fam = family_te if r["q"] == "te" else family_ne
        if fam not in r["fits"]:
            continue
        p = r["fits"][fam]["p"]
        if not peaked(r, fam):
            y = np.asarray(r["y"])[np.asarray(r["ok"], dtype=bool)]
            p = _flat(fam, float(np.median(y)))
        by_t.setdefault(r["t_ms"], {})[r["q"]] = p
    ts = sorted(t for t, v in by_t.items() if "te" in v and "ne" in v)
    te = smooth_profiles(family_te, np.array([by_t[t]["te"] for t in ts]), smooth)
    ne = smooth_profiles(family_ne, np.array([by_t[t]["ne"] for t in ts]), smooth)
    df = pd.DataFrame({"t_ms": ts, "family_te": family_te, "family_ne": family_ne})
    for j in range(te.shape[1]):
        df[f"te_p{j}"] = te[:, j]
    for j in range(ne.shape[1]):
        df[f"ne_p{j}"] = ne[:, j]
    return df


def fixed_shape(rows: list[dict], q: str, family: str = "power", edge_prior: dict | None = EDGE_PRIOR) -> dict:
    """Time-invariant shape test: (α, β) shared by all times, X_0(t) and X_e(t) free (same edge prior);
    χ²_red and BIC against the per-time fits."""
    from scipy.optimize import minimize
    rs = [r for r in rows if r["q"] == q and family in r["fits"]]
    data = []
    for r in rs:
        ok = np.asarray(r["ok"])
        data.append((np.asarray(r["rho"])[ok], np.asarray(r["y"])[ok], np.asarray(r["sig"])[ok]))
    prior = None if not edge_prior else ([1.0], [edge_prior[q][0]], [edge_prior[q][1]])

    def total(th):
        a, b = float(np.clip(th[0], 2.0, 12.0)), float(np.clip(th[1], 1.0, 8.0))
        return sum(tp.fit(family, x, y, s, {2: a, 3: b}, prior).chi2 for x, y, s in data)

    P = np.array([r["fits"][family]["p"] for r in rs])
    best = None
    for a0, b0 in ((float(np.median(P[:, 2])), float(np.median(P[:, 3]))), (2.0, 1.0), (3.0, 4.0), (2.0, 6.0)):
        sol = minimize(total, [a0, b0], method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-2, "maxiter": 120})
        if best is None or sol.fun < best.fun:
            best = sol
    a, b = float(np.clip(best.x[0], 2.0, 12.0)), float(np.clip(best.x[1], 1.0, 8.0))
    chi2_fixed = float(best.fun)
    n = int(sum(x.size for x, _, _ in data))
    chi2_free = float(sum(r["fits"][family]["chi2"] for r in rs))
    k_free, k_fixed = 4 * len(rs), 2 * len(rs) + 2
    return {"q": q, "family": family, "alpha": a, "beta": b, "n": n, "n_profiles": len(rs),
            "chi2_red_fixed": chi2_fixed / max(n - k_fixed, 1), "chi2_red_free": chi2_free / max(n - k_free, 1),
            "bic_fixed": chi2_fixed + k_fixed * np.log(n), "bic_free": chi2_free + k_free * np.log(n)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw")
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True, help="directory for ts_fit_<shot>.csv")
    ap.add_argument("--json", default=None, help="all per-time fits")
    ap.add_argument("--t-lo", type=float, default=520.0)
    ap.add_argument("--t-hi", type=float, default=1220.0)
    ap.add_argument("--family-te", default="power")
    ap.add_argument("--family-ne", default="power")
    ap.add_argument("--no-loo", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="read the fits from --json instead of refitting")
    args = ap.parse_args(argv)
    raw = load_raw(args.raw)
    shot = int(raw["shot"].iloc[0])
    if args.reuse:
        rows = json.loads(Path(args.json).read_text())["rows"]
    else:
        rows = fit_shot(raw, ChannelMap(Path(args.run_dir) / "profiles.npz"), args.t_lo, args.t_hi, not args.no_loo)
    print(summary(rows).to_string(index=False))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table(rows, args.family_te, args.family_ne).to_csv(out / f"ts_fit_{shot}.csv", index=False, float_format="%.6g")
    if args.json and not args.reuse:
        Path(args.json).write_text(json.dumps({"shot": shot, "rows": rows}, default=float))


if __name__ == "__main__":
    main()
