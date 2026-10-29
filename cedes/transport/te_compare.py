"""Thomson comparison for the evolved temperature.

Rules 1–4 are the chord cuts in ``ts_interp``: a finite positive value and
uncertainty, relative uncertainty at most 0.5, Te at most 3 keV, and the
channel inside the last closed surface. Calibration minimises the weighted
square error of those points with ρ < 0.85. Acceptance reads the same points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cedes.transport.ts_interp import REL_ERR_MAX, T_OFFSET_MS, TE_MAX_KEV


def load_chord(path: Path) -> pd.DataFrame:
    """One row per sample. ``t_ms`` is CEDES time (file time is seconds after the 500 ms offset)."""
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "t_ms": np.round(T_OFFSET_MS + 1.0e3 * df["time"].to_numpy(dtype=np.float64), 3),
        "channel": df["channel"].to_numpy(dtype=np.int64),
        "z": df["z"].to_numpy(dtype=np.float64),
        "te": df["te"].to_numpy(dtype=np.float64) * 1.0e3,
        "te_err": df["te_error"].to_numpy(dtype=np.float64) * 1.0e3,
    })
    return out.sort_values(["t_ms", "channel"]).reset_index(drop=True)


def rules_1_to_4(te, err, rho) -> np.ndarray:
    te = np.asarray(te, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    return (
        np.isfinite(te) & np.isfinite(err) & np.isfinite(rho)
        & (te > 0.0) & (err > 0.0) & (err / te <= REL_ERR_MAX)
        & (te <= TE_MAX_KEV * 1.0e3) & (rho <= 1.0)
    )


def _table(run_dir: Path) -> pd.DataFrame:
    run_dir = Path(run_dir)
    for name in ("rampup.csv", "evolution_summary.csv"):
        path = run_dir / name
        if path.is_file():
            return pd.read_csv(path)
    raise FileNotFoundError(f"no rampup.csv or evolution_summary.csv in {run_dir}")


def _profiles(run_dir: Path) -> dict | None:
    path = Path(run_dir) / "profiles.npz"
    if not path.is_file():
        return None
    z = np.load(path)
    return {k: z[k] for k in z.files}


def channel_errors(run_dir: Path, chord: pd.DataFrame, t0: float, t1: float, rho_max: float = 0.85):
    """Model-minus-measurement samples inside the window. Each row is one chord point."""
    prof = _profiles(run_dir)
    if prof is None or "rho_ch" not in prof or "Te" not in prof:
        return pd.DataFrame(columns=["t_ms", "channel", "rho", "te_mod", "te_meas", "te_err", "w"])
    t_prof = np.asarray(prof["t_ms"], dtype=np.float64)
    rows = []
    times = np.unique(chord["t_ms"].to_numpy())
    times = times[(times >= t0) & (times <= t1)]
    for t in times:
        k = int(np.argmin(np.abs(t_prof - t)))
        if abs(float(t_prof[k]) - float(t)) > 15.0:
            continue
        sample = chord[np.isclose(chord["t_ms"], t)].sort_values("channel")
        rho = np.asarray(prof["rho_ch"][k], dtype=np.float64)
        te_prof = np.asarray(prof["Te"][k], dtype=np.float64)
        rho_nodes = np.asarray(prof["rho"][k], dtype=np.float64)
        if sample.shape[0] != rho.shape[0]:
            continue
        te = sample["te"].to_numpy()
        err = sample["te_err"].to_numpy()
        ok = rules_1_to_4(te, err, rho) & (rho < rho_max)
        if not np.any(ok):
            continue
        te_mod = np.interp(rho, rho_nodes, te_prof)
        for i in np.flatnonzero(ok):
            rows.append({
                "t_ms": float(t), "channel": int(sample["channel"].iloc[i]),
                "rho": float(rho[i]), "te_mod": float(te_mod[i]),
                "te_meas": float(te[i]), "te_err": float(err[i]),
                "w": 1.0 / float(err[i]) ** 2,
            })
    return pd.DataFrame(rows)


def weighted_square_error(samples: pd.DataFrame) -> float:
    if samples.empty:
        return float("inf")
    d = samples["te_mod"].to_numpy() - samples["te_meas"].to_numpy()
    return float(np.sum(samples["w"].to_numpy() * d ** 2))


def point_relative(table: pd.DataFrame, t0: float, t1: float) -> float:
    """Mean |te_ts − te_target| / te_target. The R = 0.80 m, Z = −0.02 m point."""
    m = (table["t_ms"] >= t0) & (table["t_ms"] <= t1)
    m &= np.isfinite(table["te_ts"]) & np.isfinite(table["te_target"]) & (table["te_target"] > 50.0)
    if not np.any(m):
        return float("nan")
    return float(np.mean(np.abs(table.loc[m, "te_ts"] - table.loc[m, "te_target"]) / table.loc[m, "te_target"]))


def profile_rms(samples: pd.DataFrame) -> float:
    """Median over times of the weighted relative RMS."""
    if samples.empty:
        return float("nan")
    vals = []
    for _t, g in samples.groupby("t_ms"):
        w = g["w"].to_numpy()
        d = g["te_mod"].to_numpy() - g["te_meas"].to_numpy()
        meas = g["te_meas"].to_numpy()
        vals.append(float(np.sqrt(np.sum(w * d ** 2) / max(np.sum(w * meas ** 2), 1.0e-30))))
    return float(np.median(vals))


def peaking_ratio(samples: pd.DataFrame, t0: float, t1: float) -> float:
    """(T(ρ≈0.2)/T(ρ≈0.6))_model / the same ratio of the measurements, averaged over the window."""
    ratios = []
    sub = samples[(samples["t_ms"] >= t0) & (samples["t_ms"] <= t1)]
    for _t, g in sub.groupby("t_ms"):
        def at(target, col):
            i = int(np.argmin(np.abs(g["rho"].to_numpy() - target)))
            if abs(float(g["rho"].iloc[i]) - target) > 0.08:
                return None
            # Two nearest channels, inverse-distance weights.
            order = np.argsort(np.abs(g["rho"].to_numpy() - target))[:2]
            rr = g["rho"].to_numpy()[order]
            yy = g[col].to_numpy()[order]
            w = 1.0 / np.maximum(np.abs(rr - target), 1.0e-3)
            return float(np.sum(w * yy) / np.sum(w))
        tm02, tm06 = at(0.2, "te_mod"), at(0.6, "te_mod")
        ts02, ts06 = at(0.2, "te_meas"), at(0.6, "te_meas")
        if None in (tm02, tm06, ts02, ts06) or min(tm06, ts06) <= 1.0:
            continue
        ratios.append((tm02 / tm06) / (ts02 / ts06))
    return float(np.mean(ratios)) if ratios else float("nan")


def energy_gap(table: pd.DataFrame) -> float:
    """max |ΔW/Δt − (P_OH − P_rad − P_edge)| / P_OH over steps that have the columns."""
    need = {"w_th", "p_oh_int", "p_rad", "p_edge", "t_ms"}
    if not need <= set(table.columns):
        return float("nan")
    w = table["w_th"].to_numpy(dtype=np.float64)
    t = table["t_ms"].to_numpy(dtype=np.float64)
    poh = table["p_oh_int"].to_numpy(dtype=np.float64)
    prad = table["p_rad"].to_numpy(dtype=np.float64)
    pedge = table["p_edge"].to_numpy(dtype=np.float64)
    gaps = []
    for i in range(1, len(table)):
        dt = (t[i] - t[i - 1]) * 1.0e-3
        if dt <= 0.0 or not np.isfinite(w[i] + w[i - 1] + poh[i]) or poh[i] == 0.0:
            continue
        dw = (w[i] - w[i - 1]) / dt
        gaps.append(abs(dw - (poh[i] - prad[i] - pedge[i])) / abs(poh[i]))
    return float(np.max(gaps)) if gaps else float("nan")


def ohmic_ratio(table: pd.DataFrame, t0: float, t1: float) -> float:
    """Mean |∫Q_OH dV − p_ohm| / p_ohm. ∫Q is ``p_oh_shape`` when the column exists, else ``p_oh_int``."""
    col = "p_oh_shape" if "p_oh_shape" in table.columns else "p_oh_int"
    if col not in table.columns or "p_ohm" not in table.columns:
        return float("nan")
    m = (table["t_ms"] >= t0) & (table["t_ms"] <= t1)
    a = table.loc[m, col].to_numpy(dtype=np.float64)
    b = table.loc[m, "p_ohm"].to_numpy(dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1.0)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(np.abs(a[ok] - b[ok]) / np.abs(b[ok])))


def acceptance_table(run_dir: Path, chord_csv: Path) -> dict:
    """The section 8.3 numbers for one run. Windows are the plan's."""
    table = _table(run_dir)
    chord = load_chord(chord_csv)
    flat = channel_errors(run_dir, chord, 600.0, 1180.0)
    return {
        "t_end": float(table["t_ms"].iloc[-1]) if len(table) else float("nan"),
        "n_steps": int(len(table)),
        "G1": point_relative(table, 820.0, 1180.0),
        "G1p": point_relative(table, 600.0, 800.0),
        "G2": profile_rms(flat),
        "G2p": peaking_ratio(flat, 820.0, 1180.0),
        "G4": energy_gap(table),
        "G4p": ohmic_ratio(table, 820.0, 1180.0),
        "n_chord": int(len(flat)),
        "objective_600_1150": weighted_square_error(
            channel_errors(run_dir, chord, 600.0, 1150.0)
        ),
    }
