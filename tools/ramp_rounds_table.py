"""Read-only summary of the saved ITER ramp histories."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from cedes.io.adapters.dina_scenario import load_scenario
from tools.ramp_compare import SCENARIO, _window


def _at(t, y, ts, t_stop):
    if float(t_stop) + 1.0e-6 < ts:
        return ""
    i = int(np.argmin(np.abs(t - ts)))
    return float(y[i])


def rounds_table(pairs, scenario: str = SCENARIO) -> list[dict]:
    """One row per ``(label, history.csv)``. Times that were not reached stay blank."""
    sc = load_scenario(scenario)
    rows = []
    for label, path in pairs:
        h = np.genfromtxt(path, delimiter=",", names=True)
        t = np.asarray(h["t_s"], dtype=float)
        ip = np.asarray(h["Ip_A"], dtype=float) / 1.0e6
        ref = np.array([sc.ip_A(float(x)) / 1.0e6 for x in t])
        t_stop = float(t[-1])
        rms_early, _ = _window(t, ip, ref, 3.5, 11.2)
        rms_stop, _ = _window(t, ip, ref, 3.5, min(t_stop, 20.0))
        if "z_cur" in h.dtype.names:
            zname = "z_cur"
        elif "Z_m" in h.dtype.names:
            zname = "Z_m"
        else:
            zname = ""
        z = np.asarray(h[zname], dtype=float) if zname else np.full(t.shape, np.nan)
        mz = (t >= 4.0) & (t <= 11.2) & np.isfinite(z)
        if "V_VS3" in h.dtype.names:
            mv = (t >= 3.5) & np.isfinite(h["V_VS3"])
            vs3 = float(np.mean(np.abs(h["V_VS3"][mv]) >= 574.5)) if np.any(mv) else float("nan")
        else:
            vs3 = float("nan")
        if "I_VS3" in h.dtype.names:
            mi = (t >= 4.0) & np.isfinite(h["I_VS3"])
            ivs = float(np.max(np.abs(h["I_VS3"][mi])) / 1.0e6) if np.any(mi) else float("nan")
        else:
            ivs = float("nan")
        if t_stop + 1.0e-6 < 20.0:
            rmin_g6 = "未到"
        else:
            i = int(np.argmin(np.abs(t - 20.0)))
            g6 = float(sc.waveforms["g6"].at(float(t[i]))) / 100.0
            rmin_g6 = float(h["Rmin_m"][i] - g6)
        rows.append({
            "label": label,
            "t_stop": t_stop,
            "ip_rms_3p5_11p2": rms_early,
            "ip_rms_3p5_stop": rms_stop,
            "ip_11": _at(t, ip, 11.0, t_stop),
            "ip_13": _at(t, ip, 13.0, t_stop),
            "ip_stop": float(ip[-1]),
            "z_max_4_11p2": float(np.max(np.abs(z[mz]))) if np.any(mz) else float("nan"),
            "z_uses": zname,
            "z_stop": float(z[-1]) if zname else "",
            "rmin_g6_20": rmin_g6,
            "vs3_sat": vs3,
            "ivs3_max": ivs,
        })
    return rows


def select_round(rows: list[dict], candidates: set[str]) -> dict:
    """Longer history wins. Stops within 1 s are ranked by the smaller Ip rms."""
    pool = [r for r in rows if r["label"] in candidates]
    winner = pool[0]
    for row in pool[1:]:
        if abs(float(row["t_stop"]) - float(winner["t_stop"])) < 1.0:
            if float(row["ip_rms_3p5_stop"]) < float(winner["ip_rms_3p5_stop"]):
                winner = row
        elif float(row["t_stop"]) > float(winner["t_stop"]):
            winner = row
    return winner


def write_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
