"""Compare a ramp history.csv with the 15MA_40ka scenario waveforms."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cedes.io.adapters.dina_scenario import load_scenario

SCENARIO = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka"


def _window(t, y, yref, t0, t1):
    m = (t >= t0) & (t <= t1) & np.isfinite(y) & np.isfinite(yref)
    if not np.any(m):
        return float("nan"), float("nan")
    d = y[m] - yref[m]
    return float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d)))


def compare(history: str | Path, scenario: str = SCENARIO) -> dict:
    h = np.genfromtxt(history, delimiter=",", names=True)
    sc = load_scenario(scenario)
    t = h["t_s"].astype(float)
    ip = h["Ip_A"].astype(float) / 1.0e6
    ref = np.array([sc.ip_A(float(x)) / 1.0e6 for x in t])
    g6 = np.array([sc.waveforms["g6"].at(float(x)) / 100.0 for x in t])
    g3 = np.array([sc.waveforms["g3"].at(float(x)) / 100.0 for x in t])
    out = {}
    for name, t0, t1 in (("3.5-43", 3.5, 43.0), ("3.5-75", 3.5, 75.0), ("15-75", 15.0, 75.0)):
        out[f"ip_rms_{name}"] , out[f"ip_max_{name}"] = _window(t, ip, ref, t0, t1)
        out[f"rmin_rms_{name}"], out[f"rmin_max_{name}"] = _window(t, h["Rmin_m"], g6, t0, t1)
        out[f"rmax_rms_{name}"], out[f"rmax_max_{name}"] = _window(t, h["Rmax_m"], g3, t0, t1)
    m = (t >= 3.5) & np.isfinite(h["V_VS3"])
    out["vs3_sat"] = float(np.mean(np.abs(h["V_VS3"][m]) >= 574.5)) if np.any(m) else float("nan")
    late = (t >= 4.0) & np.isfinite(h["z_cur"])
    out["z_cur_max"] = float(np.max(np.abs(h["z_cur"][late]))) if np.any(late) else float("nan")
    def at(ts):
        i = int(np.argmin(np.abs(t - ts)))
        return float(ip[i]), float(h["Rmin_m"][i]), float(h["Rmax_m"][i]), float(t[i])
    out["at_43"] = at(43.0)
    out["at_75"] = at(75.0)
    hand = (t >= 3.45) & (t <= 3.60)
    if np.any(hand):
        out["rmin_span_3p45_3p60"] = float(np.nanmax(h["Rmin_m"][hand]) - np.nanmin(h["Rmin_m"][hand]))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("history")
    p.add_argument("--scenario", default=SCENARIO)
    args = p.parse_args(argv)
    stats = compare(args.history, args.scenario)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
