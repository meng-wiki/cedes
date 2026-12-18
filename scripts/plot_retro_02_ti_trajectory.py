#!/usr/bin/env python3
"""Retrospective fig 02: central ion temperature trajectory, F=300 runaway vs F=500 pinned.

Data: nkuai runs/{w86_full, w92_bh}/history.json (ti0_eV vs time_ms).
Output: docs/assets/02_ti_trajectory.png
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = os.environ.get("CEDES_RUNS", "/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs")
OUT = os.environ.get("CEDES_OUT", "docs/assets")
os.makedirs(OUT, exist_ok=True)


def load_hist(run):
    with open(os.path.join(DATA_ROOT, run, "history.json")) as f:
        hist = json.load(f)["hist"]
    t = np.array([r["time_ms"] / 1000.0 for r in hist])
    ti = np.array([r["ti0_eV"] for r in hist], dtype=np.float64) / 1000.0  # keV
    return t, ti


t300, ti300 = load_hist("w86_full")    # F=300, runaway
t500, ti500 = load_hist("w92_bh")      # F=500, pinned

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.plot(t300, ti300, color="#c0392b", lw=1.8, label="F = 300 (runaway)")
ax.plot(t500, ti500, color="#1a5fb4", lw=2.2, label="F = 500 (pinned)")

# annotations
ax.axhline(14.5, color="#1a5fb4", ls="--", lw=1.0, alpha=0.7)
ax.text(100.4, 14.5, "14.5 keV", va="center", ha="left", fontsize=9, color="#1a5fb4")
ax.annotate("171.9 keV @ 100 s", xy=(100, 171.9), xytext=(88, 130),
            fontsize=9, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))

ax.set_xlim(75, 101)
ax.set_ylim(0, 185)
ax.set_xlabel("time (s)")
ax.set_ylabel("central ion temperature $T_i$ (keV)")
ax.set_title("Central $T_i$: F=300 runaway vs F=500 pinned ($\\chi_{eff}\\propto 1/n$)")
ax.legend(loc="upper left", framealpha=0.9)
ax.grid(alpha=0.3)

out = os.path.join(OUT, "02_ti_trajectory.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
