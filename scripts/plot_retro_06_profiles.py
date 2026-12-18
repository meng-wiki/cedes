#!/usr/bin/env python3
"""Retrospective fig 06: full-window (75-100 s) central profile evolution.

Data: nkuai runs/w92_bh/history.json (ti0_eV, te0_eV, ne0_1e19 vs time).
Output: docs/assets/06_profiles.png
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = os.environ.get("CEDES_RUNS", "/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs")
OUT = os.environ.get("CEDES_OUT", "docs/assets")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(DATA_ROOT, "w92_bh", "history.json")) as f:
    hist = json.load(f)["hist"]
t = np.array([r["time_ms"] / 1000.0 for r in hist])
ti = np.array([r["ti0_eV"] for r in hist], dtype=np.float64) / 1000.0
te = np.array([r["te0_eV"] for r in hist], dtype=np.float64) / 1000.0
ne = np.array([r["ne0_1e19"] for r in hist], dtype=np.float64)

fig, axes = plt.subplots(3, 1, figsize=(8, 8), dpi=150, sharex=True)

axes[0].plot(t, ti, color="#c0392b", lw=1.8)
axes[0].axhline(14.5, color="#c0392b", ls="--", lw=1.0, alpha=0.7)
axes[0].text(75.3, 14.9, "14.5 keV @ 100 s", fontsize=8, color="#c0392b")
axes[0].set_ylabel("$T_i$ (keV)")
axes[0].set_title("central $T_i$")
axes[0].grid(alpha=0.3)

axes[1].plot(t, te, color="#1a5fb4", lw=1.8)
axes[1].axhline(24.08, color="#1a5fb4", ls="--", lw=1.0, alpha=0.7)
axes[1].text(75.3, 25.0, "24.08 keV @ 100 s", fontsize=8, color="#1a5fb4")
axes[1].set_ylabel("$T_e$ (keV)")
axes[1].set_title("central $T_e$")
axes[1].grid(alpha=0.3)

axes[2].plot(t, ne, color="#2ecc71", lw=1.8)
axes[2].axhline(9.76, color="#2ecc71", ls="--", lw=1.0, alpha=0.7)
axes[2].text(75.3, 9.9, "9.76e19 $m^{-3}$ @ 100 s", fontsize=8, color="#2ecc71")
axes[2].set_ylabel("$n_e$ ($10^{19}\\,m^{-3}$)")
axes[2].set_xlabel("time (s)")
axes[2].set_title("central $n_e$ (density evolution)")
axes[2].grid(alpha=0.3)

for ax in axes:
    ax.set_xlim(75, 101)

fig.suptitle("Full-window profile evolution (F=500, CFL off, 75\u2013100 s)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))

out = os.path.join(OUT, "06_profiles.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
