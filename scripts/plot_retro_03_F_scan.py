#!/usr/bin/env python3
"""Retrospective fig 03: chi_BGB calibration factor F scan (F vs fixed-point Ti*).

Data: summarized from W67/W73 (CFL-on early scans) and W90 (CFL-off short-window)
plus W90 F=500 full-window. Output: docs/assets/03_F_scan.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("CEDES_OUT", "docs/assets")
os.makedirs(OUT, exist_ok=True)

# F vs Ti* (keV). Early scans (CFL on): W67, W73.
F_early = [20, 40, 50, 60, 70, 100, 150]
Ti_early = [13.6, 39.9, 32.1, 27.2, 23.9, 18.4, 14.4]

# CFL-off short-window scans (W90).
F_short = [300, 600, 900, 1200, 1500, 2000]
Ti_short = [13.09, 8.98, 7.40, 3.76, 5.39, 4.96]

# F=500 full-window (W90), the final calibration.
F_full = 500
Ti_full = 14.5

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.semilogx(F_early, Ti_early, "o-", color="#9e9e9e", lw=1.2, ms=5,
            label="early scan (CFL on, W67/W73)")
ax.semilogx(F_short, Ti_short, "s-", color="#1a5fb4", lw=1.2, ms=5,
            label="CFL-off short window (W90)")
ax.plot(F_full, Ti_full, "D", color="#c0392b", ms=9,
        label="F=500 full window (final, 14.5 keV)")

# target band [12,20] keV
ax.axhspan(12, 20, color="#2ecc71", alpha=0.15)
ax.axhline(14.8, color="#2ecc71", ls=":", lw=1.2)
ax.text(21, 14.8, "Eriksson 14.8 keV", va="bottom", ha="left", fontsize=8, color="#2ecc71")

# runaway / pinned transition band 300-600
ax.axvspan(300, 600, color="#f39c12", alpha=0.12)
ax.annotate("runaway / pinned\ntransition", xy=(430, 30), xytext=(250, 34),
            fontsize=8, color="#f39c12", ha="center",
            arrowprops=dict(arrowstyle="->", color="#f39c12"))

ax.set_xlabel("calibration factor $F$ ($\\chi_{BGB}$ scale, log)")
ax.set_ylabel("fixed-point $T_i^*$ (keV)")
ax.set_title("$\\chi_{BGB}$ calibration: F scan vs $T_i^*$")
ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
ax.grid(alpha=0.3, which="both")
ax.set_ylim(0, 42)

out = os.path.join(OUT, "03_F_scan.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
