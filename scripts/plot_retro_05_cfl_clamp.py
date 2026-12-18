#!/usr/bin/env python3
"""Retrospective fig 05: CFL upper-bound clamp effect (W88), F=300 short window.

Data: nkuai runs/{w87_F300_90s (clamped), w88_nocfl_F300 (CFL off)}/history.json.
Output: docs/assets/05_cfl_clamp.png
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
    ti = np.array([r["ti0_eV"] for r in hist], dtype=np.float64) / 1000.0
    return t, ti


t_c, ti_c = load_hist("w87_F300_90s")      # CFL clamp on -> 45.9 keV
t_n, ti_n = load_hist("w88_nocfl_F300")    # CFL off -> 13.08 keV

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.plot(t_c, ti_c, color="#c0392b", lw=1.8, label="CFL clamp ON (upper bound)")
ax.plot(t_n, ti_n, color="#1a5fb4", lw=2.2, label="CFL clamp OFF")

ax.annotate("45.9 keV @ 90 s\n(artificial ignition)", xy=(90, 45.9), xytext=(81, 38),
            fontsize=9, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
ax.annotate("13.08 keV @ 90 s\n($\\alpha$=9.4 MW, bounded)", xy=(90, 13.08), xytext=(83, 20),
            fontsize=9, color="#1a5fb4", arrowprops=dict(arrowstyle="->", color="#1a5fb4"))

ax.set_xlim(75, 90.5)
ax.set_ylim(0, 52)
ax.set_xlabel("time (s)")
ax.set_ylabel("central $T_i$ (keV)")
ax.set_title("CFL upper-bound clamp removes the $\\propto T^{2.5}$ loss mechanism (W88)")
ax.legend(loc="upper left", framealpha=0.9)
ax.grid(alpha=0.3)

out = os.path.join(OUT, "05_cfl_clamp.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
