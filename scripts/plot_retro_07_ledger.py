#!/usr/bin/env python3
"""Retrospective fig 07: source-ledger channel power evolution (live write-back).

Data: nkuai runs/w92_bh/history.json (P_ohm_MW, P_ech_MW, P_nbi_MW, P_alpha_MW, P_exch_MW).
Output: docs/assets/07_ledger.png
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

cols = {
    "P_ohm": ("P_ohm_MW", "Ohmic"),
    "P_ech": ("P_ech_MW", "ECH (20 MW)"),
    "P_nbi": ("P_nbi_MW", "NBI (33 MW)"),
    "P_alpha": ("P_alpha_MW", "$\\alpha$ (live)"),
    "P_exch": ("P_exch_MW", "exch (live)"),
}
colors = {"P_ohm": "#7f7f7f", "P_ech": "#8e44ad", "P_nbi": "#e67e22",
          "P_alpha": "#c0392b", "P_exch": "#1a5fb4"}

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
for key, (colname, label) in cols.items():
    v = np.array([r[colname] for r in hist], dtype=np.float64)
    ax.plot(t, v, color=colors[key], lw=1.8, label=label)

# end-point annotations
ax.annotate("30.86 MW", xy=(100, 30.86), xytext=(95, 38),
            fontsize=9, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
ax.annotate("28.3 MW", xy=(100, 28.3), xytext=(94, 18),
            fontsize=9, color="#1a5fb4", arrowprops=dict(arrowstyle="->", color="#1a5fb4"))

ax.set_xlim(75, 101)
ax.set_ylim(-5, 85)
ax.set_xlabel("time (s)")
ax.set_ylabel("power (MW)")
ax.set_title("Source-ledger channel powers (live write-back, F=500)")
ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
ax.grid(alpha=0.3)

out = os.path.join(OUT, "07_ledger.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
