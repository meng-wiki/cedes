#!/usr/bin/env python3
"""Retrospective fig 01: architecture evolution (legacy dmod port P0-P3 -> tp1d M0-M3).

Schematic only (no data dependency). Output: docs/assets/01_architecture.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.environ.get("CEDES_OUT", "docs/assets")
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# --- Legacy column (left) ---
legacy = [
    ("P0 · geometry", "equilibrium / metric"),
    ("P1 · sources", "heating / fueling"),
    ("P2 · transport", "1.5D flux"),
    ("P3 · stage", "dmod driver"),
]
lx, lw = 16, 30
ax.text(lx + lw / 2, 92, "Legacy dmod port\n(DINA P0\u2013P3)", ha="center", va="center",
        fontsize=11, fontweight="bold", color="#7f7f7f")
for i, (name, sub) in enumerate(legacy):
    y = 74 - i * 17
    box = FancyBboxPatch((lx, y), lw, 13, boxstyle="round,pad=0.6",
                         linewidth=1.2, edgecolor="#9e9e9e", facecolor="#f2f2f2")
    ax.add_patch(box)
    ax.text(lx + lw / 2, y + 7.5, name, ha="center", va="center", fontsize=10, color="#444444")
    ax.text(lx + lw / 2, y + 2.5, sub, ha="center", va="center", fontsize=7.5, color="#888888")

# --- New column (right) ---
new = [
    ("M0 · geometry", "metric / Jacobian"),
    ("M1 · sources", "providers (α, NBI, ECH, gas)"),
    ("M2 · solver", "block-Thomas / Picard"),
    ("M3 · stage", "ledger + write-back"),
]
nx, nw = 56, 34
ax.text(nx + nw / 2, 92, "tp1d new architecture\n(M0\u2013M3)", ha="center", va="center",
        fontsize=11, fontweight="bold", color="#1a5fb4")
for i, (name, sub) in enumerate(new):
    y = 74 - i * 17
    box = FancyBboxPatch((nx, y), nw, 13, boxstyle="round,pad=0.6",
                         linewidth=1.4, edgecolor="#1a5fb4", facecolor="#e8f0fe")
    ax.add_patch(box)
    ax.text(nx + nw / 2, y + 7.5, name, ha="center", va="center", fontsize=10, color="#1a5fb4")
    ax.text(nx + nw / 2, y + 2.5, sub, ha="center", va="center", fontsize=7.5, color="#555555")

# --- Arrow ---
arrow = FancyArrowPatch((lx + lw + 2, 40), (nx - 2, 40),
                        arrowstyle="-|>", mutation_scale=22, linewidth=2, color="#c0392b")
ax.add_patch(arrow)
ax.text((lx + lw + nx) / 2, 45, "refactor", ha="center", va="center",
        fontsize=10, fontweight="bold", color="#c0392b")

ax.set_title("Architecture evolution: dmod port (P0\u2013P3) \u2192 tp1d layered (M0\u2013M3)",
             fontsize=12, pad=10)

out = os.path.join(OUT, "01_architecture.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
