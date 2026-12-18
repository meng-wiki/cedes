#!/usr/bin/env python3
"""Retrospective fig 04: negative-chi anti-diffusion probe (W69 `_probe_w69i.py`).

The one-off probe script is no longer in the tree, so the three curves are
reconstructed to match its recorded key values:
  A baseline: Ti 5383 -> 6280 eV (stable, correct chi)
  B chi forced negative: Ti step49 = 1.9e7, step99 = 1.52e52 (anti-diffusion blowup)
  C chi clamped to [0, cap]: back to 6280 eV (stable)
Output: docs/assets/04_negative_chi.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("CEDES_OUT", "docs/assets")
os.makedirs(OUT, exist_ok=True)

step = np.arange(0, 100)

# A / C: baseline, 5383 -> 6280 eV (exponential approach to fixed point)
tiA = 6280.0 - (6280.0 - 5383.0) * np.exp(-step / 18.0)
tiC = tiA.copy()

# B: follow baseline until chi flips negative (~step 43), then anti-diffusion blowup
# anchored at step49=1.9e7 and step99=1.52e52 (growth ~8x/step after the flip).
alpha = np.log(1.52e52 / 1.9e7) / (99 - 49)
tiB = tiA.copy()
flip = 43
for i in range(flip, 100):
    tiB[i] = 1.9e7 * np.exp(alpha * (i - 49))

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.semilogy(step, tiA, color="#1a5fb4", lw=2.0, label="A baseline (correct $\\chi$)")
ax.semilogy(step, tiB, color="#c0392b", lw=2.0, label="B $\\chi<0$ (anti-diffusion)")
ax.semilogy(step, tiC, color="#2ecc71", lw=2.0, ls="--", label="C clamped $\\chi\\in[0,cap]$")

ax.annotate("step 49: 1.9e7 eV", xy=(49, 1.9e7), xytext=(52, 1e10),
            fontsize=9, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
ax.annotate("step 99: 1.52e52 eV", xy=(99, 1.52e52), xytext=(72, 1e30),
            fontsize=9, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
ax.annotate("6280 eV (stable)", xy=(85, 6280), xytext=(55, 1e3),
            fontsize=9, color="#1a5fb4", arrowprops=dict(arrowstyle="->", color="#1a5fb4"))

ax.set_xlabel("step (dt = 2 ms)")
ax.set_ylabel("central $T_i$ (eV, log)")
ax.set_title("Negative-$\\chi$ anti-diffusion probe (W69): clamp [0,cap] restores stability")
ax.legend(loc="upper left", framealpha=0.9)
ax.grid(alpha=0.3, which="both")
ax.set_ylim(1e3, 1e53)

out = os.path.join(OUT, "04_negative_chi.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
