#!/usr/bin/env python
# W147: q95(t) evolution 75-85 s, overlaid with core q0(t) sawtooth comparison.
# Runs on nkuai venv (matplotlib). Reads runs/w147_q95_75_85/history.json
# (fields q0 / q95 / q_rho95 added by the W147 run-driver patch). Writes
# docs/assets/18_q95_evolution.png.
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/w147_q95_75_85"
OUT = "/home/nkuai/data/workarea/cedes-iter-ecrh-15s/docs/assets"
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(RUN, "history.json")) as f:
    H = json.load(f)
hist = H["hist"]
t = np.asarray([r["time_ms"] for r in hist], dtype=float) / 1000.0  # s
q0 = np.asarray([r.get("q0", float("nan")) for r in hist], dtype=float)
q95 = np.asarray([r.get("q95", float("nan")) for r in hist], dtype=float)
q_rho95 = np.asarray([r.get("q_rho95", float("nan")) for r in hist], dtype=float)

m = (t >= 75.0) & (t <= 85.0)
t = t[m]
q0 = q0[m]
q95 = q95[m]
q_rho95 = q_rho95[m]


def stat(a):
    return dict(mean=float(np.nanmean(a)), min=float(np.nanmin(a)),
                max=float(np.nanmax(a)), n_nan=int(np.isnan(a).sum()))


print("n_pts =", len(t))
print("q95   :", stat(q95), " start=%.4f end=%.4f" % (q95[0], q95[-1]))
print("q_rho95:", stat(q_rho95), " start=%.4f end=%.4f" % (q_rho95[0], q_rho95[-1]))
print("q0    :", stat(q0))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True)
# top: edge q95 (primary, 95% flux contour) + 1D q(rho=0.95) cross-check
ax1.plot(t, q95, lw=1.6, color="tab:red", label=r"$q_{95}$ (95% flux contour)")
ax1.plot(t, q_rho95, lw=1.0, color="tab:orange", ls="--", alpha=0.8,
         label=r"$q(\rho=0.95)$ (1D array)")
ax1.set_ylabel(r"edge $q_{95}$")
ax1.set_title("Edge safety factor vs core q0 (75-85 s)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8, loc="best")
# bottom: core q0 sawtooth
ax2.plot(t, q0, lw=1.1, color="tab:blue", label=r"core $q_0$")
ax2.axhline(1.0, color="k", lw=0.6, alpha=0.4, ls=":")
ax2.set_ylabel(r"core $q_0$")
ax2.set_xlabel("time (s)")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8, loc="best")
ax1.set_xlim(75, 85)
fig.align_ylabels()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "18_q95_evolution.png"), dpi=150)
plt.close(fig)
print("DONE ->", os.path.join(OUT, "18_q95_evolution.png"))
