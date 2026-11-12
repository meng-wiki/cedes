"""Coil figures for runs/c4_zc: currents vs scr_data.dat, voltages vs volt.dat, VS3.

Run from the worktree root: PYTHONPATH=. python docs/s1a-4000ms-figures/plot_coils.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cedes.io.adapters.dina_scenario import load_scenario

RUN = Path("runs/c4_zc/history.csv")
OUT = Path("docs/s1a-4000ms-figures")
NAMES = "CS3U CS2U CS1 CS2L CS3L PF1 PF2 PF3 PF4 PF5 PF6".split()

sc = load_scenario("runs/scen1a_root")
rows = list(csv.DictReader(RUN.open()))
t = np.array([float(r["t_s"]) for r in rows])
ic = np.array([[float(r[f"I_c{k}"]) for k in range(11)] for r in rows])
vterm = np.array([[float(r[f"Vterm_{k}"]) for k in range(11)] for r in rows])
ivs3 = np.array([float(r["I_VS3"]) for r in rows])
vvs3 = np.array([float(r["V_VS3"]) for r in rows])
turns = np.asarray(sc.turns[:11], dtype=float)
t_ref = np.linspace(0.0, 4.0, 2001)
i_ref = np.array([sc.coils_Aturns(x) for x in t_ref])
v_ref = np.array([sc.voltage_per_turn(x) for x in t_ref]) * turns

fig, ax = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
for k in range(11):
    a = ax.flat[k]
    a.plot(t_ref, i_ref[:, k] / 1e3, "k-", lw=2.5, label="scr_data.dat")
    a.plot(t, ic[:, k] / 1e3, "r--", lw=1.2, label="CEDES I_c (history)")
    d = float(np.max(np.abs(ic[:, k] - np.array([sc.coils_Aturns(x)[k] for x in t]))))
    a.set_title(f"{NAMES[k]}  max|diff| = {d:.1e} A·turn", fontsize=9)
    a.axvline(3.5, color="gray", lw=0.6)
    a.set_ylabel("kA·turn")
ax.flat[0].legend(fontsize=8)
ax.flat[11].axis("off")
for a in ax[-1]:
    a.set_xlabel("t (s)")
fig.suptitle("Fig. 1  coil current, runs/c4_zc vs scr_data.dat (A·turn = MA·turn × 1e6)")
fig.tight_layout()
fig.savefig(OUT / "fig1_coil_current.png", dpi=110)

fig, ax = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
for k in range(11):
    a = ax.flat[k]
    a.plot(t_ref, v_ref[:, k], "k-", lw=1.5, label="volt.dat × n_turn")
    a.plot(t, vterm[:, k], "r-", lw=1.2, label="CEDES Vterm (history)")
    a.set_title(f"{NAMES[k]}  volt.dat(3.5 s) = {sc.voltage_per_turn(3.5)[k] * turns[k]:.0f} V, CEDES 0", fontsize=9)
    a.axvline(3.5, color="gray", lw=0.6)
    a.set_ylabel("V")
ax.flat[0].legend(fontsize=8)
ax.flat[11].axis("off")
for a in ax[-1]:
    a.set_xlabel("t (s)")
fig.suptitle("Fig. 2  coil terminal voltage: --coil-drive scr writes 0 (no voltage is solved)")
fig.tight_layout()
fig.savefig(OUT / "fig2_coil_voltage.png", dpi=110)

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(t, ivs3, "r-")
ax[0].set_ylabel("I_VS3 (A)")
ax[0].set_title("Fig. 3  VS3: passive in scr mode; scr_data.dat and volt.dat have no VS3 column")
ax[0].axvline(3.5, color="gray", lw=0.6)
ax[1].plot(t, np.nan_to_num(vvs3, nan=0.0), "r-")
ax[1].set_ylabel("V_VS3 (NaN in history, drawn as 0)")
ax[1].set_xlabel("t (s)")
fig.tight_layout()
fig.savefig(OUT / "fig3_vs3.png", dpi=110)
print("ok")
