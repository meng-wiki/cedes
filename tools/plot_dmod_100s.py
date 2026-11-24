"""CEDES solid, this shot's control targets dashed. Axes sit on the drawn data.

The dashed curves are the references this shot commands, from
``cedes/dmod/data/ref/shot_100s_references.json``. A panel with no target
in that file is drawn solid only. This is not the DINA closed-loop history.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(TREE, "cedes", "dmod", "data", "ref", "shot_100s_references.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", required=True)
    ap.add_argument("--png", required=True)
    args = ap.parse_args()
    with open(args.hist) as fh:
        hist = json.load(fh)["hist"]
    with open(REF) as fh:
        ref = json.load(fh)
    t = np.array([r["time_ms"] for r in hist], float) / 1e3
    tr = np.asarray(ref["time_s"], float)
    gaps = np.array([r["gaps_m"] for r in hist], float)
    series = [
        ("Ip (MA)", np.array([r["ip_A"] for r in hist]) * 1e-6, "ip_command_MA"),
        ("Rmin (m)", np.array([r["xleft_m"] for r in hist]), "rmin_m"),
        ("Rmax (m)", np.array([r["xright_m"] for r in hist]), "rmax_m"),
        ("kappa", np.array([r["elong"] for r in hist]), "elong_ref"),
        ("Zmag (m)", np.array([r["zmag_m"] for r in hist]), None),
        ("g1 (m)", gaps[:, 0], "g1_m"),
        ("g2 (m)", gaps[:, 1], "g2_m"),
        ("g3 (m)", gaps[:, 2], None),
        ("g4 (m)", gaps[:, 3], "g4_m"),
        ("g5 (m)", gaps[:, 4], "g5_m"),
        ("g6 (m)", gaps[:, 5], None),
    ]
    fig, axs = plt.subplots(3, 4, figsize=(14.5, 9.2), facecolor="white")
    axs = axs.ravel()
    for ax, (lab, y, key) in zip(axs, series):
        ax.plot(t, y, "-", color="C0", lw=1.5, label="CEDES", zorder=3)
        ys = [y]
        if key is not None:
            yr = np.interp(t, tr, np.asarray(ref[key], float))
            ax.plot(t, yr, "--", color="0.25", lw=1.0, label="target", zorder=2)
            ys.append(yr)
        ax.axvline(75.0, color="0.75", lw=0.6, zorder=1)
        ax.axvline(90.0, color="0.75", lw=0.6, zorder=1)
        ax.set_ylabel(lab)
        lo = min(float(np.min(a)) for a in ys)
        hi = max(float(np.max(a)) for a in ys)
        pad = 0.04 * (hi - lo) if hi > lo else 0.01 * max(1.0, abs(hi))
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("t (s)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    axs[11].axis("off")
    fig.suptitle("CEDES solid. This shot's control target dashed. No target, no dashed line.")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    fig.savefig(args.png, dpi=120, facecolor="white")
    print(args.png)


if __name__ == "__main__":
    main()
