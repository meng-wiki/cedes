"""CEDES solid, DINA dashed where the reference exists. Axes sit on the drawn data."""
from __future__ import annotations

import argparse
import gzip
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(TREE, "cedes", "dmod", "data", "dina_ref_50s.json.gz")


def load_ref():
    with gzip.open(REF, "rt") as fh:
        cols = json.load(fh)
    ref = {k: np.asarray(cols[k], float) for k in ("time_ms", "ip_A", "xleft_m", "xright_m", "elong", "zmag_m")}
    ref["gaps_m"] = np.asarray(cols["gaps_m"], float)[:, :6]
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", required=True)
    ap.add_argument("--png", required=True)
    args = ap.parse_args()
    with open(args.hist) as fh:
        hist = json.load(fh)["hist"]
    ref = load_ref()
    t = np.array([r["time_ms"] for r in hist], float) / 1e3
    tr = ref["time_ms"] / 1e3
    m = tr <= t[-1] + 1e-9
    tr = tr[m]
    fig, axs = plt.subplots(3, 4, figsize=(14.5, 9.2), facecolor="white")
    axs = axs.ravel()
    series = [
        ("Ip (MA)", np.array([r["ip_A"] for r in hist]) * 1e-6, ref["ip_A"][m] * 1e-6),
        ("Rmin (m)", np.array([r["xleft_m"] for r in hist]), ref["xleft_m"][m]),
        ("Rmax (m)", np.array([r["xright_m"] for r in hist]), ref["xright_m"][m]),
        ("kappa", np.array([r["elong"] for r in hist]), ref["elong"][m]),
        ("Zmag (m)", np.array([r["zmag_m"] for r in hist]), ref["zmag_m"][m]),
    ]
    gaps = np.array([r["gaps_m"] for r in hist], float)
    for i in range(6):
        series.append((f"g{i + 1} (m)", gaps[:, i], ref["gaps_m"][m, i]))
    for ax, (lab, y, yr) in zip(axs, series):
        ax.plot(t, y, "-", color="C0", lw=1.5, label="CEDES", zorder=3)
        ax.plot(tr, yr, "--", color="0.25", lw=1.0, label="DINA", zorder=2)
        ax.axvline(75.0, color="0.75", lw=0.6, zorder=1)
        ax.axvline(90.0, color="0.75", lw=0.6, zorder=1)
        ax.set_ylabel(lab)
        lo = min(float(np.min(y)), float(np.min(yr)))
        hi = max(float(np.max(y)), float(np.max(yr)))
        pad = 0.04 * (hi - lo) if hi > lo else 0.01 * max(1.0, abs(hi))
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("t (s)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    axs[11].axis("off")
    fig.suptitle("CEDES 0–100 s, CS1 burnout at 90 s (solid). DINA reference dashed through 50 s.")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    fig.savefig(args.png, dpi=120, facecolor="white")
    print(args.png)


if __name__ == "__main__":
    main()
