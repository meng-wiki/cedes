"""Diagnostics for the divertor gaps. Does not enter the ramp."""

from __future__ import annotations

import argparse
import pickle

import numpy as np

from cedes.dina.machine import build_em, psi_conductors
from cedes.dina.ptoke import _solve_painted, boundary_geometry, signed_div_pair
from cedes.io.adapters.dina_scenario import load_scenario

SCENARIO = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka"
MACHINE = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat"


def _gaps(em, geo, points):
    g1, g2, _info = signed_div_pair(em, geo, points, "upstream")
    return float(g1), float(g2)


def _one(em, I, j, points):
    psi = _solve_painted(em, psi_conductors(em, I), j)
    geo = boundary_geometry(em, psi)
    if geo is None:
        return float("nan"), float("nan"), None
    return (*_gaps(em, geo, points), geo)


def coil_jacobian(checkpoint: str, dI: float = 1.0e4):
    blob = pickle.load(open(checkpoint, "rb"))
    sc = load_scenario(SCENARIO)
    em = build_em(MACHINE, sc.turns, cache_dir="/tmp/cedes-em-cache")
    I0 = np.array(blob["I"], copy=True)
    j = np.array(blob["geo"].j, copy=True)
    points = sc.codeparam_gaps_m
    g0 = _one(em, I0, j, points)
    scr = sc.coils_Aturns(11.2)
    rows = []
    for k in range(11):
        trial = np.array(I0, copy=True)
        trial[k] += dI
        g1, g2, _geo = _one(em, trial, j, points)
        rows.append({
            "k": k,
            "name": sc.names[k],
            "dI_vs_scr": float(I0[k] - scr[k]),
            "dg1": (g1 - g0[0]) / dI,
            "dg2": (g2 - g0[1]) / dI,
        })
        rows[-1]["contrib_g2"] = rows[-1]["dg2"] * rows[-1]["dI_vs_scr"]
    I_scr = np.array(I0, copy=True)
    I_scr[:11] = scr
    g_scr = _one(em, I_scr, j, points)
    return {"base": g0[:2], "scr": g_scr[:2], "rows": rows, "geo": g0[2]}


def plot_gaps(paths: list[tuple[str, str]], svg: str, png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from pathlib import Path
    font = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
    if Path(font).is_file():
        fm.fontManager.addfont(font)
        plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["font.size"] = 13
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for label, path in paths:
        h = np.genfromtxt(path, delimiter=",", names=True)
        m = (h["t_s"] >= 3.5) & (h["t_s"] <= 14.0)
        t = h["t_s"][m]
        for col, style in (("g1_sep", "-"), ("g2_sep", "--"), ("g1_up", ":"), ("g2_up", "-.")):
            if col not in h.dtype.names:
                continue
            ax.plot(t, h[col][m], style, lw=1.6, label=f"{label} {col}")
    for level in (0.05, -0.05, 0.13, -0.13):
        ax.axhline(level, color="k", ls=":", lw=0.8)
    ax.axvline(11.23, color="0.3", ls="--", lw=1.0)
    ax.set_xlim(3.5, 14.0)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("m")
    ax.set_title("g1、g2：截壁与不截壁")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(svg)
    fig.savefig(png, dpi=120)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coil-jacobian", default=None)
    p.add_argument("--plot", nargs="*", default=None, help="label=csv")
    p.add_argument("--svg", default=None)
    p.add_argument("--png", default=None)
    args = p.parse_args(argv)
    if args.coil_jacobian:
        out = coil_jacobian(args.coil_jacobian)
        print("base g1_up g2_up", out["base"])
        print("scr  g1_up g2_up", out["scr"])
        for row in out["rows"]:
            print(
                f"{row['name']:6} dI {row['dI_vs_scr']/1e6:8.3f} MA  "
                f"contrib_g2 {row['contrib_g2']:8.4f} m"
            )
    if args.plot:
        pairs = []
        for item in args.plot:
            label, path = item.split("=", 1)
            pairs.append((label, path))
        plot_gaps(pairs, args.svg, args.png)
        print(args.svg)


if __name__ == "__main__":
    main()
