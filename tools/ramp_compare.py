"""Compare a ramp history.csv with the DINA ITER scenario waveforms.

The default scenario is the ohmic case in ``cedes.dina.a_dina.SCENARIO``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cedes.dina.a_dina import SCENARIO
from cedes.io.adapters.dina_scenario import load_scenario


def _window(t, y, yref, t0, t1):
    m = (t >= t0) & (t <= t1) & np.isfinite(y) & np.isfinite(yref)
    if not np.any(m):
        return float("nan"), float("nan")
    d = y[m] - yref[m]
    return float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d)))


def compare(history: str | Path, scenario: str = SCENARIO) -> dict:
    h = np.genfromtxt(history, delimiter=",", names=True)
    sc = load_scenario(scenario)
    t = h["t_s"].astype(float)
    ip = h["Ip_A"].astype(float) / 1.0e6
    ref = np.array([sc.ip_A(float(x)) / 1.0e6 for x in t])
    g6 = np.array([sc.waveforms["g6"].at(float(x)) / 100.0 for x in t])
    g3 = np.array([sc.waveforms["g3"].at(float(x)) / 100.0 for x in t])
    out = {}
    for name, t0, t1 in (("3.5-43", 3.5, 43.0), ("3.5-75", 3.5, 75.0), ("15-75", 15.0, 75.0)):
        out[f"ip_rms_{name}"] , out[f"ip_max_{name}"] = _window(t, ip, ref, t0, t1)
        out[f"rmin_rms_{name}"], out[f"rmin_max_{name}"] = _window(t, h["Rmin_m"], g6, t0, t1)
        out[f"rmax_rms_{name}"], out[f"rmax_max_{name}"] = _window(t, h["Rmax_m"], g3, t0, t1)
    m = (t >= 3.5) & np.isfinite(h["V_VS3"])
    out["vs3_sat"] = float(np.mean(np.abs(h["V_VS3"][m]) >= 574.5)) if np.any(m) else float("nan")
    late = (t >= 4.0) & np.isfinite(h["z_cur"])
    out["z_cur_max"] = float(np.max(np.abs(h["z_cur"][late]))) if np.any(late) else float("nan")
    def at(ts):
        i = int(np.argmin(np.abs(t - ts)))
        return float(ip[i]), float(h["Rmin_m"][i]), float(h["Rmax_m"][i]), float(t[i])
    out["at_43"] = at(43.0)
    out["at_75"] = at(75.0)
    hand = (t >= 3.45) & (t <= 3.60)
    if np.any(hand):
        out["rmin_span_3p45_3p60"] = float(np.nanmax(h["Rmin_m"][hand]) - np.nanmin(h["Rmin_m"][hand]))
    return out


def plot_overlay(paths: list[tuple[str, str]], scenario: str, svg_path: str, png_path: str | None = None,
                 xmax: float = 75.0, main: str | None = None) -> None:
    """Overlay several rounds. ``paths`` is a list of (label, history.csv)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    font = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
    if __import__("pathlib").Path(font).is_file():
        fm.fontManager.addfont(font)
        plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
    plt.rcParams["svg.fonttype"] = "path"
    sc = load_scenario(scenario)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
    panels = (
        (axes[0, 0], "Ip", "Ip_A", 1.0e-6, "MA"),
        (axes[0, 1], "z", "z_cur", 1.0, "m"),
        (axes[1, 0], "Rmin", "Rmin_m", 1.0, "m"),
        (axes[1, 1], "Rmax", "Rmax_m", 1.0, "m"),
        (axes[2, 0], "Te0", "Te0_eV", 1.0e-3, "keV"),
        (axes[2, 1], "I_VS3", "I_VS3", 1.0e-6, "MA·匝"),
    )
    for label, path in paths:
        h = np.genfromtxt(path, delimiter=",", names=True)
        t = np.asarray(h["t_s"], dtype=float)
        for ax, _name, col, scale, _unit in panels:
            if col == "z_cur" and col not in h.dtype.names and "Z_m" in h.dtype.names:
                y = np.asarray(h["Z_m"], dtype=float)
            elif col not in h.dtype.names:
                continue
            else:
                y = np.asarray(h[col], dtype=float) * scale
            shown = "r1（钉电流，已弃用，仅参照）" if main is not None and label.startswith("r1") else label
            width = 1.2 if main is None else (2.4 if label == main else 1.0)
            style = {"label": shown, "lw": width}
            if main is not None and label.startswith("r1"):
                style["color"] = "0.6"
            line, = ax.plot(t, y, **style)
            finite = np.isfinite(y)
            if np.any(finite):
                k = int(np.flatnonzero(finite)[-1])
                ax.plot(t[k], y[k], "x", ms=7, color=line.get_color())
    t_ref = np.linspace(0.0, 75.0, 400)
    axes[0, 0].plot(t_ref, [sc.ip_A(float(x)) / 1.0e6 for x in t_ref], "k--", lw=1.0, label="scr_data")
    axes[1, 0].plot(t_ref, [sc.waveforms["g6"].at(float(x)) / 100.0 for x in t_ref], "k--", lw=1.0, label="g6")
    axes[1, 1].plot(t_ref, [sc.waveforms["g3"].at(float(x)) / 100.0 for x in t_ref], "k--", lw=1.0, label="g3")
    axes[0, 1].axhline(0.15, color="k", ls=":", lw=0.8)
    axes[0, 1].axhline(-0.15, color="k", ls=":", lw=0.8)
    axes[2, 1].axhline(0.24, color="k", ls=":", lw=0.8)
    axes[2, 1].axhline(-0.24, color="k", ls=":", lw=0.8)
    for ax in axes.ravel():
        ax.axvline(20.0, color="0.45", ls=":", lw=0.7)
        ax.set_xlim(0.0, xmax)
    titles = {
        axes[0, 0]: "Ip",
        axes[0, 1]: "z_cur（r1 为磁轴 Z）",
        axes[1, 0]: "Rmin",
        axes[1, 1]: "Rmax",
        axes[2, 0]: "Te0",
        axes[2, 1]: "I_VS3",
    }
    for ax, title in titles.items():
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    axes[2, 0].set_xlabel("t (s)")
    axes[2, 1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(svg_path)
    if png_path:
        fig.savefig(png_path, dpi=120)
    plt.close(fig)


def plot_slice(history: str | Path, scenario: str, svg_path: str, png_path: str | None = None,
               xmax: float = 4.0) -> None:
    """One ohmic history against the scenario references.

    Panels: Ip, Rmin/Rmax, κ, z_cur, Te, VS3. Vertical lines mark 1.1, 1.3,
    1.9, 2.2 and 3.3 s.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    font = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
    if Path(font).is_file():
        fm.fontManager.addfont(font)
        plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
    plt.rcParams["svg.fonttype"] = "path"
    sc = load_scenario(scenario)
    h = np.genfromtxt(history, delimiter=",", names=True)
    t = np.asarray(h["t_s"], dtype=float)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
    t_ref = np.linspace(0.0, float(xmax), 400)

    ax = axes[0, 0]
    ax.plot(t, np.asarray(h["Ip_A"], dtype=float) / 1.0e6, lw=1.4, label="Ip")
    ax.plot(t_ref, [sc.ip_A(float(x)) / 1.0e6 for x in t_ref], "k--", lw=1.0, label="scr_data")
    ax.set_title("Ip")
    ax.set_ylabel("MA")

    ax = axes[0, 1]
    ax.plot(t, np.asarray(h["Rmin_m"], dtype=float), lw=1.4, label="Rmin")
    ax.plot(t, np.asarray(h["Rmax_m"], dtype=float), lw=1.4, label="Rmax")
    ax.plot(t_ref, [sc.waveforms["g6"].at(float(x)) / 100.0 for x in t_ref], "k--", lw=1.0, label="g6")
    ax.plot(t_ref, [sc.waveforms["g3"].at(float(x)) / 100.0 for x in t_ref], "k:", lw=1.0, label="g3")
    ax.set_title("Rmin / Rmax")
    ax.set_ylabel("m")

    ax = axes[1, 0]
    ax.plot(t, np.asarray(h["kappa"], dtype=float), lw=1.4, label="κ")
    if "elong" in sc.waveforms:
        ax.plot(t_ref, [float(sc.waveforms["elong"].at(float(x))) for x in t_ref], "k--", lw=1.0, label="elong_ref")
    ax.set_title("κ")

    ax = axes[1, 1]
    ax.plot(t, np.asarray(h["z_cur"], dtype=float), lw=1.4, label="z_cur")
    ax.axhline(0.20, color="k", ls=":", lw=0.8)
    ax.axhline(-0.20, color="k", ls=":", lw=0.8)
    ax.set_title("z_cur")
    ax.set_ylabel("m")

    ax = axes[2, 0]
    ax.plot(t, np.asarray(h["Te0_eV"], dtype=float), lw=1.4, label="Te0")
    ax.plot(t, np.asarray(h["Te_edge_eV"], dtype=float), lw=1.4, label="Te 边界")
    ax.set_title("Te")
    ax.set_ylabel("eV")
    ax.set_xlabel("t (s)")

    ax = axes[2, 1]
    ax.plot(t, np.asarray(h["V_VS3"], dtype=float), lw=1.2, color="C0", label="V_VS3")
    ax.axhline(575.0, color="C0", ls=":", lw=0.8)
    ax.axhline(-575.0, color="C0", ls=":", lw=0.8)
    ax.set_ylabel("V")
    ax2 = ax.twinx()
    ax2.plot(t, np.asarray(h["I_VS3"], dtype=float) / 1.0e6, lw=1.2, color="C1", label="I_VS3")
    ax2.axhline(0.24, color="C1", ls=":", lw=0.8)
    ax2.axhline(-0.24, color="C1", ls=":", lw=0.8)
    ax2.set_ylabel("MA·匝")
    ax.set_title("VS3")
    ax.set_xlabel("t (s)")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=8, loc="best")

    for ax in axes.ravel():
        for mark in (1.1, 1.3, 1.9, 2.2, 3.3):
            ax.axvline(mark, color="0.45", ls=":", lw=0.7)
        ax.set_xlim(0.0, float(xmax))
        ax.grid(True, alpha=0.3)
        if ax is not axes[2, 1]:
            ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(svg_path)
    if png_path:
        fig.savefig(png_path, dpi=120)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("history", nargs="?")
    p.add_argument("--scenario", default=SCENARIO)
    p.add_argument("--overlay", nargs="*", default=None, help="label=csv pairs")
    p.add_argument("--svg", default=None)
    p.add_argument("--png", default=None)
    p.add_argument("--xmax", type=float, default=75.0)
    p.add_argument("--main", default=None)
    args = p.parse_args(argv)
    if args.svg and not args.overlay:
        png = args.png
        if png is None and str(args.svg).endswith(".svg"):
            png = str(args.svg)[:-4] + ".png"
        if args.history is None:
            raise SystemExit("history.csv is required")
        plot_slice(args.history, args.scenario, args.svg, png, xmax=args.xmax)
        print(args.svg)
        if png:
            print(png)
        return
    if args.overlay:
        pairs = []
        for item in args.overlay:
            label, path = item.split("=", 1)
            pairs.append((label, path))
        plot_overlay(pairs, args.scenario, args.svg, args.png, xmax=args.xmax, main=args.main)
        print(args.svg)
        return
    stats = compare(args.history, args.scenario)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
