"""SVG figures of the Thomson profile fits (``ts_fit --json`` output).

    python -m cedes.transport.ts_fit_figures FITS_14795.json [FITS_*.json ...] --out DIR --family-te power --family-ne power
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cedes.transport import ts_profile as tp

FONT = {"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "font.sans-serif": ["DejaVu Sans", "WenQuanYi Micro Hei"], "axes.unicode_minus": False}
COLORS = {"power": "C0", "poly4": "C1", "poly6": "C2", "mtanh": "C3"}
LABELS = {"power": "power (1−ρ^α)^β", "poly4": "poly ρ⁰–ρ⁴", "poly6": "poly ρ⁰–ρ⁶", "mtanh": "mtanh + core"}
QLAB = {"te": ("Te [keV]", "Te"), "ne": ("ne [10¹⁹ m⁻³]", "ne")}
SHOT_COLORS = {14079: "C4", 14488: "C5", 14793: "C1", 14794: "C2", 14795: "C0"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(FONT)
    return plt


def profiles(fits: dict, times, out: Path, chosen: dict) -> Path:
    plt = _plt()
    shot = fits["shot"]
    rows = {(r["t_ms"], r["q"]): r for r in fits["rows"]}
    avail = sorted({t for t, _ in rows})
    times = [min(avail, key=lambda a: abs(a - t)) for t in times]
    fig, axs = plt.subplots(2, len(times), figsize=(4.6 * len(times), 8.6), sharex=True)
    rr = np.linspace(0.0, 1.0, 201)
    for j, t in enumerate(times):
        for i, q in enumerate(("te", "ne")):
            ax = axs[i, j]
            r = rows.get((t, q))
            if r is None:
                continue
            x, y, s = (np.asarray(r[k], dtype=float) for k in ("rho", "y", "sig"))
            ok, z = np.asarray(r["ok"], bool), np.asarray(r["z"], float)
            up = z > 0
            ax.errorbar(x[ok & ~up], y[ok & ~up], s[ok & ~up], fmt="o", color="k", ms=6, capsize=2, label="Z<0")
            ax.errorbar(x[ok & up], y[ok & up], s[ok & up], fmt="^", color="k", mfc="w", ms=7, capsize=2,
                        label="Z>0")
            bad = ~ok & np.isfinite(x)
            if np.any(bad):
                ax.plot(x[bad], y[bad], "x", color="r", ms=9, mew=2, label="dropped")
            for fam, f in r["fits"].items():
                lw = 3.0 if fam == chosen[q] else 1.4
                ax.plot(rr, tp.evaluate(fam, rr, f["p"]), color=COLORS[fam], lw=lw, label=LABELS[fam])
            f = r["fits"].get(chosen[q])
            if f is not None:
                ax.text(0.97, 0.95, f"χ²ᵣ={f['chi2_red']:.1f}", transform=ax.transAxes, ha="right", va="top",
                        fontsize=13, color=COLORS[chosen[q]])
            ax.set_xlim(0, 1.05)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"{shot}  {t:.0f} ms")
            if j == 0:
                ax.set_ylabel(QLAB[q][0])
            if i == 1:
                ax.set_xlabel("ρ_tor")
    handles, labels = [], []
    for ax in axs.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7), fontsize=13, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    p = out / f"{shot}-profiles.svg"
    fig.savefig(p)
    plt.close(fig)
    return p


PARAM_NAMES = {"power": ["X₀", "X_edge", "α", "β"], "poly4": ["c₀", "c₁", "c₂"], "poly6": ["c₀", "c₁", "c₂", "c₃"],
               "mtanh": ["X_edge", "h", "ρ_ped", "w", "A"]}


def params(all_fits: list[dict], q: str, family: str, out: Path, tables: dict | None = None) -> Path:
    """Shape parameters against time, every shot; last panel χ²_red. ``tables`` overlays the smoothed CEDES table."""
    plt = _plt()
    unit = QLAB[q][0].split(" ", 1)[1]
    mnames = [("x0", f"X(0) {unit}"), ("x1", f"X(1) {unit}"), ("peaking", "X(0)/⟨X⟩"), ("rho_half", "ρ½")]
    pnames = PARAM_NAMES[family] if family == "power" else []
    pidx = [2, 3] if family == "power" else []
    names = [m[1] for m in mnames] + [pnames[i] for i in pidx]
    n = len(names) + 1
    fig, axs = plt.subplots(n, 1, figsize=(10, 2.4 * n), sharex=True)
    for fits in all_fits:
        shot = fits["shot"]
        rs = [r for r in fits["rows"] if r["q"] == q and family in r["fits"]]
        t = np.array([r["t_ms"] for r in rs])
        P = np.array([r["fits"][family]["p"] for r in rs])
        M = [tp.metrics(family, p) for p in P]
        c = SHOT_COLORS.get(shot, None)
        tb = tables.get(shot) if tables else None
        if tb is not None:
            Pt = tb[[f"{q}_p{j}" for j in range(tp.n_params(family))]].to_numpy()
            Mt = [tp.metrics(family, p) for p in Pt]
        for k, (key, _lab) in enumerate(mnames):
            axs[k].plot(t, [m[key] for m in M], "o", color=c, ms=4, alpha=0.6)
            if tb is not None:
                axs[k].plot(tb["t_ms"], [m[key] for m in Mt], "-", color=c, lw=2, label=str(shot) if k == 0 else None)
        for k, j in enumerate(pidx):
            ax = axs[len(mnames) + k]
            ax.plot(t, P[:, j], "o", color=c, ms=4, alpha=0.6)
            if tb is not None:
                ax.plot(tb["t_ms"], Pt[:, j], "-", color=c, lw=1.5)
        axs[-1].semilogy(t, [r["fits"][family]["chi2_red"] for r in rs], "o-", color=c, ms=4, lw=1,
                         label=None if tables else str(shot))
    for k, nm in enumerate(names):
        axs[k].set_ylabel(nm)
        axs[k].grid(alpha=0.3)
    axs[-1].set_ylabel("χ²_red")
    axs[-1].grid(alpha=0.3, which="both")
    axs[-1].set_xlabel("CEDES t [ms]")
    axs[0].set_title(f"{QLAB[q][1]}, {LABELS[family]}: dots per-time fit, lines CEDES table")
    (axs[0] if tables else axs[-1]).legend(ncol=5, loc="best")
    fig.tight_layout()
    p = out / f"params-{q}-{family}.svg"
    fig.savefig(p)
    plt.close(fig)
    return p


def comparison(summary_rows: list[dict], out: Path) -> Path:
    """Pooled χ²_red, mean LOO χ², ΔBIC per family, Te and ne."""
    plt = _plt()
    fams = list(tp.FAMILIES)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    w = 0.38
    xs = np.arange(len(fams))
    for i, q in enumerate(("te", "ne")):
        d = {r["family"]: r for r in summary_rows if r["q"] == q}
        bic0 = min(d[f]["bic_sum"] for f in fams)
        axs[0].bar(xs + (i - 0.5) * w, [d[f]["chi2_red_pooled"] for f in fams], w, label=QLAB[q][1])
        axs[1].bar(xs + (i - 0.5) * w, [d[f]["loo_median"] for f in fams], w, label=QLAB[q][1])
        axs[2].bar(xs + (i - 0.5) * w, [d[f]["bic_sum"] - bic0 for f in fams], w, label=QLAB[q][1])
    for ax, t in zip(axs, ("pooled χ²_red", "leave-one-channel-out χ² (median)", "ΣBIC − min")):
        ax.set_xticks(xs, fams)
        ax.set_title(t)
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
    fig.tight_layout()
    p = out / "family-comparison.svg"
    fig.savefig(p)
    plt.close(fig)
    return p


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fits", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family-te", default="power")
    ap.add_argument("--family-ne", default="power")
    ap.add_argument("--tables", default=None, help="directory with ts_fit_<shot>.csv")
    ap.add_argument("--times", default="560,640,800,1000,1200")
    args = ap.parse_args(argv)
    import pandas as pd
    from cedes.transport.ts_fit import summary
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_fits = [json.loads(Path(f).read_text()) for f in args.fits]
    chosen = {"te": args.family_te, "ne": args.family_ne}
    times = [float(x) for x in args.times.split(",")]
    tables = None
    if args.tables:
        tables = {}
        for f in all_fits:
            p = Path(args.tables) / f"ts_fit_{f['shot']}.csv"
            if p.exists():
                tables[f["shot"]] = pd.read_csv(p)
    for f in all_fits:
        print(profiles(f, times, out, chosen))
    for q in ("te", "ne"):
        print(params(all_fits, q, chosen[q], out, tables))
    rows = [r for f in all_fits for r in f["rows"]]
    s = summary(rows)
    print(s.to_string(index=False))
    print(comparison(s.to_dict("records"), out))


if __name__ == "__main__":
    main()
