"""SVG comparison of a CEDES flattop segment with the 15MA_40ka scenario."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
plt.rcParams.update({
    "font.family": "WenQuanYi Micro Hei",
    "axes.unicode_minus": False,
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "lines.linewidth": 2.0,
})


def _csv(path: Path) -> dict[str, np.ndarray]:
    lines = Path(path).read_text().splitlines()
    if len(lines) < 2:
        return {}
    hdr = lines[0].split(",")
    cols = {name: [] for name in hdr}
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < len(hdr):
            continue
        for name, val in zip(hdr, parts):
            try:
                cols[name].append(float(val))
            except ValueError:
                cols[name].append(np.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def _numeric_rows(path: Path) -> np.ndarray:
    rows = []
    for line in Path(path).read_text().splitlines():
        vals = []
        ok = True
        for tok in line.split():
            try:
                vals.append(float(tok))
            except ValueError:
                ok = False
                break
        if ok and len(vals) >= 2:
            rows.append(vals)
    if not rows:
        return np.zeros((0, 2))
    n = min(len(r) for r in rows)
    return np.asarray([r[:n] for r in rows], dtype=np.float64)


def _scenario(root: Path) -> dict[str, np.ndarray]:
    dat = root / "dat"
    out = {}
    scr = _numeric_rows(dat / "scr_data.dat")
    if scr.size:
        # time in seconds, Ip in MA, coil currents in MA·turns
        out["t"] = scr[:, 0]
        out["Ip"] = scr[:, 1] * 1.0e6
        out["i_cs1"] = scr[:, 4] * 1.0e6
    for name, scale in (("g3", 1.0e-2), ("g6", 1.0e-2)):
        rows = _numeric_rows(dat / f"{name}.dat")
        if rows.size:
            out[name + "_t"] = rows[:, 0]
            out[name] = rows[:, 1] * scale
    elong = _numeric_rows(dat / "elong_ref.dat")
    if elong.size:
        out["elong_t"] = elong[:, 0]
        out["elong"] = elong[:, 1]
    return out


def _draw(ax, x, y, label, color):
    m = np.isfinite(x) & np.isfinite(y)
    if np.any(m):
        ax.plot(x[m], y[m], color=color, label=label)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cedes", type=Path, default=None, help="CEDES history.csv")
    p.add_argument("--scenario", type=Path, required=True)
    p.add_argument("--dina", type=Path, default=None, help="DINA history.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--t0", type=float, default=70.0)
    p.add_argument("--t1", type=float, default=None)
    args = p.parse_args(argv)
    ced = _csv(args.cedes) if args.cedes else {}
    sc = _scenario(args.scenario)
    dina = _csv(args.dina) if args.dina else {}
    if ced:
        t_hi = float(np.nanmax(ced["t_s"]))
    elif dina and "time_ms" in dina:
        t_hi = float(np.nanmax(dina["time_ms"]) / 1e3)
    else:
        raise SystemExit("need a CEDES or DINA history")
    t1 = float(args.t1 if args.t1 is not None else t_hi)
    t0 = float(args.t0)
    args.out.mkdir(parents=True, exist_ok=True)

    def cy(key, scale=1.0):
        if not ced or key not in ced:
            return None
        return ced[key] / scale

    panels = [
        ("ip", "等离子体电流 Ip", "MA", cy("Ip", 1e6), "Ip"),
        ("zaxis", "磁轴高度", "m", cy("Z_A"), None),
        ("rmin", "中平面内半径", "m", cy("R_in"), "g6"),
        ("rmax", "中平面外半径", "m", cy("R_out"), "g3"),
        ("kappa", "拉长比 κ", "", cy("kappa"), "elong"),
        ("te", "磁轴电子温度", "keV", cy("Te0", 1e3), None),
        ("li3", "ℓi(3)", "", cy("li3"), None),
        ("ne", "体平均电子密度", "10$^{19}$ m$^{-3}$", cy("ne", 1e19), None),
        ("i_cs1", "CS1 电流", "MA·匝", cy("i_cs1", 1e6), "i_cs1"),
    ]
    for stem, title, ylab, y, ref in panels:
        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        if ced and y is not None:
            _draw(ax, ced["t_s"], y, "CEDES", "#0b3a82")
        if ref == "Ip" and "t" in sc:
            _draw(ax, sc["t"], sc["Ip"] / 1e6, "场景 scr_data", "#c45c26")
        elif ref == "i_cs1" and "t" in sc:
            _draw(ax, sc["t"], sc["i_cs1"] / 1e6, "场景 scr_data", "#c45c26")
        elif ref == "g6" and "g6" in sc:
            _draw(ax, sc["g6_t"], sc["g6"], "场景 g6", "#c45c26")
        elif ref == "g3" and "g3" in sc:
            _draw(ax, sc["g3_t"], sc["g3"], "场景 g3", "#c45c26")
        elif ref == "elong" and "elong" in sc:
            _draw(ax, sc["elong_t"], sc["elong"], "场景 elong_ref", "#c45c26")
        if stem == "zaxis":
            ax.axhline(0.124, color="#2f6b3a", ls="--", label="0.124 m")
        if dina and "time_ms" in dina:
            td = dina["time_ms"] / 1e3
            mapping = {
                "ip": dina["ip_A"] / 1e6,
                "zaxis": dina.get("zmag_m"),
                "rmin": dina.get("xleft_m"),
                "rmax": dina.get("xright_m"),
                "kappa": dina.get("elong"),
                "te": None if "te0_eV" not in dina else dina["te0_eV"] / 1e3,
            }
            yy = mapping.get(stem)
            if yy is not None:
                _draw(ax, td, yy, "DINA", "#6b2d5b")
        ax.set_xlim(t0, t1)
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, alpha=0.35)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(handles, labels, loc="best")
        fig.tight_layout()
        fig.savefig(args.out / f"{stem}.svg")
        plt.close(fig)
        print(args.out / f"{stem}.svg")


if __name__ == "__main__":
    main()
