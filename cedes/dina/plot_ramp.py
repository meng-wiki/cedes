"""SVG comparison of the voltage-driven ramp with the 15MA_40ka scenario files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cedes.io.adapters.dina_scenario import load_scenario

import matplotlib.font_manager as fm
_CJK = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
if __import__("pathlib").Path(_CJK).is_file():
    fm.fontManager.addfont(_CJK)
    plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["font.size"] = 11


def _series(path: Path):
    rows = np.genfromtxt(path, delimiter=",", names=True)
    return rows


def write_svg(history_csv: Path, scenario: Path, svg_path: Path) -> dict:
    h = _series(history_csv)
    sc = load_scenario(scenario)
    t = np.asarray(h["t_s"], dtype=np.float64)
    ip = np.asarray(h["Ip_A"], dtype=np.float64) / 1.0e6
    rmin = np.asarray(h["Rmin_m"], dtype=np.float64)
    rmax = np.asarray(h["Rmax_m"], dtype=np.float64)
    te0 = np.asarray(h["Te0_eV"], dtype=np.float64) / 1.0e3
    te_edge = np.asarray(h["Te_edge_eV"], dtype=np.float64)
    ip_ref = np.array([sc.ip_A(float(x)) for x in t]) / 1.0e6
    # g6, g3 are centimetres in the scenario files.
    g6 = np.array([sc.waveforms["g6"].at(float(x)) for x in t]) * 1.0e-2
    g3 = np.array([sc.waveforms["g3"].at(float(x)) for x in t]) * 1.0e-2
    m = (t >= 3.5) & np.isfinite(ip) & np.isfinite(ip_ref)
    if np.any(m):
        dip = ip[m] - ip_ref[m]
        stats = {
            "t_end_s": float(t[-1]),
            "ip_bias_MA": float(np.mean(dip)),
            "ip_rms_MA": float(np.sqrt(np.mean(dip ** 2))),
            "ip_max_abs_MA": float(np.max(np.abs(dip))),
            "ip_at_3p5_MA": float(ip[np.argmin(np.abs(t - 3.5))]),
            "ip_ref_3p5_MA": float(ip_ref[np.argmin(np.abs(t - 3.5))]),
            "ip_at_end_MA": float(ip[-1]),
            "ip_ref_end_MA": float(ip_ref[-1]),
            "rmin_rms_m": float(np.sqrt(np.mean((rmin[m] - g6[m]) ** 2))),
            "rmax_rms_m": float(np.sqrt(np.mean((rmax[m] - g3[m]) ** 2))),
            "te0_end_keV": float(te0[-1]),
        }
    else:
        stats = {"t_end_s": float(t[-1]) if t.size else 0.0}

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True)
    ax = axes[0, 0]
    ax.plot(t, ip_ref, color="#9aa0a6", lw=2.0, label="scr_data.dat")
    ax.plot(t, ip, color="#1a73e8", lw=1.6, label="CEDES")
    ax.set_ylabel("Ip / MA")
    ax.set_title("等离子体电流")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t, g6, color="#9aa0a6", lw=2.0, label="g6.dat")
    ax.plot(t, rmin, color="#1a73e8", lw=1.4, label="CEDES")
    ax.set_ylabel("Rmin / m")
    ax.set_title("中平面内侧半径")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t, g3, color="#9aa0a6", lw=2.0, label="g3.dat")
    ax.plot(t, rmax, color="#1a73e8", lw=1.4, label="CEDES")
    ax.set_ylabel("Rmax / m")
    ax.set_xlabel("t / s")
    ax.set_title("中平面外侧半径")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(t, te0, color="#1a73e8", lw=1.6, label="轴心 Te")
    ax.plot(t, te_edge / 1.0e3, color="#e37400", lw=1.2, label="边界 Te")
    ax.set_ylabel("Te / keV")
    ax.set_xlabel("t / s")
    ax.set_title("电子温度")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.suptitle("CEDES 与 15MA_40ka 场景：0–75 s 电压驱动爬升", y=1.01)
    fig.tight_layout()
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return stats


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("history")
    p.add_argument("--scenario", default="/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka")
    p.add_argument("--svg", required=True)
    args = p.parse_args(argv)
    stats = write_svg(Path(args.history), Path(args.scenario), Path(args.svg))
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
