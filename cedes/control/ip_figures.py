"""SVG figures for the 14795 flat-top Ip controller (text 13–15 pt, glyphs as paths)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cedes.control.drive import SUPPLY_NAMES
from cedes.startup.figures import _style


def write_all(csv_path: Path, out_dir: Path, target_kA: float = 500.0) -> list[Path]:
    df = pd.read_csv(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt = _style()
    t = df.t_ms.to_numpy()
    paths = []

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(t, df.Ip_A / 1e3, color="tab:red", lw=2.2, label="plasma Ip")
    ax.axhline(target_kA, color="k", ls="--", lw=1.4, label=f"{target_kA:.0f} kA target")
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("Ip [kA]")
    ax.set_title("14795 flat top, Ip under the six-supply controller")
    ax.legend()
    ax.grid(alpha=0.3)
    paths.append(_save(fig, out_dir / "14795-ip.svg"))

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    stepped = df.iloc[1:]
    for name in SUPPLY_NAMES:
        ax.plot(stepped.t_ms, stepped[f"V_{name}_V"], lw=2.0, label=name)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("supply voltage [V]")
    ax.set_title("14795 flat top, six supply voltages")
    ax.legend(ncol=2)
    ax.grid(alpha=0.3)
    paths.append(_save(fig, out_dir / "14795-voltage.svg"))

    for col, ylabel, title, fname in (
        ("Rmin_m", "R_min [m]", "14795 flat top, R_min", "14795-rmin.svg"),
        ("Rmax_m", "R_max [m]", "14795 flat top, R_max", "14795-rmax.svg"),
        ("kappa", "κ", "14795 flat top, elongation", "14795-kappa.svg"),
    ):
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        ax.plot(t, df[col], color="tab:red", lw=2.2)
        ax.set_xlabel("t [ms]")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        paths.append(_save(fig, out_dir / fname))
    return paths


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    for path in write_all(args.csv, args.out):
        print(path)


if __name__ == "__main__":
    main()
