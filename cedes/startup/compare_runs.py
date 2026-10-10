"""Overlay two or more ramp-up runs of one shot: Ip, R_max, ECCD and li (one SVG each) plus error table.

    python -m cedes.startup.compare_runs configs/14795.yaml runs/base_14795:point runs/new_14795:ts_fit \
        --out media/ts-profiles [--json errors.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.startup.discharge_figures import _efit_points, _load, _smooth, errors
from cedes.startup.figures import _style

COLORS = ("tab:blue", "tab:red", "tab:green", "tab:purple")


def _runs(specs):
    out = []
    for s in specs:
        d, _, lab = s.partition(":")
        df, pb, summ, pr = _load(Path(d))
        out.append((lab or Path(d).name, df, summ))
    return out


def figures(cfg: Config, specs, out_dir: Path) -> dict:
    from cedes.compare import efit_for
    from cedes.startup.report import experiment_of
    plt = _style()
    exp = experiment_of(cfg)
    efit = efit_for(exp, cfg)
    runs = _runs(specs)
    shot = cfg.shot
    t0 = min(float(s.get("t_switch1_ms") or df.t_ms.iloc[0]) for _, df, s in runs)
    t1 = max(float(df.t_ms.iloc[-1]) for _, df, _ in runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    m = (exp.t_ms >= t0) & (exp.t_ms <= t1)
    ax.plot(exp.t_ms[m], exp.Ip[m] / 1e3, "k", lw=2.2, label="IP_EXP")
    for c, (lab, df, _) in zip(COLORS, runs):
        ax.plot(df.t_ms, df.Ip_synth / 1e3, color=c, lw=1.8, label=f"CEDES {lab}")
        rel = (df.Ip_synth / df.ip_exp.where(np.abs(df.ip_exp) > 1e3) - 1.0) * 100.0
        bx.plot(df.t_ms, rel, color=c, lw=1.4, label=lab)
    ax.set_ylabel("synthetic Ip [kA]")
    ax.set_title(f"#{shot}  Ip")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    bx.axhspan(-3, 3, color="tab:green", alpha=0.12)
    bx.set_ylim(-15, 15)
    bx.set_ylabel("rel. error [%]")
    bx.set_xlabel("CEDES t [ms]")
    bx.grid(alpha=0.3)
    fig.tight_layout()
    paths["ip"] = out_dir / f"{shot}-compare-ip.svg"
    fig.savefig(paths["ip"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    te, ye = _efit_points(efit, "R_out", (t0, t1))
    ax.plot(te, ye, "ko", ms=5, label="EFIT")
    for c, (lab, df, _) in zip(COLORS, runs):
        ax.plot(df.t_ms, df.R_out, color=c, lw=1.8, label=f"CEDES {lab}")
    ax.set_ylabel("R_max [m]")
    ax.set_xlabel("CEDES t [ms]")
    ax.set_title(f"#{shot}  R_max")
    ax.set_ylim(0.9, 1.45)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    paths["rmax"] = out_dir / f"{shot}-compare-rmax.svg"
    fig.savefig(paths["rmax"])
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for c, (lab, df, _) in zip(COLORS, runs):
        ax.plot(df.t_ms, _smooth(df.t_ms, df.i_ni) / 1e3, color=c, lw=1.8, label=f"fitted I_ECCD, {lab}")
        bx.plot(df.t_ms, 100.0 * _smooth(df.t_ms, df.i_ni / np.maximum(np.abs(df.ip_exp), 1e3)), color=c, lw=1.8,
                label=lab)
    ax.set_ylabel("I_ECCD [kA] (10 ms avg)")
    ax.set_title(f"#{shot}  fitted ECCD (uniform j)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    bx.set_ylabel("I_ECCD / Ip_exp [%]")
    bx.set_xlabel("CEDES t [ms]")
    bx.grid(alpha=0.3)
    fig.tight_layout()
    paths["eccd"] = out_dir / f"{shot}-compare-eccd.svg"
    fig.savefig(paths["eccd"])
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for c, (lab, df, _) in zip(COLORS, runs):
        ax.plot(df.t_ms, df.li3, color=c, lw=1.8, label=lab)
        bx.plot(df.t_ms, df.te0 / 1e3, color=c, lw=1.8, label=lab)
    ax.set_ylabel("li(3)")
    ax.set_title(f"#{shot}  internal inductance and Te(0)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    bx.set_ylabel("Te(0) [keV]")
    bx.set_xlabel("CEDES t [ms]")
    bx.grid(alpha=0.3)
    fig.tight_layout()
    paths["li"] = out_dir / f"{shot}-compare-li-te0.svg"
    fig.savefig(paths["li"])
    plt.close(fig)

    err = {}
    for lab, df, s in runs:
        t_sw = float(s.get("t_switch1_ms") or df.t_ms.iloc[0])
        t2 = float((s.get("switch2") or {}).get("t_ms") or t1)
        acc = s.get("acceptance") or {}
        at800 = next((r for r in acc.get("shape", []) if abs(r["t_ms"] - 800.0) < 1e-6), {})
        win = lambda a, b: df[(df.t_ms >= a) & (df.t_ms < b)]
        eccd = {f"{a}-{b}": float(win(a, b).i_ni.mean()) for a, b in
                ((520, 560), (560, 600), (600, 700), (700, 800), (800, 900), (900, 1100), (1100, 1200))}
        err[lab] = {"all": errors(df, exp, efit, (t_sw, t1)), "flattop": errors(df, exp, efit, (t2, t1)),
                    "ip_rel_800": acc.get("ip_rel_avg"), "dRmax_800": at800.get("dRmax"),
                    "dRmin_800": at800.get("dRmin"), "li3_800": float(np.interp(800.0, df.t_ms, df.li3)),
                    "eccd_mean_A": eccd, "failed": s.get("failed")}
    return {"figures": {k: str(v) for k, v in paths.items()}, "errors": err}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("runs", nargs="+", help="RUN_DIR[:label]")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    r = figures(Config.load(args.config, []), args.runs, args.out)
    print(json.dumps(r, indent=2))
    if args.json is not None:
        args.json.write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
