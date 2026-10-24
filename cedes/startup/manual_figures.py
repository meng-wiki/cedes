"""Figures for a manual-phase run (one SVG per quantity, text 13–15 pt) and the per-phase error table.

    python -m cedes.startup.manual_figures configs/14795.yaml runs/manual_14795 --out media/manual-phases-14795 \
        [--base runs/main_14795 --base-label "criteria switches"] [--json errors.json]

The run directory is the output of ``python -m cedes.startup.rampup`` with ``rampup.phases.mode: manual``
(``rampup.csv``, ``phase_b_tail.csv``, ``rampup_summary.json``, ``profiles.npz``, ``disk_start.npz``).
``--base`` adds a second run (e.g. the criteria-switch path) as a dashed line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.startup.discharge_figures import _efit_points, _load, errors
from cedes.startup.figures import _style

RUN_C = "tab:red"
BASE_C = "tab:blue"


def _phases(s) -> list[tuple[float, str]]:
    ph = s.get("phases") or {}
    if ph:
        marks = [(ph["breakdown_ms"], "breakdown"), (ph["rampup_ms"], "ramp-up"), (ph["flattop_ms"], "flat-top")]
        rd, end = ph.get("rampdown_ms"), ph.get("end_ms")
        if rd is not None and end is not None and float(rd) < float(end) - 1e-6:
            marks.append((float(rd), "ramp-down"))
        return marks
    out = [(s.get("t_switch1_ms"), "switch 1"), ((s.get("switch2") or {}).get("t_ms"), "switch 2")]
    return [(t, lab) for t, lab in out if t is not None]


def _marks(ax, s, frac=0.97):
    lo, hi = ax.get_ylim()
    for k, (t, lab) in enumerate(_phases(s)):
        if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]:
            ax.axvline(t, color="0.4", ls=":", lw=1.2)
            ax.text(t, lo + (frac - 0.07 * (k % 2)) * (hi - lo), f" {lab}", color="0.3", fontsize=13, va="top")


def _end_note(ax, s, df):
    f = s.get("failed")
    if f:
        ax.axvline(f["t_ms"], color=RUN_C, ls="--", lw=1.0, alpha=0.7)


def ip_figure(df, pb, s, exp, base, path, t_range, base_label):
    plt = _style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    te = (exp.t_ms >= t_range[0]) & (exp.t_ms <= t_range[1])
    bd = (s.get("handover") or {}).get("breakdown") or {}
    linear = bd.get("ip_mode") == "linear"
    ax.plot(exp.t_ms[te], exp.Ip[te] / 1e3, "k", lw=2.2, label="IP_EXP (experiment)")
    if pb is not None:
        ramp_label = ("击穿段合成电流 Ip+P（线性规定，只在 520 ms 对齐实验）" if linear
                      else "breakdown: Ip + pickup")
        ax.plot(pb.t_ms, (pb.Ip + pb.pickup) / 1e3, color=RUN_C, lw=1.8, ls="--", label=ramp_label)
    if linear and bd.get("I_target_A") is not None:
        t_mark = float((s.get("phases") or {}).get("rampup_ms", 520.0))
        ax.plot([t_mark], [float(bd["I_target_A"]) / 1e3], "o", color="tab:green", ms=10,
                label=f"I_T = {float(bd['I_target_A']) / 1e3:.1f} kA")
    ax.plot(df.t_ms, df.Ip_synth / 1e3, color=RUN_C, lw=2.0, label="CEDES synthetic Ip (manual phases)")
    if base is not None:
        ax.plot(base.t_ms, base.Ip_synth / 1e3, color=BASE_C, lw=1.4, ls="--", label=base_label)
    ax.set_ylabel("Ip [kA]")
    ax.set_xlim(*t_range)
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    ax.legend(loc="lower right", fontsize=13)
    ax.grid(alpha=0.3)
    ax.set_title(f"#{s['shot']}  Ip: circuits → breakdown → ramp-up → flat-top → ramp-down")
    _marks(ax, s)
    _end_note(ax, s, df)
    rel = (df.Ip_synth / df.ip_exp.where(np.abs(df.ip_exp) > 1e3) - 1.0) * 100.0
    bx.plot(df.t_ms, rel, color=RUN_C, lw=1.5, label="manual phases")
    if base is not None:
        bx.plot(base.t_ms, (base.Ip_synth / base.ip_exp.where(np.abs(base.ip_exp) > 1e3) - 1.0) * 100.0,
                color=BASE_C, lw=1.1, ls="--", label=base_label)
    bx.axhspan(-3, 3, color="tab:green", alpha=0.12, label="±3 %")
    bx.set_ylim(-20, 20)
    bx.set_ylabel("rel. error [%]")
    bx.set_xlabel("CEDES t [ms]  (= t_exp + 500 ms)")
    bx.legend(loc="lower right", fontsize=13, ncol=3)
    bx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def series_figure(df, s, base, path, col, ylabel, t_range, base_label, efit=None, key=None, ylim=None,
                  exp_t=None, exp_y=None, exp_label=None, scale=1.0, extra_cols=None):
    plt = _style()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    if exp_t is not None:
        m = (exp_t >= t_range[0]) & (exp_t <= t_range[1])
        ax.plot(exp_t[m], exp_y[m] * scale, color="k", lw=1.2, label=exp_label)
    ax.plot(df.t_ms, df[col] * scale, color=RUN_C, lw=2.0, label="CEDES (manual phases)")
    for extra_col, extra_label, extra_kw in extra_cols or []:
        if extra_col in df.columns:
            ax.plot(df.t_ms, df[extra_col] * scale, label=extra_label, **extra_kw)
    if base is not None:
        ax.plot(base.t_ms, base[col] * scale, color=BASE_C, lw=1.4, ls="--", label=base_label)
    if efit is not None and key is not None:
        te, ye = _efit_points(efit, key, t_range)
        ax.plot(te, ye, "ko", ms=4, label="EFIT")
    ax.set_xlim(*t_range)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("CEDES t [ms]")
    ax.set_title(f"#{s['shot']}  {ylabel}")
    ax.legend(loc="best", fontsize=13)
    ax.grid(alpha=0.3)
    _marks(ax, s)
    _end_note(ax, s, df)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _limiter(cfg):
    from cedes.io.adapters.tokamak_config import load_machine
    m = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    return np.asarray(m.limiter.R), np.asarray(m.limiter.Z)


def _grid(cfg):
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    m = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    t = build_tables(m, cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="data/exl50u/tables_cache")))
    return np.asarray(t.R), np.asarray(t.Z)


def disk_figure(cfg, run_dir: Path, s, pr, path):
    """(a) disk, its closed surfaces, the C0 boundary and the 15 channels; (b) ρ of the channels; (c) Te, ne knots."""
    plt = _style()
    z = dict(np.load(Path(run_dir) / "disk_start.npz"))
    R, Z = _grid(cfg)
    lr, lz = _limiter(cfg)
    R_c, Z_c, a, Ip, t0 = z["disk"]
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25])
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(lr, lz, color="k", lw=1.5, label="limiter")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.fill(R_c + a * np.cos(th), Z_c + a * np.sin(th), color="tab:orange", alpha=0.35,
            label=f"uniform disk, a = {a:.2f} m, j = {Ip / (np.pi * a * a) / 1e3:.0f} kA/m²")
    for key, ab, axis, c, lab in (("psi_disk", "disk_psi_AB", "disk_axis", "tab:orange", "disk guess"),
                                  ("psi_c0", "c0_psi_AB", "c0_axis", "tab:green", "C0 equilibrium")):
        psi = z[key]
        pA, pB = z[ab]
        mask = z["disk_mask" if key == "psi_disk" else "c0_mask"] > 0.5
        psiN = np.where(mask, (psi - pA) / (pB - pA), 2.0)
        ax.contour(R, Z, psiN.T, levels=[0.25, 0.5, 0.75], colors=c, linewidths=0.8, alpha=0.7)
        ax.contour(R, Z, psiN.T, levels=[0.999], colors=c, linewidths=2.2)
        ax.plot([], [], color=c, lw=2.2, label=f"{lab}: LCFS (thin: ψ_N = ¼, ½, ¾)")
        ax.plot(*z[axis], "+", color=c, ms=14, mew=2.5)
    sc = ax.scatter(z["R_ch"], z["Z_ch"], c=np.nan_to_num(z["rho_c0"], nan=1.1), cmap="viridis", vmin=0, vmax=1.1,
                    s=55, edgecolors="k", zorder=5, label="Thomson channels (colour: ρ on C0)")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="ρ_tor on C0")
    ax.set_aspect("equal")
    ax.set_xlim(0.1, 1.5)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title(f"#{s['shot']}  {t0:.0f} ms, Ip = {Ip / 1e3:.1f} kA")
    ax.legend(loc="lower left", fontsize=13, framealpha=0.9)
    bx = fig.add_subplot(gs[0, 1])
    zc = z["Z_ch"]
    bx.plot(zc, z["rho_disk"], "o-", color="tab:orange", lw=1.8, label="on the disk guess")
    bx.plot(zc, z["rho_c0"], "s-", color="tab:green", lw=1.8, label="on C0 (first step uses these)")
    if pr is not None and "rho_ch" in pr:
        k = int(np.argmin(np.abs(np.asarray(pr["t_ms"]) - 800.0)))
        bx.plot(zc, pr["rho_ch"][k], "^--", color="tab:purple", lw=1.4, label=f"previous step at {pr['t_ms'][k]:.0f} ms")
    bx.axhline(1.0, color="0.5", ls=":")
    bx.set_xlabel("channel Z [m]  (R = 0.80 m)")
    bx.set_ylabel("ρ_tor")
    bx.set_ylim(0, 1.1)
    bx.set_title("ρ of the 15 Thomson channels (missing = outside the LCFS)")
    bx.legend(loc="upper left", fontsize=13)
    bx.grid(alpha=0.3)
    cx = fig.add_subplot(gs[1, 1])
    if pr is not None and "Te" in pr:
        k = int(np.argmin(np.abs(np.asarray(pr["t_ms"]) - t0)))
        rho = np.asarray(pr["rho"][k])
        cx.plot(rho, pr["Te"][k], color="tab:red", lw=2.0, label=f"Te, {pr['t_ms'][k]:.1f} ms")
        cx.set_ylabel("Te [eV]", color="tab:red")
        dx = cx.twinx()
        dx.plot(rho, np.asarray(pr["ne"][k]) / 1e19, color="tab:blue", lw=2.0, label="ne")
        dx.set_ylabel("ne [10¹⁹ m⁻³]", color="tab:blue")
        dx.set_ylim(bottom=0)
        cx.set_ylim(bottom=0)
        cx.set_xlim(0, 1)
        cx.set_xlabel("ρ_tor")
        cx.set_title("first-step profiles (linear in ρ, 0 at ρ = 1, held inside the innermost knot)")
        cx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_all(cfg: Config, run_dir: Path, out_dir: Path, base_dir: Path | None = None,
              base_label: str = "criteria switches") -> dict:
    from cedes.compare import efit_for
    from cedes.startup.report import experiment_of
    df, pb, s, pr = _load(run_dir)
    base = _load(base_dir)[0] if base_dir is not None else None
    exp = experiment_of(cfg)
    efit = efit_for(exp, cfg)
    ph = s.get("phases") or {}
    t_lo = float(ph.get("breakdown_ms", pb.t_ms.iloc[0] if pb is not None else df.t_ms.iloc[0])) - 10.0
    t_hi = float(ph.get("end_ms", df.t_ms.iloc[-1]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shot = cfg.shot
    p = {k: out_dir / f"{shot}-{k}.svg" for k in ("ip", "rmin", "rmax", "kappa", "zmag", "ksigma", "disk-start")}
    ip_figure(df, pb, s, exp, base, p["ip"], (t_lo, t_hi), base_label)
    t_eq = float(df.t_ms.iloc[0]) - 5.0
    tr = (t_eq, t_hi)
    series_figure(df, s, base, p["rmin"], "R_in", "R_min [m]", tr, base_label, efit, "R_in", (0.2, 0.5))
    series_figure(df, s, base, p["rmax"], "R_out", "R_max [m]", tr, base_label, efit, "R_out", (0.8, 1.45))
    series_figure(df, s, base, p["kappa"], "kappa", "κ (elongation)", tr, base_label, efit, "kappa", (0.9, 2.2))
    series_figure(df, s, base, p["zmag"], "Z_A", "Z_mag [mm]", tr, base_label, ylim=(-100, 100),
                  exp_t=np.asarray(exp.t_ms), exp_y=np.asarray(exp.Z), exp_label="Z_EXP (experiment)", scale=1e3,
                  extra_cols=[("z_ref", "Z reference", {"color": "tab:green", "lw": 1.5, "ls": "--"})])
    if (s.get("fit_scalar") or "sigma_corr") == "eccd":
        ni_label = ("拟合附加电流（欧姆形状） [kA]" if s.get("eccd_profile") == "sigma"
                    else "拟合 ECCD 电流 [kA]")
        series_figure(df, s, base, p["ksigma"], "i_ni", ni_label, tr, base_label, scale=1e-3)
    else:
        series_figure(df, s, base, p["ksigma"], "fit", "k_σ (conductivity correction)", tr, base_label, ylim=(0, 10.5))
    disk_figure(cfg, run_dir, s, pr, p["disk-start"])
    err = {}
    t_end = float(df.t_ms.iloc[-1])
    if ph:
        rd = float(ph.get("rampdown_ms", ph["end_ms"]))
        windows = {"rampup": (ph["rampup_ms"], ph["flattop_ms"]), "flattop": (ph["flattop_ms"], rd),
                   "all": (ph["rampup_ms"], ph["end_ms"])}
        if rd < float(ph["end_ms"]) - 1e-6:
            windows["rampdown"] = (rd, ph["end_ms"])
        for name, (a, b) in windows.items():
            if a < t_end:
                err[name] = errors(df, exp, efit, (a, min(b, t_end)))
                m = (df.t_ms >= a) & (df.t_ms <= b)
                if (s.get("fit_scalar") or "sigma_corr") == "eccd":
                    err[name]["eccd_median_kA"] = float(np.median(df.i_ni[m]) / 1e3)
                    ip = df.ip_exp[m].to_numpy(dtype=float)
                    frac = df.i_ni[m].to_numpy(dtype=float) / np.where(np.abs(ip) > 1e3, ip, np.nan)
                    err[name]["eccd_frac_median"] = float(np.nanmedian(frac))
                else:
                    err[name]["ksigma_median"] = float(np.median(df.fit[m]))
                    err[name]["ksigma_p10_p90"] = [float(np.percentile(df.fit[m], 10)),
                                                   float(np.percentile(df.fit[m], 90))]
                    err[name]["ksigma_at_max_frac"] = float(np.mean(df.fit[m] >= 0.999 * float(df.fit.max())))
        if pb is not None:
            m = (pb.t_ms >= ph["breakdown_ms"]) & (pb.t_ms <= ph["rampup_ms"])
            ie = pb.ip_exp[m].where(np.abs(pb.ip_exp[m]) > 1e3)
            rel = (pb.Ip[m] + pb.pickup[m]) / ie - 1.0
            err["breakdown"] = {"t_range_ms": [ph["breakdown_ms"], ph["rampup_ms"]],
                                "ip_rel_rms": float(np.sqrt(np.nanmean(rel ** 2))),
                                "ip_rel_max": float(np.nanmax(np.abs(rel)))}
            if ((s.get("handover") or {}).get("breakdown") or {}).get("ip_mode") == "linear":
                err["breakdown"]["note"] = "线性规定，只在 rampup_ms 对齐 3 ms 平均；全程相对误差不是跟踪误差"
    return {"figures": {k: str(v) for k, v in p.items()}, "errors": err, "t_end_ms": t_end,
            "failed": s.get("failed")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--base-label", default="criteria switches")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, [])
    r = write_all(cfg, args.run_dir, args.out, args.base, args.base_label)
    print(json.dumps(r, indent=2))
    if args.json is not None:
        args.json.write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
