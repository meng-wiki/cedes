"""Whole-discharge figures (one SVG per quantity, text 13–15 pt) and error table from a ramp-up run.

    python -m cedes.startup.discharge_figures configs/14795.yaml runs/full_14795 --out media/full-discharge-14795 \
        [--ref DIR --ref-label NAME] [--ref-eccd data/exl50u/reference/eccd_14795.csv] [--json errors.json]

The run directory holds ``rampup.csv``, ``phase_b_tail.csv``, ``rampup_summary.json`` and
``profiles.npz`` from ``python -m cedes.startup.rampup``. A reference simulation is
``<ref>/<shot>_rampup/key_quantities_<shot>.csv`` (see ``cedes.startup.report``); a reference
ECCD table has t_ms and j_A_m2 (uniform current density).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.startup.figures import _style


def _load(run_dir: Path):
    import pandas as pd
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "rampup.csv")
    pb = pd.read_csv(run_dir / "phase_b_tail.csv") if (run_dir / "phase_b_tail.csv").is_file() else None
    s = json.loads((run_dir / "rampup_summary.json").read_text())
    pr = dict(np.load(run_dir / "profiles.npz")) if (run_dir / "profiles.npz").is_file() else None
    return df, pb, s, pr


def _marks(ax, s, ymax_frac=0.97):
    for t, lab in ((s.get("t_switch1_ms"), "switch 1"), ((s.get("switch2") or {}).get("t_ms"), "switch 2")):
        if t is not None:
            ax.axvline(t, color="0.4", ls=":", lw=1.2)
            ax.text(t, ax.get_ylim()[1] * ymax_frac, f" {lab}", color="0.3", fontsize=13, va="top")


def _efit_points(efit, key, t_range):
    t = np.asarray(efit["t_ms"], dtype=np.float64)
    y = np.asarray(efit[key], dtype=np.float64)
    m = (t >= t_range[0]) & (t <= t_range[1]) & np.isfinite(y) & (y > 0)
    return t[m], y[m]


def errors(df, exp, efit, t_range) -> dict:
    """RMS / max differences against the experiment over ``t_range`` (EFIT on its own times)."""
    out = {"t_range_ms": list(t_range)}
    m = (df.t_ms >= t_range[0]) & (df.t_ms <= t_range[1])
    d = df[m]
    rel = d.Ip_synth / d.ip_exp.where(np.abs(d.ip_exp) > 1e3) - 1.0
    out["ip_rel_rms"] = float(np.sqrt(np.nanmean(rel ** 2)))
    out["ip_rel_max"] = float(np.nanmax(np.abs(rel)))
    for key, col in (("R_in", "R_in"), ("R_out", "R_out"), ("kappa", "kappa")):
        te, ye = _efit_points(efit, key, t_range)
        te, ye = te[te <= float(df.t_ms.iloc[-1])], ye[te <= float(df.t_ms.iloc[-1])]
        if te.size == 0:
            continue
        ys = np.interp(te, df.t_ms, df[col])
        out[f"{key}_rms"] = float(np.sqrt(np.mean((ys - ye) ** 2)))
        out[f"{key}_mean"] = float(np.mean(ys - ye))
        out[f"{key}_max"] = float(np.max(np.abs(ys - ye)))
    zt = d.t_ms.to_numpy()
    ze = np.interp(zt, exp.t_ms, exp.Z)
    out["Z_rms_mm"] = float(np.sqrt(np.mean((d.Z_A.to_numpy() - ze) ** 2)) * 1e3)
    return out


def _smooth(t, y, window_ms: float = 10.0):
    """Centred moving average on a 0.25 ms grid, back on ``t``."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.arange(t[0], t[-1] + 0.25, 0.25)
    yg = np.interp(g, t, np.nan_to_num(y))
    n = max(int(round(window_ms / 0.25)), 1)
    k = np.ones(n) / n
    ys = np.convolve(np.pad(yg, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")
    return np.interp(t, g, ys)


def _ref_t(ref):
    return ref.t_exp_s.to_numpy() * 1e3 + 500.0


def ip_figure(df, pb, s, exp, ref, path, t_range, ref_label):
    plt = _style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    te = (exp.t_ms >= t_range[0]) & (exp.t_ms <= t_range[1])
    ax.plot(exp.t_ms[te], exp.Ip[te] / 1e3, "k", lw=2.2, label="IP_EXP (experiment)")
    if pb is not None:
        ax.plot(pb.t_ms, (pb.Ip + pb.pickup) / 1e3, color="tab:red", lw=1.8, ls="--",
                label="CEDES synthetic, phase B (Ip + pickup)")
    ax.plot(df.t_ms, df.Ip_synth / 1e3, color="tab:red", lw=2.0, label="CEDES synthetic Ip")
    ax.plot(df.t_ms, df.Ip / 1e3, color="tab:red", lw=1.0, alpha=0.6, label="CEDES plasma Ip")
    if ref is not None:
        ax.plot(_ref_t(ref), ref.ip_sim_kA, color="tab:gray", lw=1.8, ls="--", label=ref_label)
    ax.set_ylabel("Ip [kA]")
    ax.set_xlim(*t_range)
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    ax.legend(loc="lower right", fontsize=13)
    ax.grid(alpha=0.3)
    ax.set_title(f"#{s['shot']}  Ip, charging → breakdown → ramp-up → flat-top")
    _marks(ax, s)
    rel = (df.Ip_synth / df.ip_exp.where(np.abs(df.ip_exp) > 1e3) - 1.0) * 100.0
    bx.plot(df.t_ms, rel, color="tab:red", lw=1.5, label="CEDES")
    if ref is not None:
        tr = _ref_t(ref)
        ie = np.interp(tr, exp.t_ms, exp.Ip) / 1e3
        bx.plot(tr, np.where(np.abs(ie) > 1.0, (ref.ip_sim_kA / ie - 1.0) * 100.0, np.nan),
                color="tab:gray", lw=1.5, ls="--", label=ref_label)
    bx.axhspan(-3, 3, color="tab:green", alpha=0.12, label="±3 %")
    bx.set_ylim(-15, 15)
    bx.set_ylabel("rel. error [%]")
    bx.set_xlabel("CEDES t [ms]  (= t_exp + 500 ms)")
    bx.legend(loc="lower right", fontsize=13, ncol=3)
    bx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def shape_figure(df, s, efit, ref, path, key, col, ref_col, ylabel, t_range, ref_label, ylim=None):
    plt = _style()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    t0 = max(t_range[0], float(df.t_ms.iloc[0]))
    ax.plot(df.t_ms, df[col], color="tab:red", lw=2.0, label="CEDES")
    if ref is not None and ref_col in ref:
        tr = _ref_t(ref)
        m = tr >= t0
        ax.plot(tr[m], ref[ref_col][m], color="tab:gray", lw=1.8, ls="--", label=ref_label)
    if efit is not None and key is not None:
        te, ye = _efit_points(efit, key, t_range)
        ax.plot(te, ye, "ko", ms=4, label="EFIT")
    ax.set_xlim(t0, t_range[1])
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("CEDES t [ms]")
    ax.set_title(f"#{s['shot']}  {ylabel}")
    ax.legend(loc="best", fontsize=13)
    ax.grid(alpha=0.3)
    _marks(ax, s)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def zmag_figure(df, s, exp, ref, path, t_range, ref_label):
    plt = _style()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    t0 = max(t_range[0], float(df.t_ms.iloc[0]))
    m = (exp.t_ms >= t0) & (exp.t_ms <= t_range[1])
    ax.plot(exp.t_ms[m], exp.Z[m] * 1e3, color="k", lw=1.2, label="Z_EXP (experiment)")
    ax.plot(df.t_ms, df.Z_A * 1e3, color="tab:red", lw=2.0, label="CEDES Z_A (magnetic axis)")
    if ref is not None and "zmag_m" in ref:
        tr = _ref_t(ref)
        k = tr >= t0
        ax.plot(tr[k], ref.zmag_m[k] * 1e3, color="tab:gray", lw=1.8, ls="--", label=f"{ref_label} Z_mag")
    ax.set_xlim(t0, t_range[1])
    ax.set_ylim(-60, 60)
    ax.set_ylabel("Z [mm]")
    ax.set_xlabel("CEDES t [ms]")
    ax.set_title(f"#{s['shot']}  vertical position")
    ax.legend(loc="lower left", fontsize=13)
    ax.grid(alpha=0.3)
    _marks(ax, s)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def eccd_figure(df, s, exp, pr, ref_eccd, path, t_range, ref_label, ecrh_channels=(0, 3), prof_times=None,
                dep=(None, None)):
    """(a) I_ECCD; (b) j_ECCD = I_ECCD/S_pol; (c) deposition: j_ECCD(ρ) against the total ⟨j_φ⟩(ρ).

    ``dep`` = (rho0, width) of a Gaussian j_ECCD(ρ); (None, None) for the uniform profile.
    """
    from cedes.closure import gyrotrons_on
    from cedes.coupling.ip_fit import deposition_fraction
    plt = _style()
    fig = plt.figure(figsize=(11, 13))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.0, 1.1])
    ax, bx, cx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    t0 = max(t_range[0], float(df.t_ms.iloc[0]))
    on = gyrotrons_on(exp, list(ecrh_channels), 10.0, 5.0)
    ax.plot(df.t_ms, df.ip_exp / 1e3, color="k", lw=1.0, alpha=0.5, label="Ip_exp")
    ax.plot(df.t_ms, df.i_ni / 1e3, color="tab:red", lw=0.8, alpha=0.5)
    ax.plot(df.t_ms, _smooth(df.t_ms, df.i_ni) / 1e3, color="tab:red", lw=2.2,
            label="CEDES fitted I_ECCD (10 ms mean; thin: per step)")
    if "I_eccd" in df:
        ax.plot(df.t_ms, (df.I_eccd + df.I_ee) / 1e3, color="tab:blue", lw=1.5, ls="-.",
                label="physics estimate (ECCD ζ-model + fast e⁻), not applied")
    if ref_eccd is not None:
        sp = np.interp(ref_eccd.t_ms, df.t_ms, df.s_pol, left=np.nan, right=np.nan)
        ax.plot(ref_eccd.t_ms, ref_eccd.j_A_m2 * sp / 1e3, color="tab:gray", lw=1.8, ls="--",
                label=f"{ref_label} table × CEDES S_pol")
    ytop = 1.05 * float(np.nanmax(df.ip_exp)) / 1e3
    for j, (ch, c) in enumerate(zip(ecrh_channels, ("tab:orange", "tab:purple"))):
        m = on[:, j] > 0.5
        ax.fill_between(exp.t_ms, 0, ytop * 0.04 * (j + 1), where=m, color=c, alpha=0.35, step="mid",
                        label=f"ECRH{ch} on")
    ax.set_xlim(t0, t_range[1])
    ax.set_ylim(0, ytop)
    ax.set_ylabel("current [kA]")
    form = "uniform j over the cross-section" if dep[1] is None else "peaked Gaussian j(ρ)"
    ax.set_title(f"#{s['shot']}  ECCD ({form}, amplitude fitted to Ip)")
    ax.legend(loc="upper left", fontsize=13, ncol=2)
    ax.grid(alpha=0.3)
    _marks(ax, s)
    bx.plot(df.t_ms, df.j_ni / 1e3, color="tab:red", lw=0.8, alpha=0.5)
    bx.plot(df.t_ms, _smooth(df.t_ms, df.j_ni) / 1e3, color="tab:red", lw=2.2,
            label="CEDES j_ECCD = I_ECCD / S_pol")
    if ref_eccd is not None:
        bx.plot(ref_eccd.t_ms, ref_eccd.j_A_m2 / 1e3, color="tab:gray", lw=1.8, ls="--", label=f"{ref_label} table")
    bx2 = bx.twinx()
    bx2.plot(df.t_ms, df.i_ni / df.ip_exp.where(np.abs(df.ip_exp) > 1e3), color="tab:green", lw=1.2, alpha=0.8)
    bx2.set_ylabel("I_ECCD / Ip_exp", color="tab:green")
    bx2.set_ylim(0, 1)
    bx.set_xlim(t0, t_range[1])
    bx.set_ylabel("j_ECCD [kA/m²]")
    bx.set_xlabel("CEDES t [ms]")
    bx.legend(loc="upper right", fontsize=13)
    bx.grid(alpha=0.3)
    if pr is not None:
        tp = np.asarray(pr["t_ms"])
        if prof_times is None:
            prof_times = [t for t in (560.0, 600.0, 700.0, 800.0, 1000.0, 1150.0) if tp[0] <= t <= tp[-1]]
        colors = plt.cm.viridis(np.linspace(0.0, 0.9, max(len(prof_times), 1)))
        for t, c in zip(prof_times, colors):
            k = int(np.argmin(np.abs(tp - t)))
            rho, S, I = pr["rho"][k], pr["S"][k], pr["I_enc"][k]
            dS = np.diff(S)
            ok = dS > 1e-9 * max(S[-1], 1e-12)
            jt = np.where(ok, np.diff(I) / np.where(ok, dS, 1.0), np.nan)
            rm = 0.5 * (rho[1:] + rho[:-1])
            cx.plot(rm, jt / 1e3, color=c, lw=1.6, label=f"⟨j_φ⟩ total, {tp[k]:.0f} ms")
            fr = deposition_fraction(rho, 2.0 * np.pi * S, np.ones_like(S), None, dep[0], dep[1])
            je = np.where(ok, float(pr["i_ni"][k]) * np.diff(fr) / np.where(ok, dS, 1.0), np.nan)
            cx.plot(rm, je / 1e3, color=c, lw=2.2, ls="--")
        lab = "j_ECCD (uniform)" if dep[1] is None else f"j_ECCD (Gaussian ρ_dep={dep[0]:.2f}, w={dep[1]:.2f})"
        cx.plot([], [], color="k", ls="--", lw=2.2, label=lab)
        cx.set_xlim(0, 1)
        cx.set_ylim(bottom=0)
        cx.set_xlabel("ρ (normalised toroidal-flux radius)")
        cx.set_ylabel("current density [kA/m²]")
        cx.set_title("deposition profile: j_ECCD (dashed) vs total ⟨j_φ⟩ = dI/dS")
        cx.legend(loc="upper right", fontsize=13, ncol=2)
        cx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_all(cfg: Config, run_dir: Path, out_dir: Path, ref_root: Path | None = None,
              ref_label: str = "reference", ref_eccd_path: Path | None = None, t_range=None) -> dict:
    import pandas as pd
    from cedes.compare import efit_for
    from cedes.startup.report import experiment_of, load_reference
    df, pb, s, pr = _load(run_dir)
    exp = experiment_of(cfg)
    efit = efit_for(exp, cfg)
    ref = load_reference(ref_root, cfg.shot) if ref_root is not None else None
    ref_eccd = pd.read_csv(ref_eccd_path, comment="#") if ref_eccd_path is not None else None
    if t_range is None:
        t_range = (float(pb.t_ms.iloc[0]) if pb is not None else 0.0, float(df.t_ms.iloc[-1]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shot = cfg.shot
    paths = {k: out_dir / f"{shot}-{k}.svg" for k in ("ip", "rmin", "rmax", "kappa", "zmag", "eccd")}
    ip_figure(df, pb, s, exp, ref, paths["ip"], t_range, ref_label)
    tr_shape = (float(s.get("t_switch1_ms") or df.t_ms.iloc[0]), t_range[1])
    shape_figure(df, s, efit, ref, paths["rmin"], "R_in", "R_in", "rmin_sim_m", "R_min [m]", tr_shape, ref_label,
                 (0.2, 0.5))
    shape_figure(df, s, efit, ref, paths["rmax"], "R_out", "R_out", "rmax_sim_m", "R_max [m]", tr_shape, ref_label,
                 (0.8, 1.45))
    shape_figure(df, s, efit, ref, paths["kappa"], "kappa", "kappa", "elong", "κ (elongation)", tr_shape, ref_label,
                 (0.9, 2.2))
    zmag_figure(df, s, exp, ref, paths["zmag"], tr_shape, ref_label)
    fb = cfg.get("rampup", "step", "ip_fit", default={}) or {}
    ch = tuple(fb.get("ecrh_channels") or (0, 3))
    dep = (float(fb.get("rho_dep", 0.0)), float(fb.get("width", 0.15))) if fb.get("profile") == "gaussian" \
        else (None, None)
    eccd_figure(df, s, exp, pr, ref_eccd, paths["eccd"], tr_shape, ref_label, ch, dep=dep)
    t2 = float((s.get("switch2") or {}).get("t_ms") or tr_shape[1])
    err = {"rampup": errors(df, exp, efit, (tr_shape[0], t2)),
           "flattop": errors(df, exp, efit, (t2, tr_shape[1])),
           "all": errors(df, exp, efit, tr_shape)}
    return {"figures": {k: str(v) for k, v in paths.items()}, "errors": err}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--ref-label", default="reference")
    ap.add_argument("--ref-eccd", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], dest="sets", help="the --set options of the run")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.sets)
    r = write_all(cfg, args.run_dir, args.out, args.ref, args.ref_label, args.ref_eccd)
    print(json.dumps(r, indent=2))
    if args.json is not None:
        args.json.write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
