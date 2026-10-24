"""SVG figures for the phase-A run (text ≥ 13 pt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cedes.startup.vacuum import ec_resonance_R, poloidal_field, vacuum_psi


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "svg.fonttype": "path",
        "font.sans-serif": ["WenQuanYi Micro Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    return plt


def pickup_figure(out, path: Path, t_range_exp=(-500.0, 30.0)):
    plt = _style()
    df = out["table"]
    s = out["summary"]
    m = (df.t_exp_ms >= t_range_exp[0]) & (df.t_exp_ms <= t_range_exp[1])
    d = df[m]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a1.plot(d.t_exp_ms, d.ip_exp / 1e3, color="k", lw=2, label="IP_EXP")
    a1.plot(d.t_exp_ms, d.pickup / 1e3, color="tab:red", lw=2,
            label=f"synthetic pickup ({out['sensor'].label})")
    a1.plot(d.t_exp_ms, d.ip_plasma / 1e3, color="tab:blue", lw=1.5, ls="--", label="IP_EXP − pickup")
    lo, hi = s["calibration"]["window_exp_ms"]
    a1.axvspan(lo, hi, color="0.9", zorder=0, label="fit window (no plasma)")
    a1.set_ylabel("current [kA]")
    a1.set_title(f"#{s['shot']}  k = {s['calibration']['global_k']:.3f},  "
                 f"R² = {s['calibration']['global_k_r2']:.2f}")
    a1.legend(loc="upper left")
    a1.grid(alpha=0.3)
    a2.plot(d.t_exp_ms, d.I_pass_sum / 1e3, color="tab:purple", lw=2, label="Σ passive")
    for col, c in (("I_inner_column", "tab:green"), ("I_outer_wall", "tab:orange"),
                   ("I_outer_corner", "tab:brown")):
        a2.plot(d.t_exp_ms, d[col] / 1e3, color=c, lw=1.3, label=col[2:].replace("_", " "))
    a2.set_xlabel("t_exp [ms]  (CEDES = t_exp + 500 ms)")
    a2.set_ylabel("vessel current [kA]")
    a2.legend(loc="lower left", ncol=2)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def field_figure(out, path: Path, t_ms: float | None = None):
    plt = _style()
    tables = out["tables"]
    res = out["result"]
    s = out["summary"]
    if t_ms is None:
        e = s["events"]["ecrh_on_ms"]
        t_ms = (e if e is not None else 300.0) + 100.0
    i = int(np.argmin(np.abs(res.t_ms - t_ms)))
    psi = vacuum_psi(tables, res.I_e[i])
    BR, BZ = poloidal_field(tables, psi)
    Bp_G = np.hypot(BR, BZ) * 1e4
    R, Z = np.asarray(tables.R), np.asarray(tables.Z)
    fig, ax = plt.subplots(figsize=(6.5, 9))
    lvl = np.linspace(0, 300, 31)
    cs = ax.contourf(R, Z, np.clip(Bp_G, 0, 300).T, levels=lvl, cmap="viridis")
    ax.contour(R, Z, psi.T, levels=25, colors="w", linewidths=0.6, alpha=0.7)
    ax.plot(tables.limiter_R, tables.limiter_Z, color="r", lw=2, label="limiter")
    cb = fig.colorbar(cs, ax=ax, shrink=0.8)
    cb.set_label("|B_p| [G]")
    styles = {(28.0, 1): "-", (50.0, 1): "--", (50.0, 2): ":", (28.0, 2): "-."}
    for f in sorted({float(v) for v in s["ecrh_freq_ghz"].values()}):
        for n in (1, 2):
            Rr = ec_resonance_R(out["F"], f, n)
            if R[0] < Rr < 1.4:
                ax.axvline(Rr, color="orange", ls=styles.get((f, n), "-"), lw=1.8, label=f"{f:.0f} GHz n={n}")
    ax.set_xlim(0.1, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title(f"#{s['shot']} vacuum field, t_exp = {res.t_ms[i] - 500:.0f} ms")
    ax.legend(loc="upper right", fontsize=12, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pickup_overview(outs, path: Path, t_range_exp=(-500.0, 30.0)):
    """IP_EXP against the synthetic pickup for several shots, one panel each."""
    plt = _style()
    fig, axes = plt.subplots(len(outs), 1, figsize=(10, 3.4 * len(outs)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, out in zip(axes, outs):
        df, s = out["table"], out["summary"]
        d = df[(df.t_exp_ms >= t_range_exp[0]) & (df.t_exp_ms <= t_range_exp[1])]
        lo, hi = s["calibration"]["window_exp_ms"]
        ax.axvspan(lo, hi, color="0.9", zorder=0)
        ax.plot(d.t_exp_ms, d.ip_exp / 1e3, color="k", lw=2, label="IP_EXP")
        ax.plot(d.t_exp_ms, d.pickup / 1e3, color="tab:red", lw=2, label="k·Σ I_pass")
        ax.plot(d.t_exp_ms, d.ip_plasma / 1e3, color="tab:blue", lw=1.5, ls="--", label="IP_EXP − pickup")
        ax.set_ylim(-20, 90)
        ax.set_ylabel("kA")
        ax.set_title(f"#{s['shot']}:  k = {s['calibration']['global_k']:.3f},  R² = "
                     f"{s['calibration']['global_k_r2']:.2f},  peak Σ I_pass = "
                     f"{abs(s['passive_sum_peak_pre']) / 1e3:.0f} kA")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left", ncol=3)
    axes[-1].set_xlabel("t_exp [ms]  (grey: pre-breakdown fit window)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def vessel_figure(curves: list[dict], path: Path):
    """IP_EXP against the pickup with table and calibrated vessel, one panel per shot.

    ``curves``: dicts with shot, t_exp, ip, base, cal, r2_base, r2_cal, holdout.
    """
    plt = _style()
    n = len(curves)
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.0 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, curves):
        ax.plot(c["t_exp"], c["ip"] / 1e3, color="k", lw=2, label="IP_EXP")
        ax.plot(c["t_exp"], c["base"] / 1e3, color="tab:gray", lw=1.5, ls="--", label="table R, k fit")
        ax.plot(c["t_exp"], c["cal"] / 1e3, color="tab:red", lw=1.8, label="calibrated (S2)")
        tag = "hold-out" if c["holdout"] else "dev"
        ax.set_title(f"#{c['shot']} ({tag})  R² {c['r2_base']:.3f} → {c['r2_cal']:.3f}")
        ax.grid(alpha=0.3)
        ax.set_ylabel("kA")
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(loc="lower left", fontsize=12)
    for ax in axes[max(n - ncol, 0):n]:
        ax.set_xlabel("t_exp [ms]")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def phase_b_figure(out, path: Path, ts=None, t_range=(280.0, 521.0)):
    """Phase B: interpretive plasma current, pickup, vessel current, and the 0D n_e, T_e per prefill."""
    plt = _style()
    df = out["table_b"]
    da = out["table"]
    s = out["summary"]
    m = (df.t_ms >= t_range[0]) & (df.t_ms <= t_range[1])
    d, a = df[m], da[(da.t_ms >= t_range[0]) & (da.t_ms <= t_range[1])]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    ax = axes[0, 0]
    bsum = s["phase_b"]
    linear = bsum.get("ip_mode") == "linear"
    ax.plot(a.t_ms, a.ip_exp / 1e3, "k", lw=2, label="IP_EXP")
    synth_label = ("合成电流 Ip+P（击穿段 Ip 为线性规定，只在结束时刻对齐实验）" if linear
                   else "synthetic (Ip + pickup)")
    ax.plot(d.t_ms, d.ip_synth / 1e3, color="tab:red", ls="--", lw=1.8, label=synth_label)
    ax.plot(d.t_ms, d.ip_plasma / 1e3, color="tab:blue", lw=2, label="plasma Ip")
    ax.plot(d.t_ms, d.pickup / 1e3, color="tab:orange", lw=1.5, label="pickup")
    if linear and bsum.get("I_target_A") is not None:
        t_mark = float(bsum.get("t_target_ms", bsum.get("compare_ms", d.t_ms.iloc[-1])))
        ax.plot([t_mark], [float(bsum["I_target_A"]) / 1e3], "o", color="tab:green", ms=9,
                label=f"I_T = {float(bsum['I_target_A']) / 1e3:.1f} kA")
    ax.set_ylabel("kA")
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title(f"#{s['shot']} phase B (breakdown {bsum['t_bd_ms']:.1f} ms)")
    ax = axes[0, 1]
    ax.plot(a.t_ms, a.I_pass_sum / 1e3, color="tab:gray", lw=1.8, ls="--", label="Σ passive, no plasma")
    ax.plot(d.t_ms, d.I_pass_sum / 1e3, color="tab:purple", lw=2, label="Σ passive, with plasma")
    ax.set_ylabel("kA")
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title("vessel current")
    cols = ["tab:green", "tab:blue", "tab:red", "tab:brown"]
    for c, r in zip(cols, s["phase_b"]["zerod"]):
        p = r["prefill_pa"]
        axes[1, 0].semilogy(d.t_ms, d[f"ne_{p:g}"], color=c, lw=2, label=f"{p:.0e} Pa")
        axes[1, 1].plot(d.t_ms, d[f"te_{p:g}"], color=c, lw=2, label=f"{p:.0e} Pa")
    tsd = s["phase_b"]["ts"]
    tc = s["phase_b"]["compare_ms"]
    axes[1, 0].plot([tc], [tsd["ne"]], "ks", ms=9, label="TS")
    axes[1, 1].plot([tc], [tsd["Te_eV"]], "ks", ms=9, label="TS")
    axes[1, 0].set_ylim(1e16, 1e20)
    axes[1, 0].set_ylabel("n_e [m⁻³]")
    axes[1, 1].set_ylabel("T_e [eV]")
    axes[1, 0].legend(loc="lower right", fontsize=12, title="prefill", title_fontsize=12)
    for ax in axes[1]:
        ax.set_xlabel("CEDES t [ms]")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def switch1_figure(run_dirs: list[Path], path: Path, t_range=(500.0, 532.0)):
    """Switch 1 per shot: currents across the handover (top) and probe / model positions against RP (bottom)."""
    import json

    import pandas as pd
    plt = _style()
    fig, axes = plt.subplots(2, len(run_dirs), figsize=(5.2 * len(run_dirs), 8.5), sharex=True, squeeze=False)
    for k, d in enumerate(map(Path, run_dirs)):
        s = json.loads((d / "rampup_summary.json").read_text())
        b = pd.read_csv(d / "phase_b_tail.csv")
        r = pd.read_csv(d / "rampup.csv")
        b = b[b.t_ms >= t_range[0]]
        r = r[r.t_ms <= t_range[1]]
        ts = s["t_switch1_ms"]
        ax = axes[0, k]
        ax.plot(np.r_[b.t_ms, r.t_ms], np.r_[b.ip_exp, r.ip_exp] / 1e3, "k", lw=2, label="IP_EXP")
        ax.plot(b.t_ms, b.Ip / 1e3, color="tab:blue", lw=2, ls=":", label="seed Ip (phase B)")
        ax.plot(r.t_ms, r.Ip / 1e3, color="tab:blue", lw=2, label="plasma Ip (GS)")
        ax.plot(r.t_ms, r.Ip_synth / 1e3, color="tab:red", lw=1.8, ls="--", label="synthetic")
        pr = [p for p in s["probes"] if np.isfinite(p.get("I_crit", np.nan))]
        ax.plot([p["t_ms"] for p in pr], [p["I_crit"] / 1e3 for p in pr], "v", color="tab:gray", ms=6,
                label="I_crit (ladder)")
        ax.axvline(ts, color="tab:green", lw=1.5)
        ax.set_title(f"#{s['shot']} switch 1 at {ts:.1f} ms")
        ax.set_ylabel("kA")
        if k == 0:
            ax.legend(loc="upper left", fontsize=12)
        ax = axes[1, k]
        ax.plot(b.t_ms, b.rp_exp, "k", lw=2, label="RP (exp)")
        ax.plot(b.t_ms, b.R0, color="tab:blue", lw=1.5, ls=":", label="seed centre")
        sol = [p for p in s["probes"] if p.get("solved")]
        for ok in (True, False):
            q = [p for p in sol if bool(p["ok"]) == ok]
            ax.plot([p["t_ms"] for p in q], [p["R_cur"] for p in q], "o", ms=8, color="tab:red",
                    mfc="tab:red" if ok else "none", label="probe R_cur (" + ("pass" if ok else "fail") + ")")
        ax.plot(r.t_ms, r.R_in, color="tab:purple", lw=1.8, label="R_in / R_out (GS)")
        ax.plot(r.t_ms, r.R_out, color="tab:purple", lw=1.8)
        ax.axvline(ts, color="tab:green", lw=1.5)
        ax.set_ylim(0.2, 1.95)
        ax.set_xlabel("CEDES t [ms]")
        ax.set_ylabel("R [m]")
        if k == 0:
            ax.legend(loc="upper left", fontsize=12, ncol=2)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlim(*t_range)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rampup_figure(runs: dict, path: Path, efit: dict | None = None, ref: dict | None = None,
                  t_range=(500.0, 820.0), show_ni: bool = True, ref_label: str = "reference"):
    """Ramp-up per shot: Ip (top) and R_in / R_out (bottom).

    ``runs`` maps shot → {label: run directory}; ``efit`` maps shot → (t_ms, Rmin, Rmax);
    ``ref`` maps shot → DataFrame of a reference simulation (``key_quantities_<shot>.csv``:
    t_exp_s, ip_sim_kA, rmin_sim_m, rmax_sim_m), drawn dashed with ``ref_label``.
    """
    import pandas as pd
    plt = _style()
    shots = list(runs)
    fig, axes = plt.subplots(2, len(shots), figsize=(5.4 * len(shots), 9.0), sharex=True, squeeze=False)
    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]
    for k, shot in enumerate(shots):
        ax, bx = axes[0, k], axes[1, k]
        first = True
        for (label, d), c in zip(runs[shot].items(), colors):
            f = Path(d) / "rampup.csv"
            if not f.exists():
                continue
            r = pd.read_csv(f)
            r = r[(r.t_ms >= t_range[0]) & (r.t_ms <= t_range[1])]
            if first:
                ax.plot(r.t_ms, r.ip_exp / 1e3, "k", lw=2.2, label="IP_EXP")
                first = False
            ax.plot(r.t_ms, r.Ip_synth / 1e3, color=c, lw=1.8, label=f"synthetic, {label}")
            if show_ni and "I_ee" in r:
                ni = (r.I_eccd + r.I_ee) / 1e3
                if float(np.max(np.abs(ni))) > 0:
                    ax.plot(r.t_ms, ni, color=c, lw=1.2, ls=":", label=f"I_NI, {label}")
            bx.plot(r.t_ms, r.R_in, color=c, lw=1.8, label=label)
            bx.plot(r.t_ms, r.R_out, color=c, lw=1.8)
        if ref is not None and shot in ref:
            q = ref[shot]
            t = q.t_exp_s * 1e3 + 500.0
            m = (t >= t_range[0]) & (t <= t_range[1])
            ax.plot(t[m], q.ip_sim_kA[m], color="tab:gray", lw=1.6, ls="--", label=ref_label)
            bx.plot(t[m], q.rmin_sim_m[m], color="tab:gray", lw=1.6, ls="--", label=ref_label)
            bx.plot(t[m], q.rmax_sim_m[m], color="tab:gray", lw=1.6, ls="--")
        if efit is not None and shot in efit:
            te, rmin, rmax = efit[shot]
            m = (te >= t_range[0]) & (te <= t_range[1]) & np.isfinite(rmin) & (rmin > 0)
            bx.plot(te[m], rmin[m], "k.", ms=4, label="EFIT")
            bx.plot(te[m], rmax[m], "k.", ms=4)
        ax.set_title(f"#{shot}")
        ax.set_ylabel("kA")
        bx.set_ylabel("R_in, R_out [m]")
        bx.set_xlabel("CEDES t [ms]")
        bx.set_ylim(0.15, 1.5)
        if k == 0:
            ax.legend(loc="upper left", fontsize=13)
            bx.legend(loc="center right", fontsize=13)
    for a in axes.ravel():
        a.grid(alpha=0.3)
        a.set_xlim(*t_range)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fit_ni_figure(runs: dict, path: Path, t_range=(510.0, 860.0), marks: dict | None = None):
    """σ correction of the Ip fit (top) and I_NI = ECCD + energetic electrons with plasma Ip (bottom).

    ``runs`` maps label → run directory; ``marks`` maps label → switch-2 time [ms].
    """
    import pandas as pd
    plt = _style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.0, 8.5), sharex=True)
    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
    for (label, d), c in zip(runs.items(), colors):
        f = Path(d) / "rampup.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        r = r[(r.t_ms >= t_range[0]) & (r.t_ms <= t_range[1])]
        ax.plot(r.t_ms, r.fit, color=c, lw=1.8, label=label)
        bx.plot(r.t_ms, r.Ip / 1e3, color=c, lw=1.0, alpha=0.6)
        bx.plot(r.t_ms, (r.I_eccd + r.I_ee) / 1e3, color=c, lw=1.8, label=f"I_NI, {label}")
        bx.plot(r.t_ms, r.I_eccd / 1e3, color=c, lw=1.4, ls=":")
        if marks and marks.get(label):
            for a in (ax, bx):
                a.axvline(marks[label], color=c, ls="--", lw=1.0)
    ax.axhline(1.0, color="k", lw=1.0)
    ax.set_ylabel("σ correction")
    ax.legend(loc="upper right", fontsize=13)
    bx.set_ylabel("kA (thin: plasma Ip; dotted: ECCD)")
    bx.set_xlabel("CEDES t [ms]")
    bx.legend(loc="upper left", fontsize=13)
    for a in (ax, bx):
        a.grid(alpha=0.3)
        a.set_xlim(*t_range)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_figures(out, directory: Path) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shot = out["summary"]["shot"]
    paths = [directory / f"pickup-{shot}.svg", directory / f"vacuum-field-{shot}.svg"]
    pickup_figure(out, paths[0])
    field_figure(out, paths[1])
    if "table_b" in out:
        paths.append(directory / f"phase-b-{shot}.svg")
        phase_b_figure(out, paths[-1])
    return paths
