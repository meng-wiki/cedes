"""Compare a discharge table with the experiment and the reference evolution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.config import Config
from cedes.coupling.ip_fit import is_off
from cedes.io.adapters.efit_axis import align_extents
from cedes.io.experiment import load_experiment, load_turns


def _interp(t_src, y, t):
    return np.interp(t, np.asarray(t_src, dtype=np.float64), np.asarray(y, dtype=np.float64))


def load_run(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def reference_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def metrics(sim: pd.DataFrame, exp, ref: pd.DataFrame | None, efit: dict | None = None) -> dict:
    s = sim
    t = s["t_ms"].to_numpy()
    ip = s["Ip"].to_numpy()
    ip_exp = np.array([exp.scalar("Ip", float(tt)) for tt in t])
    dip = np.abs(ip - ip_exp) / np.maximum(np.abs(ip_exp), 1.0)
    def col(name, default=None):
        if ref is None:
            return default
        rt = ref["t_dina_ms"].to_numpy() if "t_dina_ms" in ref.columns else ref.iloc[:, 1].to_numpy()
        if name in ref.columns:
            return _interp(rt, ref[name], t)
        return default
    rout = col("xright_m")
    rin = col("xleft_m")
    z = col("zmag_m")
    kappa = col("elong")
    out = {
        "n": int(t.size),
        "ip_rel_mean": float(np.mean(dip)) if t.size else float("nan"),
        "ip_rel_max": float(np.max(dip)) if t.size else float("nan"),
        "dRout_mean_m": float(np.mean(np.abs(s["R_out"] - rout))) if rout is not None else float("nan"),
        "dRin_mean_m": float(np.mean(np.abs(s["R_in"] - rin))) if rin is not None else float("nan"),
        "dZ_max_m": float(np.max(np.abs(s["Z_A"] - z))) if z is not None else float("nan"),
        "dkappa_mean": float(np.mean(np.abs(s["kappa"] - kappa))) if kappa is not None else float("nan"),
        "ip_consistency_max": float(np.max(np.abs(s["Ip"] - s["Ip_1d"]) / np.maximum(np.abs(s["Ip"]), 1.0))),
        "lam_max": float(np.max(np.abs(s["lam"] - 1.0))),
        "geo_mean": float(np.mean(s["n_geo"])),
        "q0_min": float(np.min(s["q0"])),
        "q0_max": float(np.max(s["q0"])),
        "ts_te_max": float(np.max(np.abs(s["te_ts"] - s["te_target"]))),
        "ts_ne_max": float(np.max(np.abs(s["ne_ts"] - s["ne_target"]))),
        "z_exp_max_m": float(np.max(np.abs(s["Z_A"].to_numpy()
                                           - np.array([exp.scalar("Z", float(tt)) for tt in t])))),
    }
    # Reconstruction samples inside the simulated window only (no end-point holding).
    for key, name in (("R_out", "dRout_efit_mean_m"), ("R_in", "dRin_efit_mean_m"), ("kappa", "dkappa_efit_mean")):
        val = float("nan")
        if efit is not None and efit["t_ms"].size:
            m = (efit["t_ms"] >= t[0]) & (efit["t_ms"] <= t[-1])
            if np.any(m):
                sim_at = np.interp(efit["t_ms"][m], t, s[key].to_numpy())
                val = float(np.mean(np.abs(sim_at - efit[key][m])))
        out[name] = val
    return out


def gates(m: dict) -> dict:
    """Gates whose reference is missing (NaN metric) are reported as None."""
    def ok(v, cond):
        return None if not np.isfinite(v) else bool(cond)
    g = {
        "steps_30": m["n"] >= 30,
        "ip_mean": m["ip_rel_mean"] <= 0.03,
        "ip_max": m["ip_rel_max"] <= 0.05,
        "dRout": m["dRout_mean_m"] <= 0.01,
        "dRin": m["dRin_mean_m"] <= 0.01,
        "dZ": m["dZ_max_m"] <= 0.005,
        "dkappa": m["dkappa_mean"] <= 0.03,
        "ip_1d": m["ip_consistency_max"] <= 1e-4,
        "lam": m["lam_max"] <= 5e-3,
        "geo": m["geo_mean"] <= 2.5,
        "q0": 0.7 <= m["q0_min"] and m["q0_max"] <= 1.3,
        "ts": m["ts_te_max"] <= 1e-10 and m["ts_ne_max"] <= 1e-10,
    }
    for key, metric in (("dRout", "dRout_mean_m"), ("dRin", "dRin_mean_m"),
                        ("dZ", "dZ_max_m"), ("dkappa", "dkappa_mean")):
        g[key] = ok(m[metric], g[key])
    return g


def _use_cjk_font() -> None:
    """Legend text is Chinese. Use a local face when the environment has one."""
    import matplotlib
    from matplotlib import font_manager
    from pathlib import Path as P
    candidates = [
        P.home() / ".local/share/fonts/NotoSansSC-Regular.otf",
        P("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    ]
    for face in candidates:
        if face.is_file():
            font_manager.fontManager.addfont(str(face))
            name = font_manager.FontProperties(fname=str(face)).get_name()
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


def efit_for(exp, cfg) -> dict:
    clock = cfg.get("experiment", "efit", default={}) or {}
    skip = clock.get("skip_ms", [700])
    return align_extents(
        exp.efit_Rmax, exp.efit_Rmin, exp.efit_kappa,
        t0=float(clock.get("t_start_ms", 600.0)),
        t1=float(clock.get("t_end_ms", 1400.0)),
        step=float(clock.get("dt_ms", 10.0)),
        skip=skip,
    )


def _window(t_src, y, t0, t1):
    m = (t_src >= t0) & (t_src <= t1)
    if not np.any(m):
        return None
    return np.asarray(t_src)[m], np.asarray(y)[m]


def _scale_curve(value, t0: float, t1: float, n: int = 400):
    """Piecewise-linear table on the same clock as ``lookup``, ends held."""
    t = np.linspace(t0, t1, n)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return t, np.full(t.shape, float(np.ravel(arr)[0])), None
    return t, np.interp(t, arr[:, 0], arr[:, 1]), arr


def plot_run(sim: pd.DataFrame, exp, path: Path, efit: dict | None = None, sigma_scale=1.0,
             fit_name: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _use_cjk_font()
    t = sim["t_ms"].to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    ip_exp = np.array([exp.scalar("Ip", float(tt)) for tt in t]) / 1e3
    z_exp = np.array([exp.scalar("Z", float(tt)) for tt in t]) * 1e3
    # The reconstruction samples sit on a 10 ms clock. Keep the one just
    # before the first step so the 800 ms point is visible.
    t0 = float(t[0]) - 10.0
    t1 = float(t[-1])
    fit_out = fit_in = fit_k = None
    if efit is not None and efit["t_ms"].size:
        fit_out = _window(efit["t_ms"], efit["R_out"], t0, t1)
        fit_in = _window(efit["t_ms"], efit["R_in"], t0, t1)
        fit_k = _window(efit["t_ms"], efit["kappa"], t0, t1)
    series = [
        (axes[0, 0], sim["Ip"] / 1e3, "Ip (kA)", (t, ip_exp), "实验"),
        (axes[0, 2], sim["Z_A"] * 1e3, "Z_A (mm)", (t, z_exp), "实验"),
        (axes[1, 0], sim["kappa"], "kappa", fit_k, "EFIT"),
        (axes[1, 1], sim["te0"], "Te0 (eV)", (t, sim["te_target"].to_numpy()), "TS 点"),
    ]
    for ax, y, title, extra, label in series:
        ax.plot(t, y, label="cedes")
        if extra is not None:
            ax.plot(extra[0], extra[1], ":", label=label)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    ax_r = axes[0, 1]
    ax_r.plot(t, sim["R_out"], color="C0", label="cedes R_out")
    ax_r.plot(t, sim["R_in"], color="C0", linestyle="--", label="cedes R_in")
    if fit_out is not None:
        ax_r.plot(fit_out[0], fit_out[1], ":", color="C1", label="EFIT R_out")
    if fit_in is not None:
        ax_r.plot(fit_in[0], fit_in[1], ":", color="C1", marker=".", label="EFIT R_in")
    ax_r.set_title("R_in / R_out (m)")
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(fontsize=7)
    ax_s = axes[1, 2]
    if fit_name and "fit" in sim.columns and np.any(np.isfinite(sim["fit"])):
        ax_s.plot(t, sim["fit"], color="C0", label=fit_name)
        ax_s.set_title(f"ip_fit: {fit_name}")
    else:
        ts, ys, knots = _scale_curve(sigma_scale, t0, t1)
        ax_s.plot(ts, ys, color="C0", label="sigma_scale")
        if knots is not None:
            inside = (knots[:, 0] >= t0) & (knots[:, 0] <= t1)
            ax_s.plot(knots[inside, 0], knots[inside, 1], "o", color="C0", markersize=4)
        ax_s.set_title("sigma_scale")
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(fontsize=7)
    axes[0, 0].set_xlim(t0, t1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> None:
    import argparse
    p = argparse.ArgumentParser(prog="cedes.compare")
    p.add_argument("run_dir")
    p.add_argument("--config", default="configs/14795.yaml")
    args = p.parse_args(argv)
    run = Path(args.run_dir)
    eff = run / "config_effective.json"
    if eff.is_file():
        blob = json.loads(eff.read_text())
        cfg = Config(raw=blob["raw"], root=Path(blob["root"]))
    else:
        cfg = Config.load(args.config)
    sim = load_run(run / "evolution_summary.csv")
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    exp = load_experiment(cfg.path(cfg.get("experiment", "csv")), turns,
                          t_offset_ms=float(cfg.get("experiment", "t_offset_ms", default=500.0)))
    ref_path = cfg.get("output", "reference", default=None)
    ref_file = None if ref_path is None else cfg.path(ref_path) / "evolution_summary.csv"
    ref = reference_table(ref_file) if ref_file is not None and ref_file.is_file() else None
    efit = efit_for(exp, cfg)
    m = metrics(sim, exp, ref, efit)
    g = gates(m)
    fit = cfg.get("ip_fit", default=None)
    if cfg.get("mode", default="interpretive") == "predictive":
        fit_name = "closure"
    else:
        fit_name = None if is_off(fit) else (fit.get("scalar", "chi_shape") if isinstance(fit, dict) else str(fit))
    plot_run(sim, exp, run / "compare.png", efit,
             cfg.get("transport", "sigma_scale", default=1.0), fit_name)
    (run / "metrics.json").write_text(json.dumps({"metrics": m, "gates": g}, indent=2))
    print(json.dumps(g, indent=2))


if __name__ == "__main__":
    main()
