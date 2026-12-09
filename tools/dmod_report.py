"""Errors and figure of a ``tools/dmod_run.py`` run against DINA (repo data), plus
optional whole-state check and timing against DINA's own dumps.

    python tools/dmod_report.py --run /tmp/dmod_run1 --png docs/cedes-iter-dina-align-3s/x.png
    python tools/dmod_report.py --run ... --png ... --dina-dumps   # also whole state + timing

DINA's history: ``cedes/dmod/data/dina_ref_50s.json.gz``. Reference tables (dashed):
``data/kmc/scr_data.dat`` (Ip) and ``data/ref/{g1..g6,elong_ref}.dat``.
"""
from __future__ import annotations

import argparse
import gzip
import glob
import hashlib
import json
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cedes.dmod.state import DState, compare  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cedes", "dmod", "data")
REF = os.path.join(DATA, "dina_ref_50s.json.gz")
SCR = os.path.join(DATA, "kmc", "scr_data.dat")
TABS = os.path.join(DATA, "ref")
# relative-error denominators: max(|DINA|, floor)
FLOOR = {"ip_A": 1.0, "xleft_m": 1.0e-6, "xright_m": 1.0e-6, "elong": 1.0e-6, "zmag_m": 1.0e-2,
         **{f"g{i + 1}": 1.0e-2 for i in range(6)}}
NAMES = {"ip_A": "Ip", "xleft_m": "Rmin", "xright_m": "Rmax", "elong": "kappa", "zmag_m": "Zmag",
         **{f"g{i + 1}": f"g{i + 1}" for i in range(6)}}
# scratch overwritten before every read
SKIP = ("fluxc3.work", "fluxc3.u", "fluxc3.sib", "c_ptoke1_trace")


def _dina_runs():
    from cedes.dmod.fixtures import DUMP_DIR, RUNS
    return DUMP_DIR, os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_timing", "timing.json")


def load_ref():
    with gzip.open(REF, "rt") as fh:
        cols = json.load(fh)
    ref = {k: np.asarray(cols[k], float) for k in ("time_ms", "ip_A", "xleft_m", "xright_m", "elong", "zmag_m")}
    ref["gaps_m"] = np.asarray(cols["gaps_m"], float)[:, :6]
    for i in range(6):
        ref[f"g{i + 1}"] = ref["gaps_m"][:, i]
    return ref


def series(h, k):
    if k.startswith("g") and k[1:].isdigit():
        return np.array([r["gaps_m"][int(k[1:]) - 1] for r in h])
    return np.array([r[k] for r in h])


def tab(name):
    a = np.loadtxt(os.path.join(TABS, name), ndmin=2)
    return a[:, 0], a[:, 1]


def scr_ip():
    a = np.loadtxt(SCR, skiprows=1)
    return a[:, 0], a[:, 1] * 1.0e6


def mean_rel(t, y, tr, yr, floor, t0, t1):
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9) & (t >= tr[0]) & (t <= tr[-1])
    if m.sum() < 2:
        return float("nan")
    yi = np.interp(t[m], tr, yr)
    rel = np.abs(y[m] - yi) / np.maximum(np.abs(yi), floor)
    return float(np.trapezoid(rel, t[m]) / (t[m][-1] - t[m][0]))


def errors(h, ref):
    t = np.array([r["time_ms"] for r in h])
    out = {}
    for k in NAMES:
        y = series(h, k)
        yr_end = float(np.interp(t[-1], ref["time_ms"], ref[k]))
        out[k] = {"end": abs(y[-1] - yr_end) / max(abs(yr_end), FLOOR[k]),
                  "full": mean_rel(t, y, ref["time_ms"], ref[k], FLOOR[k], 0.0, t[-1]),
                  "post1202": mean_rel(t, y, ref["time_ms"], ref[k], FLOOR[k], 1202.0, t[-1]),
                  "max_post1202": float(np.max(np.abs(y[t >= 1202] - np.interp(t[t >= 1202], ref["time_ms"], ref[k]))
                                        / np.maximum(np.abs(np.interp(t[t >= 1202], ref["time_ms"], ref[k])), FLOOR[k])))
                  if np.any(t >= 1202) else float("nan")}
    return out


def figure(h, ref, png, t_end_s):
    t = np.array([r["time_ms"] for r in h]) / 1e3
    win = ref["time_ms"] / 1e3 <= t_end_s + 1e-9
    tr = ref["time_ms"][win] / 1e3
    ref = {k: (v[win] if k != "gaps_m" else v[win, :]) for k, v in ref.items()}
    fig, axs = plt.subplots(3, 4, figsize=(17, 10.5), facecolor="white")
    axs = axs.ravel()
    panels = [("Ip (MA)", "ip_A", 1e-6), ("Rmin (m)", "xleft_m", 1.0), ("Rmax (m)", "xright_m", 1.0),
              ("kappa", "elong", 1.0), ("Zmag (m)", "zmag_m", 1.0)]
    refs = {"ip_A": (scr_ip(), 1e-6, "scr_data"), "xleft_m": (tab("g6.dat"), 0.01, "g6.dat"),
            "xright_m": (tab("g3.dat"), 0.01, "g3.dat"), "elong": (tab("elong_ref.dat"), 1.0, "elong_ref")}
    for ax, (lab, k, sc) in zip(axs, panels):
        ax.plot(t, np.array([r[k] for r in h]) * sc, "-", color="C0", lw=1.6, label="CEDES (dmod)")
        ax.plot(tr, ref[k] * sc, "-", color="C3", lw=0.9, label="DINA")
        if k in refs:
            (rt, ry), rs, rl = refs[k]
            m = rt <= t_end_s + 1e-9
            rt2 = np.r_[rt[m], t_end_s]
            ry2 = np.r_[ry[m], np.interp(t_end_s, rt, ry)]
            ax.plot(rt2, ry2 * rs, "--", color="k", lw=1.0, label=rl)
        ax.set_ylabel(lab)
    g = np.array([r["gaps_m"] for r in h])
    for i in range(6):
        ax = axs[5 + i]
        ax.plot(t, g[:, i], "-", color="C0", lw=1.6, label="CEDES (dmod)")
        ax.plot(tr, ref["gaps_m"][:, i], "-", color="C3", lw=0.9, label="DINA")
        if i not in (2, 5):
            rt, ry = tab(f"g{i + 1}.dat")
            rt2 = np.r_[rt[rt <= t_end_s], t_end_s]
            ry2 = np.r_[ry[rt <= t_end_s], np.interp(t_end_s, rt, ry)]
            ax.plot(rt2, ry2 * 0.01, "--", color="k", lw=1.0, label=f"g{i + 1}.dat")
        ax.set_ylabel(f"g{i + 1} (m)")
    axs[11].axis("off")
    for ax in axs[:11]:
        ax.set_xlim(0.0, t_end_s)
        ax.set_xlabel("t (s)")
        ax.set_facecolor("white")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.25)
    fig.suptitle(f"15 MA, modular reproduction (cedes.dmod) vs DINA, t = 0 to {t_end_s:.3f} s")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(png)), exist_ok=True)
    fig.savefig(png, dpi=110, facecolor="white")
    with open(png, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def whole_state(run):
    DUMP_DIR, _ = _dina_runs()
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "ckpt_t*.pkl"))):
        t = float(os.path.basename(p)[6:-4])
        d = os.path.join(DUMP_DIR, f"t{t:08.1f}.npz")
        if not os.path.exists(d):
            continue
        with open(p, "rb") as fh:
            S = pickle.load(fh)["S"]
        z = np.load(d)
        ref = DState({k: z[k] for k in z.files if not k.startswith("L:")})
        worst = []
        for name, blk in ref.blocks.items():
            if name in S.blocks and name not in SKIP:
                worst += compare(name, S.blocks[name], blk, skip=SKIP)
        worst.sort(key=lambda r: -r[2])
        rows.append((t, worst[0][2] if worst else 0.0, worst[:3]))
    return rows


def timing(hist_timer):
    _, TIMING = _dina_runs()
    with open(TIMING) as fh:
        T = json.load(fh)
    dina = {}
    for v in T.values():
        for r, (c, ns) in v.items():
            a = dina.setdefault(r.rstrip("_"), [0, 0.0])
            a[0] += c
            a[1] += ns * 1e-9
    rows = []
    for name, (n, s) in sorted(hist_timer.items(), key=lambda x: -x[1][1]):
        d = dina.get(name)
        rows.append((name, n, s / n * 1e3, (d[1] / d[0] * 1e3) if d else float("nan"), d[0] if d else 0))
    return rows, dina


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--png", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--dina-dumps", action="store_true", help="whole-state check and timing from DINA's run dirs")
    args = ap.parse_args()
    with open(os.path.join(args.run, "history.json")) as fh:
        H = json.load(fh)
    h = H["hist"]
    ref = load_ref()
    t_end = h[-1]["time_ms"]
    err = errors(h, ref)
    md5 = figure(h, ref, args.png, t_end / 1e3)
    ws, tm, dina_steps = [], [], []
    if args.dina_dumps:
        ws = whole_state(args.run)
        tm, _ = timing(H["timer"])
        dina_steps = [v["step"][1] * 1e-9 for k, v in json.load(open(_dina_runs()[1])).items()
                      if 1204 < float(k) <= t_end]
    steps = [r["step_s"] for r in h if r["time_ms"] > 1204]
    rep = {"t_end_ms": t_end, "stop": H["stop"], "errors": err, "png": args.png, "md5": md5,
           "whole_state": [(t, w, [(n, d, r) for n, d, r in top]) for t, w, top in ws],
           "timing": tm, "step_mean_s": float(np.mean(steps)) if steps else None,
           "dina_step_mean_s": float(np.mean(dina_steps)) if dina_steps else None}
    print(json.dumps({k: rep[k] for k in ("t_end_ms", "stop", "errors", "png", "md5", "step_mean_s", "dina_step_mean_s")}, indent=1))
    for t, w, top in ws:
        print(f"state t={t:7.1f} worst rel {w:.2e}  " + "; ".join(f"{n} {r:.1e}" for n, _d, r in top))
    for name, n, ms, dms, dn in tm[:45]:
        print(f"{name:24s} n={n:6d} {ms:9.3f} ms/call  DINA {dms:9.3f} ms/call (n={dn})")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rep, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
