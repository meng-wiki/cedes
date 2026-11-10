#!/usr/bin/env python3
"""S1y: drive one cylindrical poloidal-flux diffusion equation with the recorded S1u
boundary motion (bm phi_old/phi, Ip) and Te0, a, kappa, and print li(t) against 0.917.

Read-only on the record; does not import cedes.
"""
import argparse
import csv
import math
import re

import numpy as np

MU0 = 4.0e-7 * math.pi
DOC = "docs/iter-dina-py-75ma-ohmic-s1/说明.md"
LI_FROZEN = 0.917
CASES = [
    ("E", "无扩散", dict(diffuse=False)),
    ("A", "f=1 Te_b=25", dict()),
    ("B", "f=8 Te_b=25", dict(f=8.0)),
    ("C", "f=8 Te_b=1 c=0.38", dict(f=8.0, te_b=1.0, csig=0.38)),
    ("D", "f=30 Te_b=1 c=0.38", dict(f=30.0, te_b=1.0, csig=0.38)),
    ("F", "C + bs 0.6", dict(f=8.0, te_b=1.0, csig=0.38, fbs=0.6)),
    ("G", "C, nu=0.5", dict(f=8.0, te_b=1.0, csig=0.38, nu=0.5)),
    ("H", "C, nu=2", dict(f=8.0, te_b=1.0, csig=0.38, nu=2.0)),
]


def read_doc(path):
    text = open(path, encoding="utf-8").read()
    bm = {}
    pat = r"^bm t=(\S+) n=\d+ phi_old=(\S+) phi=(\S+) q_b=\S+ s=\S+ Ip=(\S+)"
    for m in re.finditer(pat, text, re.M):
        t, po, p, ip = (float(x) for x in m.groups())
        bm.setdefault(round(t, 3), (po, p, ip))
    tab = {}
    for line in text.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[3] == "无此列":
            tab[round(float(c[0]), 3)] = (float(c[1]), float(c[5]), float(c[6]))
    return bm, tab


def read_history(path, bm, tab):
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            t = round(float(row["t_s"]), 3)
            if t in bm and t not in tab:
                tab[t] = (float(row["Te0_eV"]), float(row["a_m"]), float(row["kappa"]))


def run(bm, tab, f=1.0, te_b=25.0, nu=1.0, csig=0.0, fbs=0.0, diffuse=True, N=400):
    times = sorted(bm)
    r = np.linspace(0.0, 1.0, N + 1)
    h = r[1]
    rm = 0.5 * (r[1:] + r[:-1])
    enc = bm[times[0]][2] * (1.0 - (1.0 - r ** 2) ** (nu + 1.0))
    jb = r * (1.0 - r ** 2)
    ibs = np.r_[0.0, np.cumsum(0.5 * (jb[1:] * r[1:] + jb[:-1] * r[:-1]) * h)]
    ibs /= ibs[-1]
    li = {}
    for t in times:
        po, p, ip = bm[t]
        te0, a, kappa = tab.get(t, tab[1.224])
        enc = np.interp(np.minimum(r * math.sqrt(p / po), 1.0), r, enc)
        if diffuse:
            te = te_b + (te0 - te_b) * (1.0 - r ** 2)
            eta = 5.2e-5 * 17.0 * f * (1.0 + csig * r) / te ** 1.5
            em = 0.5 * (eta[1:] + eta[:-1]) / rm
            c = 0.002 / (MU0 * a * a * kappa)
            lo = -c * r[1:N] * em[: N - 1] / h ** 2
            up = -c * r[1:N] * em[1:] / h ** 2
            A = np.diag(np.r_[1.0, 1.0 - lo - up, 1.0]) + np.diag(np.r_[lo, 0.0], -1) + np.diag(np.r_[0.0, up], 1)
            dib = fbs * ip * np.diff(ibs) / h
            rhs = enc.copy()
            rhs[1:N] -= c * r[1:N] * (em[1:] * dib[1:] - em[: N - 1] * dib[: N - 1]) / h
            rhs[0], rhs[N] = 0.0, ip
            enc = np.linalg.solve(A, rhs)
        else:
            enc[0], enc[N] = 0.0, ip
        li[t] = 2.0 * np.trapz(np.r_[0.0, (enc[1:] / ip) ** 2 / r[1:]], r)
    return li


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=DOC)
    ap.add_argument("--history", default=None)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    bm, tab = read_doc(args.doc)
    src = "说明"
    if args.history:
        read_history(args.history, bm, tab)
        src = args.history
    shown = [t for t in sorted(bm) if t >= 1.224]
    window = [t for t in shown if t >= 1.226]
    out = [
        "",
        "## 记下的边界运动驱动单方程扩散，li(t) 对 0.917（S1y）",
        "",
        f"`bm` 行 {len(bm)} 行（{min(bm):.3f}–{max(bm):.3f} s），`Te0`/`a`/`κ` 来自 {src}；"
        f"缺的行用 1.224 s 的值。脚本 `docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py`，不 import `cedes`。",
        "",
        "| 算例 | 假设 | " + " | ".join(f"{t:.3f}" for t in shown) + " | 窗内最大 |",
        "|---|---|" + "---|" * (len(shown) + 1),
    ]
    above = {}
    for key, label, kw in CASES:
        li = run(bm, tab, **kw)
        w = max(li[t] for t in window)
        above[key] = [f"{t:.3f}" for t in window if li[t] >= LI_FROZEN]
        out.append(f"| {key} | {label} | " + " | ".join(f"{li[t]:.3f}" for t in shown) + f" | {w:.3f} |")
    main_hits = sum(len(v) for k, v in above.items() if k != "H")
    out += [
        "",
        f"1.226–1.248 s 上 li ≥ {LI_FROZEN}：A–G 共 {main_hits} 格；H 是 {', '.join(above['H']) or '无'}。",
        "",
    ]
    text = "\n".join(out)
    print(text)
    if args.append:
        with open(args.doc, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
