"""Compare a ``--coil-drive scr`` history with ``scr_data.dat``.

Coil currents and the reference ``Ip`` are linearly interpolated at each
history ``t_s`` with ``numpy.interp``, then scaled by 1e6. The history
columns are not changed. Equilibrium columns are listed. Gates A0–A4 are
the 0–1.30 s checks. A run that reached 3.60 s or 6.00 s is checked against
the later gates as well.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

_COIL = "scr_data.dat prescribed, 11 circuits; VS3 and vessel passive; Ip from plasma circuit"
_EQ = (
    "eq_mode", "confined", "a_m", "kappa", "Rmin_m", "Rmax_m", "Z_m", "z_cur",
    "lim_R", "lim_Z", "diverted", "qmin", "Te0_eV", "ne0_m3", "zeff", "E_loop",
    "I_VS3", "g1", "g2", "g1_ref", "g2_ref",
)
_IP_LIST = (1.15, 1.20, 1.25, 1.30)
_EQ_LIST = (1.10, 1.15, 1.20, 1.25, 1.30)
_KMC_MARKERS = ("kmc_extract", "kmc_vs", "Divcontr", "VS_D=")


def _numeric_rows(path: Path) -> list[list[float]]:
    rows = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("!")[0]
        if not line.strip():
            continue
        try:
            rows.append([float(tok) for tok in line.split()])
        except ValueError:
            continue
    return rows


def _load_scr(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.asarray([row for row in _numeric_rows(path) if len(row) >= 13], dtype=np.float64)
    if data.size == 0:
        raise ValueError(f"no scr rows in {path}")
    return data[:, 0], data[:, 1], data[:, 2:13]


def _load_history(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        return fields, list(reader)


def _f(text: str) -> float:
    return float(text)


def _near(times: np.ndarray, target: float) -> int | None:
    if times.size == 0:
        return None
    i = int(np.argmin(np.abs(times - float(target))))
    if abs(float(times[i]) - float(target)) > 1.0e-6:
        return None
    return i


def _interp_ref(t_scr, ip_ma, coils, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ip = np.interp(t_s, t_scr, ip_ma) * 1.0e6
    i_ref = np.column_stack([np.interp(t_s, t_scr, coils[:, k]) * 1.0e6 for k in range(11)])
    return ip, i_ref


def _elong(path: Path | None, t: float) -> str:
    if path is None or not path.is_file():
        return ""
    rows = [row for row in _numeric_rows(path) if len(row) >= 2]
    if not rows:
        return ""
    data = np.asarray(rows, dtype=np.float64)
    return f"{float(np.interp(t, data[:, 0], data[:, 1])):.6g}"


def _replay_rows(t_end: float, dt_early: float, dt_2d: float, t_2d: float, t_vac: float = 1.098) -> int:
    """Row count of the solver clock, including t = 0."""
    t = 0.0
    n = 1
    while t < t_vac - 1.0e-12 and t < t_end - 1.0e-12:
        t = t + min(dt_early, t_vac - t, t_end - t)
        n += 1
    while t < t_end - 1.0e-12:
        if t < t_2d - 1.0e-12:
            step = min(dt_early, t_2d - t, t_end - t)
        else:
            step = min(dt_2d, t_end - t)
        t = t + step
        n += 1
    return n


def compare(history: Path, scr: Path, out: Path, summary: Path | None = None,
            log_path: Path | None = None) -> dict:
    fields, rows = _load_history(history)
    t_scr, ip_ma, coils = _load_scr(scr)
    t_s = np.array([_f(row["t_s"]) for row in rows], dtype=np.float64)
    ip = np.array([_f(row["Ip_A"]) for row in rows], dtype=np.float64)
    i_c = np.column_stack([np.array([_f(row[f"I_c{k}"]) for row in rows]) for k in range(11)])
    ip_ref, i_ref = _interp_ref(t_scr, ip_ma, coils, t_s)
    d_ip = ip - ip_ref
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(ip_ref) > 0.0, np.abs(d_ip) / np.abs(ip_ref), np.nan)
    d_i = i_c - i_ref

    summary_path = summary if summary is not None else history.parent / "summary.json"
    meta = {}
    if summary_path.is_file():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
    if log_path is None:
        guess = history.parent.parent / f"{history.parent.name}.log"
        log_path = guess if guess.is_file() else None
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path and log_path.is_file() else ""
    elong_path = scr.parent / "elong_ref.dat"

    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["t_s", "Ip_A", "Ip_ref", "dIp_abs", "dIp_rel"]
    for k in range(11):
        header += [f"I_c{k}", f"I_ref{k}", f"dI{k}"]
    header += [name for name in _EQ if name in fields]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for i, row in enumerate(rows):
            item = {
                "t_s": row["t_s"],
                "Ip_A": row["Ip_A"],
                "Ip_ref": f"{ip_ref[i]:.16g}",
                "dIp_abs": f"{d_ip[i]:.16g}",
                "dIp_rel": f"{rel[i]:.16g}",
            }
            for k in range(11):
                item[f"I_c{k}"] = row[f"I_c{k}"]
                item[f"I_ref{k}"] = f"{i_ref[i, k]:.16g}"
                item[f"dI{k}"] = f"{d_i[i, k]:.16g}"
            for name in _EQ:
                if name in fields:
                    item[name] = row[name]
            writer.writerow(item)

    print(f"rows {len(rows)}  t {t_s[0] if t_s.size else 'empty'} .. {t_s[-1] if t_s.size else 'empty'}")
    max_abs = [float(np.max(np.abs(d_i[:, k]))) if len(rows) else float("nan") for k in range(11)]
    for k, value in enumerate(max_abs):
        print(f"max |I_c{k} - I_ref| = {value:.6e} A·turns")
    print("Ip at table nodes:")
    for node in _IP_LIST:
        i = _near(t_s, node)
        if i is None:
            print(f"  t={node:.2f}  missing")
            continue
        print(
            f"  t={t_s[i]:.6f}  Ip={ip[i]:.6e}  Ip_ref={ip_ref[i]:.6e}  "
            f"abs={abs(d_ip[i]):.6e}  rel={rel[i]:.6e}"
        )
    print("equilibrium samples (listed, not judged except the gates below):")
    for node in _EQ_LIST:
        i = _near(t_s, node)
        if i is None:
            print(f"  t={node:.2f}  missing")
            continue
        bits = [f"t={t_s[i]:.6f}"]
        for name in _EQ:
            if name in rows[i]:
                bits.append(f"{name}={rows[i][name]}")
        elong = _elong(elong_path, float(t_s[i]))
        if elong:
            bits.append(f"elong_ref={elong}")
        print("  " + "  ".join(bits))

    gates = _gates(rows, t_s, ip, ip_ref, rel, d_i, fields, meta, log_text, log_path)
    failed = [name for name, gate in gates.items() if not gate["pass"]]
    for name, gate in gates.items():
        print(f"{name} {'PASS' if gate['pass'] else 'FAIL'}  {gate['detail']}")
    return {"gates": gates, "failed": failed, "max_abs_I": max_abs, "out": str(out)}


def _gates(rows, t_s, ip, ip_ref, rel, d_i, fields, meta, log_text, log_path) -> dict:
    end = meta.get("t_end_requested_s")
    stage = "A"
    if end is not None and abs(float(end) - 3.60) <= 1.0e-9:
        stage = "B"
    elif end is not None and abs(float(end) - 6.00) <= 1.0e-9:
        stage = "C"
    nan_ip = int(np.sum(~np.isfinite(ip))) if ip.size else 0
    t_reached = meta.get("t_reached_s")
    stopped = meta.get("stopped")
    if stage == "A":
        t_ok = t_reached is not None and float(t_reached) == 1.30
        n_ok = len(rows) == 651
        n_expect = 651
    else:
        t_2d = 3.5
        dt_early = float(meta.get("dt_early_s", 2.0e-3))
        dt_2d = float(meta.get("dt_2d_s", 1.0e-2))
        n_expect = _replay_rows(float(end), dt_early, dt_2d, t_2d) if end is not None else -1
        t_ok = t_reached is not None and end is not None and float(t_reached) == float(end)
        n_ok = len(rows) == n_expect
    a0 = stopped == "completed" and t_ok and n_ok and nan_ip == 0
    a0_detail = (
        f"stopped={stopped!r} t_reached_s={t_reached!r} rows={len(rows)} "
        f"expect_rows={n_expect} nan_Ip={nan_ip}"
    )

    max_di = float(np.max(np.abs(d_i))) if d_i.size else float("nan")
    a1 = bool(d_i.size) and max_di <= 1.0e-6
    a1_detail = f"max |I_c-I_ref|={max_di:.6e} A·turns"

    v_names = [f"Vff_{k}" for k in range(11)] + [f"Vfb_{k}" for k in range(11)] + [f"Vterm_{k}" for k in range(11)]
    missing_v = [name for name in v_names + ["V_VS3"] if name not in fields]
    v_bad = 0
    vs_bad = 0
    if not missing_v:
        for row in rows:
            for name in v_names:
                if _f(row[name]) != 0.0:
                    v_bad += 1
            if not math.isnan(_f(row["V_VS3"])):
                vs_bad += 1
    markers = [mark for mark in _KMC_MARKERS if mark in log_text]
    coil = meta.get("coil_drive")
    sat_absent = "supply_sat_fraction" not in meta
    log_note = "no log" if not log_text else ("markers " + ",".join(markers) if markers else f"log {log_path} has no KMC extract markers")
    a2 = (
        not missing_v and v_bad == 0 and vs_bad == 0 and not markers and sat_absent and coil == _COIL
    )
    a2_detail = (
        f"nonzero Vff/Vfb/Vterm={v_bad} non-NaN V_VS3={vs_bad} "
        f"supply_sat_fraction_absent={sat_absent} coil_drive={coil!r} {log_note}"
    )

    window = np.where((t_s >= 1.10 - 1.0e-9) & (t_s <= 1.30 + 1.0e-9))[0] if t_s.size else np.array([], dtype=int)
    positive = bool(window.size) and bool(np.all(ip[window] > 0.0))
    mono = True
    mono_at = ""
    if window.size >= 2:
        dip = np.diff(ip[window])
        mono = bool(np.all(dip >= 0.0))
        if not mono:
            j = int(np.argmin(dip))
            mono_at = f" first drop {t_s[window[j]]:.6f}->{t_s[window[j + 1]]:.6f} {ip[window[j]]:.6e}->{ip[window[j + 1]]:.6e}"
    nodes = {}
    nodes_ok = True
    limit = 0.20 if stage == "A" else 0.10
    node_list = (1.20, 1.30) if stage == "A" else ((1.5, 2.0, 2.5, 3.0, 3.5) if stage == "B" else (5.6,))
    if stage == "C":
        node_list = (5.6,)
    for node in node_list:
        i = _near(t_s, node)
        if i is None or not np.isfinite(rel[i]):
            nodes_ok = False
            nodes[node] = None
        else:
            nodes[node] = float(rel[i])
            if rel[i] > limit:
                nodes_ok = False
    a3 = positive and mono and nodes_ok
    shown = " ".join(
        f"{node:.2f}:{'missing' if nodes[node] is None else format(nodes[node], '.4f')}" for node in node_list
    )
    a3_detail = f"positive={positive} monotonic={mono}{mono_at} rel_limit={limit} {shown}"

    after = np.where(t_s > 1.098 + 1.0e-9)[0] if t_s.size else np.array([], dtype=int)
    a4 = True
    a4_at = ""
    if after.size == 0:
        a4 = False
        a4_at = "no rows after 1.098 s"
    else:
        for i in after:
            row = rows[int(i)]
            reasons = []
            if int(float(row["confined"])) != 1:
                reasons.append("confined")
            a_m = _f(row["a_m"])
            if not (0.3 < a_m < 2.5):
                reasons.append(f"a_m={a_m}")
            rmin = _f(row["Rmin_m"])
            if not (rmin >= 4.0):
                reasons.append(f"Rmin_m={rmin}")
            z = _f(row["z_cur"])
            if not (abs(z) < 0.3):
                reasons.append(f"z_cur={z}")
            if stage in ("B", "C") and t_s[i] > 1.5 + 1.0e-9 and row.get("eq_mode") != "free":
                reasons.append(f"eq_mode={row.get('eq_mode')}")
            if reasons:
                a4 = False
                a4_at = f"t={t_s[i]:.6f} " + ",".join(reasons) + f" row={row['t_s']}"
                break
    a4_detail = a4_at or f"rows_after_1.098={after.size}"
    return {
        "A0": {"pass": bool(a0), "detail": a0_detail},
        "A1": {"pass": bool(a1), "detail": a1_detail},
        "A2": {"pass": bool(a2), "detail": a2_detail},
        "A3": {"pass": bool(a3), "detail": a3_detail},
        "A4": {"pass": bool(a4), "detail": a4_detail},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--history", required=True)
    p.add_argument("--scr", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default=None)
    p.add_argument("--log", default=None)
    args = p.parse_args(argv)
    result = compare(
        Path(args.history),
        Path(args.scr),
        Path(args.out),
        Path(args.summary) if args.summary else None,
        Path(args.log) if args.log else None,
    )
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
