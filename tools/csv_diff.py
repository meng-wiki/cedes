"""Compare two rampup.csv files column by column.

Aligns rows on ``t_ms``. Prints, for every compared column, the maximum
absolute difference and the first time the values differ. ``--exact`` exits
nonzero when any compared value differs. Columns named by ``--ignore`` are
skipped. Columns present on only one side are reported and count as a
difference under ``--exact`` only when ``--strict-columns`` is set; the
round-2 host check compares the original columns and allows new ones.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


def _load(path: Path, key: str = "t_ms", tmax: float | None = None,
          tmin: float | None = None) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = {}
        for row in reader:
            raw = row[key]
            if key == "t_ms":
                label = raw
                value = float(raw)
            else:
                value = float(raw)
                label = f"{round(value, 6):.6f}"
            if tmax is not None and value > float(tmax) + 1.0e-12:
                continue
            if tmin is not None and value < float(tmin) - 1.0e-12:
                continue
            rows[label] = row
        return fields, rows


def _as_float(text: str):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _same(a: str, b: str) -> tuple[bool, float]:
    """Return (equal, absolute difference or 0). NaN matches NaN. Text must match exactly."""
    if a == b:
        return True, 0.0
    fa, fb = _as_float(a), _as_float(b)
    if fa is None and fb is None:
        # Both non-numeric, or both NaN written differently.
        na = a.strip().lower() in ("nan", "")
        nb = b.strip().lower() in ("nan", "")
        if na and nb:
            return True, 0.0
        return False, float("nan")
    if fa is None or fb is None:
        return False, float("nan")
    diff = abs(fa - fb)
    return diff == 0.0, diff


def compare(left: Path, right: Path, ignore: set[str], key: str = "t_ms",
             tmax: float | None = None, tmin: float | None = None) -> tuple[list[dict], list[str]]:
    lf, lrows = _load(left, key, tmax, tmin)
    rf, rrows = _load(right, key, tmax, tmin)
    only_l = [c for c in lf if c not in rf and c not in ignore]
    only_r = [c for c in rf if c not in lf and c not in ignore]
    columns = [c for c in lf if c in rf and c not in ignore and c != key]
    times = sorted(set(lrows) | set(rrows), key=lambda s: float(s))
    reports = []
    for col in columns:
        max_abs = 0.0
        first = None
        n = 0
        numeric = True
        for t in times:
            a = lrows.get(t, {}).get(col, "")
            b = rrows.get(t, {}).get(col, "")
            if t not in lrows or t not in rrows:
                first = first or t
                n += 1
                numeric = False
                continue
            ok, diff = _same(a, b)
            if not ok:
                n += 1
                if first is None:
                    first = t
                if diff == diff:  # not NaN
                    max_abs = max(max_abs, diff)
                else:
                    numeric = False
        reports.append({
            "column": col,
            "n_diff": n,
            "max_abs": max_abs if numeric or n == 0 else float("nan"),
            "first_t_ms": first,
        })
    missing = []
    for t in times:
        if t not in lrows or t not in rrows:
            missing.append(t)
    notes = []
    if only_l:
        notes.append("only in left: " + ",".join(only_l))
    if only_r:
        notes.append("only in right: " + ",".join(only_r))
    if missing:
        notes.append(f"unmatched t_ms: {len(missing)} (first {missing[0]})")
        reports.append({
            "column": "t_ms",
            "n_diff": len(missing),
            "max_abs": float("nan"),
            "first_t_ms": missing[0],
        })
    return reports, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("left")
    ap.add_argument("right")
    ap.add_argument("--ignore", default="", help="comma-separated column names to skip")
    ap.add_argument("--exact", action="store_true", help="exit 1 when any compared value differs")
    ap.add_argument("--strict-columns", action="store_true",
                    help="treat columns present on only one side as a difference")
    ap.add_argument("--key", default="t_ms")
    ap.add_argument("--tmax", type=float, default=None)
    ap.add_argument("--tmin", type=float, default=None)
    args = ap.parse_args(argv)
    ignore = {s.strip() for s in args.ignore.split(",") if s.strip()}
    reports, notes = compare(Path(args.left), Path(args.right), ignore, args.key, args.tmax, args.tmin)
    bad = False
    for note in notes:
        print(note)
        if args.strict_columns and note.startswith("only in"):
            bad = True
    print(f"{'column':<22} {'n_diff':>8} {'max_abs':>14} first_t_ms")
    for row in reports:
        flag = "" if row["n_diff"] == 0 else " DIFF"
        if row["n_diff"]:
            bad = True
        max_abs = row["max_abs"]
        shown = "n/a" if max_abs != max_abs else f"{max_abs:.3e}"
        print(f"{row['column']:<22} {row['n_diff']:8d} {shown:>14} {row['first_t_ms'] or '-'}{flag}")
    if args.exact and bad:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
