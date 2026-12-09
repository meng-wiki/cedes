"""Keyword scan: the solver must not name the codes it was written to replace."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "cedes"
PATTERN = re.compile(r"dina|difmf|torax|meq|ptefit|freegs|fge|metis|liuqe", re.IGNORECASE)
SKIP = (
    Path("io") / "adapters",
    Path("compare.py"),
    # These modules read or compare the external scenario by the name the plan gave them.
    Path("compare_dina.py"),
    Path("iter_discharge.py"),
    Path("io") / "scenario.py",
)


def test_no_forbidden_names():
    hits = []
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if any(rel.parts[: len(s.parts)] == s.parts if s.suffix == "" else rel == s for s in SKIP):
            continue
        if rel == Path("compare.py"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if PATTERN.search(line):
                hits.append(f"{rel}:{i}:{line.strip()}")
    assert hits == []
