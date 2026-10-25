"""Prefer this worktree over the editable install of the other checkout."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _prefer_worktree() -> None:
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_EditableFinder"]
    root = str(ROOT)
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != ROOT]
    sys.path.insert(0, root)
    for name in list(sys.modules):
        if name == "cedes" or name.startswith("cedes."):
            mod = sys.modules[name]
            path = getattr(mod, "__file__", "") or ""
            if path and not path.startswith(root):
                del sys.modules[name]


_prefer_worktree()
