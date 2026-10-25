"""Run a module against this worktree, not the editable install of the other checkout.

    python tools/py_r3.py -m cedes.startup.rampup configs/14794.yaml ...
    python tools/py_r3.py -m pytest -q
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_EditableFinder"]
sys.path.insert(0, str(ROOT))

if len(sys.argv) < 3 or sys.argv[1] != "-m":
    raise SystemExit("usage: python tools/py_r3.py -m <module> [args...]")
sys.argv = sys.argv[2:]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
