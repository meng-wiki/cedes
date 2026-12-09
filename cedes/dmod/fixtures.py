"""Per-call DINA fixtures from ``tools/dina_tap_run.py``.

``calls_t<ms>.npz`` holds a JSON event list and the bytes of every block
that changed at that event. ``CallLog`` replays the deltas so that the full
COMMON state before and after any call can be rebuilt.
"""
from __future__ import annotations

import json
import os

import numpy as np

from cedes.dmod.state import DState, compare

RUNS = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow/python/runs"
TAP_DIR = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_tap", "calls")
DUMP_DIR = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_dump1p5", "dump")


class CallLog:
    def __init__(self, t_ms, tap_dir=TAP_DIR):
        self.t_ms = float(t_ms)
        self.z = np.load(os.path.join(tap_dir, f"calls_t{self.t_ms:08.1f}.npz"))
        self.events = json.loads(self.z["events"].tobytes())

    def calls(self, routine):
        """Indices (pre, post) of every call of ``routine`` (no trailing _ needed)."""
        r = routine if routine.endswith("_") else routine + "_"
        out, open_ = [], []
        for k, (_seq, name, phase, _ch) in enumerate(self.events):
            if name != r:
                continue
            if phase == 0:
                open_.append(k)
            elif phase == 1:
                out.append((open_.pop(), k))
        return sorted(out)

    def state_at(self, k):
        """Full COMMON state right at event ``k`` (after its recorded blocks)."""
        raw = {}
        for _seq, _name, _phase, changed in self.events[: k + 1]:
            for blk, key in changed.items():
                raw[blk] = self.z[key]
        return DState(raw)

    def changed_between(self, k0, k1):
        names = set()
        for _seq, _name, _phase, changed in self.events[k0 + 1: k1 + 1]:
            names.update(changed)
        return sorted(names)


def check(fn, routine, t_ms, which=None, skip=(), quiet=False):
    """Run ``fn(state)`` on DINA's input of each call, compare to DINA's output.

    Returns ``(worst_rel, rows, n_calls)`` where ``rows`` are per-variable
    errors of the worst call. Only blocks DINA changed in the call are compared.
    """
    log = CallLog(t_ms)
    pairs = log.calls(routine)
    if which is not None:
        pairs = [pairs[i] for i in which]
    worst, worst_rows = 0.0, []
    for k0, k1 in pairs:
        pre = log.state_at(k0)
        post = log.state_at(k1)
        mine = pre.copy()
        fn(mine)
        rows = []
        for sym in log.changed_between(k0, k1):
            name = sym[:-1]
            if name not in post.blocks:
                continue
            rows += compare(name, mine.blocks[name], post.blocks[name], skip=skip)
        rel = max((r[2] for r in rows), default=0.0)
        if rel >= worst:
            worst, worst_rows = rel, rows
    if not quiet:
        for name, dm, rel in sorted(worst_rows, key=lambda r: -r[2])[:12]:
            print(f"  {routine} t={t_ms} {name:28s} max|d|={dm:.3e} rel={rel:.3e}")
    return worst, worst_rows, len(pairs)
