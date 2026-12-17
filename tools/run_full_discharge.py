"""Full-discharge (0-520 s, five phases) entry point — wraps ``tools/run_15s_ecrh.py``.

All source terms are switched on (NBI 33 MW + ECRH 20 MW + gas + pellet) with the
five-phase case-design schedule in ``configs/iter_15MA_full_discharge.yaml``
(docs/iter_15ma_case_design.md §3):

    A init 0-3.5 s, B ramp 3.5-78.5 s, C L-H 78.5-108.5 s (NBI/EC 10 s ramps,
    ne 0.5->1.0e20, L-H ~95-100 s), D flat-top 108.5-403.5 s, E exit 403.5-520 s
    (403.5 s NBI down, 413.3 s H-L, 413.3-479.3 s Ip ramp-down, 445 s pellet
    stop, 480-520 s burn-out).

Usage (same argv contract as run_15s_ecrh.py, t_end default = 520000 ms)::

    python tools/run_full_discharge.py [out_dir] [t_end_ms] [ip_stop] [ckpt_ms] [resume_pkl]

    out_dir     default runs/full_discharge
    t_end_ms    default 520000
    ip_stop     default 0.5   (only applies up to the 50 s DINA reference)
    ckpt_ms     default 0     (0 = no checkpoint; e.g. 400000 for one at 400 s)
    resume_pkl  default ""    (empty = cold start at t = 2 ms; a pickle continues)

The only difference from run_15s_ecrh.py is that ``CEDES_DEPOSITION_YAML`` is
pointed at the full-discharge config before ``main()`` runs, so the deposition /
ECCD / NBI / fuelling sections are all read from that file. The 15 s smoke test
is untouched.
"""
from __future__ import annotations

import os
import sys

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)
TOOLS = os.path.join(TREE, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

FULL_YAML = os.path.join(TREE, "configs", "iter_15MA_full_discharge.yaml")

import run_15s_ecrh as r15  # noqa: E402  (sets thread env + CEDES_CS1_BURN_START_S on import)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/full_discharge"
    t_end = sys.argv[2] if len(sys.argv) > 2 else "520000"
    ip_stop = sys.argv[3] if len(sys.argv) > 3 else "0.5"
    ckpt_ms = sys.argv[4] if len(sys.argv) > 4 else "0"
    resume = sys.argv[5] if len(sys.argv) > 5 else ""

    # Point the wrapped run at the full-discharge config; run_15s_ecrh reads the
    # deposition / ECCD / NBI / fuelling sections from this yaml.
    os.environ["CEDES_DEPOSITION_YAML"] = FULL_YAML

    argv = [sys.argv[0], out_dir, t_end, ip_stop, ckpt_ms]
    if resume:
        argv.append(resume)
    sys.argv = argv
    r15.main()


if __name__ == "__main__":
    main()
