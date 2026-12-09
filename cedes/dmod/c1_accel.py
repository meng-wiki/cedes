"""C1: Anderson mixing for the label 2005 loop (not bitwise).

``CEDES_DMOD_C1`` is a comma list (default ``off``: DINA
iteration):

* ``aa``: Anderson(m) mixing of ``pspl`` (``CEDES_DMOD_C1_M``, default 3;
  mixing ``CEDES_DMOD_C1_BETA``, default 0.5) instead of
  ``pspl = (old + new) / 2``; history cleared at every entry to label 2005;
* ``eq2``: only in ``equil2``; ``free_step`` keeps the 1/2 mixing;
* ``keep``: keep the history across label 2000 passes;
* ``warm``: initial ``pspl`` of each step extrapolated from the last two steps.

``keep`` and ``warm`` were tried and are not used: ``keep`` doubles the
iterations, ``warm`` saves none.
"""
from __future__ import annotations

import os

import numpy as np

_OPTS = {s.strip() for s in os.environ.get("CEDES_DMOD_C1", "off").split(",") if s.strip()}
WARM = "warm" in _OPTS
AA = "aa" in _OPTS
KEEP = "keep" in _OPTS
EQ2_ONLY = "eq2" in _OPTS
M = int(os.environ.get("CEDES_DMOD_C1_M", "3"))
BETA = float(os.environ.get("CEDES_DMOD_C1_BETA", "0.5"))


def warm_start(S, memo):
    if not WARM:
        return
    cur = S.eq1.pspl.copy()
    prev = memo.get("c1_pspl_prev")
    memo["c1_pspl_prev"] = cur
    if prev is not None and prev.shape == cur.shape:
        S.eq1.pspl[:] = 2.0 * cur - prev


def loop_start(memo, first, free=False):
    if not AA or (free and EQ2_ONLY):
        memo["c1_aa"] = None
    elif first or not KEEP or memo.get("c1_aa_kept") is None:
        memo["c1_aa"] = []
    else:
        memo["c1_aa"] = memo["c1_aa_kept"]


def loop_end(memo):
    memo["c1_aa_kept"] = memo.get("c1_aa")
    memo["c1_aa"] = None


def mix(memo, x, g):
    """Next ``pspl`` from input ``x`` and the ``psi_pl`` output ``g``."""
    hist = memo.get("c1_aa")
    if hist is None:
        return 0.5 * (x + g)
    f = g - x
    hist.append((x.copy(), f))
    if len(hist) > M + 1:
        del hist[0]
    if len(hist) == 1:
        return x + BETA * f
    dX = np.stack([hist[i + 1][0] - hist[i][0] for i in range(len(hist) - 1)], axis=1)
    dF = np.stack([hist[i + 1][1] - hist[i][1] for i in range(len(hist) - 1)], axis=1)
    gam = np.linalg.lstsq(dF, f, rcond=None)[0]
    return x + BETA * f - (dX + BETA * dF) @ gam
