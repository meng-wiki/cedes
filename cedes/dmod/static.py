"""Blocks that DINA fills once at start-up and keeps (M0 reference output).

``static.npz`` is written by ``tools/dina_static_dump.py``: COMMON blocks of
1 MB or more (Green's matrices, coil resistance table) after the warm-up steps.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from cedes.dmod.commons import decode
from cedes.dmod.state import Block

STATIC_NPZ = os.path.join(
    "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow/python/runs",
    "d15ma_flattop660_vsg025_zhold_vs1_ipint_dump1p5",
    "static.npz",
)


STATIC_LATE_NPZ = "/tmp/dina-big/static_late.npz"
LATE_ONLY = {"c_bound2"}


@lru_cache(maxsize=None)
def _npz(path=STATIC_NPZ):
    return np.load(path)


@lru_cache(maxsize=None)
def block(name, tag="warm"):
    if name in LATE_ONLY:
        raw = _npz(STATIC_LATE_NPZ)[f"late:{name}_"]
    else:
        raw = _npz()[f"{tag}:{name}_"]
    return Block(decode(name + "_", raw))


class Static(dict):
    """``Static()['eq3']`` decodes a big block on first use; ``memo`` holds DINA's ``save`` counters."""

    def __init__(self):
        super().__init__()
        self.memo = {}

    def __missing__(self, name):
        b = block(name)
        self[name] = b
        return b
