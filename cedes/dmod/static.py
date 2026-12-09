"""Blocks that DINA fills once at start-up and keeps (M0 reference output).

``data/static_used.npz`` holds the COMMON blocks of 1 MB or more that the
modules read (Green's matrices after the warm-up steps, ``init:ves3_``), copied
from DINA's ``static.npz`` by ``tools/dmod_pack_start.py``.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from cedes.dmod.commons import decode
from cedes.dmod.state import Block

STATIC_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "static_used.npz")


@lru_cache(maxsize=None)
def _npz(path=STATIC_NPZ):
    return np.load(path)


@lru_cache(maxsize=None)
def block(name, tag="warm"):
    return Block(decode(name + "_", _npz()[f"{tag}:{name}_"]))


class Static(dict):
    """``Static()['eq3']`` decodes a big block on first use; ``memo`` holds DINA's ``save`` counters."""

    def __init__(self):
        super().__init__()
        self.memo = {}

    def __missing__(self, name):
        b = block(name)
        self[name] = b
        return b
