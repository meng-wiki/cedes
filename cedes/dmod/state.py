"""State contract: DINA COMMON blocks, decoded, with DINA variable names.

``DState`` keeps every block as a dict of NumPy arrays (Fortran order,
DINA units: cm, kA, DINA flux units, ms). Modules read and write these
arrays in place, the way the Fortran routine reads and writes its COMMON.
``encode`` turns a block back into bytes so a module's output can be
compared with DINA's bytes after the same call.
"""
from __future__ import annotations

import copy

import numpy as np

from cedes.dmod.commons import _NP, decode, layouts


class Block(dict):
    """COMMON block. Reads go through the instance dict, which is this mapping.

    Writes keep the original conversion: arrays are filled in place, scalars
    are stored as ``type(current)(value)``. ``__getstate__`` stores a plain
    dict so old and new pickles do not recurse through ``__dict__ is self``.
    """

    def __new__(cls, *args, **kwargs):
        # Pickle restores a dict subclass with NEWOBJ + SETITEMS and does not
        # call __init__. Bind the instance dict here so those objects, and
        # objects built in the usual way, both read attributes from the mapping.
        obj = dict.__new__(cls)
        object.__setattr__(obj, "__dict__", obj)
        return obj

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __getattr__(self, k):
        # An old pickle may have replaced __dict__ with a plain dict. The first
        # missed lookup rebinds it; the value itself still lives in the mapping.
        try:
            value = dict.__getitem__(self, k)
        except KeyError as e:
            raise AttributeError(k) from e
        if object.__getattribute__(self, "__dict__") is not self:
            object.__setattr__(self, "__dict__", self)
        return value

    def __setattr__(self, k, v):
        if k == "__dict__":
            object.__setattr__(self, "__dict__", v)
            return
        try:
            cur = self[k]
        except KeyError as e:
            raise AttributeError(f"no variable {k}") from e
        if isinstance(cur, np.ndarray):
            cur[...] = v
        else:
            self[k] = type(cur)(v)

    def __getstate__(self):
        return dict(self)

    def __setstate__(self, state):
        self.update(state)
        object.__setattr__(self, "__dict__", self)


class DState:
    """All decodable COMMON blocks of one moment."""

    def __init__(self, raw: dict | None = None):
        object.__setattr__(self, "blocks", {})
        object.__setattr__(self, "raw", {})
        if raw:
            for sym, b in raw.items():
                self.set_raw(sym, b)

    def set_raw(self, sym, b):
        b = np.asarray(b, dtype=np.uint8)
        self.raw[sym] = b
        if sym in layouts():
            self.blocks[sym[:-1]] = Block(decode(sym, b))

    def __getattr__(self, name):
        if name in ("blocks", "raw"):
            raise AttributeError(name)
        try:
            return self.blocks[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def copy(self):
        new = DState()
        new.blocks.update(copy.deepcopy(self.blocks))
        new.raw.update({k: v.copy() for k, v in self.raw.items()})
        return new


def encode(name, block):
    lay = layouts()[name + "_"]
    buf = bytearray(lay["size"])
    for nm, kind, shape, off in lay["vars"]:
        if kind.startswith("S"):
            v = bytes(block[nm])
            buf[off:off + len(v)] = v
            continue
        a = np.asarray(block[nm], dtype=_NP[kind])
        b = (a.ravel(order="F") if shape else a.reshape(1)).tobytes()
        buf[off:off + len(b)] = b
    return np.frombuffer(bytes(buf), dtype=np.uint8)


SCALE_FLOOR = {
    "cont13.zmag": 1.0, "cont13e.zmag0": 1.0, "pol4.vm": 1.0, "point1.z0": 1.0,
    "vic_rz_cur.z_cur": 1.0, "vic_rz_cur.z_cur0": 1.0, "eq15.zsep": 1.0, "ge7.zout": 1.0,
    "eq14e.zsep_pf": 1.0, "con1.zref": 1.0,
    # triangularities pass through zero; compare on the O(1) shape scale
    "c_eq_phasec_r.zmag_in": 1.0, "c_eq_phasec_r.vm_help": 1.0,
    "cont13.delzmag": 1.0, "cont13.delrmag": 1.0, "cont13.zvel": 1.0, "cont13e.rvel": 1.0,
    "graf1.tri": 1.0, "graf1.tri_up": 1.0, "graf1.tri_dw": 1.0,
}


def compare(name, mine, ref, skip=()):
    """Per-variable max |diff| and max relative diff of one block.

    Coordinates whose reference sits at 0 (z of the axis, cm) are scaled by
    at least ``SCALE_FLOOR`` so that round-off there does not read as 100 %.
    """
    rows = []
    for nm, val in ref.items():
        if nm in skip or f"{name}.{nm}" in skip or isinstance(val, (bytes, bytearray)):
            continue
        a = np.asarray(mine[nm], dtype=np.float64)
        b = np.asarray(val, dtype=np.float64)
        d = np.abs(a - b)
        if d.size == 0:
            continue
        dm = float(np.nanmax(d))
        scale = max(float(np.nanmax(np.abs(b))) if b.size else 0.0, SCALE_FLOOR.get(f"{name}.{nm}", 0.0))
        rows.append((f"{name}.{nm}", dm, dm / scale if scale > 0 else (0.0 if dm == 0 else np.inf)))
    return rows
