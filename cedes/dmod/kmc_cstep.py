"""Call the compiled ``kmc_t15_2.step``.

Scalar fields are copied in and out. Arrays are the same ``float64`` buffers
the S-functions write. Accumulation order is the generated C.
"""
from __future__ import annotations

import ctypes
import json
import os

import numpy as np

from cedes.dmod import scenario_time

_DIR = os.path.dirname(os.path.abspath(__file__))
_IDX = json.load(open(os.path.join(_DIR, "_kmc_step_index.json")))
_SO = os.path.join(_DIR, "_kmc_step.so")
_C = os.path.join(_DIR, "_kmc_step.c")


def _ensure_so():
    if os.path.exists(_SO) and os.path.getmtime(_SO) >= os.path.getmtime(_C):
        return
    import subprocess
    cmd = [
        "gcc", "-O2", "-std=c99", "-fPIC", "-shared",
        "-ffp-contract=off", "-fno-fast-math", "-fno-unsafe-math-optimizations",
        "-fno-associative-math", "-o", _SO, _C, "-lm",
    ]
    subprocess.check_call(cmd)


_ensure_so()
_LIB = ctypes.CDLL(_SO)

_P = ctypes.POINTER(ctypes.c_double)
_SFUN = ctypes.CFUNCTYPE(None, ctypes.c_int)

_LIB.kmc_step.argtypes = [
    _P, ctypes.POINTER(_P),
    _P, ctypes.POINTER(_P),
    _P, ctypes.POINTER(_P),
    _P, ctypes.POINTER(_P),
    _P, ctypes.POINTER(_P),
    _P, _P,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.POINTER(ctypes.c_int),
    _SFUN,
]
_LIB.kmc_step.restype = None


def _as_f64(obj, name):
    cur = getattr(obj, name)
    arr = np.ascontiguousarray(cur, dtype=np.float64)
    if arr is not cur:
        setattr(obj, name, arr)
    return arr


def _ptrs(rows):
    table = (_P * len(rows))()
    for i, arr in enumerate(rows):
        table[i] = arr.ctypes.data_as(_P)
    return table


def _bind(ctrl):
    blocks = {}
    scalars = {}
    for blk in ("B", "DW", "P", "U", "Y"):
        obj = getattr(ctrl, blk)
        arrs = [_as_f64(obj, name) for name in _IDX["arrays"][blk]]
        blocks[blk] = (obj, arrs, _ptrs(arrs))
        scalars[blk] = np.zeros(len(_IDX["scalars"][blk]), dtype=np.float64)
    k = ctrl.K
    gdc = _as_f64(k, "kmc_ipint_gdc")
    ksc = np.zeros(len(_IDX["k_scalars"]), dtype=np.float64)
    ctrl._kmc_c = {
        "blocks": blocks,
        "scalars": scalars,
        "ksc": ksc,
        "gdc": gdc,
        "sfun": _SFUN(lambda i: ctrl._sfun(int(i))),
    }


def _copy_in(obj, names, buf):
    for i, name in enumerate(names):
        buf[i] = float(getattr(obj, name, 0.0))


_K_REFRESH = ("kmc_div_vs_gain", "kmc_vs3_z_gain", "kmc_gap_shape_gain")


def step(ctrl):
    """Run one controller step. ``ctrl`` is a ``KavContr`` after ``initialize``.

    Scalar blocks stay in the compiled step's buffers after the first call.
    Python only writes the three extension gains between steps.
    """
    box = getattr(ctrl, "_kmc_c", None)
    k = ctrl.K
    if box is None:
        _bind(ctrl)
        box = ctrl._kmc_c
        for blk in ("B", "DW", "P", "U", "Y"):
            obj, _arrs, _table = box["blocks"][blk]
            _copy_in(obj, _IDX["scalars"][blk], box["scalars"][blk])
        for i, name in enumerate(_IDX["k_scalars"]):
            box["ksc"][i] = float(getattr(k, name))
        box["none"] = ctypes.c_int(1 if k.kmc_ipint_log is None else 0)
        box["logv"] = ctypes.c_double(0.0 if k.kmc_ipint_log is None else float(k.kmc_ipint_log))
        box["seed"] = ctypes.c_uint32(int(ctrl.DW.RandSeed) & 0xFFFFFFFF)
        box["stop"] = ctypes.c_int(int(ctrl.stop[0]))
        box["k_refresh"] = [_IDX["k_scalars"].index(n) for n in _K_REFRESH]
        box["args"] = (
            box["scalars"]["B"].ctypes.data_as(_P), box["blocks"]["B"][2],
            box["scalars"]["DW"].ctypes.data_as(_P), box["blocks"]["DW"][2],
            box["scalars"]["P"].ctypes.data_as(_P), box["blocks"]["P"][2],
            box["scalars"]["U"].ctypes.data_as(_P), box["blocks"]["U"][2],
            box["scalars"]["Y"].ctypes.data_as(_P), box["blocks"]["Y"][2],
            box["ksc"].ctypes.data_as(_P), box["gdc"].ctypes.data_as(_P),
            ctypes.byref(box["seed"]), ctypes.byref(box["none"]), ctypes.byref(box["logv"]),
            1 if scenario_time.burn_scheduled() else 0,
            float(scenario_time.CS1_BURN_START_S),
            float(scenario_time.REFERENCE_BURN_S),
            float(scenario_time.KAPPA_TRIM),
            float(scenario_time.ELONG_REF_FLAT),
            float(scenario_time.G4_HOLD_CM),
            ctypes.byref(box["stop"]),
            box["sfun"],
        )
    else:
        for name, i in zip(_K_REFRESH, box["k_refresh"]):
            box["ksc"][i] = float(getattr(k, name))
    _LIB.kmc_step(*box["args"])
    ctrl.stop[0] = int(box["stop"].value)
