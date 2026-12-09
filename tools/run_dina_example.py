"""Run-directory wrapper. Switches live here, not in the DINA or CEDES trees.

DINA_TT_DW
    Passed into DinaCore.step on every controlled step. 0 leaves the library
    default.
KMC_IP_SIGN
    Multiplies only the Ip handed to KMC. This campaign keeps it at +1.
KMC_TPL_DIR
    Scheme C: set to +1 so measurement and reference share one frame.
    Leave unset to keep KMCController.TPL_DIR = -1.
KMC_PF_SCALE
    Twelve comma-separated factors. Applied only to a copy of
    state["pf_currents_A"] before KMC sees it. The driver's state is unchanged.
    Unset means all ones.
KMC_VMULT
    Twelve comma-separated factors. Replaces KMCController.VMULT. Unset keeps
    the class default (all ones).
KMC_IO_LOG
    If set, append one line per control step: time_ms, input_1[0..14],
    input_2[0..20], output_2[0..37]. Inputs are rebuilt with the same rules as
    KMCController.get_voltages (circuit map NCIRC/DIRCIRC/TPL_DIR, then the
    15+gaps+15-slot assembly). output_2 is the array the controller just
    returned.
"""
import importlib.util
import os
import sys

import numpy as np

CORE = os.environ["DINA_CORE"]
sys.path.insert(0, CORE)
import controller
import dina_core

TT_DW = float(os.environ.get("DINA_TT_DW", "0"))
KMC_IP_SIGN = float(os.environ.get("KMC_IP_SIGN", "1"))
_tpl = os.environ.get("KMC_TPL_DIR", "").strip()
if _tpl:
    controller.KMCController.TPL_DIR = float(_tpl)


def _twelve(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 12:
        raise SystemExit(f"{name} needs 12 comma-separated values, got {len(parts)}")
    return parts


_pf_scale = _twelve("KMC_PF_SCALE")
_vmult = _twelve("KMC_VMULT")
if _vmult is not None:
    controller.KMCController.VMULT = list(_vmult)
IO_LOG = os.environ.get("KMC_IO_LOG", "").strip()
_io_header_done = False

_step = dina_core.DinaCore.step


def step(self, *a, **k):
    if TT_DW > 0 and "pf_voltages" in k:
        k.setdefault("tt_dw", TT_DW)
    return _step(self, *a, **k)


dina_core.DinaCore.step = step

_gv = controller.KMCController.get_voltages


def _as_float_list(value, n):
    if value is None:
        return [0.0] * n
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    out = [0.0] * n
    for i in range(min(n, arr.size)):
        out[i] = float(arr[i])
    return out


def _rebuild_inputs(ctrl, state):
    """Match KMCController.get_voltages input assembly."""
    tpl = float(ctrl.TPL_DIR)
    in1 = [
        float(state.get("z_cur_m", 0.0)),
        float(state.get("zmag_m", 0.0)),
        float(state.get("elong", 1.0)),
        tpl * float(state.get("ip_A", 0.0)),
        float(state.get("klim", 0)),
        float(state.get("xleft_m", 0.0)),
        float(state.get("xright_m", 0.0)),
        float(state.get("rsep_m", 0.0)),
        float(state.get("time_ms", 0.0)),
        float(state.get("zsep", 0.0)),
        float(ctrl.NPF_KMC),
        6.0,
        1.0,
        float(state.get("ncam", 102)),
        0.0,
    ]
    gaps = np.asarray(state.get("gaps_m", np.zeros(6)), dtype=np.float64).reshape(-1)
    n_gaps = int(min(gaps.size, 6))
    pf = np.asarray(state.get("pf_currents_A", np.zeros(ctrl.NPFA)), dtype=np.float64).reshape(-1)
    pf_circuit = np.zeros(ctrl.NPF_KMC, dtype=np.float64)
    n_pf = int(min(ctrl.NPFA, pf.size, len(ctrl.NCIRC)))
    for i in range(n_pf):
        circ_idx = int(ctrl.NCIRC[i]) - 1
        if circ_idx < 0 or circ_idx >= ctrl.NPF_KMC:
            continue
        pf_circuit[circ_idx] += tpl * float(ctrl.DIRCIRC[i]) * float(pf[i])
    in2 = [0.0] * 21
    for i in range(n_gaps):
        in2[i] = float(gaps[i])
    # Controller writes the 15 PF slots immediately after the gaps it sent.
    for i in range(ctrl.NPF_KMC):
        slot = n_gaps + i
        if slot >= 21:
            break
        in2[slot] = float(pf_circuit[i])
    return in1, in2


def _write_io(ctrl, state, output2):
    global _io_header_done
    in1, in2 = _rebuild_inputs(ctrl, state)
    out = _as_float_list(output2, 38)
    nums = [float(state.get("time_ms", 0.0))] + in1 + in2 + out
    with open(IO_LOG, "a") as fh:
        if not _io_header_done:
            if fh.tell() == 0:
                names = (
                    ["time_ms"]
                    + [f"in1_{i}" for i in range(15)]
                    + [f"in2_{i}" for i in range(21)]
                    + [f"out_{i}" for i in range(38)]
                )
                fh.write("# " + " ".join(names) + "\n")
            _io_header_done = True
        fh.write(" ".join(f"{x:.8e}" for x in nums) + "\n")


def get_voltages(self, state, target):
    state_in = state
    if KMC_IP_SIGN != 1.0 or _pf_scale is not None:
        state_in = dict(state)
        if KMC_IP_SIGN != 1.0:
            state_in["ip_A"] = KMC_IP_SIGN * float(state["ip_A"])
        if _pf_scale is not None:
            pf = np.array(state["pf_currents_A"], dtype=np.float64, copy=True)
            n = min(12, pf.size)
            pf[:n] *= np.asarray(_pf_scale[:n], dtype=np.float64)
            state_in["pf_currents_A"] = pf
    volts = _gv(self, state_in, target)
    if IO_LOG:
        _write_io(self, state_in, getattr(self, "_last_output2", None))
    return volts


controller.KMCController.get_voltages = get_voltages

spec = importlib.util.spec_from_file_location(
    "dina_flattop_dump", os.environ["CEDES_ROOT"] + "/tools/dina_flattop_dump.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.exit(mod.main(sys.argv[1:]))
