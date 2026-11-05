"""Run-directory wrapper. Switches live here, not in the DINA or CEDES trees.

DINA_TT_DW: passed into DinaCore.step on every controlled step (0 leaves the
library default). KMC_IP_SIGN: multiplies only the Ip handed to KMC.
"""
import importlib.util
import os
import sys

CORE = os.environ["DINA_CORE"]
sys.path.insert(0, CORE)
import controller
import dina_core

TT_DW = float(os.environ.get("DINA_TT_DW", "0"))
KMC_IP_SIGN = float(os.environ.get("KMC_IP_SIGN", "1"))
# Scheme C only: flip the whole KMC sign. Leave unset to keep TPL_DIR = -1.
_tpl = os.environ.get("KMC_TPL_DIR", "").strip()
if _tpl:
    controller.KMCController.TPL_DIR = float(_tpl)
PF_LOG = os.environ.get("KMC_PF_LOG", "").strip()

_step = dina_core.DinaCore.step


def step(self, *a, **k):
    if TT_DW > 0 and "pf_voltages" in k:
        k.setdefault("tt_dw", TT_DW)
    return _step(self, *a, **k)


dina_core.DinaCore.step = step

_gv = controller.KMCController.get_voltages


def get_voltages(self, state, target):
    if PF_LOG:
        pf = state.get("pf_currents_A")
        with open(PF_LOG, "a") as fh:
            nums = ""
            if pf is not None:
                nums = " ".join(f"{float(x):.8e}" for x in pf)
            fh.write(f"{state.get('time_ms')} {state.get('ip_A')} {nums}\n")
    if KMC_IP_SIGN != 1.0:
        state = dict(state)
        state["ip_A"] = KMC_IP_SIGN * state["ip_A"]
    return _gv(self, state, target)


controller.KMCController.get_voltages = get_voltages

spec = importlib.util.spec_from_file_location(
    "dina_flattop_dump", os.environ["CEDES_ROOT"] + "/tools/dina_flattop_dump.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.exit(mod.main(sys.argv[1:]))
