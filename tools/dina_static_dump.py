"""Dump DINA COMMON blocks >= 1 MB after ``dina_init`` and the two warm-up steps.

These blocks (Green's matrices, coil resistance table, vessel inductance)
do not change during the run; they are M0's reference output.
"""
import ctypes
import os
import subprocess
import sys

import numpy as np

DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
CORE = os.path.join(DINA, "python", "core")
BASE = os.path.join(CORE, "libdina.base.so")
SRC = os.path.join(DINA, "python", "runs", "d15ma_flattop660_vsg025_zhold_vs1_ipint_dump1p5")


def main(out):
    os.chdir(SRC)
    sys.path.insert(0, CORE)
    from dina_core import DinaCore

    dina = DinaCore(os.path.join(CORE, "libdina.so"), suppress_output=True)
    dina.init()
    blobs = {}

    def grab(tag):
        sym = subprocess.run(["nm", "-S", "-D", "--defined-only", BASE], capture_output=True, text=True).stdout
        for line in sym.splitlines():
            p = line.split()
            if len(p) == 4 and p[2] in "BD" and int(p[1], 16) >= 1_000_000 and not p[3].startswith("c_imas_"):
                a = ctypes.addressof(ctypes.c_char.in_dll(dina.lib, p[3]))
                blobs[f"{tag}:{p[3]}"] = np.frombuffer(ctypes.string_at(a, int(p[1], 16)), dtype=np.uint8)
            elif len(p) == 4 and p[2] in "BD" and tag == "init":
                a = ctypes.addressof(ctypes.c_char.in_dll(dina.lib, p[3]))
                blobs[f"small:{p[3]}"] = np.frombuffer(ctypes.string_at(a, int(p[1], 16)), dtype=np.uint8)

    grab("init")
    dina.step()
    dina.step()
    grab("warm")
    late = int(os.environ.get("LATE_STEPS", "0"))
    if late:
        for _ in range(late - 2):
            dina.step()
        grab("late")
    np.savez_compressed(out, **blobs)
    print(out, len(blobs))


if __name__ == "__main__":
    main(sys.argv[1])
