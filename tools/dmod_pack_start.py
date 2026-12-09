"""Copy the closed-loop start data of ``tools/dmod_run.py`` from DINA's run into the repo.

    python tools/dmod_pack_start.py

Writes, under ``cedes/dmod/data/``:

- ``start_t2ms.npz``: every COMMON block right after event 0 (the first
  ``equil_`` entry) of ``calls_t000002.0.npz`` of the early tap, plus
  ``fluxc1_`` (contour scratch, not in the per-call tap) from ``static.npz``;
- ``static_used.npz``: the big start-up blocks the modules read through
  ``Static`` (``warm:`` Green's matrices, ``init:ves3_``);
- ``imp/sp*.dat``: atomic data read by ``m7_zerod``.

Only this tool reads DINA's directories.
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import numpy as np

DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
RUNS = os.path.join(DINA, "python", "runs")
EARLY_TAP = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_tap_early", "calls")
STATIC_SRC = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_dump1p5", "static.npz")
IMP_SRC = os.path.join(DINA, "machines", "imp")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cedes", "dmod", "data")
STATIC_KEYS = ("warm:eq3_", "warm:eq10_", "warm:loop5_", "warm:probe4_", "warm:c_pfres_",
               "init:ves3_", "warm:ves3_")


def main():
    from cedes.dmod.fixtures import CallLog

    log = CallLog(2.0, tap_dir=EARLY_TAP)
    S = log.state_at(0)
    st = np.load(STATIC_SRC)
    raw = {sym: np.asarray(b, np.uint8) for sym, b in S.raw.items()}
    raw["fluxc1_"] = np.asarray(st["init:fluxc1_"], np.uint8)
    meta = {"source": "calls_t000002.0.npz (tap_early), state after event 0",
            "event0": list(log.events[0][:3]), "fluxc1_": "static.npz init:fluxc1_"}
    np.savez_compressed(os.path.join(OUT, "start_t2ms.npz"),
                        meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **raw)
    np.savez_compressed(os.path.join(OUT, "static_used.npz"), **{k: st[k] for k in STATIC_KEYS})
    os.makedirs(os.path.join(OUT, "imp"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(IMP_SRC, "sp*.dat"))):
        shutil.copy(f, os.path.join(OUT, "imp", os.path.basename(f)))
    print(f"start_t2ms.npz: {len(raw)} blocks; static_used.npz: {len(STATIC_KEYS)} blocks")


if __name__ == "__main__":
    main()
