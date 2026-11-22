"""KMC controller: Python ``KMCController`` (v8 ``kav_contr``/``t15_2``) against the reference run.

The reference run ``d15ma_flattop660_vsg025_zhold_vs1_ipint`` used the v8
``libdina.so`` (``t15_2.c`` with the ``kmc_*`` additions, limiter kappa gain 5)
and wrote every applied coil voltage to ``output/kmc_voltages.dat``
(``%.15e``). ``tools/dmod_tests/data/kmc_v8_volt_50s.npz`` holds those rows
for 0-50 s as text (the limiter-to-divertor switch at 11.268 s and the CS1
end-of-burn Ip latch at 47.192 s are inside). The port is fed the same history
(``cedes/dmod/data/dina_ref_50s.json.gz``) and its voltages, printed with
``%.15e``, must match the file character by character.

    python tools/dmod_tests/test_kmc.py            # compare
    python tools/dmod_tests/test_kmc.py --record   # rebuild the fixture (reads the DINA run dir)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
FIXTURE = os.path.join(ROOT, "tools", "dmod_tests", "data", "kmc_v8_volt_50s.npz")
HIST = os.path.join(ROOT, "cedes", "dmod", "data", "dina_ref_50s.json.gz")
START = os.path.join(ROOT, "cedes", "dmod", "data", "start_t2ms.npz")
REF_RUN = ("/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow/python/runs/"
           "d15ma_flattop660_vsg025_zhold_vs1_ipint")


def history():
    with gzip.open(HIST, "rt") as fh:
        h = json.load(fh)
    keys = list(h)
    return [{k: h[k][i] for k in keys} for i in range(len(h["time_ms"]))]


def record():
    rows = []
    with open(os.path.join(REF_RUN, "output", "kmc_voltages.dat")) as fh:
        for line in fh:
            if float(line.split()[0]) > 50000.0 + 1e-9:
                break
            rows.append(line.split())
    np.savez_compressed(FIXTURE, rows=np.array(rows))
    print(f"recorded {len(rows)} rows -> {FIXTURE}")


def controller():
    from cedes.dmod.m1_kmc import KMCController
    from cedes.dmod.state import DState
    z = np.load(START)
    S = DState({k: z[k] for k in ("eq2_", "pf1_")})
    ke = int(S.eq2.ke)
    return KMCController(S.eq2.xu[:ke] / 100.0, S.eq2.yu[:ke] / 100.0, num_pf_coils=int(S.pf1.npf))


def compare():
    rows = np.load(FIXTURE)["rows"]
    ctrl = controller()
    hist = history()
    nbad, first, worst = 0, None, 0.0
    t0 = time.perf_counter()
    for k, (cs, row) in enumerate(zip(hist, rows)):
        assert float(row[0]) == cs["time_ms"], (row[0], cs["time_ms"])
        v = ctrl.get_voltages(cs, {})
        got = [f"{x:.15e}" for x in v]
        if got != list(row[1:1 + len(v)]):
            nbad += 1
            ref = np.array([float(x) for x in row[1:1 + len(v)]])
            worst = max(worst, float(np.max(np.abs(v - ref) / np.maximum(np.abs(ref), 1e-300))))
            if first is None:
                first = (k, cs["time_ms"], got[:4], list(row[1:5]))
    dt = (time.perf_counter() - t0) / len(rows)
    print(f"KMC v8: {len(rows)} calls 0-{rows[-1][0]} ms, {nbad} differ in %.15e (worst rel {worst:.3e}), "
          f"{dt * 1e3:.2f} ms/call")
    if first:
        print("first difference:", first)
    print("PASS" if nbad == 0 else "FAIL")
    return nbad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.record:
        record()
    sys.exit(0 if compare() else 1)
