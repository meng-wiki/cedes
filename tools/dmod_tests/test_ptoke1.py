import sys
import time
import numpy as np
from cedes.dmod.fixtures import check
from cedes.dmod.static import Static
from cedes.dmod import m3_ptoke1 as m3

st = Static()
SCR = ("fluxc3.work", "fluxc3.u", "fluxc3.sib")
times = []


def fn(S):
    t0 = time.perf_counter()
    m3.ptoke1(S, st, S.c_tab1.pptab, S.c_tab1.fptab)
    times.append(time.perf_counter() - t0)


for T in [float(a) for a in sys.argv[1:]] or [1204.0]:
    w, rows, n = check(fn, "ptoke1", T, skip=SCR, quiet=False)
    print(f"== ptoke1 t={T}: worst rel {w:.3e} over {n} calls, mean {np.mean(times)*1e3:.1f} ms/call")
    times.clear()
