import sys
import time
import numpy as np
from cedes.dmod.fixtures import check
from cedes.dmod.static import Static
from cedes.dmod.m6_tpl_cal import tpl_cal

st = Static()
times = []


def fn(S):
    t0 = time.perf_counter()
    tpl_cal(S, st)
    times.append(time.perf_counter() - t0)


rows = []
for T in [float(a) for a in sys.argv[1:]] or [1204.0, 1206.0, 1212.0, 1222.0]:
    w, _, n = check(fn, "tpl_cal", T, quiet=False)
    rows.append((T, n, w, np.mean(times) * 1e3))
    times.clear()

print(f"{'routine':10s} {'t_ms':>7s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}")
for T, n, w, ms in rows:
    print(f"{'tpl_cal':10s} {T:7.0f} {n:5d} {w:10.3e} {ms:8.3f}")
