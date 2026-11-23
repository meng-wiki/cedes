"""Short closed-loop scan from a checkpoint. Not part of the 100 s driver."""
import os
import sys
import pickle
import time

os.environ.setdefault("CEDES_CS1_BURN_START_S", "90")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

sys.path[:0] = ["/tmp/cedes-100s", "/tmp/cedes-100s/tools"]
import dmod_run as D  # noqa: E402
from cedes.dmod import m9_driver as m9  # noqa: E402
import numpy as np  # noqa: E402

CK = sys.argv[1]
T_END = float(sys.argv[2])
ck = pickle.load(open(CK, "rb"))
S = pickle.loads(pickle.dumps(ck["S"], protocol=-1))
st = D.init_static()
st["ves3"] = ck["ves3"]
st.memo.update(ck["memo"])
ctrl = D.make_controller(S)
t0 = time.perf_counter()
for h in ck["ctrl_hist"]:
    ctrl.get_voltages(h, {})
print(f"replay {time.perf_counter() - t0:.0f}s from {float(S.ge2.tt):.0f}", flush=True)
timer = m9.Timer()
R = m9.registry(st, timer)
last = ck["last"]
while float(S.ge2.tt) < T_END - 1e-6:
    cs = D.controller_state(last, S)
    v = np.asarray(ctrl.get_voltages(cs, {}), float)
    last = m9.dina2(S, st, R, pf_voltages=v)
    t = float(last["tt"])
    if abs(t / 1000.0 - round(t / 1000.0)) < 1e-6:
        g = [round(float(x), 3) for x in last["gaps"][:6]]
        print(
            "t=%5.1f k=%.4f Z=%.2e Ip=%.3f g=%s PF2=%+.1f PF4=%+.1f VS3=%+.0f"
            % (t / 1000.0, float(last["elong"]), float(S.cont13.zmag) * 1e-2,
               float(last["tpl"]) / 1e6, g, v[6], v[8], v[11]),
            flush=True,
        )
print("DONE", float(last["elong"]), flush=True)
