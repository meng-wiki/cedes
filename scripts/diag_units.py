"""Nail down the emo.dat / qde0 / qbeam units empirically."""
import pickle
import numpy as np

pkl = "/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/ecrh-75-80/state_t75000.pkl"
ck = pickle.load(open(pkl, "rb"))
S = ck["S"]
n = int(S.n_m.n)
pi = float(S.ge1.pi)
PNOR = 6.25e8

vi = np.asarray(S.mid2.vi[:n])
ha = np.asarray(S.ge3.ha[:n])
qde0 = np.asarray(S.en14.qde0[:n])
qdq0 = np.asarray(S.en14.qdq0[:n])

def vol_mw(q):
    return float(np.sum(q[1:] * 2.0 * pi * vi[1:] * ha[1:])) / PNOR

emoe = float(S.en14.emoe)
emoq = float(S.en14.emoq)
ndop = int(S.en14.ndop)

print("emoe (scalar) = %.6g" % emoe)
print("emoq (scalar) = %.6g" % emoq)
print("ndop = %d" % ndop)
print("vol_mw(qde0) = %.6g MW" % vol_mw(qde0))
print("vol_mw(qdq0) = %.6g MW" % vol_mw(qdq0))
print("vol_mw(qde0+qdq0) = %.6g MW" % vol_mw(qde0 + qdq0))
print("emoe/PNOR = %.6g ; emoq/PNOR = %.6g" % (emoe / PNOR, emoq / PNOR))
# qbeam units test: physical 33 MW beam -> what qbeam magnitude gives vol_mw=33?
# i.e. what scale factor k makes vol_mw(k * shape) = 33 when sum(shape*2pi vi ha)=1W
print("---")
print("vi[1]=%.6g ha[1]=%.6g  (units? vi is %s)" % (vi[1], ha[1], "cm if ~1e2"))
print("sum(2pi vi ha) = %.6g" % float(np.sum(2.0 * pi * vi[1:] * ha[1:])))
