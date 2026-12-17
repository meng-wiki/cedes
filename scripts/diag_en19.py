"""Dump en19 (beam) and en16e (qbeam) fields from the resume pickle."""
import pickle
import numpy as np

pkl = "/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/ecrh-75-80/state_t75000.pkl"
ck = pickle.load(open(pkl, "rb"))
S = ck["S"]
n = int(S.n_m.n)

e19 = S.en19
print("en19.dd =", float(e19.dd))
print("en19.dt =", float(e19.dt))
print("en19.dh =", float(e19.dh))
print("en19.eee =", float(e19.eee), "(keV)")
print("en27.nij =", int(S.en27.nij))
qb = np.asarray(S.en16e.qbeam[:n])
print("en16e.qbeam: min=%.6g max=%.6g sum=%.6g" % (qb.min(), qb.max(), qb.sum()))
aj = np.asarray(S.c_ener12.aj_cd[:n])
print("aj_cd: min=%.6g max=%.6g sum=%.6g" % (aj.min(), aj.max(), aj.sum()))
print("en16.qpe: min=%.6g max=%.6g" % (np.asarray(S.en16.qpe[:n]).min(), np.asarray(S.en16.qpe[:n]).max()))
print("en16.qpq: min=%.6g max=%.6g" % (np.asarray(S.en16.qpq[:n]).min(), np.asarray(S.en16.qpq[:n]).max()))
