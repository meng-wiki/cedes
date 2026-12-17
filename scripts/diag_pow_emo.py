import pickle
import numpy as np
from cedes.dmod import m7_inputs as m7i

ck = pickle.load(open("/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/ecrh-75-80/state_t75000.pkl", "rb"))
S = ck["S"]
n = int(S.n_m.n)

# Reproduce apply_ec_cd + ech_power_calc (post-78.5s)
S.c_ech0.i_ech = 1
S.c_ech8.r_e2[0] = 660.0
S.c_ech8.z_e2[0] = 40.0
S.c_ech8.dr_e2[0] = 10.0
S.c_ech8.dz_e2[0] = 10.0
S.c_ech8.p_e2[0] = 20.0e6
S.c_ech14.c_e2[0] = 5.1e5
for kk in range(1, 9):
    S.c_ech8.p_e2[kk] = 0.0
    S.c_ech14.c_e2[kk] = 0.0

st = type("St", (), {"memo": {"pow_emo.eff_cd": 1.0}})()

print("del_ech0 =", float(S.c_ech15.del_ech0))
print("psval[0],psval[-1] =", float(S.eq11.psval[0]), float(S.eq11.psval[n-1]))
print("dm0[0],dm0[-1] =", float(S.dfm2.dm0[0]), float(S.dfm2.dm0[n-1]))

try:
    m7i.pow_emo(S, st)
    ro = float(S.c_ech10.ro_ech)
    dl = float(S.c_ech10.del_ech)
    print("ro_ech =", ro, " del_ech =", dl)
    sb = np.asarray(S.c_ech4.sb_ech2[:n])
    print("sb_ech2: min,max,nan,sum =", float(np.nanmin(sb)), float(np.nanmax(sb)), int(np.isnan(sb).sum()), float(np.nansum(sb)))
    print("power_ech2 =", float(S.c_ech3.power_ech2))
    print("tpl_ech2 =", float(S.c_ech3.tpl_ech2))
    aj = np.asarray(S.c_ech4.aj0_ech2[:n])
    print("aj0_ech2: nan,sum =", int(np.isnan(aj).sum()), float(np.nansum(aj)))
except Exception as ex:
    import traceback
    traceback.print_exc()
