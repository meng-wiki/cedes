import pickle
import numpy as np
from cedes.dmod import m7_inputs as m7i

ck = pickle.load(open("/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/ecrh-75-80/state_t75000.pkl", "rb"))
S = ck["S"]
n = int(S.n_m.n)

S.c_ech0.i_ech = 1
S.c_ech8.r_e2[0] = 660.0
S.c_ech8.z_e2[0] = 40.0
S.c_ech8.dr_e2[0] = 10.0
S.c_ech8.dz_e2[0] = 10.0
S.c_ech14.c_e2[0] = 5.1e5
for kk in range(1, 9):
    S.c_ech8.p_e2[kk] = 0.0
    S.c_ech14.c_e2[kk] = 0.0

st = type("St", (), {"memo": {"pow_emo.eff_cd": 1.0}})()

for p in (20.0e6, 4000.0):
    S.c_ech8.p_e2[0] = p
    # reset
    S.c_ech4.sb_ech2[:n] = 0.0
    S.c_ech4.aj0_ech2[:n] = 0.0
    S.c_ech2.sb_ech1[:n] = 0.0
    S.c_ech2.aj0_ech1[:n] = 0.0
    m7i.pow_emo(S, st)
    sb = np.asarray(S.c_ech4.sb_ech2[:n])
    aj = np.asarray(S.c_ech4.aj0_ech2[:n])
    print(f"p_e1={p:.3g}W  power_ech2={float(S.c_ech3.power_ech2):.6g}W  tpl_ech2={float(S.c_ech3.tpl_ech2):.6g}kA  "
          f"sb_ech2_nan={int(np.isnan(sb).sum())}  aj0_ech2_nan={int(np.isnan(aj).sum())}  ro={float(S.c_ech10.ro_ech):.4f} dl={float(S.c_ech10.del_ech):.4f}")
