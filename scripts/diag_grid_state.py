import pickle

ck = pickle.load(open("/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/ecrh-75-80/state_t75000.pkl", "rb"))
S = ck["S"]
e = S.eq1
print("grid x[0],x[-1],dx,nx =", e.x[0], e.x[-1], float(e.dx), e.x.size)
print("grid y[0],y[-1],dy,ny =", e.y[0], e.y[-1], float(e.dy), e.y.size)
print("psi.shape =", S.eq1.psi.shape)
print("pol4.um,vm =", float(S.pol4.um), float(S.pol4.vm))
print("ge7.eu =", float(S.ge7.eu))
print("cont13e.rmag,zmag =", float(S.cont13e.rmag), float(S.cont13.zmag))
print("c_ech8 r_e2,z_e2,dr_e2,dz_e2 =", float(S.c_ech8.r_e2[0]), float(S.c_ech8.z_e2[0]), float(S.c_ech8.dr_e2[0]), float(S.c_ech8.dz_e2[0]))
print("c_ech8 p_e2[0] =", float(S.c_ech8.p_e2[0]))
print("c_ech15.del_ech0 =", float(S.c_ech15.del_ech0))
print("c_ech0.i_ech =", float(S.c_ech0.i_ech))
print("eq23.xleft,xright =", float(S.eq23.xleft), float(S.eq23.xright))
