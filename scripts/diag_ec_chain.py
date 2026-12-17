"""Diagnose the full EC chain on nkuai: apply_ec_cd -> ech_power_calc -> pow_emo.

Confirms whether c_e2 is actually scaled by the instantaneous EC power and
what tpl_ech2 (total ECCD current) comes out at tt ~ 78.5 s.
"""
import sys, os
ROOT = "/home/nkuai/data/workarea/cedes-iter-ecrh-15s"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import numpy as np
from cedes.dmod import m7_ec_cd as m7ec
from cedes.dmod import m7_inputs as m7i
from cedes.dmod import m7_nbi as m7n

import run_15s_ecrh as R


def main():
    pkl = sys.argv[1] if len(sys.argv) > 1 else "runs/ecrh-75-80/state_t75000.pkl"
    yaml = sys.argv[2] if len(sys.argv) > 2 else "configs/iter_15MA_full_discharge.yaml"
    os.environ.setdefault("CEDES_CS1_BURN_START_S", "300")
    os.environ.setdefault("CEDES_DEPOSITION_YAML", os.path.join(ROOT, yaml))

    ck, st, timer, Rm, ctrl = R.resume_checkpoint(os.path.abspath(pkl))
    S = ck["S"]
    ec_cfg = R.load_ec_cd(R.deposition_yaml())
    nbi_cfg = R.load_nbi(R.deposition_yaml())
    m7ec.apply_ec_cd(S, st, ec_cfg["ec_cd"], ec_cfg["ech_params"])
    m7n.apply_nbi(st, nbi_cfg["nbi"])

    print("memo ech.power_t_s =", st.memo.get("ech.power_t_s"))
    print("memo ech.power_p_MW =", st.memo.get("ech.power_p_MW"))
    print("memo ech.eta_A_per_MW =", st.memo.get("ech.eta_A_per_MW"))
    print("memo nbi.power_t_s =", st.memo.get("nbi.power_t_s"))
    print("memo nbi.power_p_W =", st.memo.get("nbi.power_p_W"))

    for tt_ms in (77500.0, 78000.0, 78500.0, 78546.0, 78548.0, 78600.0, 79000.0):
        S.ge2.tt = tt_ms
        m7ec.ech_power_calc(S, st)
        m7i.pow_emo(S, st)
        print(
            f"tt={tt_ms}ms p_e2={S.c_ech8.p_e2[0]:.6g}MW "
            f"c_e2={S.c_ech14.c_e2[0]:.6g}A "
            f"tpl_ech1={S.c_ech1.tpl_ech1:.6g}kA "
            f"power_ech2={S.c_ech3.power_ech2:.6g}MW "
            f"tpl_ech2={S.c_ech3.tpl_ech2:.6g}kA "
            f"sb_ech2_sum={float(np.sum(S.c_ech4.sb_ech2)):.6g}"
        )


if __name__ == "__main__":
    main()
