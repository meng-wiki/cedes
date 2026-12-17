"""M9: the DINA step driver (``dina2`` in a_dina_standalone.f, ``equil_c`` in
n_matlab_kav.f) over the modular routines.

``R`` is a registry ``{fortran_name: callable(S, st)}`` filled by
:func:`registry`; ``S`` is the DINA COMMON state (``cedes.dmod.state.DState``)
and ``st`` the start-up blocks plus DINA's hidden ``save`` locals
(``cedes.dmod.static.Static``, locals in ``st.memo``).

``equil_c`` dummy arguments that the wrapper ``equil()`` passes from its own
never-assigned locals are 0 in DINA: ``i_pres``, ``i_gen``, ``key_eq``,
``i_exit``, ``eps_vel``, ``n_pas``. Their branches are fixed accordingly.
"""
from __future__ import annotations

import time

import numpy as np

from cedes.dmod import c1_accel


class Timer:
    """Wall time per routine name (inclusive)."""

    def __init__(self):
        self.t = {}
        self.n = {}

    def wrap(self, name, fn):
        def run(S, st, *a):
            t0 = time.perf_counter()
            out = fn(S, st, *a)
            self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0
            self.n[name] = self.n.get(name, 0) + 1
            return out
        return run


def _err_tpl(tpl, tpl_in):
    return abs(tpl - tpl_in) / tpl


def free_step(S, st, R):
    """``equil_c`` from label 2323 to the end, taken every step after the crossing (``i_en2 > 1``)."""
    memo = st.memo
    S.c_data_in_time2.i_c_data = 0
    S.c_data_in_time2.i_c_data1 = 0
    ntay = int(S.ge2.ntay)
    if ntay > 5:
        S.con_keys1.k_dm0 = 1
    if ntay <= 2:
        S.c_eq_phasec_r.zmag_in = S.cont13.zmag
    S.c_eq_phasec_i.ntay1 = int(S.c_eq_phasec_i.ntay1) + 1
    S.efit5.it1 = 1
    if int(S.keys7.i_c) == 1:
        raise NotImplementedError("avr/movem with i_c=1")
    S.en14.ndop = 1
    S.c_avr1.int_2000 = 0
    S.ge4.eps2 = S.c_eq_phasec_r.eps20
    next2 = int(S.c_eq_phasec_i.next2)
    i_con = int(S.keys13.i_con)
    key_equil = int(S.c_eq_state.key_equil)
    if ntay > next2 + 1 and i_con != 3 and key_equil in (2, 3):
        S.con1.kzref = 0
        S.con2.krref = 0
    if ntay >= next2 + 1:
        S.cont9.brad = S.cont9.brad * 0.95
        S.con2.bvert = S.con2.bvert * 0.95
    if i_con == 3:
        raise NotImplementedError("i_con=3 shape control (s_zpp, shape_udd, shape_rpp)")
    if key_equil == 1:
        raise NotImplementedError("key_equil=1 skips the equilibrium (go to 2001)")

    c1_accel.warm_start(S, memo)
    while True:  # label 2000
        S.c_avr1.int_2000 = int(S.c_avr1.int_2000) + 1
        S.c_eq_phasec_i.ntay1 = int(S.ge2.ntay) + 1
        R["ppx_pffx"](S, st)
        R["ppx_pffx_corr2"](S, st)
        zvel_0 = float(S.cont13.zvel)
        S.ge4.eps2 = S.c_eq_phasec_r.eps20
        S.fluxc18.int_tok = 0
        tpl_help = float(S.ge1e.tpl)
        c1_accel.loop_start(memo, int(S.c_avr1.int_2000) == 1, free=True)
        from cedes.dmod import m3_ptoke1 as _m3
        _m3.lp_defer_begin(st)
        try:
            while True:  # label 2005
                S.fluxc18.int_tok = int(S.fluxc18.int_tok) + 1
                R["ptoke1"](S, st)
                R["shape_pfres"](S, st)
                R["gen"](S, st)
                R["loopflux"](S, st)
                R["probefield"](S, st)
                if int(S.fluxc18.int_tok) > 5:
                    S.ge4.eps2 = S.ge4.eps2 * 2.0
                c13, c13e = S.cont13, S.cont13e
                c13.delzmag = c13.zmag - S.c_eq_phasec_r.zmag_in
                c13.delrmag = c13e.rmag - S.c_eq_phasec_r.rmag_in
                tay = float(S.ge2.tay)
                c13.zvel = (c13.zmag - c13e.zmag0) / tay
                c13e.rvel = (c13e.rmag - c13e.rmag0) / tay
                if int(S.fluxc18.int_tok) <= 3:
                    S.efit5.it1 = 1
                if int(S.efit5.it1) == 0:
                    break
        finally:
            _m3.lp_defer_end(S, st)
        c1_accel.loop_end(memo)
        S.ge1e.tpl = tpl_help
        R["ppx_pffx_save1"](S, st)
        S.pol4.um = S.cont13e.rmag
        S.pol4.vm = S.cont13.zmag
        zvel = float(S.cont13.zvel)
        d_zvel = abs(zvel - zvel_0) / (abs(zvel) + 1.0e-1)
        if d_zvel > 5.0e-2 and int(S.c_avr1.int_2000) < 15:
            S.efit5.it1 = 1
        if int(S.c_avr1.int_2000) == 1:
            mp = int(S.n_m.mp)
            memo["uk_help"] = S.pol4.uk[:mp].copy()
            memo["vk_help"] = S.pol4.vk[:mp].copy()
            S.c_eq_phasec_r.um_help = S.pol4.um
            S.c_eq_phasec_r.vm_help = S.pol4.vm
        R["map_ps"](S, st)
        R["transf_b_tor"](S, st)
        S.halo1.tpl_in = S.ge1e.tpl
        tpl_in = float(S.ge1e.tpl)
        R["tpl_cal"](S, st)
        R["pp_calc"](S, st)
        R["pff_calc"](S, st)
        if _err_tpl(float(S.ge1e.tpl), tpl_in) > 1.0e-3 and int(S.c_avr1.int_2000) < 10:
            S.efit5.it1 = 1
        if int(S.efit5.it1) != 0:
            continue
        break

    # label 63
    R["trian"](S, st)
    R["dfmax_calc"](S, st)
    R["index_calc"](S, st)
    R["bta"](S, st)
    n = int(S.n_m.n)
    R["ech_power_calc"](S, st)
    if int(S.keys5.next) not in (9998, 9997):
        go = R["pre_energy"](S, st)
        tpl_help = float(memo["equil_c.tpl_help"])
        if go:
            R["pellet_calc"](S, st)
            for _ in range(3):
                for name in ("en_01", "en_01_min", "into_impu", "den_imp_bal", "den_imp_0d", "to_0d", "en_loss"):
                    R[name](S, st)
            R["into_imp_kav"](S, st)
            c = S.c_tran2
            if int(c.k_dens_ext) == 1 or int(c.k_ajb_ext) == 1 or int(c.k_ener_ext) == 1:
                raise NotImplementedError("external density/current/energy correction")
            S.ge1e.tpl = tpl_help
            R["dopp_00"](S, st)
            R["write_data_in_time_kav"](S, st)
            R["nbi_calc"](S, st)
            R["enit_kav"](S, st)
            R["dopp_kav"](S, st)
            R["time_step_00"](S, st)
            R["imp_time_step"](S, st)
            R["neut_time_step"](S, st)
            R["time_out"](S, st)
            R["time_out_kav"](S, st)
        else:
            R["enit_kav"](S, st)
    R["q_calc"](S, st)
    R["v_sec"](S, st)
    R["kpl_out"](S, st)
    R["ppx_pffx_save0"](S, st)
    R["pet_tab_wr"](S, st)
    R["time_gen"](S, st)
    R["time_step"](S, st)
    # psi_eav is a never-assigned local of equil_c
    S.c_eq_phasec_r.psi_eav0 = 0.0
    mp = int(S.n_m.mp)
    memo["uk_help"] = S.pol4.uk[:mp].copy()
    memo["vk_help"] = S.pol4.vk[:mp].copy()
    S.c_eq_phasec_r.um_help = S.pol4.um
    S.c_eq_phasec_r.vm_help = S.pol4.vm
    R["separ_coor"](S, st)
    if abs(float(S.cont13.delzmag)) >= 300.0:
        raise RuntimeError(f"|delzmag| >= 300 cm at tt={float(S.ge2.tt)} (DINA i_exit=1)")


def equil(S, st, R):
    """``equil_c`` dispatch on the phase."""
    from cedes.dmod import m0_init as m0
    from cedes.dmod import m3a_ptoke0 as m3a
    m0.equil_head(S)
    i_en2 = int(S.c_eq_state.i_en2)
    if int(S.c_eq_state.key_equil) in (2, 3):
        if i_en2 == 1:
            return m0.init_block(S, st, R)
        if m3a.ptoke0_step(S, st, R):
            m3a.crossing_step(S, st, R)
        return
    if float(S.ge2.tt) > float(S.c_eq_block1.time_end):
        raise NotImplementedError("tt > time_end (label 3323)")
    if i_en2 == 1:
        return m3a.crossing_step(S, st, R)
    return free_step(S, st, R)


def dina2(S, st, R, pf_voltages=None, tpl_target=0.0, tt_dw=0.0):
    """One ``dina2`` call (a_dina_standalone.f); returns ``put_dina_signals``."""
    from cedes.dmod import m0_init as m0
    c = S.c_ien_dina2
    c.i_en = int(c.i_en) + 1
    if int(c.i_init_done) == 0:
        m0.dina2_first_call(S, st)
    R["apply_pf_turns"](S, st)
    if int(c.i_en) > 2:
        R["get_contr_signals"](S, st, pf_voltages, tpl_target, tt_dw)
        S.c_curr_drive.k_cd = 0
        S.c_curr_drive.m_cd[: int(S.pf1.npf)] = 0
        S.c_force_vctrl.k_force_vctrl = 0
        S.c_force_vctrl.zref_force = 0.0
    if float(S.ge2.tt) > float(S.c_tt_kavin.tt_kavin_c):
        # libdina.base.so resets tay to tay_c around equil2 (not in a_dina.f)
        from cedes.dmod import m10_equil2 as m10
        S.ge2.tay = S.c_for002_kav.tay_c
        S.eq12.omega = 0.33
        m10.equil2(S, st, R)
        S.ge2.tay = S.c_for002_kav.tay_c
    else:
        S.eq12.omega = 1.0
        equil(S, st, R)
    from cedes.dmod import m3_ptoke1 as m3
    m3.lp_defer_end(S, st, force=True)
    m3.flush_ptoke1(S, st.memo)
    if float(S.ge2.tt) > float(S.ge2e.t_end) + float(S.ge2.tay):
        R["separ_coor"](S, st)
        R["separ_coor2"](S, st)
        R["get_gaps"](S, st)
        c.i_en3 = int(c.i_en3) + 1
    S.ge2.ntay = int(S.ge2.ntay) + 1
    S.ge2.tt = float(S.ge2.tt) + float(S.ge2.tay)
    R["apply_pf_turns"](S, st)
    return R["put_dina_signals"](S, st)


def registry(st, timer=None):
    """``{fortran_name: fn(S, st)}`` over every ported module."""
    from cedes.dmod import m0_init as m0
    from cedes.dmod import m1_diag as m1
    from cedes.dmod import m2_circuit as m2
    from cedes.dmod import m3_ptoke1 as m3
    from cedes.dmod import m3a_ptoke0 as m3a
    from cedes.dmod import m5_profiles as m5
    from cedes.dmod import m6_tpl_cal as m6
    from cedes.dmod import m7_dopp as m7d
    from cedes.dmod import m7_ec_cd as m7ec
    from cedes.dmod import m7_enit as m7e
    from cedes.dmod import m7_inputs as m7i
    from cedes.dmod import m7_nbi as m7n
    from cedes.dmod import m7_pellet as m7p
    from cedes.dmod import m7_zerod as m7z
    from cedes.dmod import m8_time_step as m8
    from cedes.dmod import m9_gaps as m9g

    memo = st.memo
    R = m0.registry({"v_sec": m1.v_sec})
    R.update({
        "shape_pfres": lambda S, st_: m2.shape_pfres(S, st_, memo.setdefault("shape_pfres", {})),
        "ptoke1": lambda S, st_: m3.ptoke1(S, st_, S.c_tab1.pptab, S.c_tab1.fptab),
        "ppx_pffx": lambda S, st_: m5.ppx_pffx(S),
        "ppx_pffx_corr2": lambda S, st_: m5.ppx_pffx_corr2(S),
        "ppx_pffx_save0": lambda S, st_: m5.ppx_pffx_save(S, 0, memo),
        "ppx_pffx_save1": lambda S, st_: m5.ppx_pffx_save(S, 1, memo),
        "map_ps": lambda S, st_: m5.map_ps(S, memo),
        "transf_b_tor": lambda S, st_: m5.transf_b_tor(S),
        "tpl_cal": m6.tpl_cal,
        "pp_calc": lambda S, st_: m5.pp_calc(S),
        "pff_calc": lambda S, st_: m5.pff_calc(S),
        "trian": lambda S, st_: m5.trian(S),
        "dfmax_calc": lambda S, st_: m5.dfmax_calc(S),
        "index_calc": lambda S, st_: m5.index_calc(S),
        "bta": lambda S, st_: m5.bta(S),
        "q_calc": lambda S, st_: m5.q_calc(S, memo),
        "pre_energy": m7i.pre_energy,
        "ech_power_calc": m7ec.ech_power_calc,
        "en_01": lambda S, st_: m7z.en_01(S, memo),
        "en_01_min": lambda S, st_: m7z.en_01_min(S),
        "into_impu": lambda S, st_: m7z.into_impu(S),
        "den_imp_bal": lambda S, st_: m7z.den_imp_bal(S),
        "den_imp_0d": lambda S, st_: m7z.den_imp_0d(S),
        "to_0d": lambda S, st_: m7z.to_0d(S),
        "en_loss": lambda S, st_: m7z.en_loss(S),
        "into_imp_kav": lambda S, st_: m7z.into_imp_kav(S),
        "dopp_00": lambda S, st_: m7z.dopp_00(S),
        "time_step_00": lambda S, st_: m7z.time_step_00(S),
        "imp_time_step": lambda S, st_: m7z.imp_time_step(S),
        "neut_time_step": lambda S, st_: m7z.neut_time_step(S),
        "enit_kav": m7e.enit_kav,
        "nbi_calc": m7n.nbi_calc,
        "pellet_calc": m7p.pellet_calc,
        "dopp_kav": m7d.dopp_kav,
                "kpl_out": m1.kpl_out,
        "time_out": m7i.time_out,
        "time_out_kav": m7i.time_out_kav,
        "pet_tab_wr": m7i.pet_tab_wr,
        "separ_coor": m9g.separ_coor,
        "separ_coor2": m9g.separ_coor2,
        "get_gaps": m9g.get_gaps,
        "time_gen": lambda S, st_: m2.time_gen(S),
        "time_step": lambda S, st_: m8.time_step(S),
        "gen": lambda S, st_: m2.gen(S),
    })
    for name in ("imp_neut_calc", "imp_neut_calc2", "ech_calc", "n_dd_read", "gamma_z_read",
                 "gamma_z2_read", "anom_e_read", "pow_emo", "zyb"):
        R[name] = getattr(m7i, name)
    R["dopp_in"] = lambda S, st_: m0.dopp_in(S, st_, R)
    for name in ("in_neut_0d", "in_imp_0d", "ptoke0", "ppx_pffx_tab", "lim_mesh", "ves_pind", "bc_state_dump", "eq_res_ps", "map_tor"):
        if hasattr(m3a, name):
            R.setdefault(name, getattr(m3a, name))
    # add.f write_data_in_time_kav_c returns on entry
    R["write_data_in_time_kav"] = getattr(m1, "write_data_in_time_kav", lambda S, st_=None: None)
    if timer is not None:
        R = {k: timer.wrap(k, v) for k, v in R.items()}
    return R
