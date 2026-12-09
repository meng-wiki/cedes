"""M7: energy balance, confinement times and time-trace output (dop_pet.f).

``dopp_kav`` is ``DOPP_kav`` (dop_pet.f:186) with ``DOPP_kav_c``
(dop_pet.f:201) and the include ``dop_vs_pfw_1.inc``. Its callees that
change COMMON are ported here as well: ``get_data_in_time`` (add.f:802),
``get_start_data`` (dop_pet.f:2089), ``s_calc`` (victor_imp_new1_H.f:2291),
``vic_turn`` (victor_imp_new1_H.f:479), ``write_data_in_time``
(write_plasma_W_imas.f:132), ``tri_filter`` (add.f:1805) and ``bp_gribov``
(bp_gribov_1.f:2). ``zrad`` and the ``out42``/``print`` and file writes only
produce diagnostics and are skipped.

Fortran ``save`` locals that persist between calls live in ``memo``
(``Static().memo``). Keys and their value before DINA's first call:

* ``dopp_kav.i_en`` 0, ``dopp_kav.vs_0`` 0.0, ``dopp_kav.gfus`` 0.0
* ``wdit.i_en`` 0, ``wdit.pvs3`` 0.0 (``write_data_in_time``)
* ``tri_filter.time/f9a/e1/f9af/v1/time1`` 0.0, ``tri_filter.i_en`` 0

Every other local of ``DOPP_kav_c`` is either assigned before use in each
call or never assigned at all; the latter read as 0 (static storage).
Arithmetic is done in ``np.float64`` so that DINA's divisions by zero and
powers of negative numbers give inf/NaN instead of Python exceptions.
"""
from __future__ import annotations

import numpy as np

from cedes.dmod import geom

F = np.float64

MEMO0 = {
    "dopp_kav.i_en": 0, "dopp_kav.vs_0": 0.0, "dopp_kav.gfus": 0.0,
    "wdit.i_en": 0, "wdit.pvs3": 0.0,
    "tri_filter.time": 0.0, "tri_filter.f9a": 0.0, "tri_filter.e1": 0.0,
    "tri_filter.f9af": 0.0, "tri_filter.v1": 0.0, "tri_filter.time1": 0.0,
    "tri_filter.i_en": 0,
}


def _m(memo, key):
    return memo.get(key, MEMO0[key])


# ------------------------------------------------------------------ helpers
def vic_turn(S):
    """``vic_turn`` (victor_imp_new1_H.f:479): every coil has one turn."""
    S.v_turn.pf_turns[:] = 1.0


def s_calc(S):
    """``s_calc`` (victor_imp_new1_H.f:2291): plasma surface from the boundary polygon."""
    m = int(S.n_m.m)
    uk, vk = S.pol4.uk, S.pol4.vk
    pi = F(S.ge1.pi)
    s = F(0.0)
    for j in range(1, m - 1):
        u1, u2, v1, v2 = F(uk[j]), F(uk[j - 1]), F(vk[j]), F(vk[j - 1])
        uc = 0.5 * (u1 + u2)
        dl = np.sqrt((u2 - u1) ** 2 + (v2 - v1) ** 2)
        s = s + 2 * pi * uc * dl
    S.vic_005.s_plasma = s


def get_data_in_time(S):
    """``get_data_in_time`` (add.f:802) -> (pne, tene, p_dop, p_tot, p_loss)."""
    q_ech = F(S.c_break5.q_ech_s)
    return (F(S.c_break1.n_e_s) * 10.0, F(S.c_break5.tay_ee_s), q_ech,
            F(S.c_br4.p_oh) * F(S.c_break4.v_p_s) + q_ech, F(S.c_imp_out2.qlos_imp))


def get_start_data(S):
    """``get_start_data`` (dop_pet.f:2089) -> (wdop, tene, wdh)."""
    return F(S.c_break5.q_ech_s), F(S.c_break5.tay_ee_s), F(S.c_br4.p_oh) * F(S.c_break4.v_p_s)


def tri_filter(S, memo):
    """``tri_filter`` (add.f:1805) applied to ``graf1.tri``: first-order filter, tau = 5 tay."""
    tt, tay = F(S.ge2.tt), F(S.ge2.tay)
    k = "tri_filter."
    if F(memo.get(k + "time", 0.0)) < tt - 0.5 * tay:
        memo[k + "e1"] = memo.get(k + "f9a", 0.0)
        memo[k + "v1"] = memo.get(k + "f9af", 0.0)
        memo[k + "time1"] = memo.get(k + "time", 0.0)
    memo[k + "time"] = tt
    memo[k + "f9a"] = F(S.graf1.tri)
    memo[k + "i_en"] = int(memo.get(k + "i_en", 0)) + 1
    if memo[k + "i_en"] == 1:
        memo[k + "e1"] = memo[k + "f9a"]
        memo[k + "f9af"] = memo[k + "e1"]
        memo[k + "v1"] = memo[k + "f9af"]
        memo[k + "time1"] = memo[k + "time"]
    taup = 5.0 * tay
    qqp = 0.5 * (memo[k + "time"] - F(memo[k + "time1"])) / taup
    f9af = (qqp * (memo[k + "f9a"] + F(memo[k + "e1"])) - (qqp - 1.0) * F(memo[k + "v1"])) / (qqp + 1.0)
    memo[k + "f9af"] = f9af
    S.graf1.tri = f9af


def bp_gribov(S):
    """``bp_gribov`` (bp_gribov_1.f:2): B_z [T] at (xleft, zmag) and (xright, zmag)."""
    e = S.eq1
    out = []
    for urr in (float(S.eq23.xleft), float(S.eq23.xright)):
        pdd = geom.boxd1(e.psi, e.x, e.y, float(e.dx), float(e.dy), urr, float(S.cont13.zmag))
        out.append(F(pdd[1]) / urr * 0.1)
    return out[0], out[1]


def write_data_in_time(S, memo, a):
    """``write_data_in_time`` (write_plasma_W_imas.f:132): fills ``maksim_03.wr/wr_imas``.

    ``a`` holds the dummy arguments by their Fortran names (``pf``/``zv`` are
    the 11 values pf1..pf11 / zv1..zv11). Side effects on COMMON:
    ``vic_018.r_lh_new``, ``graf1.tri`` (``tri_filter``), ``maksim_03``.
    Returns the updated dummy ``qtep``.
    """
    from cedes.dmod import m3_ptoke1 as m3
    m3.flush_ptoke1(S, memo)
    tpl_dir = F(S.c_interface1.tpl_dir)
    tpl = F(a["tpl"])
    tpl_imas = tpl * tpl_dir
    pf = [F(v) for v in a["pf"]]
    zv = [F(v) for v in a["zv"]]
    pf_imas = [v * tpl_dir for v in pf]
    zv_imas = [v * tpl_dir for v in zv]
    curr_vs2 = u_vs2 = pvs2 = F(0.0)
    curr_vs1_imas = F(a["curr_vs1"]) * tpl_dir
    curr_vs2_imas = curr_vs2 * tpl_dir
    u_vs1_imas = F(a["u_vs1"]) * tpl_dir
    u_vs2_imas = u_vs2 * tpl_dir
    uact = F(a["uact"])
    uact_imas = uact * tpl_dir

    memo["wdit.i_en"] = i_en = int(_m(memo, "wdit.i_en")) + 1

    p_hl = F(a["p_hl"])
    S.vic_018.r_lh_new = F(a["p_sep_tot"]) / p_hl

    tri_filter(S, memo)

    t = F(a["tt"]) / 1.0e3
    pcch = F(a["pcch"])
    coef_he = F(S.vic_012.palf) / pcch
    wdop = F(a["wdop"])
    qtep = F(a["qtep"])
    if wdop < 1.0e-5:
        qtep = F(0.0)
    pohm = F(S.c_br4.wdh)
    psi_ext = F(S.vic_psi_av.psiext_av) * tpl_dir
    psi_pf_imas = F(a["psi_pf"]) * tpl_dir
    psi_ax_imas = F(a["psi_ax"]) * tpl_dir
    emag = F(S.vic_psi_av.psipl_av) * tpl / 1000.0 / 2.0
    pl_inductance = 2.0 * emag / tpl ** 2
    v12 = S.vic_012
    w_be, w_w, w_ar, w_ne = F(v12.w_imp2), F(v12.w_imp3), F(v12.w_imp4), F(v12.w_imp5)

    curr_vs1, u_vs1 = F(a["curr_vs1"]), F(a["u_vs1"])
    curr_vs3, u_vs3 = F(a["curr_vs3"]), F(a["u_vs3"])
    pvs1 = curr_vs1 * u_vs1
    ptotal = pvs1 + pvs2
    for p_i, z_i in zip(pf, zv):
        ptotal = ptotal + p_i * z_i
    pvs3 = F(0.0) if i_en == 1 else F(_m(memo, "wdit.pvs3"))
    coef_t = 0.05 / (F(S.ge2.tay) * 1.0e-3)
    pvs3 = (pvs3 * coef_t + curr_vs3 * u_vs3) / (1.0 + coef_t)
    memo["wdit.pvs3"] = pvs3
    pvs3_rg = min(max(pvs3, 0.0), 5.0) if not np.isnan(pvs3) else pvs3
    p_rg = ptotal + pvs3_rg

    bz_left, bz_right = bp_gribov(S)

    dnb = np.asarray(a.get("dnb", np.zeros(24)), dtype=float) / 100.0

    ge7 = S.ge7
    rout, eu = F(ge7.rout), F(ge7.eu)
    vol, surf = F(S.v_surface.volume), F(S.v_surface.surface)
    tri = F(S.graf1.tri)
    tec, tqc = F(a["tec"]), F(a["tqc"])
    w_alfa, w_fusion = F(a["w_alfa"]), F(a["w_fusion"])
    gfus = F(a["gfus"])
    wtor, qc, w_imp = F(a["wtor"]), F(a["qc"]), F(a["w_imp"])
    p_sep_tot = F(a["p_sep_tot"])
    tene = F(a["tene"])
    r_lh_new = F(S.vic_018.r_lh_new)
    c = S
    gaps_nga1 = F(c.cont20.gaps[int(c.cont21.n_ga)])
    head = [
        t, None, rout / 100.0, eu / 100.0, F(a["eksk"]), tri, vol, surf, F(a["s_plasma"]),
        F(a["r_cur"]) / 100.0, F(a["z_cur"]) / 100.0, F(a["zvel"]), F(a["rmag"]) / 100.0,
        F(a["zmag"]) / 100.0, F(a["rsep"]) / 100.0, F(a["zsep"]) / 100.0, F(a["q_95"]),
        F(a["q_ax"]), F(a["uli"]), F(a["betpj"]),
    ]
    wr = S.maksim_03.wr
    wi = S.maksim_03.wr_imas
    with np.errstate(all="ignore"):
        w = [None] * 106
        w[1:21] = head
        w[2] = tpl_imas / 1000.0
        w[21:35] = [pcch, F(a["gamma"]), F(v12.pion), tec / 1000.0, F(a["te_ax"]) / tec, tqc / 1000.0,
                    F(a["tq_ax"]) / tqc, F(a["zeff_a"]), uact_imas, F(a["vs"]), F(a["c_e_old"]),
                    psi_ext, psi_pf_imas, psi_ax_imas]
        w[35:46] = pf_imas
        w[46:57] = zv_imas
        w[57:63] = [curr_vs1_imas, curr_vs2_imas, curr_vs3, u_vs1_imas, u_vs2_imas, u_vs3]
        w[63:76] = [ptotal, p_rg, pohm, wdop, w_alfa, w_fusion, gfus, qtep, wdop + w_alfa + pohm,
                    p_hl, r_lh_new, emag, pl_inductance]
        w[76] = F(S.en28.wen2) / 1000.0
        w[77] = -(uact + 1.0e-8) / w[2]
        w[78] = w[75] / w[77] * 1.0e6
        w[79:84] = [coef_he, F(S.vic_imp1.coef_imp1), F(S.vic_imp2.coef_imp2), F(S.vic_imp3.coef_imp3),
                    F(S.vic_imp4.coef_imp4)]
        w[84:94] = [wtor, qc, w_be, w_w, w_ar, w_ne, w_imp, w_imp + wtor + qc, p_sep_tot, tene / 1000.0]
        w[94:106] = [F(S.c_ramp2.rsep2) / 100.0, F(S.c_ramp2.zsep2) / 100.0, gaps_nga1 / 100.0,
                     F(S.vic_008.rsep2_r) / 100.0, F(S.vic_008.zsep2_r) / 100.0, bz_left, bz_right,
                     F(a["dist_min_xx"]) / 100.0, F(a["rdist_min_xx"]) / 100.0,
                     F(a["zdist_min_xx"]) / 100.0, F(S.c_grib2.dist2) / 100.0, F(S.c_grib2.dist1) / 100.0]
        wr[:105] = w[1:106]

        v = list(w)
        v[2] = tpl_imas * 1000.0
        v[21] = pcch * 1.0e19
        v[23] = F(v12.pion) * 1.0e19
        v[24] = tec
        v[26] = tqc
        v[35:46] = [p * 1.0e3 for p in pf_imas]
        v[46:57] = [z * 1.0e3 for z in zv_imas]
        v[57:63] = [x * 1.0e3 for x in (curr_vs1_imas, curr_vs2_imas, curr_vs3, u_vs1_imas, u_vs2_imas, u_vs3)]
        v[63:69] = [x * 1.0e6 for x in (ptotal, p_rg, pohm, wdop, w_alfa, w_fusion)]
        v[69] = gfus * (1.0e6 / 3.6e3)
        v[71] = (wdop + w_alfa + pohm) * 1.0e6
        v[72] = p_hl * 1.0e6
        v[74] = emag * 1.0e6
        v[76] = F(S.en28.wen2) * 1000.0
        v[77] = v[29] / v[2]
        v[78] = v[75] / v[77]
        v[84:93] = [x * 1.0e6 for x in (wtor, qc, w_be, w_w, w_ar, w_ne, w_imp, w_imp + wtor + qc, p_sep_tot)]
        wi[:105] = v[1:106]
        wi[105:129] = dnb
    if F(S.ge2.tt) > F(S.c_imas_t_end2.t_end2):
        wi[2:34] = 0.0
        wi[64:150] = 0.0
    a["dnb"] = dnb
    return qtep


# ------------------------------------------------------------------ dopp_kav
def dopp_kav(S, st):
    """``DOPP_kav`` / ``DOPP_kav_c`` (dop_pet.f:186/201): one energy-balance diagnostic step.

    Writes ``c_br4.wdh``, ``c_ener1.tene_e``, ``c_ener5.tene/ptot_dop``,
    ``c_ktm_2.vs_res``, ``en12.talfa``, ``en13.pot``, ``en25.zhib/teoh``,
    ``en28.wen1/wen2``, ``ge8.pcch``, ``maksim_01.tqc``, ``vic_012.pion``,
    ``vic_005.s_plasma``, ``vic_scen_data.vs_start``, ``dfm12.betj`` (clipped at
    5), ``dfm2.dm0(1)`` (when ~0), ``igr``/``ng_igr`` and, through
    ``write_data_in_time``, ``maksim_03``, ``graf1.tri``, ``vic_018``.
    """
    memo = st.memo
    with np.errstate(all="ignore"):
        _dopp_kav(S, memo)


def _dopp_kav(S, memo):
    n = int(S.n_m.n)
    pi = F(S.ge1.pi)
    ntay, tay, tt = int(S.ge2.ntay), F(S.ge2.tay), F(S.ge2.tt)
    tpl = F(S.ge1e.tpl)
    eu, rs, eksk = F(S.ge7.eu), F(S.ge7.rout), F(S.ge7.elong)
    bt = F(S.dfm7.bt0)
    q = S.dfm4.q
    qn = F(q[n - 1])
    en33 = S.en33
    anom_e = F(en33.anom_e)
    key_t11 = int(en33.key_t11)
    k_ener = int(S.keys4.k_ener)

    memo["dopp_kav.i_en"] = i_en = int(_m(memo, "dopp_kav.i_en")) + 1
    if i_en == 1:
        S.vic_005.s_plasma = 1.0e4
        rmag0 = F(S.cont13e.rmag)
        S.eq23.xleft = rmag0 - 0.5 * eu
        S.eq23.xright = rmag0 + 0.5 * eu
        vic_turn(S)

    pne, te0, tq0 = S.en1.pne, S.en2.te0, S.en2.tq0
    pd0, pt0, ph0 = S.en1.pd0, S.en1.pt0, S.en1.ph0
    vg, ug = S.en10.vg, S.en10.ug
    vi, ha = S.mid2.vi, S.ge3.ha
    vn = S.en6.vn
    ken2 = F(S.en11.ken2)

    wdre = wdrq = F(0.0)
    for i in range(1, n):
        wdre = wdre + ken2 * (F(pne[i]) * te0[i] - pne[i - 1] * te0[i - 1]) * vg[i]
        wdrq = wdrq + ken2 * (F(pne[i]) * tq0[i] - pne[i - 1] * tq0[i - 1]) * vg[i]
    wdr = 2.5 * F(ug[n - 1])
    wdre = wdre + wdr * 0.5 * (te0[n - 2] + te0[n - 1])
    wdrq = wdre + wdr * 0.5 * (tq0[n - 2] + tq0[n - 1])

    welt = 2.0 * pi * S.en2.we0[n - 1] / vn[n - 1] * vi[n - 1]
    wiot = 2.0 * pi * S.en2.wq0[n - 1] / vn[n - 1] * vi[n - 1]
    welp = 2.0 * pi * wdre / vn[n - 1] * vi[n - 1]
    wiop = 2.0 * pi * wdrq / vn[n - 1] * vi[n - 1]
    wel = welt + welp
    wio = wiot + wiop

    qce, qae, qaq = S.en21.qce, S.en17.qae, S.en17.qaq
    qpe, qpq, qtor, qdh = S.en16.qpe, S.en16.qpq, S.en16.qtor, S.en16.qdh
    qpr = S.ge6.qpr
    qde0, qdq0, qnet = S.en14.qde0, S.en14.qdq0, S.en15.qnet
    qe0, qq0 = S.en9.qe0, S.en9.qq0
    z = F(0.0)
    wen2 = wen_e = wen_i = qen2 = z
    wae = waq = wpe = wpq = wtor = wdh = wde = wdq = wnet = z
    ppch = pion = tec = tqc = qc = prim = vv = z
    for i in range(1, n):
        dqd = pi * vi[i] * ha[i]
        if i == n - 1:
            dqd = pi * vi[i] * ha[i] * 0.5
        qc = qc + dqd * 2.0 * qce[i]
        wae = wae + dqd * 2.0 * qae[i]
        waq = waq + dqd * 2.0 * qaq[i]
        wpe = wpe + dqd * 2.0 * qpe[i]
        wpq = wpq + dqd * 2.0 * qpq[i]
        wtor = wtor + dqd * 2.0 * qtor[i]
        prim = prim + dqd * 2.0 * qpr[i]
        wdh = wdh + dqd * 2.0 * qdh[i]
        wde = wde + dqd * 2.0 * qde0[i]
        wdq = wdq + dqd * 2.0 * qdq0[i]
        wnet = wnet + dqd * 2.0 * qnet[i]
        pm = 1.5 * 0.5 * (pne[i] + pne[i - 1])
        wen2 = wen2 + dqd * (te0[i] + tq0[i] + te0[i - 1] + tq0[i - 1]) * pm
        wen_e = wen_e + dqd * (te0[i] + te0[i - 1]) * pm
        wen_i = wen_i + dqd * (tq0[i] + tq0[i - 1]) * pm
        qen2 = qen2 + 1.0 * dqd * 2 * (qe0[i] + qq0[i])
        tqc = tqc + pi * (tq0[i] + tq0[i - 1]) * vi[i] * ha[i]
        tec = tec + pi * (te0[i] + te0[i - 1]) * vi[i] * ha[i]
        ppch = ppch + pi * (pne[i] + pne[i - 1]) * vi[i] * ha[i]
        pion = pion + dqd * (pd0[i] + pd0[i - 1] + pt0[i] + pt0[i - 1] + ph0[i] + ph0[i - 1])
        vv = vv + vi[i] * ha[i]
    vv = 2.0 * pi * vv
    pion = pion / vv
    tqc = tqc / vv
    tec = tec / vv
    pcch = ppch / vv
    pnor = 6.25e8
    wnet = wnet / pnor
    wen2 = wen2 / pnor * 0.1e-3
    wen_e = wen_e / pnor
    wen_i = wen_i / pnor
    qen2 = qen2 / pnor
    wae, qc, waq, wpe, wpq = wae / pnor, qc / pnor, waq / pnor, wpe / pnor, wpq / pnor
    wtor, wdh, prim = wtor / pnor, wdh / pnor, prim / pnor
    wde, wdq = wde / pnor, wdq / pnor

    ptot = wae + waq + wde + wdq + wpe + wpq
    ptot = ptot + abs(wdh)
    if abs(ptot) < 1.0e-5:
        ptot = F(1.0e-5)
    wel, wio, welt, wiot = wel / pnor, wio / pnor, welt / pnor, wiot / pnor

    if k_ener == 1:
        S.en28.wen1 = wen2

    # first set of scalings (dop_pet.f:656-761): only tepr and teoh survive
    pot = F(0.5 * (2.0 + 3.0))
    S.en13.pot = pot
    duh2 = 0.001 ** 0.85 * 0.01 ** 1.2 * 0.01 ** 0.3 * 0.1 ** 0.1 * 0.1 ** 0.2 * 1.0e3
    if int(S.c_tau_scaling_mode.k_tau_scaling_mode) == 1:
        duh2_new = 0.001 ** 0.53 * 0.01 ** 2.66 * 0.1 ** 0.65 * 0.1 ** 1.05 * 1.0e3
        alfa2 = 0.066 * duh2_new * tpl ** 0.53 * rs ** 2.66 * eksk ** 0.78 * pcch ** 0.65 * bt ** 1.05
    else:
        alfa2 = (0.048 * duh2 * tpl ** 0.85 * rs ** 1.2 * eu ** 0.3 * eksk ** 0.5 * pcch ** 0.1
                 * bt ** 0.2 * pot ** 0.5)
    teit_l = alfa2 / np.sqrt(ptot)
    teoh = 7.0e-6 * pcch * rs * rs * eu * qn
    tepr = teit_l
    if tepr > teoh:
        tepr = teoh
    if ntay < 1:
        tepr = teoh

    # second set (dop_pet.f:790-1071)
    wtp = wel + wio
    tene = wen2 / (welt + wiot + 1.0e-8)
    tene_e = wen_e / (welt + 1.0e-8)
    tene_i = wen_i / (wiot + 1.0e-8)
    talfa = 0.2 * tene

    duh1 = 0.001 ** 0.85 * 0.01 ** 0.85 * 0.01 ** 0.3 * 0.1 ** 0.1 * 0.1 ** 0.3 * 1.0e3
    alfa1 = 0.067 * duh1 * tpl ** 0.85 * rs ** 0.85 * eu ** 0.3 * eksk ** 0.25 * pcch ** 0.1 * bt ** 0.3 * pot ** 0.5
    alfa1 = alfa1 / anom_e
    teka = alfa1 ** 2 / wen2
    alfa2 = 0.048 * duh2 * tpl ** 0.85 * rs ** 1.2 * eu ** 0.3 * eksk ** 0.5 * pcch ** 0.1 * bt ** 0.2 * pot ** 0.5
    alfa2 = alfa2 / anom_e
    teit = alfa2 / np.sqrt(ptot)
    duh4 = 0.001 * 0.01 ** 1.75 * 0.01 ** (-0.37) * 1.0e3
    alfa4 = 0.037 * duh4 * tpl * rs ** 1.75 * eu ** (-0.37) * eksk ** 0.5 * (pot / 1.5) ** 0.5
    alfa4 = alfa4 / anom_e
    tego = alfa4 ** 2 / wen2
    epi = eu / rs
    delta = np.sqrt(2.0 * epi / (1.0 + epi))
    telg = (0.21 * (tpl * 1.0e-3) ** (4.0 / 5.0) * (pcch * 0.1 / (wen2 * 1.0e-3)) ** (3.0 / 5.0)
            * qn ** (2.0 / 5.0) * (rs * 1.0e-2) * (eu * 1.0e-2) ** (6.0 / 5.0) * eksk ** (7.0 / 5.0)
            / (delta ** (8.0 / 5.0) * (1.0 + epi) ** (4.0 / 5.0) * (1.0 + eksk ** 2) ** (4.0 / 5.0)))
    telg = telg / anom_e
    telg = telg ** (1.0 / (1.0 - 3.0 / 5.0)) * 1.0e3
    te11 = 3.5e-5 * (eu / rs) ** 0.25 * qn * pcch * rs ** 3 / np.sqrt(tec)
    te11 = te11 / anom_e

    teit_97 = (0.073 * (tpl * 1.0e-3) ** 0.9 * (rs * 1.0e-2) ** 1.84 * (eu * 1.0e-2) ** 0.19
               * (pcch * 0.1) ** 0.4 * (bt * 0.1) ** 0.2 * eksk ** 0.92 * pot ** 0.2 / (wen2 * 1.0e-3) ** 0.66)
    teit_97 = teit_97 / anom_e
    teit_97 = teit_97 ** (1.0 / (1.0 - 0.66)) * 1.0e3
    teit_95 = (0.023 * (tpl * 1.0e-3) ** 0.96 * (rs * 1.0e-2) ** 1.89 * (eu * 1.0e-2) ** (-0.06)
               * pcch ** 0.4 * (bt * 0.1) ** 0.03 * eksk ** 0.64 * pot ** 0.2 / (wen2 * 1.0e-3) ** 0.73)
    teit_95 = teit_95 / anom_e
    teit_95 = teit_95 ** (1.0 / (1.0 - 0.73)) * 1.0e3
    te_sup = (0.019 * (tpl * 1.0e-3) ** 0.96 * (rs * 1.0e-2) ** 1.82 * pcch ** 0.43 * (bt * 0.1) ** 0.2
              / (wen2 * 1.0e-3) ** 0.75)
    te_sup = te_sup / anom_e
    te_sup = te_sup ** (1.0 / (1.0 - 0.75)) * 1.0e3
    teoh = 70.0 * (pcch * 0.1) * (rs * 1.0e-2) ** 2 * (eu * 1.0e-2) * qn
    teoh = teoh / anom_e
    te_shim = 70.0 * (eu * 1.0e-2) * (rs * 1.0e-2) * (bt * 0.1) * np.sqrt(pot * eksk / 2.0)
    te_shim = te_shim / anom_e
    zeff2 = F(S.ge6.zeff[1])
    geo = rs * 0.01 * (eu * 0.01) ** 2 * eksk
    rlwcst = 0.012 * (tpl * 1.0e-3) * geo ** 0.5 / zeff2 ** 0.5
    te_rlw = (2.6e-2 * pcch ** 0.75 * zeff2 ** 0.25 * (bt * 0.1) ** 0.5 * (tpl * 1.0e-3) ** 0.5
              * geo ** (11.0 / 12.0) / ptot + rlwcst)
    te_rlw = te_rlw * 1.0e3
    te_rlw = te_rlw / anom_e
    teit_98 = (0.0562 * (tpl * 1.0e-3) ** 0.93 * (bt * 0.1) ** 0.15 * pcch ** 0.41 * pot ** 0.19
               * (rs * 1.0e-2) ** 1.97 * (eu / rs) ** 0.58 * eksk ** 0.78 / ptot ** 0.69 * 1.0e3)
    teit_98 = teit_98 / anom_e
    S.en25.tego = teoh

    sel = {0: te_rlw, 2: te_rlw, 3: te_rlw, 4: te11, 5: telg, 6: teit, 7: te_sup, 8: te_shim,
           9: teka, 10: tego, 11: teit_95, 12: teit_97, 13: teit_98, 14: teoh}
    if key_t11 in sel:
        tepr = sel[key_t11]
    if ntay < 3:
        tepr = teoh
    if tepr <= 1:
        tepr = F(1.0)
    if tene_e <= 0.0:
        tene_e = tepr
    if tene <= 0.0:
        tene = tepr
    if tepr > 1.0e5:
        tepr = F(1.0e5)
    if tene_e > tepr:
        tene_e = tepr
    zhib = F(S.en25.zhib)
    if zhib > 100.0:
        zhib = F(100.0)
    zhib0 = zhib
    if ntay > 1 and k_ener == 1 and key_t11 != 1:
        zhib = zhib * (0.5 + 0.5 * tene_e / tepr)
        zhib = 0.5 * (zhib0 + zhib)
    S.en25.zhib = zhib
    if ntay <= 3:
        tene_e = tepr
        tene_i = tepr
        tene = tepr
    S.en12.talfa = talfa

    qtep = (wnet + wae + waq) / (wde + wdq + 1.0e-5)
    vs_res = F(S.c_ktm_2.vs_res) + F(S.vic_1.uact) * tay * 1.0e-3
    S.c_ktm_2.vs_res = vs_res
    vs = vs_res
    S.vic_scen_data.vs_start = vs

    S.igr.igr = 1
    S.igr.tgr[0] = tt
    if abs(S.dfm2.dm0[0]) <= 1.0e-5:
        S.dfm2.dm0[0] = F(S.fluxc14.vs_tot) * 1.0e5

    pcch, tene, wdop, _p_sum, _p_loss = get_data_in_time(S)
    wdop, tene, wdh_new = get_start_data(S)
    S.c_br4.wdh = wdh_new
    wde, wdq = wdop, F(0.0)
    tene = tene * 1.0e3
    psi_pf = F(S.fluxc14.vs_pf)
    zeff_a = F(S.ge6.zeff[0])
    vs = vs_res
    if int(S.c_data_in_time2.i_c_data1) == 1:
        wen2 = F(0.0)

    S.ge8.pcch = pcch
    S.maksim_01.tqc = tqc
    S.vic_012.pion = pion
    S.c_ener1.tene_e = tene_e
    S.c_ener5.tene = tene
    S.c_ener5.ptot_dop = ptot
    S.en28.wen2 = wen2

    _dop_vs_pfw_1(S, memo, locals())


def _dop_vs_pfw_1(S, memo, L):
    """``dop_vs_pfw_1.inc``: time-trace column ``ygr(:,1)`` and ``write_data_in_time``."""
    pi, n, ntay, tay, tt, tpl = L["pi"], L["n"], L["ntay"], L["tay"], L["tt"], L["tpl"]
    eu, eksk = L["eu"], L["eksk"]
    if S.dfm12.betj > 5.0:
        S.dfm12.betj = 5.0
    betpj = F(S.dfm12.betj)
    rmag, zmag = F(S.cont13e.rmag), F(S.cont13.zmag)
    pcch, tqc, pion = F(S.ge8.pcch), F(S.maksim_01.tqc), F(S.vic_012.pion)
    wde, wdq, wae, waq, wnet = L["wde"], L["wdq"], L["wae"], L["waq"], L["wnet"]
    vs, tene = L["vs"], L["tene"]
    pf_turns = S.v_turn.pf_turns
    pf, vch = S.pf1.pf, S.cont1.vchopper
    zvc, u_kd = S.vic_satur.zvconverter, S.vic_kavin.u_kd
    npf = int(S.pf1.npf)
    pd0 = S.en1.pd0

    y = np.zeros(178)
    y[0] = tpl / 1.0e3
    y[1] = betpj
    y[2] = eu
    y[3] = S.dfm15.uli
    y[4] = rmag
    y[5] = zmag
    y[6] = S.c_br4.wdh
    y[7] = eksk
    y[8] = pcch / 10.0
    gamma = (pcch / 10.0) * pi * eu ** 2 * 1.0e-4 / (tpl / 1.0e3)
    y[9] = gamma
    y[12] = L["tec"]
    y[13] = tqc
    y[14] = S.en2.te0[0]
    y[15] = S.en2.tq0[0]
    wdop = wde + wdq
    y[16] = wdop
    y[17] = S.halo5.q_95
    y[18] = S.dfm4.q[1]
    y[19] = vs
    y[20] = tene
    y[21] = S.eq15.zsep
    ce_0 = 0.25
    c_ip = 0.1 * 4 * pi * rmag * 1.0e-2 * tpl * 1.0e-3
    if ntay == int(S.keys5.next):
        memo["dopp_kav.vs_0"] = ce_0 * c_ip
    vs_0 = F(_m(memo, "dopp_kav.vs_0"))
    c_e_old = (vs_0 + vs) / c_ip
    c_e_new = vs / c_ip
    y[22] = pion
    y[38] = pd0[n - 1]
    y[39] = pd0[0] / pd0[n - 1]
    for i in range(12):
        y[50 + 2 * i] = pf[i] / 1.0e3
        y[51 + 2 * i] = vch[i]
        y[74 + i] = zvc[i] * pf_turns[i]
        y[98 + i] = u_kd[i]
    y[110] = S.eq15.rsep
    y[111] = L["teit_95"]
    y[112] = L["teit_98"]
    y[114] = eksk
    y[138] = L["qc"]
    y[139] = L["wtor"]
    y[142] = wae + waq
    s_calc(S)
    s_plasma = F(S.vic_005.s_plasma)
    y[143] = s_plasma / 1.0e4
    y[144] = L["qtep"]
    w_fusion = wnet + wae + waq
    gfus = F(_m(memo, "dopp_kav.gfus"))
    if ntay <= 2:
        gfus = F(0.0)
    if ntay > 2:
        gfus = gfus + w_fusion * tay * 1.0e-3 / 3600.0
    memo["dopp_kav.gfus"] = gfus
    y[145] = w_fusion
    y[10] = w_fusion
    p_sum = wae + waq + wdop
    y[146] = p_sum
    p_hl = 0.082 / 2.5 * (pcch / 10.0) ** 0.73 * 5.3 ** 0.74 * (s_plasma / 1.0e4) ** 0.98
    y[147] = p_hl
    pmag_out_1 = F(S.dfm2.dm0[0]) * 1.0e-5
    S.igr.ygr[:178, 0] = y
    S.ng_igr.ng = 178

    curr_vs3 = pf[11] / 4.0
    u_vs3 = u_kd[11] * 4.0 * 1.0e-3
    curr_vs1 = -pf[6] / pf_turns[6] - pf[7] / pf_turns[7] + pf[8] / pf_turns[8] + pf[9] / pf_turns[9]
    u_vs1 = -u_kd[6] * pf_turns[6] * 1.0e-3

    vrz = S.vic_rz_cur
    a = dict(
        tt=tt, tpl=tpl, betpj=betpj, uli=S.dfm15.uli, r_cur=vrz.r_cur, z_cur=vrz.z_cur,
        eksk=eksk, pcch=pcch, zeff_a=L["zeff_a"], tec=L["tec"], te_ax=S.en2.te0[0], tqc=tqc,
        tq_ax=S.en2.tq0[0], tene=tene, zsep=S.eq15.zsep, rsep=S.eq15.rsep, c_e_old=c_e_old,
        rmag=rmag, gamma=gamma, vs=vs, q_95=S.halo5.q_95, q_ax=S.dfm4.q[1], zvel=F(S.cont13.zvel) * 10.0,
        psi_pf=L["psi_pf"], psi_ax=pmag_out_1, uact=S.vic_1.uact,
        pf=[pf[i] / pf_turns[i] for i in range(11)],
        zv=[zvc[i] * pf_turns[i] * 1.0e-3 for i in range(11)],
        u_vs1=u_vs1, u_vs3=u_vs3, curr_vs1=curr_vs1, curr_vs3=curr_vs3,
        wdop=wdop, qtep=L["qtep"], w_fusion=w_fusion, w_alfa=wae + waq, s_plasma=s_plasma / 1.0e4,
        p_hl=p_hl, zmag=zmag, wtor=L["wtor"], qc=L["qc"], w_imp=0.0, gfus=gfus, p_sep_tot=0.0,
        dist_min_xx=0.0, rdist_min_xx=0.0, zdist_min_xx=0.0,
    )
    write_data_in_time(S, memo, a)
