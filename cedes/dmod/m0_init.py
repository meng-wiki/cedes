"""M0: grid / machine initialisation and the vacuum-phase step.

Fortran sources:
* ``dina2`` (python/core/a_dina_standalone.f 9-286) with ``get_contr_signals``
  (366-381), ``put_dina_signals`` (293-358) and ``dina_apply_pf_turns``
  (python/core/dina_standalone_init.f 901-914);
* ``equil_c`` (src/scenario/n_matlab_kav.f 31-705): head 228-254, init block
  261-422 (``i_en2 == 1``) and the vacuum branch 437-705 (``tt <= tt_end``,
  ``i_imp == 0``);
* the routines of the init block that no other module ports: ``anglep_kav``,
  ``angl_p``, ``ONE2``, ``cur_prof``, ``pl_bound`` (ndop1_new2_400.f),
  ``tok_new`` (camloop.f 608), ``cam_t`` (camlxt.f 1), ``loopflux`` /
  ``probefield`` (zcam_d3d.f 1-118), ``vic_read_gaps`` (victor_imp_new1_H.f
  1014) and ``DOPP_in`` (dop_pet.f 1-182; its ``write_data_in_time`` is
  ``m7_dopp``'s, through ``R``).
  ``cur_prof_data``, ``tcam_corr`` (add.f 198, 209) and ``write_fc``
  (sh_d3d.f 2035) return at once in DINA and are no-ops here.

The init block reads no input file itself: everything it consumes was put in
COMMON by ``dina_standalone_init`` (dina_data.dat, scr_data.dat, *_mat.flat).

``R`` is a registry ``{fortran_name: callable(S, st)}`` (see
:func:`registry`); routines owned by other modules are only reached through
it. ``st`` is ``cedes.dmod.static.Static``: big blocks (``ves3``) and DINA's
``save`` locals in ``st.memo``:

* ``equil_c.vol`` (0.0): running volume of the ``vi`` loop of the init block;
* ``dopp_in`` ``{"i_en": 0, "tqc": 0.0}``: call counter of ``DOPP_in_c`` and the
  wrapper local ``tqc`` it fills;
* ``write_data_in_time`` / ``tri_filter`` locals: keys of ``m7_dopp.MEMO0``.

``equil_c`` dummy arguments ``i_gen`` and ``n_pas`` are never-assigned
locals of the wrapper ``equil()``, i.e. 0: ``inv_gen``/``gen`` are taken and
``tcam_corr`` is not. ``i_flat_ext`` is set to 0 just before its test, so
``flat_ext``/``avr``/``movem`` never run.
"""
from __future__ import annotations

import math

import numpy as np


def _memo(st, name, init):
    m = st.memo.setdefault(name, {})
    for k, v in init.items():
        m.setdefault(k, v)
    return m


# ------------------------------------------------------------------ dina2 I/O
def apply_pf_turns(S, st=None):
    """``dina_apply_pf_turns``: copy the ``pf_turns.dat`` cache into ``/v_turn/``."""
    c = S.c_pf_turns_cache
    n = int(c.n_pf_cache)
    if n > 0:
        S.v_turn.pf_turns[:n] = c.pf_turns_cache[:n]


def get_contr_signals(S, vchopper_V, tpl_target=0.0, tt_dw=0.0):
    """``get_contr_signals``: controller voltages [V per turn, IMAS sign] -> ``vchopper``.

    ``tpl_target`` and ``tt_dw`` are accepted and ignored, as in DINA.
    """
    npf = int(S.pf1.npf)
    v = np.asarray(vchopper_V, dtype=float)[:npf]
    S.cont1.vchopper[:npf] = float(S.c_interface1.tpl_dir) * v / S.v_turn.pf_turns[:npf]


def put_dina_signals(S, st=None):
    """``put_dina_signals``: the ``c_output1``/``c_output2`` values of ``dina2`` (SI, IMAS sign).

    Side effect as in DINA: ``n_ga`` 0 becomes 6, ``n_gaps = n_ga``.
    ``klim`` is a never-assigned local there, i.e. 0.
    """
    tpl_dir = float(S.c_interface1.tpl_dir)
    if int(S.cont21.n_ga) == 0:
        S.cont21.n_ga = 6
    S.cont20.n_gaps = int(S.cont21.n_ga)
    ng = int(S.cont20.n_gaps)
    npf = int(S.pf1.npf)
    ncam = int(S.ves2.ncam)
    return {
        "z_cur": S.vic_rz_cur.z_cur * 1.0e-2,
        "zvel": S.cont13.zmag * 1.0e-2,
        "elong": float(S.ge7.elong),
        "tpl": tpl_dir * S.ge1e.tpl * 1.0e3,
        "klim": 0,
        "xleft": S.eq23.xleft * 1.0e-2,
        "xright": S.eq23.xright * 1.0e-2,
        "rsep": S.eq15.rsep * 1.0e-2,
        "tt": float(S.ge2.tt),
        "zsep": float(S.eq15.zsep),
        "npf": npf,
        "n_gaps": ng,
        "ntay": int(S.ge2.ntay),
        "ncam": ncam,
        "i_wr": int(S.v_wr.i_wr),
        "gaps": S.cont20.gaps[:ng] * 1.0e-2,
        "pf": tpl_dir * 1.0e3 * S.pf1.pf[:npf] / S.v_turn.pf_turns[:npf],
        "tcam": tpl_dir * 1.0e3 * S.ves1.tcam[:ncam],
    }


def vic_read_gaps(S, st=None):
    """``vic_read_gaps``: gap points from ``/c_gaps_data_ramp/`` (dina_data.dat)."""
    c = S.c_gaps_data_ramp
    n = int(c.n_ga_c)
    S.cont21.n_ga = n
    S.cont20.x_gaps[:n] = c.x_gaps_c[:n]
    S.cont20.y_gaps[:n] = c.y_gaps_c[:n]


def dina2_first_call(S, st=None):
    """``dina2`` lines 73-91 (``i_init_done == 0``)."""
    c = S.c_ien_dina2
    c.i_init_done = 1
    S.c_imas_is.ih_imas = 0
    cd = S.c_curr_drive
    cd.k_cd = 0
    cd.m_cd[:] = 0
    cd.pf_cd[:] = 0.0
    S.c_force_vctrl.k_force_vctrl = 0
    S.c_force_vctrl.zref_force = 0.0
    if float(S.ge2.tt) <= 0.0:
        S.ves1.tcam[: int(S.ves2.ncam)] = 0.0
    vic_read_gaps(S)


def dina2(S, st, R, vchopper_V=None, tpl_target=0.0, tt_dw=0.0, k_cd=0, k_force_vctrl=0, zref_force_m=0.0):
    """One ``dina2`` call while ``tt <= tt_kavin`` (``omega = 1``, ``equil``).

    ``vchopper_V``, ``tpl_target``, ``tt_dw``, ``k_cd``, ``k_force_vctrl`` and
    ``zref_force_m`` are ``c_input2(1:npf)`` and ``c_input1(1..5)``; they are
    read only from the third call on (``i_en > 2``). Returns
    :func:`put_dina_signals`.
    """
    c = S.c_ien_dina2
    c.i_en = int(c.i_en) + 1
    if int(c.i_init_done) == 0:
        dina2_first_call(S, st)
    apply_pf_turns(S)
    if int(c.i_en) > 2:
        get_contr_signals(S, vchopper_V, tpl_target, tt_dw)
        cd = S.c_curr_drive
        cd.k_cd = int(k_cd)
        if int(k_cd) == 1:
            raise NotImplementedError("coil current drive (k_cd=1) is not used in the 15 MA case")
        cd.m_cd[: int(S.pf1.npf)] = 0
        S.c_force_vctrl.k_force_vctrl = int(k_force_vctrl)
        S.c_force_vctrl.zref_force = float(zref_force_m) * 100.0
    if float(S.ge2.tt) > float(S.c_tt_kavin.tt_kavin_c):
        raise NotImplementedError("equil2 phase (tt > tt_kavin)")
    S.eq12.omega = 1.0
    R["equil"](S, st)
    if float(S.ge2.tt) > float(S.ge2e.t_end) + float(S.ge2.tay):
        raise NotImplementedError("post-crossing separ_coor/get_gaps (tt > t_end + tay)")
    S.ge2.ntay = int(S.ge2.ntay) + 1
    S.ge2.tt = float(S.ge2.tt) + float(S.ge2.tay)
    apply_pf_turns(S)
    return put_dina_signals(S)


# ------------------------------------------------------------- equil_c parts
def equil_head(S):
    """``equil_c`` 228-254: phase counter; the first call selects ``key_equil = 3``."""
    S.c_eq_state.i_en2 = int(S.c_eq_state.i_en2) + 1
    if int(S.c_eq_state.i_en2) == 1:
        S.c_eq_state.key_equil = 3
        S.c_imas_t_end2.t_end2 = 1.0e10


def equil_early(S, st, R):
    """``equil_c`` up to the vacuum branch: head, then init block or vacuum step."""
    equil_head(S)
    return equil_body(S, st, R)


def equil_body(S, st, R):
    """``equil_c`` 261-705 after the head: init block (``i_en2 == 1``) or vacuum step."""
    i_en2 = int(S.c_eq_state.i_en2)
    key_equil = int(S.c_eq_state.key_equil)
    if key_equil not in (2, 3):
        raise NotImplementedError("free-boundary phase (key_equil not 2/3)")
    if i_en2 == 1:
        return init_block(S, st, R)
    if float(S.ge2.tt) <= float(S.c_eq_block1.tt_end) and int(S.c_eq_phasec_i.i_imp) == 0:
        return vacuum_step(S, st, R)
    raise NotImplementedError("ptoke0 ramp phase (tt > tt_end or i_imp != 0)")


def phase_times(S):
    """``equil_c`` 265-322: constants, phase times (``/c_eq_block1/``) and ``tpl_imp``."""
    S.c_data_in_time2.i_c_data = 1
    S.c_data_in_time2.i_c_data1 = 1
    pi = 4.0 * math.atan(1.0)
    S.ge1.pi = pi
    S.efit4.coef_efit = 10.0 / (4.0 * pi)
    t_end, tt_br, time_end = 1.2e3, 101.99, 2.5e5
    u = S.c_phase_times_user
    if int(u.k_phase_times_user) == 1:
        t_end, tt_br, time_end = float(u.t_end_user), float(u.tt_br_user), float(u.time_end_user)
    b = S.c_eq_block1
    b.time_end = time_end
    b.tt_br = tt_br
    b.next_in = 2
    tpl = float(S.ge1e.tpl)
    tt = float(S.ge2.tt)
    b.tpl_init = tpl
    b.tpl_init1 = tpl
    b.tt_end = tt + (t_end - tt_br)
    S.ge2e.t_end = tt + t_end
    b.tpl_imp = tpl + 100.0
    if int(S.c_tpl_ramp_user.k_tpl_ramp_user) == 1:
        b.tpl_imp = tpl + float(S.c_tpl_ramp_user.tpl_ramp_user)


def anglep_kav(S, st=None):
    """``anglep_kav``: poloidal angle mesh ``tet``/``ht`` (``/eq7/``) and its sin/cos (``/eq6/``)."""
    m = int(S.n_m.m)
    pi = float(S.ge1.pi)
    tet = [0.0] * (m + 1)
    ht = [0.0] * (m + 1)
    h2 = 2.0 * pi / (m - 2)
    for j in range(2, m + 1):
        tet[j] = (j - 2) * h2
    tet[1] = tet[m - 1]
    for j in range(3, m + 1):
        ht[j] = tet[j] - tet[j - 1]
    ht[2] = ht[m]
    tet_sep = pi + 0.645 * 0.5 * pi
    d_tet_sep = 0.4 * pi
    alftet = 1.0
    alftet1 = 1.0 / alftet
    for j in range(3, m + 1):
        if tet_sep - d_tet_sep < tet[j] <= tet_sep:
            ht[j] = ht[j - 1] * alftet
        if tet_sep < tet[j] < tet_sep + d_tet_sep:
            ht[j] = ht[j - 1] * alftet1
    tetsum = 0.0
    for j in range(3, m + 1):
        tetsum += ht[j]
    alftet = 2.0 * pi / tetsum
    for j in range(3, m + 1):
        ht[j] = ht[j] * alftet
        tet[j] = tet[j - 1] + ht[j]
    tet[1] = tet[m - 1]
    ht[2] = ht[m]
    S.eq7.tetq[:m] = tet[1:]
    S.eq7.htq[1:m] = ht[2:]
    S.eq6.sinus[:m] = [math.sin(t) for t in tet[1:]]
    S.eq6.cosin[:m] = [math.cos(t) for t in tet[1:]]


def angl_p(S, st=None):
    """``angl_p``: boundary angles ``tet_p`` (``/eq7e/``) from ``tet``."""
    mp = int(S.n_m.mp)
    tp = S.eq7e.tet
    tp[1:mp] = S.eq7.tetq[1:mp]
    tp[0] = tp[1] - (tp[mp - 1] - tp[mp - 2])


def one2(S, st=None):
    """``ONE2``: radial mesh ``a, ha, ai, a0, ha2`` (``/ge3/``), ``/pol3/`` copy, ``ro = a``."""
    n, m = int(S.n_m.n), int(S.n_m.m)
    a = [0.0] * (n + 1)
    ha = [0.0] * (n + 1)
    ai = [0.0] * (n + 1)
    g = S.ge3
    a0 = g.a0
    ha2 = g.ha2
    a0[0] = 0.0
    for i in range(2, n + 1):
        a[i] = (i - 1.5) / (n - 1.5)
        ha[i] = a[i] - a[i - 1]
    for i in range(2, n + 1):
        if i >= n // 2:
            ha[i] = ha[i - 1] * 0.95
    s = 0.0
    for i in range(2, n + 1):
        s += ha[i]
    al1 = 1.0 / s
    for i in range(2, n + 1):
        ha[i] = ha[i] * al1
        a[i] = a[i - 1] + ha[i]
    a[n] = 1.0
    for i in range(2, n + 1):
        a0[i - 1] = a[i - 1]
        ha[i] = a[i] - a[i - 1]
    ai[2] = 0.0
    for i in range(3, n + 1):
        ai[i] = 0.5 * (a[i] + a[i - 1])
        ha2[i - 2] = ai[i] - ai[i - 1]
    ai[2] = 0.5 * a[2]
    ha2[n - 1] = a[n] - ai[n]
    g.a[:n] = a[1:]
    g.ha[:n] = ha[1:]
    g.ai[:n] = ai[1:]
    S.pol3.a[:n] = a[1:]
    S.pol3.ha[:n] = ha[1:]
    S.pol1.ro[:n, :m] = np.asarray(a[1:])[:, None]


def cur_prof(S, st=None):
    """``cur_prof``: initial ``ppx/pffx`` (``/pol6/``), density, temperatures, ``zeff``, ``p(n)``."""
    n = int(S.n_m.n)
    a = S.ge3.a[:n]
    rs0 = float(S.ge1e.rs0)
    kefit = int(S.efit0.kefit)
    alfax, betax = S.efit1.alfax, S.efit1.betax
    alfa0, beta, alfa1 = float(S.efit2.alfa0), float(S.efit2.beta), float(S.efit2.alfa1)
    pw_1, pw_2 = float(S.efit3.pw_1), float(S.efit3.pw_2)
    ppx, pffx = S.pol6.ppx, S.pol6.pffx
    for i in range(n):
        ai = float(a[i])
        xpsi = ai ** 2
        if kefit == 1:
            p = alfax[0] + alfax[1] * xpsi - (alfax[0] + alfax[1]) * xpsi ** 2
            ppx[i] = -alfa0 * p * rs0 * 1.0e-2
            p = betax[0] + betax[1] * xpsi - (betax[0] + betax[1]) * xpsi ** 2
            pffx[i] = -alfa0 * 2.0 * p / (rs0 * 1.0e-2)
        if kefit == 0:
            ppx[i] = -alfa0 * beta * (1.0 - ai ** pw_1)
            pffx[i] = -2.0 * alfa0 * (1.0 - beta) * (1.0 - ai ** pw_1) ** pw_2
        if kefit == 2:
            expa = math.exp(alfa1)
            expx = math.exp(alfa1 * (1.0 - xpsi))
            expon = (expx - 1.0) / (expa - 1.0)
            ppx[i] = -alfa0 * beta * expon
            pffx[i] = -2.0 * alfa0 * (1.0 - beta) * expon
    ppx[0] = ppx[1]
    pffx[0] = pffx[1]
    e1, e1e, e2, e2e = S.en1, S.en1e, S.en2, S.en2e
    zeff_a, zeff_b = float(S.ge6e.zeff_a), float(S.ge6e.zeff_b)
    for i in range(n):
        psix = float(a[i])
        e1.pd0[i] = e2e.pd0_b + ((1.0 - psix ** e2e.pw_p)) ** 1.0 * (e2e.pd0_a - e2e.pd0_b)
        e1.pne[i] = e1.pd0[i] + e1.pt0[i]
        e2.te0[i] = e1e.te_b + (1.0 - psix ** e1e.pw_e) * (e1e.te_a - e1e.te_b)
        e2.tq0[i] = e1e.ti_b + (1.0 - psix ** e1e.pw_e) * (e1e.ti_a - e1e.ti_b)
        S.ge6.zeff[i] = zeff_a + (zeff_b - zeff_a) * psix
    i = n - 1
    S.dfm4.p[i] = (e2.te0[i] + e2.tq0[i]) * (e1.pd0[i] + e1.pt0[i]) * 200.0 * 1.0e-6


def pl_bound(S, st=None):
    """``pl_bound``: initial boundary ``uk, vk`` (``/pol4/``), an ellipse on ``tet_p``."""
    mp = int(S.n_m.mp)
    g7 = S.ge7
    rs, eu, zout, eksk = float(g7.rout), float(g7.eu), float(g7.zout), float(g7.elong)
    tp = S.eq7e.tet
    for j in range(mp):
        S.pol4.uk[j] = rs + eu * math.cos(tp[j])
        S.pol4.vk[j] = zout + eksk * eu * math.sin(tp[j])


def volume_init(S, st):
    """``equil_c`` 341-354: ``vi`` from the elliptic volume, ``vn = vi / 1e5``.

    ``vol`` is a ``save`` local of ``equil_c`` (``st.memo["equil_c.vol"]``).
    """
    n = int(S.n_m.n)
    a, ha = S.ge3.a, S.ge3.ha
    rmag, eu, elong, pi = float(S.cont13e.rmag), float(S.ge7.eu), float(S.ge7.elong), float(S.ge1.pi)
    vol = st.memo.get("equil_c.vol", 0.0)
    vi = S.mid2.vi
    for i in range(1, n):
        vol1 = vol
        vol = a[i] * rmag * pi * eu ** 2 * elong
        vi[i] = (vol - vol1) / ha[i]
    st.memo["equil_c.vol"] = vol * 2.0 * pi
    S.en6.vn[:n] = vi[:n] / 1.0e5


def tok_new(S, st=None):
    """``tok_new``: PF currents of circuits 1..11 from ``/c_scr_data_c1/`` (scr_data.dat)."""
    S.pf1.pf[:11] = S.c_scr_data_c1.pf_c1[:11]
    S.pf1.pf0[:11] = S.pf1.pf[:11]


def cam_t(S, st):
    """``cam_t``: ``b = (pmj + tay*1e5*diag(rcam))^-1`` into ``st["ves3"].b``.

    DINA's ``obrm`` is Gauss-Jordan without pivoting; LAPACK ``inv`` gives the
    same matrix to round-off.
    """
    ncam = int(S.ves2.ncam)
    tay = float(S.ge2.tay)
    v3 = st["ves3"]
    a = v3["pmj"][:ncam, :ncam].copy()
    a[np.arange(ncam), np.arange(ncam)] += tay * S.ves4.rcam[:ncam] * 1.0e5
    b = v3["b"].copy()
    b[:ncam, :ncam] = np.linalg.inv(a)
    v3["b"] = b


def _accumulate(y0, g, c):
    """``y(i) = y0(i) + sum_j g(i,j)*c(j)`` summed in DINA's order (j ascending).

    ``vloop`` differences two such sums of nearly equal size, so the
    summation order of BLAS would show up at 1e-9 there. The compiled loop is
    the same multiply-then-add, j outer and i inner.
    """
    from cedes.dmod import _nb

    y = np.array(y0, dtype=np.float64)
    _nb.seq_accumulate(y, np.asarray(g, dtype=np.float64), np.asarray(c, dtype=np.float64))
    return y


def loopflux(S, st=None):
    """``loopflux``: flux loops from plasma + vessel + PF (V s / 2 pi), ``psf1a``, ``vloop``."""
    ncam, npf = int(S.ves2.ncam), int(S.pf1.npf)
    tcam = np.asarray(S.ves1.tcam[:ncam], dtype=np.float64)
    pf = np.asarray(S.pf1.pf[:npf], dtype=np.float64)
    tay = float(S.ge2.tay)
    psf1a0 = float(S.loop3.psf1a0)
    d = st.memo.get("_lp_defer") if st is not None else None
    if d is not None and d.get("on"):
        d["seq"] += 1
        d["lp"] = {
            "tcam": np.array(tcam, copy=True), "pf": np.array(pf, copy=True),
            "tay": tay, "psf1a0": psf1a0, "fv": d.get("fv"), "coef1": d.get("coef1"),
            "seq": d["seq"],
        }
        return
    loopflux_at(S, tcam, pf, tay, psf1a0)


def loopflux_at(S, tcam, pf, tay, psf1a0):
    k = int(S.loop1.kloop)
    pi = float(S.ge1.pi)
    l2 = S.loop2
    ps = _accumulate(S.loop6.psloopp[:k], l2.vesgreen[:k, :tcam.shape[0]], tcam)
    ps = _accumulate(ps, l2.pfgreen[:k, :pf.shape[0]], pf)
    S.loop1.psloop[:k] = ps * 1.0e-5 / (2.0 * pi)
    l3 = S.loop3
    l3.psf1a = S.loop1.psloop[0]
    l3.vloop = 2.0 * pi * (float(l3.psf1a) - psf1a0) / (tay * 1.0e-3)


def probefield(S, st=None):
    """``probefield``: magnetic probes from plasma + PF + vessel, in tesla."""
    ncam, npf = int(S.ves2.ncam), int(S.pf1.npf)
    tcam = np.asarray(S.ves1.tcam[:ncam], dtype=np.float64)
    pf = np.asarray(S.pf1.pf[:npf], dtype=np.float64)
    d = st.memo.get("_lp_defer") if st is not None else None
    if d is not None and d.get("on"):
        return
    probefield_at(S, tcam, pf)


def probefield_at(S, tcam, pf):
    k = int(S.probe1.kprobe)
    p2 = S.probe2
    b = _accumulate(S.probe5.bprobep[:k], p2.pfprobe[:k, :pf.shape[0]], pf)
    b = _accumulate(b, p2.vesprobe[:k, :tcam.shape[0]], tcam)
    S.probe1.bprobe[:k] = b * 0.1


def dopp_in(S, st, R):
    """``DOPP_in`` / ``DOPP_in_c``: start-up edge values, ``psi_pf``, ``psiext_av`` and the output record.

    The record is ``R["write_data_in_time"](S, st, a)`` (shared with
    ``DOPP_kav``, so its ``save`` locals must be too). Arguments ``DOPP_in_c``
    does not get from COMMON are never-assigned locals there (0), except
    ``p_hl = 1`` and the start values of the first call (``te0(1) = tq0(1) =
    tqc = 1e-2``). ``eu``, ``rout`` and ``rmag`` are 0 during the call.
    """
    m = _memo(st, "dopp_in", {"i_en": 0, "tqc": 0.0})
    m["i_en"] += 1
    if m["i_en"] == 1:
        rmag, eu = float(S.cont13e.rmag), float(S.ge7.eu)
        S.eq23.xleft = rmag - 0.5 * eu
        S.eq23.xright = rmag + 0.5 * eu
        S.v_t_edge.tec = 1.0e-2
        m["tqc"] = 1.0e-2
        S.ge8.pcch = 1.0e-5
        S.v_turn.pf_turns[:] = 1.0
    S.c_data_in_time2.i_c_data = 2
    psi_pf = float(S.fluxc14.vs_pf)
    S.vic_003.psi_pf = psi_pf
    S.vic_psi_av.psiext_av = S.c_ktm_2.vs_ext
    pf = S.pf1.pf
    pt = S.v_turn.pf_turns
    u_kd = S.vic_kavin.u_kd
    zvc = S.vic_satur.zvconverter
    a = {
        "tt": float(S.ge2.tt), "tpl": float(S.ge1e.tpl), "pcch": float(S.ge8.pcch),
        "tec": float(S.v_t_edge.tec), "tqc": m["tqc"], "te_ax": 1.0e-2, "tq_ax": 1.0e-2,
        "tene": float(S.c_ener5.tene), "psi_pf": psi_pf, "psi_ax": float(S.fluxc14.vs_tot),
        "uact": float(S.vic_1.uact),
        "pf": [pf[k] / pt[k] for k in range(11)],
        "zv": [zvc[k] * pt[k] * 1.0e-3 for k in range(11)],
        "curr_vs1": -pf[6] / pt[6] - pf[7] / pt[7] + pf[8] / pt[8] + pf[9] / pt[9],
        "u_vs1": -u_kd[6] * pt[6] * 1.0e-3,
        "curr_vs3": pf[11] / 4.0,
        "u_vs3": u_kd[11] * 4.0 * 1.0e-3,
        "p_hl": 1.0, "dnb": np.zeros(24),
    }
    for k in ("betpj", "uli", "r_cur", "z_cur", "eksk", "zeff_a", "zsep", "rsep", "c_e_old", "gamma", "vs",
              "q_95", "q_ax", "zvel", "wdop", "qtep", "w_fusion", "w_alfa", "s_plasma", "rmag", "zmag", "wtor",
              "qc", "w_imp", "gfus", "p_sep_tot", "dist_min_xx", "rdist_min_xx", "zdist_min_xx"):
        a[k] = 0.0
    g7, c13e = S.ge7, S.cont13e
    saved = (float(g7.eu), float(g7.rout), float(c13e.rmag))
    g7.eu = 0.0
    g7.rout = 0.0
    c13e.rmag = 0.0
    R["write_data_in_time"](S, st, a)
    g7.eu, g7.rout, c13e.rmag = saved


def init_block(S, st, R):
    """``equil_c`` 261-422, the first call (``i_en2 == 1``, ``key_equil`` 2 or 3)."""
    phase_times(S)
    R["anglep_kav"](S, st)
    R["angl_p"](S, st)
    R["one2"](S, st)
    R["cur_prof"](S, st)
    R["pl_bound"](S, st)
    volume_init(S, st)
    R["tok_new"](S, st)
    R["cam_t"](S, st)
    R["shape_pfres"](S, st)
    R["inv_gen"](S, st)
    R["loopflux"](S, st)
    R["probefield"](S, st)
    R["gen"](S, st)
    R["dopp_in"](S, st)
    R["time_gen"](S, st)
    R["time_step"](S, st)
    R["v_sec"](S, st)


def vacuum_step(S, st, R):
    """``equil_c`` 437-705 when ``tt <= tt_end`` and ``i_imp == 0`` (no plasma, circuit only)."""
    R["dopp_in"](S, st)
    R["shape_pfres"](S, st)
    R["gen"](S, st)
    R["loopflux"](S, st)
    R["probefield"](S, st)
    R["time_gen"](S, st)
    R["time_step"](S, st)
    R["v_sec"](S, st)
    if float(S.ge2.tt) > float(S.ge2e.t_end) - 0.5 * float(S.ge2.tay):
        raise NotImplementedError("BC transition (tt > t_end - tay/2) inside the vacuum branch")


def registry(R=None):
    """Registry with the M0 routines and the ported M2/M8 ones; ``v_sec`` must come from ``R``."""
    from cedes.dmod import m2_circuit as m2
    from cedes.dmod import m7_dopp as m7
    from cedes.dmod import m8_time_step as m8

    base = {
        "anglep_kav": anglep_kav,
        "angl_p": angl_p,
        "one2": one2,
        "cur_prof": cur_prof,
        "pl_bound": pl_bound,
        "tok_new": tok_new,
        "cam_t": cam_t,
        "loopflux": loopflux,
        "probefield": probefield,
        "apply_pf_turns": apply_pf_turns,
        "put_dina_signals": put_dina_signals,
        "get_contr_signals": lambda S, st, v, tpl=0.0, tdw=0.0: get_contr_signals(S, v, tpl, tdw),
        "gen": lambda S, st: m2.gen(S),
        "time_gen": lambda S, st: m2.time_gen(S),
        "inv_gen": lambda S, st: m2.inv_gen(S, st),
        "shape_pfres": lambda S, st: m2.shape_pfres(S, st, st.memo),
        "time_step": lambda S, st: m8.time_step(S),
        "write_data_in_time": lambda S, st, a: m7.write_data_in_time(S, st.memo, a),
    }
    base["dopp_in"] = lambda S, st: dopp_in(S, st, base)
    base["equil"] = lambda S, st: equil_early(S, st, base)
    if R:
        base.update(R)
    return base
