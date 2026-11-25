"""M1: flux diagnostics and vacuum-phase output.

* ``v_sec`` (neq0_sep_lim_32.f:808) with ``psi_tot_br`` (neq0_sep_lim_32.f:951):
  volt-seconds at the magnetic axis from the coils, the plasma and the total
  field, and the external flux ``eq1e.psext``.
* ``loopflux`` (zcam_d3d.f:1) and ``probefield`` (zcam_d3d.f:69): flux loops
  and magnetic probes from plasma + vessel + coil Green's functions.
* ``dopp_in`` (dop_pet.f:1, ``DOPP_in_c`` dop_pet.f:17): the vacuum-phase
  counterpart of ``dopp_kav``; it only refreshes the flux outputs and calls
  ``write_data_in_time``.
* ``kpl_out`` (neq0_sep_lim_32.f:2298) returns before its first statement
  that touches state, so it is a no-op.

``write_data_in_time_kav`` (add.f:220) also returns at once and is not ported.

The Green's sums are matrix products; the sum order differs from DINA's
loops only at round-off level. ``boxda`` on a work array is ``geom.boxd1``
on that array reshaped to ``(nr, nz)``.
"""
from __future__ import annotations

import numpy as np

from cedes.dmod import _nb
from cedes.dmod import geom
from cedes.dmod import m7_dopp as m7

F = np.float64


def _grid(S):
    e = S.eq1
    return e.x, e.y, float(e.dx), float(e.dy)


def _boxda(S, field, urr, vrr):
    x, y, dx, dy = _grid(S)
    return geom.boxd1(field, x, y, dx, dy, urr, vrr)


def psi_tot_br(S, st):
    """``psi_tot_br`` (neq0_sep_lim_32.f:951): ``psext = (fluxarr @ pf + vesarr @ tcam) / 2 pi``."""
    npf, ncam = int(S.pf1.npf), int(S.ves2.ncam)
    api = 1.0 / (2.0 * float(S.ge1.pi))
    S.fluxc7.api = api
    from cedes.dmod.jax_kernels import at

    ps = at(_nb.cols(st["eq3"].fluxarr, npf), S.pf1.pf[:npf])
    pscam = at(_nb.cols(st["eq10"].vesarr, ncam), S.ves1.tcam[:ncam])
    S.eq1e.psext[:] = (ps + pscam) * api


def v_sec(S, st):
    """``v_sec`` (neq0_sep_lim_32.f:808).

    Writes ``fluxc13.volt_sec``, ``fluxc14.vs_pf/vs_pl/vs_tot``,
    ``c_ktm_2.vs_ext``, ``eq1e.psext`` (via ``psi_tot_br``), ``fluxc7.api`` and
    the scratch array ``fluxc8.work`` (left holding ``2 pi pspl`` as DINA does).
    """
    nr, nz = S.eq1.psi.shape
    pi = float(S.ge1.pi)
    urr, vrr = float(S.cont13e.rmag), float(S.cont13.zmag)
    npf = int(S.pf1.npf)
    fluxarr = st["eq3"].fluxarr
    v_tot = 0.0
    for k in range(npf):
        pdd = _boxda(S, fluxarr[:, k].reshape(nr, nz), urr, vrr)
        S.fluxc13.volt_sec[k] = pdd[0] * float(S.pf1.pf[k]) * 1.0e-5
        v_tot = v_tot + float(S.fluxc13.volt_sec[k])
    S.fluxc14.vs_pf = v_tot
    pspl2 = S.eq1.pspl.reshape(nr, nz) * 2.0 * pi
    S.fluxc14.vs_pl = _boxda(S, pspl2, urr, vrr)[0] * 1.0e-5
    pdd = _boxda(S, S.eq1.psi, urr, vrr)
    vs_tot = 2.0 * pi * pdd[0] * 1.0e-5
    psi_tot_br(S, st)
    vs_ext = _boxda(S, S.eq1e.psext.reshape(nr, nz) * 2.0 * pi, urr, vrr)[0] * 1.0e-5
    S.c_ktm_2.vs_ext = vs_ext
    if abs(vs_tot) <= 1.0e-5:
        vs_tot = vs_ext
    S.fluxc14.vs_tot = vs_tot
    S.fluxc8.work[:nr * nz] = pspl2.ravel(order="F")
    S.fluxc14.vs_pl = _boxda(S, pspl2, urr, vrr)[0] * 1.0e-5


def loopflux(S, st=None):
    """``loopflux`` (zcam_d3d.f:1): ``loop1.psloop`` [V s / 2 pi], ``loop3.psf1a``, ``loop3.vloop``."""
    kl, ncam, npf = int(S.loop1.kloop), int(S.ves2.ncam), int(S.pf1.npf)
    g = S.loop2
    tcam, pf = S.ves1.tcam[:ncam], S.pf1.pf[:npf]
    ps = S.loop6.psloopp[:kl] + g.vesgreen[:kl, :ncam] @ tcam + g.pfgreen[:kl, :npf] @ pf
    p0 = float(S.loop6.psloopp[0])
    for j in range(ncam):
        p0 = p0 + float(g.vesgreen[0, j]) * float(tcam[j])
    for j in range(npf):
        p0 = p0 + float(g.pfgreen[0, j]) * float(pf[j])
    ps[0] = p0
    pi = float(S.ge1.pi)
    S.loop1.psloop[:kl] = ps * 1.0e-5 / (2.0 * pi)
    psf1a = float(S.loop1.psloop[0])
    S.loop3.psf1a = psf1a
    S.loop3.vloop = 2.0 * pi * (psf1a - float(S.loop3.psf1a0)) / (float(S.ge2.tay) * 1.0e-3)


def probefield(S, st=None):
    """``probefield`` (zcam_d3d.f:69): ``probe1.bprobe`` [T] from plasma + coils + vessel."""
    kp, ncam, npf = int(S.probe1.kprobe), int(S.ves2.ncam), int(S.pf1.npf)
    g = S.probe2
    b = S.probe5.bprobep[:kp] + g.pfprobe[:kp, :npf] @ S.pf1.pf[:npf]
    b = b + g.vesprobe[:kp, :ncam] @ S.ves1.tcam[:ncam]
    S.probe1.bprobe[:kp] = b * 0.1


def kpl_out(S, st=None):
    """``kpl_out`` (neq0_sep_lim_32.f:2298): returns before any output; no state change."""


def dopp_in(S, st):
    """``DOPP_in`` / ``DOPP_in_c`` (dop_pet.f:1/17): vacuum-phase output step.

    Writes ``c_data_in_time2.i_c_data`` (= 2), ``vic_003.psi_pf``,
    ``vic_psi_av.psiext_av`` and, through ``m7_dopp.write_data_in_time``,
    ``maksim_03``, ``graf1.tri`` and ``vic_018.r_lh_new``. On the first call
    it also sets ``eq23.xleft/xright``, ``v_t_edge.tec``, ``ge8.pcch`` and
    ``v_turn.pf_turns``.

    ``memo`` keys (value before DINA's first call): ``dopp_in.i_en`` 0 and the
    ``save`` locals ``dopp_in.te0_1``, ``dopp_in.tq0_1`` (``te0(1)``,
    ``tq0(1)`` of ``DOPP_in_c``) and ``dopp_in.tqc`` (``tqc`` of ``DOPP_in``),
    all 0.0; the first call sets them to 1e-2. Everything else ``DOPP_in_c``
    hands to ``write_data_in_time`` is a local that stays 0.
    """
    memo = st.memo
    memo["dopp_in.i_en"] = i_en = int(memo.get("dopp_in.i_en", 0)) + 1
    ge7, c13e = S.ge7, S.cont13e
    if i_en == 1:
        S.eq23.xleft = float(c13e.rmag) - 0.5 * float(ge7.eu)
        S.eq23.xright = float(c13e.rmag) + 0.5 * float(ge7.eu)
        S.v_t_edge.tec = 1.0e-2
        memo["dopp_in.tqc"] = 1.0e-2
        S.ge8.pcch = 1.0e-5
        memo["dopp_in.te0_1"] = 1.0e-2
        memo["dopp_in.tq0_1"] = 1.0e-2
        m7.vic_turn(S)
    S.c_data_in_time2.i_c_data = 2
    fl = S.fluxc14
    S.vic_003.psi_pf = fl.vs_pf
    pmag_out_1 = F(fl.vs_tot)
    S.vic_psi_av.psiext_av = S.c_ktm_2.vs_ext

    pf, pft, u_kd = S.pf1.pf, S.v_turn.pf_turns, S.vic_kavin.u_kd
    zvc = S.vic_satur.zvconverter
    curr_vs3 = F(pf[11]) / 4.0
    u_vs3 = F(u_kd[11]) * 4.0 * 1.0e-3
    curr_vs1 = -F(pf[6]) / pft[6] - pf[7] / pft[7] + pf[8] / pft[8] + pf[9] / pft[9]
    u_vs1 = -F(u_kd[6]) * pft[6] * 1.0e-3

    saved = (ge7.eu, ge7.rout, c13e.rmag)
    ge7.eu = 0.0
    ge7.rout = 0.0
    c13e.rmag = 0.0
    zero = 0.0
    a = dict(
        tt=S.ge2.tt, tpl=S.ge1e.tpl, betpj=zero, uli=zero, r_cur=zero, z_cur=zero, eksk=zero,
        pcch=S.ge8.pcch, zeff_a=zero, tec=S.v_t_edge.tec, te_ax=memo.get("dopp_in.te0_1", 0.0),
        tqc=memo.get("dopp_in.tqc", 0.0), tq_ax=memo.get("dopp_in.tq0_1", 0.0), tene=S.c_ener5.tene,
        zsep=zero, rsep=zero, c_e_old=zero, rmag=zero, gamma=zero, vs=zero, q_95=zero, q_ax=zero,
        zvel=zero, psi_pf=S.vic_003.psi_pf, psi_ax=pmag_out_1, uact=S.vic_1.uact,
        pf=[F(pf[i]) / pft[i] for i in range(11)],
        zv=[F(zvc[i]) * pft[i] * 1.0e-3 for i in range(11)],
        u_vs1=u_vs1, u_vs3=u_vs3, curr_vs1=curr_vs1, curr_vs3=curr_vs3,
        wdop=zero, qtep=zero, w_fusion=zero, w_alfa=zero, s_plasma=zero, p_hl=1.0, zmag=zero,
        wtor=zero, qc=zero, w_imp=zero, gfus=zero, p_sep_tot=zero,
        dist_min_xx=zero, rdist_min_xx=zero, zdist_min_xx=zero,
    )
    with np.errstate(all="ignore"):
        m7.write_data_in_time(S, memo, a)
    ge7.eu, ge7.rout, c13e.rmag = saved
