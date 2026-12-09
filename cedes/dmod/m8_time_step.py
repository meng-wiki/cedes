"""M8: hand-over to the next step, ``time_step`` (ndop1_new2_400.f 1685-1899).

Every "previous step" quantity used by the next step is copied here and only
here: ``pll0, tpl0, fdd0, ves_fdd0, dmn, psval0, tcam0, psp0, pf0, plasma0, ...``.
"""
from __future__ import annotations


def time_step(S):
    n = int(S.n_m.n)
    S.cont8.zp00 = S.cont7.zp
    S.cont4.dfzp0 = S.cont4.dfzp
    S.loop3.psf1a0 = S.loop3.psf1a
    S.dfm2.dmn[:n] = S.dfm2.dm0[:n]
    S.dfm3.dfmax0[:n] = S.dfm3.dfmax[:n]
    S.en4.ggtn[:n] = S.en4.ggt[:n]
    S.en1.pdn[:n] = S.en1.pd0[:n]
    S.en1.ptn[:n] = S.en1.pt0[:n]
    S.en10.ggen[:n] = S.en10.gge[:n]
    S.en2.ten[:n] = S.en2.te0[:n]
    S.en2.tqn[:n] = S.en2.tq0[:n]
    S.en18.pin0[:n] = S.en18.pin[:n]
    S.en12.pnaln[:n] = S.en12.pnal[:n]
    S.en5.sd0[:n] = 0.0
    S.en5.st0[:n] = 0.0
    S.en5.sh0[:n] = 0.0
    S.dfm14.ajae0[:n] = S.dfm14.ajae[:n]
    S.mid2_0.vi0[:n] = S.mid2.vi[:n]
    S.mid2_0.pfi0[:n] = S.dfm2.pfi[:n]
    S.eq11.psval0[:n] = S.eq11.psval[:n]
    S.eq15e.pll0 = S.eq15.pll
    S.eq15e.tpl0 = S.ge1e.tpl
    S.fluxc10e.ves_fdd0 = S.fluxc10e.ves_fdd
    S.fluxc9.fdd0 = S.fluxc9.fdd
    S.en28.wen1 = S.en28.wen2
    S.cont13e.zmag0 = S.cont13.zmag
    S.vic_rz_cur.z_cur0 = S.vic_rz_cur.z_cur
    S.cont13e.rmag0 = S.cont13e.rmag
    S.dfm7e.bt0_0 = S.dfm7.bt0
    S.halo10.fves0 = S.halo10.fves
    S.halo11.fmaxv0 = S.halo11.fmaxv
    ncam = int(S.ves2.ncam)
    S.ves1.tcam0[:ncam] = S.ves1.tcam[:ncam]
    S.ves6.pind0[:ncam] = S.ves6.pind[:ncam]
    S.ves1.psp0[:ncam] = S.ves1.psp[:ncam]
    npf = int(S.pf1.npf)
    S.pf1.pf0[:npf] = S.pf1.pf[:npf]
    S.pf6.pves0[:npf] = S.pf6.pves[:npf]
    S.pf7.plasma0[:npf] = S.pf7.plasma[:npf]
    S.fluxc9e.pf_fdd0[:npf] = S.fluxc9e.pf_fdd[:npf]
    S.ves9.tokc0 = S.ves9.tokc
    S.vic_rref.rref_0 = S.con2.rref
    S.abcdx.x0_c[:] = S.abcdx.x_c
    S.abcdx_a.x0_a[:] = S.abcdx_a.x_a
    S.abcdx_b.x0_b[:] = S.abcdx_b.x_b
    S.vic_mario_filt.state_old[:] = S.vic_mario_filt.state
    S.vic_mario_filt1.state_old_vert[:] = S.vic_mario_filt1.state_vert
    ng = int(S.cont20.n_gaps)
    if int(S.ge2.ntay) <= 2:
        S.abcdx.gaps0[:ng] = S.cont20.gaps[:ng]
    S.cont23.d_gaps0[:ng] = S.abcdx.d_gaps[:ng]
