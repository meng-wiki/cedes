"""DIFMF_3 stencil. The discharge itself is not run here."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.cde.difmf3 import (
    COEF, SIG_COEF, difmf3, eni_sigk, midc_shells, normalized_ha, pll_of_boundary, tpl_edge_kA,
)


def _base(aj0_ech, ntay=2):
    n = 5
    ha = np.array([0.0, 0.25, 0.25, 0.25, 0.25])
    c2 = np.array([0.0, -1.0, -1.2, -1.4, -1.6])
    spo = np.array([0.0, 1.0, 1.1, 1.2, 1.3])
    f = np.ones(n)
    pfi = np.array([0.0, 0.4, 0.8, 1.2, 1.6])
    dm = np.linspace(0.0, 1.0, n)
    te = np.full(n, 1000.0)
    zeff = np.full(n, 2.0)
    sigk = np.full(n, 0.4)
    return difmf3(
        tay=2.0, tpl=15.0e3, um=6.2, rs0=6.2, ha=ha, c2=c2, spo=spo, vi=spo,
        dm0=dm, dmn=dm, pfi=pfi, dfmax=np.linspace(0.0, 2.0, n),
        dfmax0=np.linspace(0.0, 1.5, n), f=f, q=np.ones(n), te0=te, zeff=zeff,
        sigk=sigk, aj0_ech=np.full(n, aj0_ech), aj_cd=np.full(n, 0.25),
        ajb=np.full(n, 5.0), ntay=ntay, next_=1, pll=0.3, pll0=0.3, tpl0=15.0e3,
        udd=0.0,
    )


def test_difmf1_pinned_edge_returns_tpl():
    """``UDM=0`` makes ``W(n)=ZDM``, so ``-coef*c2*W/GK`` is ``tpl``."""
    from cedes.cde.difmf3 import difmf1_edge

    n = 6
    ha = np.array([0.0, 0.2, 0.2, 0.2, 0.2, 0.2])
    c2 = np.array([0.0, -0.4, -0.5, -0.6, -0.7, -0.8])
    c3 = np.array([0.0, 0.02, 0.03, 0.04, 0.05, 0.06])
    f = np.full(n, 30.0)
    te = np.full(n, 500.0)
    sigk = np.full(n, 0.4)
    zeff = np.full(n, 1.5)
    dm = np.linspace(0.0, 2.0, n)
    df = np.linspace(0.0, 1.0, n)
    edge = difmf1_edge(
        tay=2.0, tpl=101.0, rs0=620.0, ha=ha, c2=c2, c3=c3, f=f, spo=np.ones(n),
        dm0=dm, dmn=np.zeros(n), dfmax=df, dfmax0=df, te0=te, zeff=zeff, sigk=sigk,
        ntay=1, next_=1, pll=10.0, pll0=10.0, tpl0=101.0, udd=0.0,
    )
    assert edge["udm"] == 0.0
    assert edge["wdm_n"] == pytest.approx(edge["zdm"])
    assert edge["tpl_kA"] == pytest.approx(101.0)
    assert edge["psi_n"] == pytest.approx(edge["wdm_n"] / edge["gk_n"])


def test_tpl_edge_is_minus_coef_c2_psi():
    c2 = np.array([0.0, -1.2, -1.6])
    psi = np.array([0.0, 0.4, 0.8])
    assert tpl_edge_kA(c2, psi) == pytest.approx(-COEF * c2[-1] * psi[-1])


def test_sig_coef_is_the_fortran_literal():
    assert SIG_COEF == 1.2 * 2.0 / 9.0 * 1.0e-7


def test_kbu_is_zero_and_noninductive_current_stays_on_the_right_hand_side():
    off = _base(0.0)
    on = _base(1.0)
    assert off["kbu"] == 0.0
    assert off["kuv"] == 1.0
    assert np.allclose(off["aj0_help"], 0.25)
    assert np.allclose(on["aj0"], 1.25)
    assert not np.allclose(off["dm0"], on["dm0"])


def test_first_step_does_not_drop_the_stored_noninductive_arrays():
    """ntay <= 1 sets kuv = 0, so the arrays are still added into aj0 and then gated."""
    out = _base(3.0, ntay=1)
    assert np.allclose(out["aj0"], 3.25)
    assert np.allclose(out["aj0_help"], 0.0)
    assert out["kbu"] == 0.0


def test_sigk_floor_and_eni_factor_are_finite():
    te = np.array([1000.0, 800.0, 400.0])
    ne = np.array([1.0, 0.8, 0.4])
    q = np.array([1.0, 1.5, 3.0])
    epi = np.array([0.0, 0.2, 0.4])
    zeff = np.full(3, 1.5)
    sigk = eni_sigk(te, ne, q, epi, zeff, rs=6.2)
    assert sigk[0] == 0.0
    assert np.isfinite(sigk[1:]).all()
    assert (sigk[1:] > 0.0).all()


def test_midc_shell_of_nested_circles_has_positive_area():
    th = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    radii = np.array([0.0, 0.5, 1.0])
    r = np.stack([6.2 + a * np.cos(th) for a in radii])
    z = np.stack([a * np.sin(th) for a in radii])
    ha = normalized_ha(r, z)
    c2, c3, spo, vi = midc_shells(r, z, ha)
    assert ha[0] == 0.0
    assert np.isclose(ha.sum(), 1.0, atol=1e-6)
    assert spo[1] > 0.0 and spo[2] > 0.0
    assert vi[2] > vi[1] > 0.0
    assert c2[2] != 0.0 and c3[2] != 0.0


def test_pll_is_the_boundary_average_of_pspl():
    R = np.linspace(4.0, 8.0, 5)
    Z = np.linspace(-2.0, 2.0, 5)
    psi = np.full((5, 5), 1.0e-5)
    bound_r = np.array([6.0, 6.2, 6.4])
    bound_z = np.array([0.0, 0.2, -0.2])
    pll = pll_of_boundary(psi, R, Z, bound_r, bound_z, tpl_kA=10.0)
    assert np.isclose(pll, 2.0 * np.pi / 10.0)
