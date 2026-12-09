"""ENERGY right-hand side and PROGPM. The discharge itself is not run here."""

from __future__ import annotations

import numpy as np

from cedes.transport.dina_energy import (
    EPS1,
    PNOR,
    _obr,
    _ymh,
    bohm_chi,
    del_of,
    energy_step,
    hi_bohm,
    hi_gbohm,
    qdg_of,
    qdh_of,
    qtor_of,
    radial_labels,
    volt_inductive,
    _qpr,
)


def test_obr_inverts_the_2x2_block():
    block = np.array([2.0, 1.0, 0.5, 3.0])
    eye = _ymh(_obr(block), block)
    assert np.allclose(eye, [1.0, 0.0, 0.0, 1.0])


def test_qdh_is_qdg_and_not_the_commented_conductivity_form():
    tok1 = np.array([0.0, 0.1])
    volt = np.array([0.0, 2.0])
    s = np.array([0.0, 10.0])
    vi = np.array([0.0, 20.0])
    qdg = qdg_of(tok1, volt, s, vi)
    expect = abs((1.0e-6 * PNOR) * (0.1 * 1.0e3) * 2.0 * 10.0 / (2.0 * np.pi * 20.0))
    assert qdg[1] == expect
    assert qdh_of(qdg[1]) == qdg[1]
    tge, sigk = 100.0, 0.4
    assert qdh_of(qdg[1]) != qdg[1] / tge ** 1.5 / sigk


def test_qtor_and_exchange_use_the_enit_lines():
    pg, tge, zeff, pot = 2.0, 100.0, 1.5, 2.0
    assert qtor_of(pg, tge, zeff) == 1.0e-3 * pg ** 2 * np.sqrt(tge) * zeff ** 2
    assert del_of(pg, tge, zeff, pot) == 700.0 * pg ** 2 * zeff ** 2 / pot / tge ** 1.5


def test_inductive_volt_cancels_the_weight():
    dm0 = np.array([0.0, 1.0, 3.0, 4.0])
    dmn = np.array([0.0, 0.0, 1.0, 1.0])
    tay = 2.0
    volt = volt_inductive(dm0, dmn, tay)
    assert volt[1] == -(1.0 - 0.0) / (100.0 * tay)
    assert volt[2] == -(3.0 - 1.0) / (100.0 * tay)
    assert volt[0] == volt[1]
    assert volt[-1] == volt[-2]


def test_bohm_coefficients_match_the_functions():
    te = np.array([10.0, 20.0])
    ane = np.array([1.0, 1.0])
    q = np.array([2.0, 2.0])
    btor = 5.0
    flux = np.array([0.0, 5.0 * np.pi])
    hb = hi_bohm(te, ane, q, flux, btor, 4.0, 8.0, 1)
    assert hb == 2.0e-4 * (2.0 / 5.0) * 10.0 * 4.0
    assert hi_bohm(te, ane, q, flux, btor, 4.0, 8.0, 0) == 0.0
    hg = hi_gbohm(te, flux, btor, 1)
    assert np.isclose(hg, 5.0e-6 * 10.0 * np.sqrt(20.0) / 25.0)
    # dxe = 10 * (hi_Bohm + hi_gBohm + 1e-5) * gra2, after the k_Bohm overwrite.
    dfmax = flux / 1.0e-5
    # r_m ± a_m are the centimetre boundaries bohm_gb converts with 1e-2.
    # 4 m and 8 m are 400 cm and 800 cm, so a_m = 200, r_m = 600 at the edge.
    a_m = np.array([0.0, 200.0])
    r_m = np.array([0.0, 600.0])
    gra2 = np.array([0.0, 3.0])
    dxe, dxq = bohm_chi(te, ane, q, dfmax, btor / 0.1, a_m, r_m, gra2, np.zeros(2))
    he = hb + hg + 1.0e-5
    xi = 2.0 * hb + 0.5 * hg + 1.0e-5
    assert np.isclose(dxe[1], 10.0 * he * 3.0)
    assert np.isclose(dxq[1], 10.0 * xi * 3.0)


def test_uniform_temperature_keeps_the_edge_and_stays_finite():
    n = 6
    ha = np.array([0.0, 0.2, 0.2, 0.2, 0.2, 0.2])
    _a, ai, ha2 = radial_labels(ha)
    te = np.full(n, 100.0)
    ti = np.full(n, 80.0)
    pne = np.full(n, 1.0)
    pd = pne.copy()
    pt = np.zeros(n)
    ph = np.zeros(n)
    zeff = np.full(n, 1.8)
    vi = np.array([0.0, 0.0, 10.0, 12.0, 14.0, 16.0])
    dxe = np.full(n, 1.0)
    dxq = np.full(n, 1.0)
    out = energy_step(
        te, ti, pne, pd, pt, ph, zeff, vi, ha, ai, ha2, np.ones(n),
        dxe, dxq, np.zeros(n), None, te, ti, 0.0, 2.0, 1,
        np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n),
    )
    assert out["te"][-1] == 100.0
    assert out["ti"][-1] == 80.0
    assert out["te"][0] == out["te"][1]
    assert np.all(np.isfinite(out["te"]))
    assert np.all(out["te"][1:] >= 2.0)
    assert out["nn"] <= 200
    assert EPS1 == 1.0e-3


def test_qpr_uses_qlos_imp_not_the_32708_table():
    te = np.array([0.0, 10.0, 20.0])
    vi = np.array([0.0, 1.0, 1.0])
    ha = np.array([0.0, 0.1, 0.1])
    assert np.all(_qpr(te, vi, ha, 0.0) == 0.0)
    shaped = _qpr(te, vi, ha, 2.0)
    assert shaped[0] == 0.0
    assert shaped[2] == 2.0 * shaped[1]
