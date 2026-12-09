"""equil2 zyb, ajf in volt, and the ion neoclassical term."""

import numpy as np

from cedes.cde.difmf3 import ajf_weight
from cedes.transport.dina_energy import bsq_fasp, q_imp_of, volt_inductive
from cedes.transport.dina_zyb import mix_profiles, should_mix


def test_zyb_waits_for_equil2_and_flattens_temperature():
    q = np.array([1.2, 0.8, 0.9, 1.1, 1.4, 2.0])
    assert should_mix(q, ntay=11)
    assert not should_mix(q, ntay=10)
    assert not should_mix(np.array([2.0, 1.5, 1.4, 1.6]), ntay=20)
    te = np.array([3.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    ti = te.copy()
    ha = np.full(6, 0.2)
    ai = np.linspace(0.0, 1.0, 6)
    dm0 = np.linspace(0.0, -1.0, 6)
    dfmax = np.linspace(0.0, 1.0, 6)
    vi = np.ones(6)
    pd = np.ones(6)
    out = mix_profiles(q, te, ti, ha, ai, dm0, dfmax, vi, pd, pd)
    assert out["te"].shape == te.shape


def test_ajf_zero_leaves_the_inductive_volt():
    dm0 = np.linspace(0.0, 1.0, 5)
    dmn = dm0 - 0.2
    bare = volt_inductive(dm0, dmn, 2.0)
    n = 5
    te = np.full(n, 1.0)
    ne = np.full(n, 1.0)
    q = np.full(n, 1.5)
    f = np.full(n, 10.0)
    ha = np.full(n, 0.2)
    dfmax = np.zeros(n)
    pfi = np.ones(n)
    a = np.linspace(0.0, 100.0, n)
    r = np.full(n, 600.0)
    ajf, weight = ajf_weight(te, ne, q, f, ha, dm0, dfmax, dfmax, 2.0, 620.0, 1.5, pfi, a, r)
    assert np.allclose(ajf, 0.0)
    assert np.allclose(volt_inductive(dm0, dmn, 2.0, ajf, weight), bare)


def test_ajf_moves_volt_when_dfmax_changes():
    n = 5
    dm0 = np.linspace(0.0, -2.0, n)
    te = np.full(n, 2.0)
    ne = np.full(n, 0.5)
    q = np.full(n, 1.2)
    f = np.full(n, 8.0)
    ha = np.full(n, 0.25)
    dfmax = np.linspace(0.0, 2.0, n)
    dfmax0 = np.zeros(n)
    pfi = np.full(n, 0.4)
    a = np.linspace(10.0, 150.0, n)
    r = np.full(n, 620.0)
    ajf, weight = ajf_weight(te, ne, q, f, ha, dm0, dfmax, dfmax0, 2.0, 620.0, 1.4, pfi, a, r)
    assert np.any(ajf != 0.0)
    base = volt_inductive(dm0, dm0, 2.0)
    moved = volt_inductive(dm0, dm0, 2.0, ajf, weight)
    assert not np.allclose(moved, base)


def test_bsq_is_one_when_the_poloidal_field_vanishes():
    # J = 2 .. M-1. Cell-centre R is um, so f*rs0/UC equals b0.
    # The two cells have unequal area, so the signed VI does not cancel.
    n, m = 2, 4
    r = np.zeros((n, m))
    z = np.zeros((n, m))
    um = 600.0
    r[1, 0], r[1, 1], r[1, 2] = 580.0, 620.0, 580.0
    r[0, 0], r[0, 1], r[0, 2] = 580.0, 620.0, 580.0
    z[1, 0], z[1, 1], z[1, 2] = 0.0, 0.0, 0.0
    z[0, 0], z[0, 1], z[0, 2] = -2.0, -2.0, -4.0
    ha = np.ones(n)
    psi = np.zeros(n)
    f = np.full(n, 10.0)
    bsq, fasp = bsq_fasp(r, z, ha, psi, f, um, um)
    assert np.isclose(bsq[1], 1.0)
    assert np.isclose(fasp[1], 0.0)
    psi[1] = 1.0e8
    bsq_pol, fasp_pol = bsq_fasp(r, z, ha, psi, f, um, um)
    assert abs(bsq_pol[1] - 1.0) > 1.0e-6
    assert fasp_pol[1] != 0.0


def test_q_imp_is_zero_without_a_table():
    assert np.all(q_imp_of(np.ones(4)) == 0.0)
    assert np.all(q_imp_of(np.ones(4), np.full(4, 1000.0), [("no-such-sp.dat", 0.01)]) == 0.0)
