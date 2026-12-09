"""Vertical controller: unit-delay dZ/dt, and the VS3 per-turn scale."""

import numpy as np

from cedes.dina.kmc import VSControl


def _dummy_vs() -> VSControl:
    eye = np.eye(9)
    return VSControl(0.5 * eye, np.zeros((9, 2)), np.zeros((2, 9)), np.zeros((2, 2)))


def test_vs3_upstream_chain():
    """Terminal voltage is the per-turn voltage of the ampere-turn circuit.

    wz2 = 1 and ntur[11] = 1, so the controller emits V. dina_contr multiplies
    by 4 and ±0.5; the two dircirc signs add those to 4·V on the wire circuit,
    which is V per turn again.
    """
    from cedes.dina.a_dina import _resistances
    from cedes.dina.circuit import step_conductors
    from cedes.dina.kmc import KMC
    from cedes.dina.machine import build_em
    from cedes.io.adapters.dina_scenario import load_scenario
    from tools.dina_kmc_extract import extract
    V = 575.0
    wz2, ntur11 = 1.0, 1.0
    to_dina = V * wz2 / ntur11
    assert to_dina == 575.0
    v_coil = (0.5 * V * 4.0, -0.5 * V * 4.0)
    vchopper = 1.0 * v_coil[0] + (-1.0) * v_coil[1]
    assert abs(vchopper - 2300.0) < 1.0e-9
    per_turn = vchopper / 4.0
    assert per_turn == 575.0
    sc = load_scenario("/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka")
    mats = extract("/home/nkuai/data/workarea/DINA-IMAS-iter")
    kmc = KMC(mats, sc)
    kmc.vs.C[:] = 0.0
    kmc.vs.D[:] = 0.0
    kmc.vs.C[1, 0] = 1.0e6
    kmc.vs.x[0] = 1.0
    kmc.vs.gain_cap = 1.0
    I = np.zeros(12)
    out = kmc.step(4.0, 0.01, 15.0e6, I, 1.6, 4.2, 8.1, np.zeros(4), 0.2)
    assert abs(float(out[11]) - 575.0) < 1.0e-6
    em = build_em(
        "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat",
        sc.turns, cache_dir="/tmp/cedes-em-cache",
    )
    r = float(_resistances(em, sc, 4.0)[11])
    assert abs(r - 7.5e-4) / 7.5e-4 < 1.0e-6
    L = np.array([[float(em.M[11, 11])]])
    cur = np.array([0.0])
    for _ in range(4000):
        cur = step_conductors(L, np.array([r]), cur, np.array([575.0]), 1.0e-3)
    target = 575.0 / 7.5e-4
    assert abs(float(cur[0]) - target) / target <= 0.01


def test_prelatch_ignores_g12():
    """Before the divertor latch, g1 and g2 are not controller inputs."""
    from cedes.dina.kmc import KMC
    from cedes.io.adapters.dina_scenario import load_scenario
    from tools.dina_kmc_extract import extract
    sc = load_scenario("/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka")
    mats = extract("/home/nkuai/data/workarea/DINA-IMAS-iter")
    I = np.zeros(12)
    outs = []
    for pair in ((0.0, 0.0), (0.7, -0.9)):
        kmc = KMC(mats, sc)
        assert kmc.tdiv is None
        acc = []
        for _ in range(20):
            gap = np.array([pair[0], pair[1], 0.1, 0.1])
            acc.append(kmc.step(3.0, 0.01, 3.0e6, I, 1.6, 4.2, 8.0, gap, 0.2).copy())
        outs.append(np.vstack(acc))
    assert np.array_equal(outs[0], outs[1])


def test_kmc_params_from_scenario():
    """Ohmic KMC: latch at 3.2 MA, ref_ramp = 1 s, pre-latch VS cap 0.3."""
    import os
    from pathlib import Path

    import pytest

    from cedes.dina.kmc import KMC
    from cedes.io.adapters.dina_scenario import load_scenario
    from tools.dina_kmc_extract import extract

    root = os.environ.get("DINA_ROOT")
    if not root:
        pytest.skip("DINA_ROOT is not set")
    sc = load_scenario(Path(root) / "machines" / "iter" / "7.5MA_30ka_ohmic")
    mats = extract(root)
    I = np.zeros(12)
    gap = np.zeros(4)
    kmc = KMC(mats, sc)
    kmc.step(4.0, 0.01, 3.25e6, I, 1.2, 4.2, 8.0, gap, 0.0)
    assert kmc.tdiv == 4.0
    kmc.step(4.5, 0.01, 3.25e6, I, 1.2, 4.2, 8.0, gap, 0.0)
    assert abs((1.0 - kmc.w_div) - 0.5) <= 1.0e-12
    kmc.step(5.0, 0.01, 3.25e6, I, 1.2, 4.2, 8.0, gap, 0.0)
    assert abs((1.0 - kmc.w_div) - 1.0) <= 1.0e-12
    fresh = KMC(mats, sc)
    fresh.step(2.0, 0.01, 1.2e6, I, 1.1, 4.2, 8.0, gap, 0.0)
    assert fresh.tdiv is None
    assert abs(fresh.last_gain - 0.3) <= 1.0e-12


def test_dzdt_unit_delay():
    vs = _dummy_vs()
    times = np.arange(3.6, 4.0 + 1.0e-12, 0.01)
    for t in times:
        vs.step(0.01 * float(t), 0.0, float(t), 5.0e6)
        err = abs(vs.last_dzdt - 0.01) / 0.01
        assert err <= 1.0e-12, (t, vs.last_dzdt, err)
