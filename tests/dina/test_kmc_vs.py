"""Vertical controller: unit-delay dZ/dt, and the VS3 per-turn scale."""

import numpy as np

from cedes.dina.kmc import VSControl


def _dummy_vs() -> VSControl:
    eye = np.eye(9)
    return VSControl(0.5 * eye, np.zeros((9, 2)), np.zeros((2, 9)), np.zeros((2, 2)))


def test_vs3_per_turn():
    """A held +575 V terminal voltage is 575/4 V per turn, so I_VS3 settles at 191.7 kA·turns."""
    from cedes.dina.a_dina import _resistances
    from cedes.dina.circuit import step_conductors
    from cedes.dina.machine import build_em
    from cedes.io.adapters.dina_scenario import load_scenario
    sc = load_scenario("/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka")
    em = build_em(
        "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat",
        sc.turns, cache_dir="/tmp/cedes-em-cache",
    )
    r = float(_resistances(em, sc, 4.0)[11])
    assert abs(r - 7.5e-4) / 7.5e-4 < 1.0e-6
    # t15_2.c:4128-4160, wz2/ntur[11] = 1/4.
    v_turn = 575.0 / 4.0
    L = np.array([[float(em.M[11, 11])]])
    I = np.array([0.0])
    dt = 1.0e-3
    for _ in range(2000):
        I = step_conductors(L, np.array([r]), I, np.array([v_turn]), dt)
    target = 575.0 / 4.0 / 7.5e-4
    assert abs(float(I[0]) - target) / target <= 0.01
    assert float(I[0]) <= 0.24e6


def test_dzdt_unit_delay():
    vs = _dummy_vs()
    times = np.arange(3.6, 4.0 + 1.0e-12, 0.01)
    for t in times:
        vs.step(0.01 * float(t), 0.0, float(t), 5.0e6)
        err = abs(vs.last_dzdt - 0.01) / 0.01
        assert err <= 1.0e-12, (t, vs.last_dzdt, err)
