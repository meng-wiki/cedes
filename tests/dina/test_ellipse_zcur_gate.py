"""Ellipse z_cur is filled only when an already-open VS can read it."""

from cedes.dina.a_dina import _ellipse_zcur_live


def test_ellipse_zcur_live_gate():
    cases = (
        (1.5000000000000004, 0.01, 3.5, False),
        (1.2000000000000002, 0.01, 3.5, False),
        (1.2000000000000002, 0.01, 1.3, False),
        (1.2780000000000002, 0.01, 1.3, False),
        (1.2800000000000002, 0.01, 1.3, True),
        (1.2980000000000003, 0.01, 1.3, True),
        (1.3, 0.01, 1.3, True),
        (1.31, 0.01, 1.3, True),
    )
    for t_next, dt_max, t_vs_on, expect in cases:
        assert _ellipse_zcur_live(t_next, dt_max, t_vs_on) is expect
