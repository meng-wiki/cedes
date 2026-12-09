"""Before 1.2 s the dina discharge starts on ptoke0, not the static handover."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_dina_branch_calls_ptoke0_and_leaves_the_static_solver_for_legacy():
    text = (ROOT / "cedes" / "iter_discharge.py").read_text()
    assert "def _ptoke0_start(" in text
    assert "t_end_zd = t_vac if dina else t_2d" in text
    # The dina startup block calls the disk. The static ladder stays defined
    # for the non-dina handover only.
    call = text.index("state, geo, info = _ptoke0_start(")
    window = text[call:call + 800]
    assert "_solve_bc_trans(" not in window
    assert "_upstream_tpl_A" in text
    assert "def _dina_voltage_vacuum(" in text
    step = (ROOT / "cedes" / "coupling" / "step.py").read_text()
    assert "5.0e4" not in step
    assert 'dina_diff.get("tpl_kA")' in step


def test_voltage_vacuum_leaves_the_initial_scr_current():
    from cedes.control.power_supply import PowerSupply
    from cedes.iter_discharge import _dina_voltage_vacuum

    class Tables:
        M_ee = np.eye(3)
        R_e = np.ones(3)

    class Scenario:
        def pfres_ohm(self, t):
            return np.zeros(12)

    class Drive:
        def coils_at(self, t_ms):
            return np.array([10.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

        def feedforward_volts(self, t_ms):
            return np.full(11, 0.0) if t_ms < 1 else np.array([4.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    turns = np.ones(3)
    supply = PowerSupply(
        v_max=np.full(13, 1.0e9), i_max_A=np.full(11, 1.0e9),
        turns=turns, c_cur_max=10.0, Tu=0.04,
    )
    out = _dina_voltage_vacuum(
        Tables(), Scenario(), Drive(), turns, np.array([0.0, 0.002]), 0.002, supply=supply,
    )
    assert out.shape == (2, 3)
    assert out[0, 0] == 10.0
    # The only step here is gen's first call, which stores the current and returns.
    assert out[1, 0] == 10.0


def test_vacuum_pfres_is_not_divided_by_turns():
    """pfres.dat is the single-turn resistance. N² must not cancel the I*R drop."""
    from cedes.control.power_supply import PowerSupply
    from cedes.iter_discharge import _dina_voltage_vacuum

    n_turn = 200.0
    L = 1.0e-3
    R = 2.0e-3
    I0 = 1.0e7
    dt = 0.002
    turns = np.ones(12)
    turns[5] = n_turn

    class Tables:
        M_ee = np.eye(12) * L
        R_e = np.zeros(12)

    class Scenario:
        def pfres_hold_ohm(self, t):
            row = np.zeros(12)
            row[5] = R
            return row

    class Drive:
        def coils_at(self, t_ms):
            I = np.zeros(11)
            I[5] = I0
            return I

        def feedforward_volts(self, t_ms):
            return np.zeros(11)

    supply = PowerSupply(
        v_max=np.full(13, 1.0e9), i_max_A=np.full(11, 1.0e12),
        turns=turns, c_cur_max=10.0, Tu=0.04,
    )
    t_v = np.array([0.0, dt, 2.0 * dt])
    out = _dina_voltage_vacuum(Tables(), Scenario(), Drive(), turns, t_v, dt, supply=supply)
    # First gen stores the current. The next step is the implicit Euler with R.
    expected = I0 * (L / dt) / (L / dt + R)
    divided = I0 * (L / dt) / (L / dt + R / n_turn ** 2)
    assert abs(out[2, 5] - expected) < 1.0
    assert abs(out[2, 5] - divided) > abs(expected - divided) * 0.5
