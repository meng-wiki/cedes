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

    out = _dina_voltage_vacuum(Tables(), Scenario(), Drive(), np.ones(3), np.array([0.0, 0.002]), 0.002)
    assert out.shape == (2, 3)
    assert out[0, 0] == 10.0
    assert out[1, 0] != 10.0
