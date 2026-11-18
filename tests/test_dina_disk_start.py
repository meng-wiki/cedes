"""Before 1.2 s the dina discharge starts on ptoke0, not the static handover."""

from pathlib import Path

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
