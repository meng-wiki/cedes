"""The voltage path must not be the old current PI or a prescribed coil current."""

from pathlib import Path

TEXT = Path("cedes/dina/a_dina.py").read_text(encoding="utf-8")


def test_old_voltage_pi_is_gone():
    assert "def _voltages" not in TEXT
    assert "v_lag" not in TEXT
    assert "dI_ref" not in TEXT
    # The integrator that nailed the coil current to scr_data.
    assert "integ" not in TEXT


def test_coil_drive_is_the_kmc():
    assert "KMC t15_2: volt.dat feedforward + state-space feedback" in TEXT


def test_coil_current_is_not_replaced_by_scr_data():
    """I[:11] is coils_Aturns only as the t = 0 initial value."""
    import re

    allowed = []
    banned = []
    root = Path("cedes/dina")
    for path in sorted(root.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if "coils_Aturns" not in code or not re.search(r"I\[:11\]\s*=", code):
                continue
            hit = f"{path.as_posix()}:{lineno}: {line.strip()}"
            if path.name == "a_dina.py" and "coils_Aturns(0.0)" in code:
                allowed.append(hit)
            else:
                banned.append(hit)
    assert banned == []
    assert len(allowed) == 1
    assert allowed[0].startswith("cedes/dina/a_dina.py:")
    assert allowed[0].endswith("I[:11] = sc.coils_Aturns(0.0)")
