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
