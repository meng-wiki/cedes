"""``--coil-drive scr`` prescribes the eleven coil currents and leaves Ip on the circuit."""

import os
from pathlib import Path

import numpy as np
import pytest

from cedes.dina import a_dina
from cedes.dina.a_dina import _scr_breakdown_ip_A, run
from cedes.dina.circuit import (
    flux_residual_passive,
    step_conductors,
    step_conductors_prescribed,
    step_prescribed_coils,
    step_prescribed_coils_ip,
    step_prescribed_ip,
    step_with_plasma,
)
from cedes.io.adapters.dina_scenario import load_scenario
from tools.scenario_overlay import build, numeric_rows, require_same_turns


def _spd(rng, n):
    draw = rng.normal(size=(n, n))
    return draw.T @ draw + (n + 1.0) * np.eye(n)


def test_step_prescribed_coils_holds_active_and_residual():
    rng = np.random.default_rng(1)
    n = 16
    n_act = 11
    M = _spd(rng, n)
    resistance = rng.random(n) + 0.2
    voltage = rng.normal(size=n)
    current = rng.normal(size=n)
    mutual = rng.normal(size=n)
    inductance = 2.0e-6
    resistance_p = 1.0e-6
    ip = 1.2e5
    ibs = 100.0
    dt = 2.0e-3
    psi_c_old = M @ current + mutual * ip
    psi_p_old = inductance * ip + float(mutual @ current)
    i_act = rng.normal(size=n_act) * 1.0e6
    i_new, ip_new, _psi_c, _psi_p = step_prescribed_coils(
        M, resistance, current, voltage, dt, mutual, inductance, resistance_p, ip, ibs,
        psi_c_old, psi_p_old, i_act, n_act=n_act,
    )
    assert np.array_equal(i_new[:n_act], np.asarray(i_act, dtype=np.float64))
    rc, r_p = flux_residual_passive(
        M, resistance, i_new, voltage, dt, mutual, inductance, resistance_p, ip_new, ibs,
        psi_c_old, psi_p_old, n_act=n_act,
    )
    term_c = np.abs(M[n_act:] @ i_new) + np.abs(mutual[n_act:] * ip_new)
    scale_c = max(float(np.max(term_c)), float(np.max(np.abs(psi_c_old[n_act:]))), 1.0)
    term_p = abs(float(mutual @ i_new)) + abs(float(inductance) * ip_new)
    scale_p = max(term_p, abs(float(psi_p_old)), 1.0)
    assert float(np.max(np.abs(rc))) / scale_c < 1.0e-12
    assert abs(r_p) / scale_p < 1.0e-12


def test_step_prescribed_coils_n_act_zero_matches_step_with_plasma():
    rng = np.random.default_rng(2)
    n = 6
    M = _spd(rng, n)
    resistance = rng.random(n) + 0.2
    voltage = rng.normal(size=n)
    current = rng.normal(size=n)
    mutual = rng.normal(size=n)
    psi_c = rng.normal(size=n)
    args = (M, resistance, current, voltage, 2.0e-3, mutual, 1.0e-5, 1.0e-6, 4.0e4, 10.0, psi_c, 0.3)
    got = step_prescribed_coils(*args, np.zeros(0), n_act=0)
    ref = step_with_plasma(*args)
    assert np.array_equal(got[0], ref[0])
    assert got[1] == ref[1]
    assert np.array_equal(got[2], ref[2])
    assert got[3] == ref[3]


def test_step_conductors_prescribed_holds_active_current():
    rng = np.random.default_rng(3)
    n = 14
    n_act = 11
    M = _spd(rng, n)
    resistance = rng.random(n) + 0.2
    voltage = rng.normal(size=n)
    current = rng.normal(size=n)
    i_act = rng.normal(size=n_act)
    dt = 2.0e-3
    i_new = step_conductors_prescribed(M, resistance, current, voltage, dt, i_act, n_act=n_act)
    assert np.array_equal(i_new[:n_act], np.asarray(i_act, dtype=np.float64))
    rhs = M @ current + dt * voltage
    lhs = M @ i_new + dt * resistance * i_new
    scale = max(float(np.max(np.abs(rhs[n_act:]))), 1.0)
    assert float(np.max(np.abs(lhs[n_act:] - rhs[n_act:]))) / scale < 1.0e-12
    same = step_conductors_prescribed(M, resistance, current, voltage, dt, np.zeros(0), n_act=0)
    assert np.array_equal(same, step_conductors(M, resistance, current, voltage, dt))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ip_schedule": "upstream"},
        {"ptoke0_eu_m": 1.00},
        {"checkpoint_at": [1.21, 1.30]},
        {"restart": "runs/missing.pkl"},
    ],
)
def test_scr_rejects_each_forbidden_flag(kwargs):
    with pytest.raises(ValueError):
        run(coil_drive="scr", scenario="/no/such/scenario", t_end_s=0.0, **kwargs)


def test_scr_accepts_upstream_disk():
    with pytest.raises(Exception) as exc:
        run(coil_drive="scr", ptoke0_eu_m=1.60, scenario="/no/such/scenario", t_end_s=0.0)
    assert "ptoke0-eu" not in str(exc.value)


def test_main_parses_coil_drive_kmc(monkeypatch):
    seen = {}

    def fake_run(*_args, **kwargs):
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main([])
    assert seen["kwargs"]["coil_drive"] == "kmc"


def test_turn_counts_must_match(tmp_path):
    target = tmp_path / "target.dat"
    base = tmp_path / "base.dat"
    target.write_text("header\n554. 554. 554. 554. 554.\n248.6 115.2 185.9 169.9 216.8 459.4 1 1 1 1 1 1\n")
    base.write_text("CS3U !n_turn\n554.0 554.0 554.0 554.0 554.0 248.6 115.2 185.9 169.9 216.8 459.4 1 1 1 1 1 1\n")
    require_same_turns(target, base)
    base.write_text("554 554 554 554 554 248.6 115.2 185.9 169.9 216.8 459.4 1 1 1 1 1 2\n")
    with pytest.raises(ValueError):
        require_same_turns(target, base)


@pytest.mark.skipif(not os.environ.get("DINA_ROOT"), reason="DINA_ROOT is not set")
def test_overlay_scenario_1a(tmp_path):
    root = Path(os.environ["DINA_ROOT"])
    target = root / "machines" / "iter" / "Scenario_1a_2MA"
    base = root / "machines" / "iter" / "7.5MA_30ka_ohmic"
    out = tmp_path / "scen1a_root"
    manifest = build(target, base, out)
    sc = load_scenario(out)
    assert sc.tt_kavin_s == 3.5
    assert sc.tt_rampup_s == 5.6
    assert sc.ip_div_A == 2.95e6
    assert sc.ics1_eob_A == 16800
    assert sc.bt0_T == 2.65
    assert not (out / "general_data.dat").is_file()
    assert not (out / "dat" / "general_data.dat").is_file()
    first = next(row for row in numeric_rows(target / "dat" / "scr_data.dat") if len(row) >= 13)
    assert np.array_equal(sc.coils_Aturns(0.0), np.asarray(first[2:13], dtype=np.float64) * 1.0e6)
    scr = np.asarray(
        [row for row in numeric_rows(out / "dat" / "scr_data.dat") if len(row) >= 13],
        dtype=np.float64,
    )
    turns = np.asarray(sc.turns[:11], dtype=np.float64)
    kiloamps = np.abs(scr[:, 2:13] * 1.0e6) / turns / 1.0e3
    assert np.all(kiloamps <= np.asarray(sc.i_max_kA[:11], dtype=np.float64) + 1.0e-6)
    origins = {row["origin"] for row in manifest["files"]}
    assert origins == {"取自 1a", "取自 base", "改写过"}
    by_path = {row["path"]: row for row in manifest["files"]}
    assert by_path["dat/turn.dat"]["origin"] == "取自 base"
    assert by_path["codeparam_dina.xml"]["origin"] == "改写过"
    base_turn = (base / "dat" / "turn.dat").read_bytes()
    assert (out / "dat" / "turn.dat").read_bytes() == base_turn


def test_step_prescribed_coils_ip_holds_active_and_ip():
    rng = np.random.default_rng(4)
    n = 16
    n_act = 11
    M = _spd(rng, n)
    resistance = rng.random(n) + 0.2
    voltage = rng.normal(size=n)
    current = rng.normal(size=n)
    mutual = rng.normal(size=n)
    inductance = 2.0e-6
    psi_c_old = M @ current + mutual * 1.0e5
    i_act = rng.normal(size=n_act) * 1.0e6
    ip_given = 1.0e5
    i_new, ip_new, psi_c, _psi_p = step_prescribed_coils_ip(
        M, resistance, current, voltage, 2.0e-3, mutual, inductance,
        ip_given, psi_c_old, i_act, n_act=n_act,
    )
    assert np.array_equal(i_new[:n_act], np.asarray(i_act, dtype=np.float64))
    assert ip_new == ip_given
    rc, _r_p = flux_residual_passive(
        M, resistance, i_new, voltage, 2.0e-3, mutual, inductance, 1.0e-6,
        ip_new, 0.0, psi_c_old, 0.0, n_act=n_act,
    )
    scale = max(float(np.max(np.abs(psi_c))), 1.0)
    assert float(np.max(np.abs(rc))) / scale <= 1.0e-9


def test_step_prescribed_coils_ip_n_act_zero_matches_step_prescribed_ip():
    rng = np.random.default_rng(5)
    n = 6
    M = _spd(rng, n)
    resistance = rng.random(n) + 0.2
    voltage = rng.normal(size=n)
    current = rng.normal(size=n)
    mutual = rng.normal(size=n)
    psi_c = rng.normal(size=n)
    args = (M, resistance, current, voltage, 2.0e-3, mutual, 1.0e-5, 1.0e5, psi_c)
    got = step_prescribed_coils_ip(*args, np.zeros(0), n_act=0)
    ref = step_prescribed_ip(*args)
    assert np.array_equal(got[0], ref[0])
    assert got[1] == ref[1]
    assert np.array_equal(got[2], ref[2])
    assert got[3] == ref[3]


def test_scr_breakdown_ip_line():
    ip_end = 1.0e5
    assert _scr_breakdown_ip_A(1.098, ip_end) is None
    assert _scr_breakdown_ip_A(1.100, ip_end) == pytest.approx(1960.784, abs=5.0e-4)
    assert _scr_breakdown_ip_A(1.15, ip_end) == pytest.approx(50980.39, abs=5.0e-3)
    assert _scr_breakdown_ip_A(1.2000000000000002, ip_end) == 1.0e5
    assert _scr_breakdown_ip_A(1.202, ip_end) is None
    times = [1.098 + 0.002 * k for k in range(1, 52)]
    values = [_scr_breakdown_ip_A(t, ip_end) for t in times]
    assert all(value is not None for value in values)
    assert all(values[i] <= values[i + 1] for i in range(len(values) - 1))


def test_scr_breakdown_ip_requires_scr():
    with pytest.raises(ValueError, match="--scr-breakdown-ip"):
        run(scr_breakdown_ip=True, scenario="/no/such/scenario", t_end_s=0.0)


def test_scr_breakdown_ip_still_rejects_upstream():
    with pytest.raises(ValueError):
        run(
            coil_drive="scr", scr_breakdown_ip=True, ip_schedule="upstream",
            scenario="/no/such/scenario", t_end_s=0.0,
        )


def test_main_parses_scr_breakdown_ip(monkeypatch):
    seen = {}

    def fake_run(*_args, **kwargs):
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main([])
    assert seen["kwargs"]["scr_breakdown_ip"] is False
    a_dina.main(["--coil-drive", "scr", "--scr-breakdown-ip"])
    assert seen["kwargs"]["scr_breakdown_ip"] is True
    assert seen["kwargs"]["coil_drive"] == "scr"


def test_scr_breakdown_ip_line_738():
    ip_end = 73800.0
    assert _scr_breakdown_ip_A(1.098, ip_end) is None
    assert _scr_breakdown_ip_A(1.100, ip_end) == pytest.approx(1447.0588, abs=5.0e-4)
    assert _scr_breakdown_ip_A(1.2000000000000002, ip_end) == 73800.0
    assert _scr_breakdown_ip_A(1.202, ip_end) is None
    times = [1.098 + 0.002 * k for k in range(1, 52)]
    values = [_scr_breakdown_ip_A(t, ip_end) for t in times]
    assert all(value is not None for value in values)
    assert all(values[i] <= values[i + 1] for i in range(len(values) - 1))


def test_scr_breakdown_ip_end_requires_switch():
    with pytest.raises(ValueError, match="--scr-breakdown-ip-end-A"):
        run(scr_breakdown_ip_end_A=73800.0, scenario="/no/such/scenario", t_end_s=0.0)


def test_main_parses_scr_breakdown_ip_end(monkeypatch):
    seen = {}

    def fake_run(*_args, **kwargs):
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main([])
    assert seen["kwargs"]["scr_breakdown_ip_end_A"] is None
    a_dina.main([
        "--coil-drive", "scr", "--scr-breakdown-ip",
        "--scr-breakdown-ip-end-A", "73800",
    ])
    assert seen["kwargs"]["scr_breakdown_ip_end_A"] == 73800.0


def test_scr_accepts_bnd_motion():
    with pytest.raises(Exception) as exc:
        run(
            coil_drive="scr", ptoke0_eu_m=1.60, bnd_motion=True,
            scenario="/no/such/scenario", t_end_s=0.0,
        )
    message = str(exc.value)
    assert "bnd-motion" not in message
    assert "bnd_motion" not in message


def test_scr_bnd_motion_still_rejects_upstream():
    with pytest.raises(ValueError):
        run(
            coil_drive="scr", bnd_motion=True, ip_schedule="upstream",
            scenario="/no/such/scenario", t_end_s=0.0,
        )


def test_main_parses_bnd_motion_with_scr(monkeypatch):
    seen = {}

    def fake_run(*_args, **kwargs):
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main(["--coil-drive", "scr", "--scr-breakdown-ip", "--bnd-motion"])
    assert seen["kwargs"]["bnd_motion"] is True
    assert seen["kwargs"]["coil_drive"] == "scr"
