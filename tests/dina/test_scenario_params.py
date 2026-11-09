"""Scenario scalars that used to be the 15MA literals."""

import os
from pathlib import Path

import pytest

from cedes.io.adapters.dina_scenario import load_scenario

_CASES = {
    "15MA_40ka": {
        "bt0_T": 5.3,
        "tt_kavin_s": 3.5,
        "tt_rampup_s": 75.0,
        "ip_div_A": 3.3e6,
        "ref_ramp_s": 3.0,
        "tcont2_s": 2.0,
        "dtcont2_s": 0.3,
        "max_vs_lim": 0.25,
        "c_a_tpl1": 5.0,
        "t_tran2d_s": 3.5,
        "ics1_eob_A": 44.0e3,
        "bohm_gbohm": 1,
        "key_t11": 1,
        "dens_ext": 1,
        "g1": (4.223, -3.792),
        "g2": (5.565, -4.404),
        "z_imp4": 10,
    },
    "7.5MA_30ka_ohmic": {
        "bt0_T": 2.65,
        "tt_kavin_s": 1.3,
        "tt_rampup_s": 30.0,
        "ip_div_A": 3.2e6,
        "ref_ramp_s": 1.0,
        "tcont2_s": 1.9,
        "dtcont2_s": 0.3,
        "max_vs_lim": 0.3,
        "c_a_tpl1": 5.0,
        "t_tran2d_s": 1.3,
        "ics1_eob_A": 29.0e3,
        "bohm_gbohm": 0,
        "key_t11": 0,
        "dens_ext": 0,
        "g1": (4.245, -3.747),
        "g2": (5.565, -4.254),
        "z_imp4": 2,
    },
}


def _root() -> Path:
    root = os.environ.get("DINA_ROOT")
    if not root:
        pytest.skip("DINA_ROOT is not set")
    return Path(root)


@pytest.mark.parametrize("name", list(_CASES))
def test_scenario_table(name):
    expect = _CASES[name]
    sc = load_scenario(_root() / "machines" / "iter" / name)
    assert sc.bt0_T == expect["bt0_T"]
    assert sc.tt_kavin_s == expect["tt_kavin_s"]
    assert sc.tt_rampup_s == expect["tt_rampup_s"]
    assert sc.ip_div_A == expect["ip_div_A"]
    assert sc.ref_ramp_s == expect["ref_ramp_s"]
    assert sc.tcont2_s == expect["tcont2_s"]
    assert sc.dtcont2_s == expect["dtcont2_s"]
    assert sc.max_vs_lim == expect["max_vs_lim"]
    assert sc.c_a_tpl1 == expect["c_a_tpl1"]
    assert sc.t_tran2d_s == expect["t_tran2d_s"]
    assert sc.ics1_eob_A == expect["ics1_eob_A"]
    assert sc.bohm_gbohm == expect["bohm_gbohm"]
    assert sc.key_t11 == expect["key_t11"]
    assert sc.transp_ext[1] == expect["dens_ext"]
    gaps = sc.codeparam_gaps_m
    assert gaps is not None
    assert (gaps[0, 0], gaps[0, 1]) == expect["g1"]
    assert (gaps[1, 0], gaps[1, 1]) == expect["g2"]
    assert sc.z_imp4 == expect["z_imp4"]
