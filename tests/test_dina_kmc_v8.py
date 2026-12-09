"""v8 controller pieces from this clone's t15_2.c."""

import numpy as np

from cedes.control.dina_kmc_v8 import (
    DIV_VS_GAIN, V8State, c_eob_e2, divertor_voltage, eob_saturation,
    ip_reference_MA, limiter_kappa,
)


def test_ip_reference_uses_scr_data_from_40s():
    assert ip_reference_MA(10.0, 12.0, 5.0, 0.5) == 2.5
    assert ip_reference_MA(40.0, 12.0, 5.0, 0.5) == 12.0
    assert ip_reference_MA(10.0, 12.0, 5.0, 1.0) == 12.0


def test_c_eob_e2_is_one_after_40s_when_ue_is_low():
    assert c_eob_e2(50.0, 0.2, 0.4) == 1.0
    assert c_eob_e2(10.0, 0.2, 0.4) == 0.4


def test_divertor_voltage_carries_ue_and_c_eob_e2():
    y = np.array([10.0, -4.0])
    scale = eob_saturation(1.5e6, 5.0)
    assert abs(scale - 0.5) < 1e-12
    got = divertor_voltage(y, 1.0, c_eob_e2(10.0, 1.0, scale))
    assert np.allclose(got, y * 0.5)
    held = divertor_voltage(y, 0.2, c_eob_e2(50.0, 0.2, scale))
    assert np.allclose(held, y * 1.0 * 0.2)
    assert ip_reference_MA(10.0, 8.0, 3.0, 1.0) == 8.0


def test_kappa_gain_and_z_hold_and_ip_integral():
    assert limiter_kappa(0.1, 2.0) == 0.2
    st = V8State()
    assert st.vs_gain(False, 0.8) == 0.8
    assert st.vs_gain(True, 0.8) == DIV_VS_GAIN
    assert st.vs3_extra(0.02, False) == 0.0
    assert st.vs3_extra(0.02, True) == 0.0
    extra = st.vs3_extra(0.05, True)
    assert extra == 1300.0 * (0.05 - 0.02)
    held, volts = st.ip_integral(1.0, 0.2, False, 0.0, 4200.0)
    assert held == 0.0
    assert volts.sum() == 0.0
    ipint, volts = st.ip_integral(1.2, 0.2, True, 0.0, 4200.0)
    assert abs(ipint - 0.2 * 0.2 / 5.0) < 1e-12
    assert volts[4] == 0.0
    frozen, _ = st.ip_integral(1.4, 1.0, True, 4200.0, 4200.0)
    assert frozen == ipint
