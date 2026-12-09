"""Ohmic conductivity normalisation. The numbers are the §1.3 formulas."""

import math

import numpy as np

from cedes.dina.transport import chi_ohmic_scaled, tau_ohmic_neo, update_zhib


def test_zhib_unchanged_when_times_match():
    zhib = 0.45
    assert update_zhib(zhib, 1.2, 1.2) == zhib


def test_zhib_scales_when_energy_time_doubles():
    zhib = 0.45
    got = update_zhib(zhib, 2.4, 1.2)
    assert abs(got - 1.25 * zhib) / zhib <= 1.0e-12


def test_tau_ohmic_neo_hand():
    nbar20, ip_A, R, a, kappa, bt = 0.5, 1.5e6, 6.2, 1.8, 1.4, 2.65
    gamma = 0.5 * math.pi * 1.8 ** 2 / 1.5
    expect = (
        0.14 * 1.4 * (1.8 * 6.2) * (2.65 ** 1.1) * gamma
        / (1.0 + 0.64 * 2.65 * 1.4 ** 2 * gamma ** 2)
    )
    got = tau_ohmic_neo(nbar20, ip_A, R, a, kappa, bt)
    assert abs(got - expect) / abs(expect) <= 1.0e-12


def test_chi_units_at_axis():
    chi_e, chi_i = chi_ohmic_scaled(np.array([0.0]), 2.0, 1.0, 1.0)
    assert abs(float(chi_e[0]) - 1.2) <= 1.0e-12
    assert abs(float(chi_i[0]) - 2.4) <= 1.0e-12
