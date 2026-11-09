"""Conductive-loss time fed to the ohmic zhib update.

The boundary flux is the last face of ``_conduction_step``. ``tau_e`` in the
history stays W/P_oh; this module only checks the new helpers.
"""

import numpy as np

from cedes.constants import E_CHARGE
from cedes.dina.transport import (
    _conduction_step,
    edge_conduction_power,
    rho_grid,
    shell_dV,
    tau_conductive,
    update_zhib,
)


def _nodal_volume(R, kappa, a, rho):
    dV = shell_dV(R, kappa, a, rho)
    vol = np.zeros_like(rho)
    vol[0] = 0.5 * dV[0]
    vol[-1] = 0.5 * dV[-1]
    vol[1:-1] = 0.5 * (dV[:-1] + dV[1:])
    return vol


def test_edge_flux_matches_energy_left_in_the_solver():
    rho = rho_grid()
    R, a, kappa = 6.2, 1.0, 1.1
    T = 25.0 + 500.0 * (1.0 - rho ** 2)
    n = np.full_like(rho, 1.0e19)
    chi = np.full_like(rho, 0.5)
    vol = _nodal_volume(R, kappa, a, rho)
    dt = 1.0e-3
    t_edge = 25.0
    Tn = _conduction_step(rho, T, n, chi, vol, a, np.zeros_like(rho), dt, t_edge)
    m = rho.size - 1
    lost = float(np.sum(1.5 * E_CHARGE * n[:m] * vol[:m] * (Tn[:m] - T[:m]) / dt))
    power = edge_conduction_power(rho, Tn, n, chi, R, a, kappa, t_edge)
    assert abs(lost + power) / abs(power) <= 1.0e-10


def test_chi_below_floor_matches_the_floor():
    rho = rho_grid()
    T = 25.0 + 200.0 * (1.0 - rho ** 2)
    n = np.full_like(rho, 2.0e19)
    low = edge_conduction_power(rho, T, n, np.full_like(rho, 1.0e-12), 6.2, 1.0, 1.1, 25.0)
    floor = edge_conduction_power(rho, T, n, np.full_like(rho, 1.0e-5), 6.2, 1.0, 1.1, 25.0)
    assert low == floor


def test_tau_conductive_matches_upstream_tene():
    got = tau_conductive(1.0e6, 3.0e5, 2.0e5, 1.2)
    expect = 1.0e6 / (5.0e5 + 0.01)
    assert abs(got - expect) / expect <= 1.0e-12
    assert tau_conductive(1.0e6, 0.0, 0.0, 1.2) == 1.0e8
    capped = update_zhib(1.0, 1.0e8, 1.0)
    assert capped == 1.0 * (0.75 + 0.25 * 10.0)
    assert tau_conductive(1.0e6, -0.02, 0.0, 1.7) == 1.7


def test_update_zhib_fixed_point_when_times_match():
    for z, tau in ((0.45, 1.2), (12.0, 0.08), (3.0, 10.0)):
        assert update_zhib(z, tau, tau) == z
