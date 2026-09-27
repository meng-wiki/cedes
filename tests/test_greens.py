"""Green function identities."""

from __future__ import annotations

import numpy as np

from cedes.constants import MU0
from cedes.machine.greens import greens_psi


def test_reciprocity():
    a = greens_psi(1.2, 0.3, 0.7, -0.4)
    b = greens_psi(0.7, -0.4, 1.2, 0.3)
    assert abs(a - b) / abs(a) < 1e-13


def test_far_field_dipole():
    Rc, Ic_area = 0.05, np.pi * 0.05 ** 2
    R, Z = 8.0, 6.0
    got = greens_psi(R, Z, Rc, 0.0)
    moment = Ic_area
    r2 = R ** 2 + Z ** 2
    analytic = (MU0 / (4.0 * np.pi)) * moment * R ** 2 / r2 ** 1.5
    assert abs(got - analytic) / abs(analytic) < 1e-4
