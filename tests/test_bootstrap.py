"""Bootstrap coefficients and the non-inductive source built from them."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.transport.bootstrap import (
    bootstrap_jb, control_volume_source, enclosed_current, redl_coefficients, sauter_coefficients,
)


def test_sauter_collisionless_values():
    # ν* = 0, Z = 1, f_t = 0.5: L31 = F31(0.5) from Sauter 1999 eq. 14.
    L31, L32, L34, a = (float(np.asarray(x)) for x in sauter_coefficients(0.5, 0.0, 0.0, 1.0))
    assert L31 == pytest.approx(1.7 * 0.5 - 0.95 * 0.25 + 0.15 * 0.125 + 0.1 * 0.0625)
    assert L34 == pytest.approx(L31)
    assert a == pytest.approx(-1.17 * 0.5 / (1.0 - 0.11 - 0.0475))
    # No trapped particles, no bootstrap; strong collisions kill it too.
    z = [float(np.asarray(x)) for x in sauter_coefficients(0.0, 0.1, 0.1, 2.5)[:3]]
    assert np.allclose(z, 0.0)
    hi = [abs(float(np.asarray(x))) for x in sauter_coefficients(0.5, 1e6, 1e6, 2.5)[:3]]
    assert max(hi) < 1e-3


def test_redl_close_to_sauter_in_banana_regime():
    for ft in (0.3, 0.5, 0.7):
        s = sauter_coefficients(ft, 0.01, 0.01, 2.5)
        r = redl_coefficients(ft, 0.01, 0.01, 2.5)
        assert abs(float(r[0]) - float(s[0])) / float(s[0]) < 0.15
        assert float(r[2]) == float(r[0])
        assert np.sign(float(r[1])) == np.sign(float(s[1]))


def _profiles(shape=1.0):
    rho = np.linspace(0.0, 1.0, 65)
    q = 1.0 + 3.0 * rho ** 2
    eps = 0.6 * rho
    ft = np.clip(1.46 * np.sqrt(eps), 0.0, 0.9)
    ne = 1e19 * (0.4 + 0.6 * (1.0 - rho ** 2) ** shape)
    te = 20.0 + 700.0 * (1.0 - rho ** 2) ** (1.5 * shape)
    return rho, q, eps, ft, ne, te


def test_peaked_profiles_drive_current_along_ip_and_flat_ones_none():
    rho, q, eps, ft, ne, te = _profiles()
    args = (rho, q, 0.3, np.full_like(rho, 0.9), np.full_like(rho, 0.8), eps, ft)
    jb = np.asarray(bootstrap_jb(*args, ne, te, 0.6, 2.5, 0.625, 1.42))
    assert jb[0] == 0.0 and np.all(jb[1:-1] > 0.0)
    flat = np.asarray(bootstrap_jb(*args, np.full_like(rho, 1e19), np.full_like(rho, 500.0), 0.6, 2.5, 0.625, 1.42))
    assert np.max(np.abs(flat)) < 1e-6 * np.max(jb)
    # Sign of F (field direction) does not flip the current relative to Ip.
    jb_neg = np.asarray(bootstrap_jb(rho, q, 0.3, -np.full_like(rho, 0.9), np.full_like(rho, 0.8), eps, ft,
                                     ne, te, 0.6, 2.5, 0.625, 1.42))
    assert np.allclose(jb_neg, jb)


def test_enclosed_current_and_source_bookkeeping():
    rho = np.linspace(0.0, 1.0, 65)
    V = 2.0 * rho ** 2
    F = np.full_like(rho, -0.9)
    jb = np.ones_like(rho)
    inv_r2, B2 = np.full_like(rho, 2.0), np.full_like(rho, 0.5)
    I = np.asarray(enclosed_current(rho, V, jb, F, inv_r2, B2))
    # density = 1·0.9·2/0.5/2π, integrated over V = 2.
    assert I[-1] == pytest.approx(0.9 * 2.0 / 0.5 / (2.0 * np.pi) * 2.0)
    s = np.asarray(control_volume_source(rho, I, F))
    assert np.sum(s * F) == pytest.approx(I[-1])
