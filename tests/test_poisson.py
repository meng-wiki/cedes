"""Discrete Grad–Shafranov operator, manufactured solution."""

from __future__ import annotations

import numpy as np

from cedes.equilibrium.poisson import PoissonSolver


def _psi_and_dstar(R, Z):
    R0, R1 = float(R[0]), float(R[-1])
    Z0, Z1 = float(Z[0]), float(Z[-1])
    kR = np.pi / (R1 - R0)
    kZ = np.pi / (Z1 - Z0)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    f = np.sin(kR * (RR - R0))
    g = np.sin(kZ * (ZZ - Z0))
    fp = kR * np.cos(kR * (RR - R0))
    fpp = -(kR ** 2) * f
    gpp = -(kZ ** 2) * g
    psi = f * g
    dstar = (fpp - fp / RR) * g + f * gpp
    return psi, dstar


def _rel(nR, nZ):
    R = np.linspace(0.2, 1.8, nR)
    Z = np.linspace(-1.2, 1.2, nZ)
    psi, exact = _psi_and_dstar(R, Z)
    got = np.asarray(PoissonSolver.build(R, Z).apply(psi))
    ref = exact[1:-1, 1:-1]
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def test_second_order():
    coarse = _rel(33, 65)
    fine = _rel(65, 129)
    ratio = coarse / fine
    assert 3.2 < ratio < 4.8
    assert fine < 1e-3
