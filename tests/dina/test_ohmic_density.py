"""Density stays a prescribed waveform. This scenario has no particle equation."""

import os
from pathlib import Path

import numpy as np
import pytest

from cedes.dina.a_dina import _init_profiles, _scale_densities, _target_density
from cedes.dina.transport import shell_dV, volume_average
from cedes.io.adapters.dina_scenario import load_scenario


def test_density_prescribed_no_pde():
    root = os.environ.get("DINA_ROOT")
    if not root:
        pytest.skip("DINA_ROOT is not set")
    sc = load_scenario(Path(root) / "machines" / "iter" / "7.5MA_30ka_ohmic")
    t0 = 1.1
    n_d0 = _target_density(sc, t0, "n_d")
    rho, _enc, _te, _ti, nD, nT, _nHe = _init_profiles(1.0e5, 25.0, 25.0, n_d0, 0.0)
    shape0 = nD / nD[0]
    R, kappa, a = 6.2, 1.2, 1.5
    for k in range(20):
        t = 1.1 + 0.05 * k
        nD, nT = _scale_densities(
            nD, nT, R, kappa, a, rho,
            _target_density(sc, t, "n_d"), _target_density(sc, t, "dens"),
        )
        dV = shell_dV(R, kappa, a, rho)
        n_d = _target_density(sc, t, "n_d")
        got = volume_average(nD, dV)
        assert abs(got - n_d) / n_d <= 1.0e-12
        assert float(np.max(nT)) <= 1.0e10
        assert np.allclose(nD / nD[0], shape0, rtol=1.0e-12, atol=0.0)
    root_py = Path(__file__).resolve().parents[2] / "cedes" / "dina"
    blob = "\n".join(p.read_text(encoding="utf-8") for p in root_py.rglob("*.py"))
    assert "particle" not in blob
    assert "TP(" not in blob
