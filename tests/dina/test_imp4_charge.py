"""Fourth impurity charge is an argument. Ohmic helium is 2; 15MA neon stays 10."""

import os
from pathlib import Path

import numpy as np
import pytest

from cedes.dina.transport import quasineutral


def _imp() -> str:
    root = os.environ.get("DINA_ROOT")
    if not root:
        pytest.skip("DINA_ROOT is not set")
    return str(Path(root) / "machines" / "imp")


def _case():
    te = np.full(5, 1.0e4)
    n_d = np.full(5, 1.0e19)
    zero = np.zeros(5)
    frac = {"Be": 0.0, "W": 0.0, "Ar": 0.0, "Ne": 0.1}
    return n_d, zero, te, frac


def test_z4_helium_fully_stripped():
    n_d, zero, te, frac = _case()
    ch = quasineutral(n_d, zero, zero, te, frac, _imp(), z4=2)
    expect = (1.0 + 0.1 * 4.0) / (1.0 + 0.1 * 2.0)
    got = float(ch.zeff[0])
    assert abs(got - expect) / expect <= 1.0e-3


def test_z4_ten_matches_default():
    n_d, zero, te, frac = _case()
    imp = _imp()
    named = quasineutral(n_d, zero, zero, te, frac, imp, z4=10)
    default = quasineutral(n_d, zero, zero, te, frac, imp)
    assert np.array_equal(named.ne, default.ne)
    assert np.array_equal(named.zeff, default.zeff)
    assert np.array_equal(named.q_line, default.q_line)


def test_z4_float_ten_reads_sp10():
    n_d, zero, te, frac = _case()
    imp = _imp()
    whole = quasineutral(n_d, zero, zero, te, frac, imp, z4=10)
    floated = quasineutral(n_d, zero, zero, te, frac, imp, z4=10.0)
    assert np.array_equal(floated.ne, whole.ne)
    assert np.array_equal(floated.zeff, whole.zeff)
    assert np.array_equal(floated.q_line, whole.q_line)
