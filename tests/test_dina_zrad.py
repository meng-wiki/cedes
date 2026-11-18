"""ZRAD k=1 from machines/imp/sp{Z}.dat. No invented res."""

from pathlib import Path

import numpy as np

from cedes.transport.atomic import _hermite, _sp_raw, zrad_k1
from cedes.transport.dina_energy import q_imp_of, q_imp_species

IMP = Path("/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/machines/imp")


def test_hermite_matches_the_node():
    _z, logt, data = _sp_raw(str(IMP / "sp4.dat"))
    x = float(logt[5])
    got = _hermite(x, logt, data[0, 4], data[0, 5])
    assert np.isclose(got, data[0, 4, 5])


def test_res_follows_temperature_and_the_prefactor():
    path = IMP / "sp4.dat"
    cold = zrad_k1(path, 0.05)
    hot = zrad_k1(path, 5.0)
    assert cold != hot
    te0 = np.full(3, 5.0e3)  # eV; ZRAD receives te0*1e-3 keV
    pne = np.ones(3)
    q = q_imp_of(pne, te0, [(str(path), 0.02)])
    res = zrad_k1(path, 5.0)
    expect = res * 1.0 * 0.02 * 1.0e6 * 6.25e-4
    assert np.allclose(q, expect)
    assert not np.allclose(q, 0.0)


class _Wave:
    def __init__(self, value):
        self.value = value

    def at(self, _t):
        return self.value


class _Scenario:
    def __init__(self, **gamma):
        self.gamma = {name: _Wave(value) for name, value in gamma.items()}
        self.z_imp4 = 10


def test_equil_reads_only_the_gamma_calls_that_run(tmp_path):
    for name in ("sp4.dat", "sp74.dat", "sp18.dat", "sp10.dat"):
        (tmp_path / name).write_text((IMP / name).read_text())
    sc = _Scenario(gamma_z=0.01, gamma_z1=0.02, gamma_z2=1.0e-5, gamma_z3=1.0e-4, gamma_z4=1.0e-3)
    early = q_imp_species(tmp_path, sc, 1000.0)
    late = q_imp_species(tmp_path, sc, 4000.0)
    assert [Path(p).name for p, _c in early] == ["sp74.dat"]
    assert [Path(p).name for p, _c in late] == ["sp4.dat", "sp74.dat", "sp18.dat", "sp10.dat"]
    assert early[0][1] == 1.0e-5
