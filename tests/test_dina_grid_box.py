"""The ITER box is the same rectangle DINA puts on the 65×129 grid."""

from pathlib import Path

from cedes.io.adapters.tokamak_config import load_machine

DINA = Path("/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow")
MACHINE = Path("/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat")


def _gridrange_bounds(path: Path) -> tuple[float, float, float, float]:
    nums = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 1:
            try:
                nums.append(float(parts[0]))
            except ValueError:
                continue
    zmin, zmax, rmin, rmax = nums[-4:]
    return rmin, rmax, zmin, zmax


def test_box_matches_gridrange_and_parf2():
    rmin, rmax, zmin, zmax = _gridrange_bounds(DINA / "python/data/iter/green/gridrange.flat")
    again = _gridrange_bounds(DINA / "imas/eq_test/gridrange.flat")
    assert (rmin, rmax, zmin, zmax) == (3.0, 9.0, -6.0, 6.0)
    assert again == (rmin, rmax, zmin, zmax)
    machine = load_machine(MACHINE, nR=65, nZ=129)
    assert machine.grid.Rmin == rmin
    assert machine.grid.Rmax == rmax
    assert machine.grid.Zmin == zmin
    assert machine.grid.Zmax == zmax
    assert machine.grid.nR == 65
    assert machine.grid.nZ == 129
