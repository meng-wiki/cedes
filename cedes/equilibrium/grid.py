"""(R, Z) mesh helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.machine.schema import GridSpec


@dataclass(frozen=True)
class Grid:
    R: np.ndarray
    Z: np.ndarray
    RR: np.ndarray
    ZZ: np.ndarray
    dR: float
    dZ: float
    nR: int
    nZ: int

    @property
    def n_int(self) -> int:
        return (self.nR - 2) * (self.nZ - 2)

    @property
    def n_bnd(self) -> int:
        return 2 * self.nR + 2 * (self.nZ - 2)

    @property
    def dA(self) -> float:
        return self.dR * self.dZ


def build_grid(spec: GridSpec) -> Grid:
    R = np.linspace(spec.Rmin, spec.Rmax, spec.nR, dtype=np.float64)
    Z = np.linspace(spec.Zmin, spec.Zmax, spec.nZ, dtype=np.float64)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    return Grid(
        R=R, Z=Z, RR=RR, ZZ=ZZ,
        dR=float(R[1] - R[0]), dZ=float(Z[1] - Z[0]),
        nR=int(spec.nR), nZ=int(spec.nZ),
    )


def interior_indices(nR: int, nZ: int) -> tuple[np.ndarray, np.ndarray]:
    iR, iZ = np.meshgrid(np.arange(1, nR - 1), np.arange(1, nZ - 1), indexing="ij")
    return iR.ravel().astype(np.int32), iZ.ravel().astype(np.int32)


def boundary_indices(nR: int, nZ: int) -> tuple[np.ndarray, np.ndarray]:
    """Boundary nodes in order: bottom, right, top, left."""
    iR: list[int] = []
    iZ: list[int] = []
    for i in range(nR):
        iR.append(i)
        iZ.append(0)
    for j in range(1, nZ):
        iR.append(nR - 1)
        iZ.append(j)
    for i in range(nR - 2, -1, -1):
        iR.append(i)
        iZ.append(nZ - 1)
    for j in range(nZ - 2, 0, -1):
        iR.append(0)
        iZ.append(j)
    return np.asarray(iR, dtype=np.int32), np.asarray(iZ, dtype=np.int32)


def unflatten_rz(vec: np.ndarray, nR: int, nZ: int) -> np.ndarray:
    """Restore a column-stacked (iR, iZ) array written in C order."""
    return np.asarray(vec, dtype=np.float64).reshape((nR, nZ), order="C")
