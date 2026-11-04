"""Coil, vessel and grid description used while building response tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Coil:
    name: str
    R_fil: np.ndarray
    Z_fil: np.ndarray
    dR: float
    dZ: float
    turns_signed: float
    circuit: int
    nR_fil: int = 1
    nZ_fil: int = 1
    Rc: float = 0.0
    Zc: float = 0.0
    W: float = 0.0
    H: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0


@dataclass
class Circuit:
    name: str
    coil_ids: list[int]
    resistance: float


@dataclass
class PassiveElement:
    name: str
    R: float
    Z: float
    dR: float
    dZ: float
    resistance: float
    R_fil: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Z_fil: np.ndarray = field(default_factory=lambda: np.zeros(0))
    turns_signed: float = 1.0
    nR_fil: int = 1
    nZ_fil: int = 1
    W: float = 0.0
    H: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0


@dataclass
class FluxLoop:
    R: float
    Z: float


@dataclass
class MagneticProbe:
    """Pick-up probe. ``angle`` is the direction of B_parallel, radians from +R."""

    R: float
    Z: float
    angle: float
    length: float
    n_segments: int = 1


@dataclass
class Limiter:
    R: np.ndarray
    Z: np.ndarray


@dataclass
class GridSpec:
    Rmin: float = 0.05
    Rmax: float = 2.5
    Zmin: float = -2.0
    Zmax: float = 2.0
    nR: int = 65
    nZ: int = 129

    @property
    def dR(self) -> float:
        return (self.Rmax - self.Rmin) / (self.nR - 1)

    @property
    def dZ(self) -> float:
        return (self.Zmax - self.Zmin) / (self.nZ - 1)


@dataclass
class MachineDescription:
    name: str
    coils: list[Coil]
    circuits: list[Circuit]
    passives: list[PassiveElement]
    limiter: Limiter
    grid: GridSpec
    loops: list[FluxLoop] = field(default_factory=list)
    probes: list[MagneticProbe] = field(default_factory=list)
    probe_segments: int = 1

    @property
    def n_coil(self) -> int:
        return len(self.coils)

    @property
    def n_circ(self) -> int:
        return len(self.circuits)

    @property
    def n_pass(self) -> int:
        return len(self.passives)


def filamentize_rectangle(
    Rc: float,
    Zc: float,
    W: float,
    H: float,
    nR: int,
    nZ: int,
    alpha: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform filaments on a parallelogram cross-section.

    ``alpha`` is the angle of the height side, ``beta`` the angle of the
    width side, both in radians from the +R axis.
    """
    nR = max(int(nR), 1)
    nZ = max(int(nZ), 1)
    r_lb = Rc - 0.5 * (W * np.cos(beta) + H * np.cos(alpha))
    z_lb = Zc - 0.5 * (W * np.sin(beta) + H * np.sin(alpha))
    dr = H / float(nZ)
    ddr = W / float(nR)
    Rs = np.empty(nR * nZ, dtype=np.float64)
    Zs = np.empty(nR * nZ, dtype=np.float64)
    kk = 0
    for i in range(nZ):
        r0 = r_lb + dr * (i + 0.5) * np.cos(alpha)
        z0 = z_lb + dr * (i + 0.5) * np.sin(alpha)
        for j in range(nR):
            Rs[kk] = r0 + ddr * (j + 0.5) * np.cos(beta)
            Zs[kk] = z0 + ddr * (j + 0.5) * np.sin(beta)
            kk += 1
    return Rs, Zs
