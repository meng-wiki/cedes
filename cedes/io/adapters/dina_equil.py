"""Read a legacy equil text checkpoint into SI quantities.

The on-disk layout and the scale factors below belong to that file format.
Nothing in the equilibrium or transport solvers imports this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cedes.equilibrium.grid import unflatten_rz


@dataclass(frozen=True)
class UnitScale:
    k_psi: float
    k_p: float
    k_f: float
    i_circ: float
    i_pass: float

    @classmethod
    def from_json(cls, path: str | Path) -> "UnitScale":
        raw = json.loads(Path(path).read_text())
        return cls(
            k_psi=float(raw["k_psi"]),
            k_p=float(raw["k_p"]),
            k_f=float(raw["k_f"]),
            i_circ=float(raw.get("I_circ_scale", 1.0)),
            i_pass=float(raw.get("I_pass_scale", 1.0)),
        )


@dataclass
class EquilCheckpoint:
    t_ms: float
    Ip: float
    s_nodes: np.ndarray
    pprime: np.ndarray
    ffprime: np.ndarray
    I_circ: np.ndarray
    I_pass: np.ndarray
    R_mag: float
    Z_mag: float
    psi: np.ndarray
    psi_pl: np.ndarray
    a_m: float
    nR: int
    nZ: int


def _take(tokens: list[str], i: int, n: int) -> tuple[int, np.ndarray]:
    out = np.empty(n, dtype=np.float64)
    for k in range(n):
        out[k] = float(tokens[i + k])
    return i + n, out


def load_equil_txt(path: str | Path, units: UnitScale) -> EquilCheckpoint:
    tokens = Path(path).read_text().split()
    i = 0
    tt = float(tokens[i]); i += 1
    tpl = float(tokens[i]); i += 1
    n_tab = int(round(float(tokens[i]))); i += 1
    i, pstab = _take(tokens, i, n_tab)
    i, pptab = _take(tokens, i, n_tab)
    i, fptab = _take(tokens, i, n_tab)
    n_pass = int(round(float(tokens[i]))); i += 1
    i, tcam = _take(tokens, i, n_pass)
    n_pf = int(round(float(tokens[i]))); i += 1
    i, pf = _take(tokens, i, n_pf)
    rmag = float(tokens[i]); i += 1
    zmag = float(tokens[i]); i += 1
    i, _dmn = _take(tokens, i, n_tab)
    nR = int(round(float(tokens[i]))); i += 1
    nZ = int(round(float(tokens[i]))); i += 1
    i, psi_col = _take(tokens, i, nR * nZ)
    i, pspl = _take(tokens, i, nR * nZ)
    eu = float(tokens[i]); i += 1
    cm = 0.01
    # Positions in this file are centimetres when the major radius exceeds 5.
    if abs(rmag) > 5.0:
        rmag *= cm
        zmag *= cm
        eu = eu * cm if abs(eu) > 5.0 else eu
    k_psi = units.k_psi if abs(units.k_psi) > 1e-30 else 1.0
    return EquilCheckpoint(
        t_ms=float(tt),
        Ip=float(tpl) * 1.0e3,
        s_nodes=pstab,
        pprime=units.k_p * pptab,
        ffprime=units.k_f * fptab,
        I_circ=pf * units.i_circ,
        I_pass=tcam * units.i_pass,
        R_mag=float(rmag),
        Z_mag=float(zmag),
        psi=unflatten_rz(psi_col, nR, nZ) / k_psi,
        psi_pl=unflatten_rz(pspl, nR, nZ) / k_psi,
        a_m=float(eu),
        nR=nR,
        nZ=nZ,
    )
