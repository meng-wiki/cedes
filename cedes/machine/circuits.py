"""How many circuits a machine has, and which of them are prescribed.

EXL-50U is 13 active circuits (11 current-prescribed, one vertical-stability
voltage, one shorted) plus 180 passive conductors. ITER 15MA is 12 active
circuits (11 poloidal supplies and VS3) plus 102 passive conductors. The
numbers come from the machine description and the ``circuits`` block. When
that block is the EXL-50U one, every index below is the value the solver
used to write literally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CircuitLayout:
    n_active: int
    prescribed: tuple[int, ...]
    vs: tuple[int, ...]
    shorted: tuple[int, ...]
    voltage_driven: tuple[int, ...]
    n_passive: int
    turns: tuple[float, ...]
    series_sign: tuple[float, ...]

    @property
    def i_vs(self) -> int:
        return int(self.vs[0]) if self.vs else -1

    @property
    def i_free(self) -> int:
        """First conductor that is not in the base current-prescribed set.

        On both machines that index is the vertical-stability circuit.
        """
        if not self.prescribed:
            return 0
        return int(max(self.prescribed) + 1)

    @property
    def i_short(self) -> int:
        return int(self.shorted[0]) if self.shorted else -1


def _one_based(values) -> tuple[int, ...]:
    return tuple(int(v) - 1 for v in values)


def series_signs(machine) -> tuple[float, ...]:
    """Sign of the summed winding direction in each circuit. VS3L is negative."""
    out = []
    for circ in machine.circuits:
        total = 0.0
        for kid in circ.coil_ids:
            total += float(machine.coils[kid].turns_signed)
        if not circ.coil_ids:
            total = 1.0
        out.append(1.0 if total >= 0.0 else -1.0)
    return tuple(out)


def layout_from_config(cfg, turns, n_passive: int, machine=None) -> CircuitLayout:
    turns_a = np.asarray(turns, dtype=np.float64).ravel()
    n_active = int(turns_a.size)
    block = {}
    if cfg is not None:
        block = cfg.get("circuits", default=None) or {}
    if any(k in block for k in ("known_current", "voltage_driven", "shorted", "vs")):
        prescribed = _one_based(block.get("known_current", []))
        voltage = _one_based(block.get("voltage_driven", []))
        shorted = _one_based(block.get("shorted", []))
        vs = _one_based(block["vs"]) if "vs" in block else voltage
    else:
        # EXL-50U implicit layout: circuits 1–11 prescribed, 12 is VS, 13 is shorted.
        prescribed = tuple(range(min(11, n_active)))
        voltage = (11,) if n_active > 11 else tuple()
        shorted = (12,) if n_active > 12 else tuple()
        vs = voltage
    signs = series_signs(machine) if machine is not None else tuple(1.0 for _ in range(n_active))
    if len(signs) < n_active:
        signs = signs + tuple(1.0 for _ in range(n_active - len(signs)))
    return CircuitLayout(
        n_active=n_active,
        prescribed=prescribed,
        vs=vs,
        shorted=shorted,
        voltage_driven=voltage,
        n_passive=int(n_passive),
        turns=tuple(float(x) for x in turns_a),
        series_sign=signs[:n_active],
    )


def n_active_of(tables) -> int:
    return int(np.shape(tables.G_circ)[0])


def layout_of(cfg, turns, tables, machine=None) -> CircuitLayout:
    """Layout consistent with the Green's tables already built for ``tables``."""
    n_active = n_active_of(tables)
    n_e = int(np.shape(tables.M_ee)[0])
    turns_a = np.asarray(turns, dtype=np.float64).ravel()
    if turns_a.size < n_active:
        raise ValueError(f"turns has length {turns_a.size}, the machine has {n_active} circuits")
    return layout_from_config(cfg, turns_a[:n_active], n_e - n_active, machine)
