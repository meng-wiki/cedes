"""Scenario waveforms behind the same calls the shot-file ``Experiment`` answers.

``scalar("Ip", t)`` still returns the scenario plasma current. Predictive runs
wrap this object in ``NoIpExperiment``, which refuses that call. ``coils_at``
returns the eleven poloidal circuits in ampere-turns. ``TF`` is the constant
current that makes ``F_edge`` equal ``R0 * Bt``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cedes.constants import MU0, TWOPI
from cedes.io.adapters.dina_scenario import DinaScenario


@dataclass
class ScenarioDrive:
    scenario: DinaScenario
    t_ms: np.ndarray
    turns: np.ndarray
    F: float
    TF: float
    n_tf: int = 1
    vs_current: np.ndarray | None = None
    disconnected: tuple[int, ...] = ()
    t_offset_ms: float = 0.0
    ecrh_ua: np.ndarray | None = None
    ecrh_uk: np.ndarray | None = None

    def coils_at(self, t_ms: float) -> np.ndarray:
        return self.scenario.coils_Aturns(float(t_ms) * 1.0e-3)

    def coils_series(self, include_vs: bool = True) -> np.ndarray:
        I = np.vstack([self.coils_at(float(t)) for t in self.t_ms])
        if not include_vs:
            return I
        vs = np.zeros(self.t_ms.size) if self.vs_current is None else np.asarray(self.vs_current)
        n_vs = float(self.turns[min(11, self.turns.size - 1)])
        return np.column_stack([I, vs * n_vs])

    def scalar(self, name: str, t_ms: float) -> float:
        t_s = float(t_ms) * 1.0e-3
        if name == "Ip":
            return self.scenario.ip_A(t_s)
        if name == "TF":
            return float(self.TF)
        if name == "Z":
            return 0.0
        if name == "Rp":
            return float(self.scenario.wf.get("rs0", 6.2))
        raise KeyError(name)

    def F_edge(self, t0_ms: float, t1_ms: float, n_tf: int = 1) -> float:
        del t0_ms, t1_ms
        n = int(n_tf or self.n_tf)
        return MU0 * n * float(self.TF) / TWOPI

    def extra_resistance(self, t_ms: float) -> np.ndarray:
        """Single-turn ohms from ``pfres.dat``, held at the last node.

        ``gen`` adds this row onto the single-turn inductance. It is not a
        winding resistance and is not divided by N².
        """
        return self.scenario.pfres_hold_ohm(float(t_ms) * 1.0e-3)

    def feedforward_volts(self, t_ms: float) -> np.ndarray:
        """Eleven supply voltages, volts on the whole winding (per-turn times turns)."""
        per = self.scenario.voltage_per_turn(float(t_ms) * 1.0e-3)
        return per * self.turns[: per.size]


def scenario_drive(scenario: DinaScenario, t_end_s: float = 200.0, dt_s: float = 0.05) -> ScenarioDrive:
    R0 = float(scenario.wf.get("rs0", 6.2))
    Bt = float(scenario.wf.get("bt0", -5.3))
    F = R0 * Bt
    # F = μ0 * N * I_tf / 2π, with N = 1, so the existing F_edge formula is unchanged.
    TF = F * TWOPI / MU0
    n = int(round(t_end_s / dt_s)) + 1
    t_ms = dt_s * 1.0e3 * np.arange(n)
    turns = np.asarray(scenario.turns, dtype=np.float64)
    return ScenarioDrive(
        scenario=scenario,
        t_ms=t_ms,
        turns=turns,
        F=float(F),
        n_tf=1,
        vs_current=np.zeros(n),
        TF=float(TF),
        ecrh_ua=np.zeros((n, 4)),
        ecrh_uk=np.zeros((n, 4)),
    )
