"""Discharge sequence: vacuum, zero-dimensional breakdown, limiter, diverted, H, termination.

Switching uses the scenario clocks and thresholds. ``dt_term.dat`` is absent
from 15MA_40ka, so the termination density drop does not wait on it
(``dt_term_h = 0``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Sequence:
    t_vacuum_s: float = 1.1
    t_2d_s: float = 3.5
    ip_div_A: float = 3.3e6
    t_rampup_s: float = 75.0
    ics1_eob_A: float = 44.0e3
    dtpl_term_s: float = 70.0
    ip_end_A: float = 1.5e6
    dt_end_s: float = 50.0
    phase: str = "vacuum"
    t_term_s: float | None = None
    dt_term_h: float = 0.0
    note: str = "dt_term.dat is not in 15MA_40ka; dt_term_h = 0"

    def update(self, t_s: float, ip_A: float, diverted: bool, h_mode: bool, i_cs1_per_turn: float) -> str:
        if self.phase == "terminated":
            if abs(float(ip_A)) <= abs(self.ip_end_A):
                self.phase = "stop"
            elif self.t_term_s is not None and float(t_s) - self.t_term_s > self.dt_end_s:
                self.phase = "stop"
            return self.phase
        if self.phase == "stop":
            return self.phase
        if float(t_s) < self.t_vacuum_s:
            self.phase = "vacuum"
        elif float(t_s) < self.t_2d_s:
            self.phase = "zerod"
        else:
            if abs(float(i_cs1_per_turn)) >= abs(self.ics1_eob_A) and self.t_term_s is None:
                self.t_term_s = float(t_s)
                self.phase = "termination"
            elif self.t_term_s is not None:
                self.phase = "termination"
            elif h_mode:
                self.phase = "H"
            elif diverted or abs(float(ip_A)) >= abs(self.ip_div_A):
                self.phase = "diverted" if diverted else "limiter"
            else:
                self.phase = "limiter"
        return self.phase

    @property
    def force_l_mode(self) -> bool:
        return self.phase in ("termination", "stop")

    def in_divertor_control(self, ip_A: float) -> bool:
        return abs(float(ip_A)) >= abs(self.ip_div_A)
