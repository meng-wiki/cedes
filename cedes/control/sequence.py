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
    # First free-boundary time. Before this the phase stays zero-dimensional.
    t_eq_s: float = 1.2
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
    # t15_2 latches the divertor controller with a memory-OR on |Ip| >= Ip_div.
    # The separatrix flag is not allowed to switch the controller back.
    divertor_latched: bool = False
    t_div_s: float | None = None
    ref_ramp_s: float = 3.0
    equilibrium_diverted: bool = False
    xpt_streak: int = 0

    def observe_xpoint(self, t_s: float, zsep_m: float, z_cur_m: float, wall_m: float) -> None:
        """Latch when the boundary point is a lower X-point inside the wall.

        Five consecutive control calls, then it stays latched. ``|Ip|`` is not
        the switch. The wall test is 5 mm, the same tolerance as ``t15_2``.
        """
        if self.divertor_latched:
            return
        vals = (float(zsep_m), float(z_cur_m), float(wall_m))
        lower = all(v == v for v in vals) and vals[0] < vals[1] and vals[2] > 5.0e-3
        self.xpt_streak = self.xpt_streak + 1 if lower else 0
        if self.xpt_streak >= 5:
            self.divertor_latched = True
            self.t_div_s = float(t_s)

    def observe_ip(self, t_s: float, ip_A: float) -> None:
        """Latch divertor control the first time |Ip| reaches ``ip_div_A``."""
        if self.divertor_latched:
            return
        if abs(float(ip_A)) >= abs(self.ip_div_A):
            self.divertor_latched = True
            self.t_div_s = float(t_s)

    def limiter_weight(self, t_s: float) -> float:
        """1 before the latch, then a linear fade to 0 over ``ref_ramp_s``.

        This is the ``Saturation1`` blend in ``t15_2``: the limiter voltage is
        frozen at the switching instant and the divertor voltage fades in.
        """
        if not self.divertor_latched or self.t_div_s is None:
            return 1.0
        span = max(float(self.ref_ramp_s), 1e-6)
        w = 1.0 - (float(t_s) - float(self.t_div_s)) / span
        if w < 0.0:
            return 0.0
        if w > 1.0:
            return 1.0
        return float(w)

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
        elif float(t_s) < self.t_eq_s:
            self.phase = "zerod"
        else:
            # CS1 is still being precharged between the breakdown and t_2d.
            # That current is allowed to pass ics1_eob without ending the shot.
            if (float(t_s) >= self.t_2d_s
                    and abs(float(i_cs1_per_turn)) >= abs(self.ics1_eob_A)
                    and self.t_term_s is None):
                self.t_term_s = float(t_s)
                self.phase = "termination"
            elif self.t_term_s is not None:
                self.phase = "termination"
            elif h_mode:
                self.phase = "H"
            else:
                # Latch on plasma current. A separatrix that appears and
                # disappears does not move the controller back to the limiter.
                self.equilibrium_diverted = bool(diverted)
                self.observe_ip(t_s, ip_A)
                self.phase = "diverted" if self.divertor_latched else "limiter"
        return self.phase

    @property
    def force_l_mode(self) -> bool:
        return self.phase in ("termination", "stop")

    def in_divertor_control(self, ip_A: float) -> bool:
        return abs(float(ip_A)) >= abs(self.ip_div_A)
