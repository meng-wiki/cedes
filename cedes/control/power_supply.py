"""Supply rate limit, voltage limits and the current-limit clamp.

``t15_2`` ``'<S7>'`` holds the previous winding voltage and moves it toward
the command at no more than ``2 Vcspf_up / Tu`` volts per second, then clips
to ``±Vcspf_up``. When a current reaches ``c_cur_max`` times its limit,
voltage in the direction that would increase |I| is set to zero.

VS1 is one supply shared by PF2–PF5 (circuits 7–10, indices 6–9). Its voltage
is added with signs − − + +, the ``wz1`` row in ``t15_2.c``. The twelve circuit
voltages are what the circuit equation sees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# control_data order: VS1, VS3, CS3U, CS2U, CS1, CS2L, CS3L, PF1, PF2, PF3, PF4, PF5, PF6
# circuit order:      CS3U, CS2U, CS1, CS2L, CS3L, PF1, PF2, PF3, PF4, PF5, PF6, VS3
# t15_2.c '<S2>/wz1' is [0 0 0 0 0 0 -1 -1 1 1 0] on the eleven poloidal circuits.
# PF2–PF5 are circuit indices 6–9.
_VS1_SIGN = np.array([-1.0, -1.0, 1.0, 1.0])


@dataclass
class PowerSupply:
    v_max: np.ndarray          # length 13: VS1, VS3, eleven PF/CS
    i_max_A: np.ndarray        # length 11, per-turn amperes
    turns: np.ndarray          # length 12
    c_cur_max: float = 0.98
    Tu: float = 0.04
    v: np.ndarray | None = None

    def __post_init__(self):
        if self.v is None:
            self.v = np.zeros(13, dtype=np.float64)

    def step(self, v_cmd, i_Aturns, dt: float) -> np.ndarray:
        """Return twelve winding voltages, volts, after the lag and the clamps.

        ``v_cmd`` is length 13 in the control_data order (VS1, VS3, eleven coils).
        ``i_Aturns`` is length 11, the poloidal circuits in ampere-turns.
        """
        cmd = np.asarray(v_cmd, dtype=np.float64).ravel()
        if cmd.size < 13:
            cmd = np.pad(cmd, (0, 13 - cmd.size))
        dt = max(float(dt), 0.0)
        vmax = np.asarray(self.v_max, dtype=np.float64)
        # '<S8>/2' and '<S8>/Divide1': the slew ceiling is 2*Vcspf_up/Tu.
        rate = 2.0 * vmax / max(float(self.Tu), 1.0e-6)
        delta = np.clip(cmd[:13] - self.v, -rate * dt, rate * dt)
        self.v = np.clip(self.v + delta, -vmax, vmax)
        # Per-turn current of the eleven poloidal circuits.
        turns = np.maximum(np.asarray(self.turns[:11], dtype=np.float64), 1.0)
        i_turn = np.asarray(i_Aturns[:11], dtype=np.float64) / turns
        limit = float(self.c_cur_max) * np.asarray(self.i_max_A[:11], dtype=np.float64)
        for k in range(11):
            slot = k + 2  # after VS1, VS3
            if i_turn[k] >= limit[k] and self.v[slot] > 0.0:
                self.v[slot] = 0.0
            if i_turn[k] <= -limit[k] and self.v[slot] < 0.0:
                self.v[slot] = 0.0
        winding = np.zeros(12, dtype=np.float64)
        # Eleven PF/CS windings, then VS3. Each supply is already inside its limit.
        # VS1 is a separate supply: its signed voltage is added afterwards and is
        # not clipped back onto the PF converter limit (t15_2 saturates the two
        # supplies, then adds them).
        winding[:11] = self.v[2:13]
        winding[6:10] += _VS1_SIGN * float(self.v[0])
        winding[11] = self.v[1]
        return winding

    def limited_fraction(self, v_cmd) -> float:
        cmd = np.asarray(v_cmd, dtype=np.float64).ravel()[:13]
        vmax = np.asarray(self.v_max, dtype=np.float64)[: cmd.size]
        return float(np.mean(np.abs(cmd) >= 0.999 * vmax)) if cmd.size else 0.0
