"""KMC vertical channel, the generated ``VS. contr`` block.

Nine states, two inputs (dZ/dt in m/s and the VS3 current in MA·turns) and
two outputs (VS1 and VS3 voltage). The discrete update is one step of the
2 ms matrices in ``t15_2.c``; the step size of the discharge is not used to
rediscretize them. Before 3.5 s both inputs are zero. The gain is
``sat(Ip[MA]·5/15, 0, 0.25)`` until Ip latches above 3.3 MA, then the ceiling
is 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_WZ1 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 1.0, 0.0])
_TURNS = np.array([554.0, 554.0, 554.0, 554.0, 554.0, 248.6, 115.2, 185.9, 169.9, 216.8, 459.4])


@dataclass
class VSOutput:
    v_vs1: float
    v_vs3: float
    v_pf_per_turn: np.ndarray
    gain: float


class CurrentControl:
    """``Curr. contr.``: 11 states, dense A, B, C, no D.

    The input is the wire-current error in amperes. The output is divided by
    the turn count to give volts per turn, as in ``t15_2.c`` before ``tcont2``.
    """

    def __init__(self, A, B, C):
        self.A = np.asarray(A, dtype=np.float64).reshape(11, 11)
        self.B = np.asarray(B, dtype=np.float64).reshape(11, 11)
        self.C = np.asarray(C, dtype=np.float64).reshape(11, 11)
        self.x = np.zeros(11, dtype=np.float64)

    def step(self, i_error_A: np.ndarray) -> np.ndarray:
        u = np.asarray(i_error_A, dtype=np.float64)
        y = self.C @ self.x
        self.x = self.A @ self.x + self.B @ u
        return y


class VSControl:
    def __init__(self, A, B, C, D, wz1=_WZ1, turns=_TURNS):
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.C = np.asarray(C, dtype=np.float64)
        self.D = np.asarray(D, dtype=np.float64)
        self.x = np.zeros(self.A.shape[0], dtype=np.float64)
        self.wz1 = np.asarray(wz1, dtype=np.float64)
        self.turns = np.asarray(turns, dtype=np.float64)
        self.tdiv = None
        self.t_2d = 3.5
        self.ip_div = 3.3e6

    @classmethod
    def from_dina(cls, dina_root: str | Path, npz_path: str | Path | None = None) -> "VSControl":
        from tools.dina_kmc_extract import check, extract
        mats = extract(dina_root)
        check(mats)
        if npz_path is not None:
            path = Path(npz_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **mats)
        return cls(mats["VS_A"], mats["VS_B"], mats["VS_C"], mats["VS_D"], mats["wz1_Value"])

    def step(self, dzdt: float, i_vs3_MA: float, t_s: float, ip_A: float, enabled: bool = True) -> VSOutput:
        """One controller update. ``enabled`` is false before ``t_tran2D``."""
        if enabled and abs(float(ip_A)) >= self.ip_div and self.tdiv is None:
            self.tdiv = float(t_s)
        u = np.zeros(2, dtype=np.float64)
        if enabled and float(t_s) > self.t_2d:
            u[0] = float(dzdt)
            u[1] = float(i_vs3_MA)
        y = self.C @ self.x + self.D @ u
        self.x = self.A @ self.x + self.B @ u
        cap = 1.0 if self.tdiv is not None else 0.25
        gain = float(np.clip(abs(float(ip_A)) / 1.0e6 * 5.0 / 15.0, 0.0, cap))
        if not enabled or float(t_s) <= self.t_2d:
            gain_out = 0.0
        else:
            gain_out = gain
        v1 = float(np.clip(gain_out * y[0], -6000.0, 6000.0))
        v3 = float(np.clip(gain_out * y[1], -575.0, 575.0))
        per = self.wz1 * v1 / np.maximum(self.turns, 1.0)
        return VSOutput(v_vs1=v1, v_vs3=v3, v_pf_per_turn=per, gain=gain_out)
