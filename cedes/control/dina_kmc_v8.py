"""The v8 pieces written into this clone's ``t15_2.c``.

Not a copy of the generated file. Each function is one block Meng named:
kappa gain, the X-point (divertor) switch, VS gain, z hold, the Ip
integrator, the 40 s ``scr_data`` Ip reference, and ``c_eob_e2``.
Burn-down (``tt_dw``, ``k_CS1``) is not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KAPPA_GAIN = 1.0
DIV_VS_GAIN = 0.25
VS3_Z_GAIN = 1300.0
IPINT_TI_S = 5.0
IPINT_GDC = np.array([
    5.131826860400871, 11.973042619861449, 20.180006713167923,
    14.696115444562992, 0.0, 10.637674220710586,
    25.151828365215998, 35.49110795190081, 29.335452928872943,
    17.57151131340678, 9.563728984113215,
], dtype=np.float64)


def ip_reference_MA(t_s, scr_ip_MA, latched_ip_MA, u_e, u_threshold=1.0):
    """``<S19>``. Before 40 s and ``u_e`` below the threshold, the latched
    reference times ``u_e``. Otherwise the live ``scr_data`` column 2.
    """
    if float(t_s) < 40.0 and float(u_e) < float(u_threshold):
        return float(latched_ip_MA) * float(u_e)
    return float(scr_ip_MA)


def c_eob_e2(t_s, u_e, saturated, u_threshold=1.0):
    """After 40 s, ``u_e < 1`` holds the gain at 1. The saturated branch is kept."""
    if float(t_s) >= 40.0 and float(u_e) < float(u_threshold):
        return 1.0
    return float(saturated)


def eob_saturation(ip_A, c_a_tpl2):
    """``<S15>`` when ``u_e >= 1``: ``sat(Ip[MA] * c_a_tpl2 / 15, 0, 1)``."""
    raw = abs(float(ip_A)) / 1.0e6 * float(c_a_tpl2) / 15.0
    return float(np.clip(raw, 0.0, 1.0))


def divertor_voltage(y_div, u_e, c_scale):
    """``Divide_o = c_eob_e2 * Divcontr``, then the coil command's ``u_e``.

    ``t15_2.c`` multiplies the divertor state-space output by ``c_eob_e2``.
    ``u_e`` is the same factor the end-of-burn blocks put on the voltage.
    Burn-down is not this path, so ``u_e`` stays 1 until that schedule.
    """
    return np.asarray(y_div, dtype=np.float64) * float(c_scale) * float(u_e)


def limiter_kappa(kappa_error, gain=KAPPA_GAIN):
    """``u_c[0] = kmc_lim_kappa_gain * Add2``. Divertor input is not scaled."""
    return float(gain) * float(kappa_error)


@dataclass
class V8State:
    z_sw: float = 0.0
    z_latched: bool = False
    ipint: float = 0.0
    t_prev: float = -1.0
    ip_latched_MA: float = 0.0
    gdc: np.ndarray = field(default_factory=lambda: IPINT_GDC.copy())

    def on_xpoint(self, z_cur: float) -> None:
        """Latch ``z_sw`` once, at the divertor switch. ``In1[0]`` is ``z_cur``."""
        if not self.z_latched:
            self.z_sw = float(z_cur)
            self.z_latched = True

    def vs3_extra(self, z_cur: float, switched: bool) -> float:
        if not switched:
            return 0.0
        self.on_xpoint(z_cur)
        return VS3_Z_GAIN * (float(z_cur) - self.z_sw)

    def vs_gain(self, switched: bool, limiter_gain: float) -> float:
        if switched:
            return DIV_VS_GAIN
        return float(limiter_gain)

    def ip_integral(self, t_s, ip_err_MA, switched: bool, v_cs1: float, v_cs1_max: float):
        """Integrate only after the switch. Freeze when CS1 is on either rail."""
        dt = 0.0
        if self.t_prev >= 0.0:
            dt = max(float(t_s) - self.t_prev, 0.0)
        self.t_prev = float(t_s)
        if not switched:
            return self.ipint, np.zeros(11)
        frozen = abs(float(v_cs1)) >= float(v_cs1_max) - 1.0 and float(v_cs1_max) > 1.0
        if not frozen:
            self.ipint += float(ip_err_MA) * dt / IPINT_TI_S
        return self.ipint, self.gdc * self.ipint
