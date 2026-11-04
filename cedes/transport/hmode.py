"""L–H threshold, the L/H state, and the boundary temperature schedule.

P_HL uses B_t fixed at 5.3 T. The transition
to H is allowed only after t_rampup + 1.1 s and only when P_sep/P_HL exceeds
the configured coefficient. The return to L is a discharge-sequence event,
not a threshold crossing. Boundary temperature is 25 eV on a limiter, 100 eV
in a diverted L-mode and 190 eV in H-mode. The ion edge equals the electron edge.
"""

from __future__ import annotations

import numpy as np


def p_hl_mw(nbar_1e19: float, area_m2: float) -> float:
    """Threshold power in MW. ``nbar`` is in 10^19 m^-3 and ``area`` is in m^2."""
    n = max(float(nbar_1e19), 1.0e-6)
    s = max(float(area_m2), 1.0e-6)
    return (0.082 / 2.5) * (n / 10.0) ** 0.73 * (5.3 ** 0.74) * s ** 0.98


def p_sep_w(p_oh, p_aux, p_alpha, p_rad, dWdt) -> float:
    """Separatrix power, watts. Losses and dW/dt are subtracted."""
    return float(p_oh) + float(p_aux) + float(p_alpha) - float(p_rad) - float(dWdt)


def edge_temperature_eV(diverted: bool, h_mode: bool) -> float:
    if h_mode:
        return 190.0
    if diverted:
        return 100.0
    return 25.0


def update_state(h_mode: int, t_h_ms: float, t_ms: float, ratio: float, t_rampup_s: float,
                 coef: float, force_l: bool) -> tuple[int, float, bool]:
    """Return (h_mode, t_h_ms, entered_now).

    H is entered at most once. ``force_l`` is the termination-phase request.
    """
    if force_l and h_mode:
        return 0, t_h_ms, False
    if h_mode:
        return 1, t_h_ms, False
    t_allow = (float(t_rampup_s) + 1.1) * 1.0e3
    if float(t_ms) > t_allow and float(ratio) > float(coef):
        return 1, float(t_ms), True
    return 0, t_h_ms, False


def volume_average(y, dV) -> float:
    y = np.asarray(y, dtype=np.float64)
    dV = np.asarray(dV, dtype=np.float64)
    n = min(y.size, dV.size)
    return float(np.sum(y[:n] * dV[:n]) / max(float(np.sum(dV[:n])), 1.0e-30))
