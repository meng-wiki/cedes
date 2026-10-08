"""Coil currents, plasma current and toroidal field from the shot file.

Coil channels contain isolated spikes of several hundred amperes. A five-point
median removes those spikes and recovers the current that is consistent with
the stored equilibrium; the underlying samples still come from the shot file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.constants import MU0, TWOPI

COIL_COLS = ["CS_EXP"] + [f"PS{i}_EXP" for i in range(1, 11)]


def _median_filter(y: np.ndarray, width: int = 5) -> np.ndarray:
    h = width // 2
    out = np.empty_like(y)
    for i in range(y.size):
        out[i] = np.median(y[max(0, i - h): i + h + 1])
    return out


@dataclass
class Experiment:
    t_ms: np.ndarray
    I_coil: np.ndarray
    Ip: np.ndarray
    Z: np.ndarray
    Rp: np.ndarray
    TF: np.ndarray
    efit_Rmax: np.ndarray
    efit_Rmin: np.ndarray
    efit_kappa: np.ndarray
    turns: np.ndarray
    disconnected: tuple[int, ...]
    # Gyrotron anode and cathode voltage channels ECRH0–3 [kV], shape (n_t, 4).
    ecrh_ua: np.ndarray | None = None
    ecrh_uk: np.ndarray | None = None

    def coils_at(self, t_ms: float) -> np.ndarray:
        I = np.array([np.interp(t_ms, self.t_ms, self.I_coil[:, k]) for k in range(11)])
        I = I * self.turns[:11]
        for circ in self.disconnected:
            I[int(circ) - 1] = 0.0
        return I

    def scalar(self, name: str, t_ms: float) -> float:
        return float(np.interp(t_ms, self.t_ms, getattr(self, name)))

    def F_edge(self, t0_ms: float, t1_ms: float, n_tf: int = 24) -> float:
        m = (self.t_ms >= t0_ms) & (self.t_ms <= t1_ms)
        tf = float(np.mean(self.TF[m])) if np.any(m) else float(np.interp(t0_ms, self.t_ms, self.TF))
        return MU0 * n_tf * tf / TWOPI


def load_experiment(csv_path: Path, turns: np.ndarray, t_offset_ms: float = 500.0,
                    disconnected: tuple[int, ...] = (4, 5)) -> Experiment:
    df = pd.read_csv(csv_path)
    t_ms = df["time"].to_numpy(dtype=np.float64) * 1.0e3 + float(t_offset_ms)
    coils = np.column_stack([
        _median_filter(df[c].to_numpy(dtype=np.float64)) for c in COIL_COLS
    ])
    def col(name, scale=1.0):
        if name not in df.columns:
            return np.zeros_like(t_ms)
        return df[name].to_numpy(dtype=np.float64) * scale
    return Experiment(
        t_ms=t_ms, I_coil=coils,
        Ip=col("IP_EXP", 1.0e3), Z=col("Z_EXP"), Rp=col("RP"), TF=col("TF_EXP"),
        efit_Rmax=col("EFIT_RMAX"), efit_Rmin=col("EFIT_RMIN"), efit_kappa=col("EFIT_KAPPA"),
        turns=np.asarray(turns, dtype=np.float64),
        disconnected=tuple(disconnected),
        ecrh_ua=np.column_stack([col(f"ECRH{k}_UA") for k in range(4)]),
        ecrh_uk=np.column_stack([col(f"ECRH{k}_UK") for k in range(4)]),
    )


class IpAccessError(RuntimeError):
    pass


class NoIpExperiment:
    """Read-only view of an ``Experiment`` that refuses the measured plasma current.

    Predictive runs go through this view, so any code path that would read Ip
    from the shot file fails loudly instead of silently steering the model.
    """

    def __init__(self, exp):
        object.__setattr__(self, "_exp", exp)

    def __getattr__(self, name):
        if name == "Ip":
            raise IpAccessError("predictive mode must not read the measured plasma current")
        return getattr(object.__getattribute__(self, "_exp"), name)

    def __setattr__(self, name, value):
        raise AttributeError("NoIpExperiment is read-only")

    def scalar(self, name: str, t_ms: float) -> float:
        if name == "Ip":
            raise IpAccessError("predictive mode must not read the measured plasma current")
        return object.__getattribute__(self, "_exp").scalar(name, t_ms)


def without_ip(exp):
    return exp if isinstance(exp, NoIpExperiment) else NoIpExperiment(exp)


def load_turns(path: Path) -> np.ndarray:
    vals = [float(x) for x in Path(path).read_text().split() if _is_float(x)]
    # The file starts with the count, then 13 turn numbers.
    if len(vals) >= 14 and abs(vals[0] - 13) < 1e-6:
        vals = vals[1:14]
    return np.asarray(vals[:13], dtype=np.float64)


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False
