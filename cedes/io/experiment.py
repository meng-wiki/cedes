"""Coil currents, plasma current and toroidal field from the shot file.

Coil channels contain isolated spikes of several hundred amperes. A five-point
median removes those spikes and recovers the current that is consistent with
the stored equilibrium; the underlying samples still come from the shot file.

Held samples. In some shot files (14795: 107 of the 700 rows in 500–1200 ms) a
row repeats the previous one exactly in every coil channel and in IP_EXP at
once, while Z_EXP and VS_IEXP move on. The coil currents then have zero dI/dt
for one millisecond and twice the rate in the next, which the circuit sees as
a loop-voltage spike. ``held_samples="interpolate"`` replaces those rows of the
coil, IP_EXP and TF channels by linear interpolation between the rows around them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cedes.constants import MU0, TWOPI

COIL_COLS = ["CS_EXP"] + [f"PS{i}_EXP" for i in range(1, 11)]
HELD_COLS = COIL_COLS + ["IP_EXP", "TF_EXP"]
HELD_MODES = ("keep", "interpolate")


def held_rows(df: pd.DataFrame) -> np.ndarray:
    """Rows equal to the previous row in every coil channel and in IP_EXP."""
    cols = [c for c in COIL_COLS + ["IP_EXP"] if c in df.columns]
    Y = df[cols].to_numpy(dtype=np.float64)
    return np.concatenate([[False], np.all(np.diff(Y, axis=0) == 0.0, axis=1)])


def interpolate_held(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """``df`` with the held rows of ``HELD_COLS`` replaced by linear interpolation in time."""
    held = held_rows(df)
    if not np.any(held):
        return df, 0
    out = df.copy()
    t = df["time"].to_numpy(dtype=np.float64)
    for c in HELD_COLS:
        if c in df.columns:
            y = df[c].to_numpy(dtype=np.float64)
            out[c] = np.interp(t, t[~held], y[~held])
    return out, int(held.sum())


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
    # VS coil current per turn [A] (median filtered), programmed Ip [A],
    # supply output voltages of CS, PS1–10 [V], shape (n_t, 11).
    vs_current: np.ndarray | None = None
    ip_ref: np.ndarray | None = None
    uout: np.ndarray | None = None
    t_offset_ms: float = 500.0
    ip_cleaning: str = "none"

    def coils_at(self, t_ms: float) -> np.ndarray:
        I = np.array([np.interp(t_ms, self.t_ms, self.I_coil[:, k]) for k in range(11)])
        I = I * self.turns[:11]
        for circ in self.disconnected:
            I[int(circ) - 1] = 0.0
        return I

    def coils_series(self, include_vs: bool = True) -> np.ndarray:
        """Turn-weighted currents of circuits 1–11 (and 12, the VS coil) on the shot clock."""
        I = self.I_coil[:, :11] * self.turns[None, :11]
        for circ in self.disconnected:
            I[:, int(circ) - 1] = 0.0
        if not include_vs:
            return I
        vs = np.zeros(self.t_ms.size) if self.vs_current is None else self.vs_current
        return np.column_stack([I, vs * self.turns[11]])

    def scalar(self, name: str, t_ms: float) -> float:
        return float(np.interp(t_ms, self.t_ms, getattr(self, name)))

    def F_edge(self, t0_ms: float, t1_ms: float, n_tf: int = 24) -> float:
        m = (self.t_ms >= t0_ms) & (self.t_ms <= t1_ms)
        tf = float(np.mean(self.TF[m])) if np.any(m) else float(np.interp(t0_ms, self.t_ms, self.TF))
        return MU0 * n_tf * tf / TWOPI


def load_experiment(csv_path: Path, turns: np.ndarray, t_offset_ms: float = 500.0,
                    disconnected: tuple[int, ...] = (4, 5), ip_cleaning: str = "none",
                    held_samples: str = "keep") -> Experiment:
    """``ip_cleaning``: see ``clean_ip``. Shots without a start-up offset keep ``none``.

    ``held_samples``: ``keep`` or ``interpolate`` (see the module docstring).
    """
    df = pd.read_csv(csv_path)
    if held_samples not in HELD_MODES:
        raise ValueError(f"experiment.held_samples must be one of {HELD_MODES}, got {held_samples!r}")
    if held_samples == "interpolate":
        df, _ = interpolate_held(df)
    t_ms = df["time"].to_numpy(dtype=np.float64) * 1.0e3 + float(t_offset_ms)
    coils = np.column_stack([
        _median_filter(df[c].to_numpy(dtype=np.float64)) for c in COIL_COLS
    ])
    def col(name, scale=1.0):
        if name not in df.columns:
            return np.zeros_like(t_ms)
        return df[name].to_numpy(dtype=np.float64) * scale
    t_exp = t_ms - float(t_offset_ms)
    ip, mode = clean_ip(t_exp, col("IP_EXP", 1.0e3), ip_cleaning)
    return Experiment(
        t_ms=t_ms, I_coil=coils,
        Ip=ip, Z=col("Z_EXP"), Rp=col("RP"), TF=col("TF_EXP"),
        efit_Rmax=col("EFIT_RMAX"), efit_Rmin=col("EFIT_RMIN"), efit_kappa=col("EFIT_KAPPA"),
        turns=np.asarray(turns, dtype=np.float64),
        disconnected=tuple(disconnected),
        ecrh_ua=np.column_stack([col(f"ECRH{k}_UA") for k in range(4)]),
        ecrh_uk=np.column_stack([col(f"ECRH{k}_UK") for k in range(4)]),
        vs_current=_median_filter(col("VS_IEXP")),
        ip_ref=col("IP_REF", 1.0e3),
        uout=np.column_stack([col(c.replace("_EXP", "_UOUT")) for c in COIL_COLS]),
        t_offset_ms=float(t_offset_ms),
        ip_cleaning=mode,
    )


def ip_offset_check(t_exp_ms: np.ndarray, ip: np.ndarray, pre_window_ms=(-600.0, -10.0),
                    tail_ms: float = 200.0, off_level: float = 5.0e3) -> dict:
    """Mean Ip before breakdown and after the discharge has ended.

    The discharge end is the last sample above ``off_level`` plus a 100 ms
    margin; the tail mean is taken over the following ``tail_ms``. If the tail
    returns to the pre-breakdown level the offset spans the whole record
    (``subtract``); if it returns to zero only t_exp < 0 is affected
    (``zero_pre``).
    """
    t = np.asarray(t_exp_ms, dtype=np.float64)
    y = np.asarray(ip, dtype=np.float64)
    pre_m = (t >= pre_window_ms[0]) & (t <= pre_window_ms[1])
    pre = float(np.mean(y[pre_m])) if np.any(pre_m) else 0.0
    above = np.nonzero((t > 0.0) & (np.abs(y) > max(off_level, 2.0 * abs(pre))))[0]
    if above.size == 0:
        return {"pre": pre, "tail": float("nan"), "mode": "zero_pre"}
    t_end = t[above[-1]] + 100.0
    tail_m = (t >= t_end) & (t <= t_end + tail_ms)
    tail = float(np.mean(y[tail_m])) if np.any(tail_m) else float("nan")
    if not np.isfinite(tail):
        mode = "zero_pre"
    else:
        mode = "subtract" if abs(tail - pre) < 0.5 * abs(pre) else "zero_pre"
    return {"pre": pre, "tail": tail, "mode": mode}


def clean_ip(t_exp_ms: np.ndarray, ip: np.ndarray, mode: str = "none") -> tuple[np.ndarray, str]:
    """Remove a start-up offset from the measured Ip.

    ``none``: unchanged. ``zero_pre``: Ip set to 0 for t_exp < 0.
    ``subtract``: the pre-breakdown mean is removed from the whole record.
    ``auto``: ``ip_offset_check`` picks one of the two. Returns (Ip, mode used).
    """
    y = np.asarray(ip, dtype=np.float64).copy()
    t = np.asarray(t_exp_ms, dtype=np.float64)
    mode = str(mode or "none").lower()
    if mode == "auto":
        mode = ip_offset_check(t, y)["mode"]
    if mode == "none":
        return y, mode
    if mode == "zero_pre":
        y[t < 0.0] = 0.0
        return y, mode
    if mode == "subtract":
        y -= ip_offset_check(t, y)["pre"]
        return y, mode
    raise ValueError(f"ip cleaning must be none, zero_pre, subtract or auto, got {mode!r}")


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
