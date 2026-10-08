"""Scheduling of linearised flat-top steps (``solver.fast_forward``).

A full nonlinear step (``advance``) sets the reference. Following steps use
``advance_fast`` about that reference until ``every_ms`` has passed, a
step fails its residual or drift check, or the next step falls in a window
around a heating switch. Every rejected linearised step is redone in full,
so the trajectory never commits a step outside the trust region.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

DEFAULTS = {
    "every_ms": 10.0,
    "newton_iter": 4,
    "predictor_iter": 1,
    "corrector": 2,
    "damping": 0.5,
    "axis_m": 5.0e-3,
    "z_m": 5.0e-4,
    "ip_rel": 2.0e-2,
    "lam": 5.0e-3,
    "vs_v": 60.0,
    "mask_cells": 12,
    "rho_mix": 0.05,
    "event_window_ms": 3.0,
}


def enabled(cfg) -> bool:
    mode = cfg.get("solver", "fast_forward", default="off")
    if mode in (False, None, "off", "false"):
        return False
    if mode in (True, "on", "true"):
        return True
    raise ValueError(f"solver.fast_forward must be off or on, got {mode!r}")


def limits(cfg) -> dict:
    block = cfg.get("solver", "fast_forward_opts", default=None) or {}
    unknown = set(block) - set(DEFAULTS) - {"events_ms", "heating_events"}
    if unknown:
        raise ValueError(f"unknown solver.fast_forward_opts keys: {sorted(unknown)}")
    lim = {k: float(block.get(k, v)) for k, v in DEFAULTS.items()}
    lim["newton_iter"] = int(lim["newton_iter"])
    lim["mask_cells"] = int(lim["mask_cells"])
    lim["corrector"] = int(lim["corrector"])
    lim["predictor_iter"] = int(lim["predictor_iter"])
    return lim


def heating_switch_ms(csv_path: Path, t_offset_ms: float) -> list[float]:
    """Times where an ECRH voltage channel crosses half of its maximum."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    t = df["time"].to_numpy(dtype=np.float64) * 1.0e3 + float(t_offset_ms)
    out = []
    for name in df.columns:
        if not str(name).upper().startswith("ECRH"):
            continue
        y = np.abs(df[name].to_numpy(dtype=np.float64))
        peak = np.nanmax(y) if y.size else 0.0
        if not np.isfinite(peak) or peak <= 0.0:
            continue
        on = y > 0.5 * peak
        out.extend(t[1:][on[1:] != on[:-1]].tolist())
    return sorted(set(round(x, 3) for x in out))


class Scheduler:
    def __init__(self, cfg):
        self.lim = limits(cfg)
        block = cfg.get("solver", "fast_forward_opts", default=None) or {}
        events = [float(x) for x in block.get("events_ms", []) or []]
        if block.get("heating_events", True):
            csv = cfg.get("experiment", "csv", default=None)
            if csv:
                events += heating_switch_ms(cfg.path(csv),
                                            float(cfg.get("experiment", "t_offset_ms", default=500.0)))
        self.events = np.asarray(sorted(events), dtype=np.float64)
        self.ref = None
        self.n_fast = 0
        self.n_full = 0
        self.n_reject = 0
        self.reasons: dict[str, int] = {}

    def wants_fast(self, t_ms: float, dt_ms: float) -> bool:
        if self.ref is None:
            return False
        t_next = t_ms + dt_ms
        if t_next - self.ref["t_ms"] > self.lim["every_ms"] + 1e-9:
            return False
        if self.events.size and np.min(np.abs(self.events - t_next)) <= self.lim["event_window_ms"]:
            return False
        return True

    def set_reference(self, pre, rec, phi_b_prev: float, dt_ms: float) -> None:
        self.ref = {"pre": pre, "t_ms": float(rec.t_ms), "R_A": float(rec.R_A), "Z_A": float(rec.Z_A),
                    "dphi_dt": (float(rec.Phi_b) - float(phi_b_prev)) / max(float(dt_ms), 1e-9),
                    "Ip": float(rec.Ip), "lam": float(rec.lam), "saw": bool(rec.saw),
                    "rho_mix": float(rec.rho_mix)}

    def drop(self) -> None:
        self.ref = None

    def rejected(self, reason: str) -> None:
        self.n_reject += 1
        key = re.sub(r"[-+]?\d[\d.eE+-]*", "", reason.split(" (")[0]).strip()
        self.reasons[key] = self.reasons.get(key, 0) + 1

    def summary(self) -> dict:
        return {"n_fast": self.n_fast, "n_full": self.n_full, "n_reject": self.n_reject,
                "reasons": self.reasons, "events_ms": self.events.tolist(), "limits": self.lim}
