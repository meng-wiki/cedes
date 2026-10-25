"""Configuration, time tables and ``--set`` overrides."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


def lookup(value, t_ms: float) -> float:
    """A number, or a ``[[t_ms, value], ...]`` table with the ends held."""
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"time table must be [[t, v], ...], got shape {arr.shape}")
    t, v = arr[:, 0], arr[:, 1]
    return float(np.interp(t_ms, t, v))


def _parse_set(text: str):
    return yaml.safe_load(text)


def apply_set(tree: dict, dotted: str, raw: str) -> None:
    keys = dotted.split(".")
    node = tree
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = _parse_set(raw)


@dataclass
class Config:
    raw: dict
    root: Path

    @classmethod
    def load(cls, path: str | Path, sets: list[str] | None = None) -> "Config":
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        for item in sets or []:
            key, _, val = item.partition("=")
            apply_set(raw, key.strip(), val.strip())
        return cls(raw=raw, root=path.parent.parent if path.parent.name == "configs" else path.parent)

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (self.root / p)

    def get(self, *keys, default=None):
        node = self.raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    @property
    def shot(self) -> int:
        return int(self.raw["shot"])

    @property
    def t_start_ms(self) -> float:
        return float(self.get("time", "t_start_ms", default=800.0))

    @property
    def t_end_ms(self) -> float:
        return float(self.get("time", "t_end_ms", default=830.0))

    @property
    def dt_ms(self) -> float:
        return float(self.get("time", "dt_ms", default=1.0))

    def at(self, *keys, t_ms: float, default=0.0) -> float:
        return lookup(self.get(*keys, default=default), t_ms)


def require_alpha(value: float, name: str) -> float:
    if float(value) < 2.0:
        raise ValueError(
            f"{name} must be >= 2: p' ∝ (dX/dρ)/ρ ∝ ρ^(α-2) diverges on the axis otherwise, got {value}"
        )
    return float(value)


def require_beta(value: float, name: str) -> float:
    if float(value) < 1.0:
        raise ValueError(f"{name} must be >= 1 so the edge derivative stays finite, got {value}")
    return float(value)
