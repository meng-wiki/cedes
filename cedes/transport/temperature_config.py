"""Discharge block ``transport.temperature`` and the shared EXL-50U multipliers.

The multiplier file is shot-independent, the same way ``resistivity_sauter.yaml``
is. ``--set`` on a discharge file does not rewrite that file.
"""

from __future__ import annotations

from pathlib import Path

import yaml

CHI_KEYS = ("alpha_b", "alpha_gb", "c_b", "c_gb", "s_edge")
_FILE_CACHE: dict = {}


def coefficient_path(root: Path | None = None) -> Path:
    base = Path(__file__).resolve().parents[2] if root is None else Path(root)
    return base / "configs" / "temperature_exl50u.yaml"


def load_chi_file(path: Path | None = None) -> dict:
    path = Path(path or coefficient_path())
    key = str(path.resolve()) if path.exists() else str(path)
    stamp = path.stat().st_mtime if path.exists() else None
    hit = _FILE_CACHE.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [k for k in CHI_KEYS if k not in raw]
    if missing:
        raise KeyError(f"temperature file {path} missing {missing}")
    _FILE_CACHE[key] = (stamp, raw)
    return raw


def clear_chi_cache() -> None:
    _FILE_CACHE.clear()


def _edge(block: dict, name: str, t_ms: float, default: float) -> float:
    from cedes.config import lookup
    edge = block.get("edge") or {}
    if name not in edge:
        return float(default)
    return float(lookup(edge[name], t_ms))


def temperature_settings(cfg, t_ms: float) -> dict:
    """Resolved settings for one kinetic time. ``model`` defaults to ``prescribed``."""
    block = cfg.get("transport", "temperature", default=None) or {}
    model = str(block.get("model", "prescribed"))
    if model not in ("prescribed", "evolve"):
        raise ValueError(f"transport.temperature.model must be prescribed or evolve, got {model!r}")
    ti = str(block.get("ti", "evolve"))
    if ti not in ("evolve", "ratio"):
        raise ValueError(f"transport.temperature.ti must be evolve or ratio, got {ti!r}")
    init = str(block.get("init", "steady"))
    if init not in ("steady", "zerod", "ts"):
        raise ValueError(f"transport.temperature.init must be steady, zerod or ts, got {init!r}")
    chi = block.get("chi") or {}
    chi_raw = chi.get("model", "bgb")
    chi_map = None
    if isinstance(chi_raw, dict):
        chi_model = "switch"
        chi_map = {str(k): str(v) for k, v in chi_raw.items()}
    else:
        chi_model = str(chi_raw)
    allowed_chi = ("bgb", "scaled_shape", "coppi_tang", "t11", "scaled_parabolic", "switch", "fixed")
    if chi_model not in allowed_chi:
        raise ValueError(f"transport.temperature.chi.model must be one of {allowed_chi}, got {chi_model!r}")
    neo = str(chi.get("neo_i", "chang_hinton"))
    if neo not in ("chang_hinton", "off"):
        raise ValueError(f"transport.temperature.chi.neo_i must be chang_hinton or off, got {neo!r}")
    rad = str(block.get("radiation", "brems"))
    if rad not in ("none", "brems", "brems_line"):
        raise ValueError(f"transport.temperature.radiation must be none, brems or brems_line, got {rad!r}")
    conv = block.get("convection") or {}
    num = block.get("numerics") or {}
    te_edge = _edge(block, "te_eV", t_ms, float(cfg.at("transport", "te_edge_eV", t_ms=t_ms, default=20.0)))
    ti_edge = _edge(block, "ti_eV", t_ms, te_edge)
    file_raw = {}
    if model == "evolve":
        rel = chi.get("params", "configs/temperature_exl50u.yaml")
        file_raw = load_chi_file(cfg.path(rel))
        if rad == "brems_line" and not block.get("boron_lz"):
            raise ValueError("transport.temperature.radiation brems_line needs boron_lz, a table path")
    scaled = file_raw.get("scaled_shape") or {}
    return {
        "model": model,
        "ti": ti,
        "init": init,
        "te_edge": float(te_edge),
        "ti_edge": float(ti_edge),
        "floor_eV": float(block.get("floor_eV", 5.0)),
        "ne_floor_frac": float(block.get("ne_floor_frac", 0.1)),
        "chi_model": chi_model,
        "chi_map": chi_map,
        "c_i": float(chi.get("c_i", 1.0)),
        "chi_min": float(chi.get("chi_min", 0.1)),
        "chi_max": float(chi.get("chi_max", 100.0)),
        "saw_mult": float(chi.get("saw_mult", 1.0)),
        "neo": neo == "chang_hinton",
        "alpha_b": float(file_raw.get("alpha_b", 8.0e-5)),
        "alpha_gb": float(file_raw.get("alpha_gb", 3.5e-2)),
        "c_b": float(file_raw.get("c_b", 1.0)),
        "c_gb": float(file_raw.get("c_gb", 1.0)),
        "s_edge": float(file_raw.get("s_edge", 1)),
        "scaling": str(scaled.get("scaling", "iter89p")),
        "H": float(scaled.get("H", 1.0)),
        "gamma": float(scaled.get("gamma", 0.5)),
        "A_main": float(scaled.get("A_main", 1.008)),
        "radiation": rad,
        "boron_lz": None if not block.get("boron_lz") else str(cfg.path(block["boron_lz"])),
        "conv": bool(conv.get("enabled", False)),
        "conv_factor": float(conv.get("factor", 2.5)),
        "n_inner": int(num.get("n_inner", 3)),
        "n_sub": int(num.get("n_sub", 1)),
        "theta": float(num.get("theta", 1.0)),
        "pereverzev": float(num.get("pereverzev", 0.0)),
    }


def load_lz_table(path: str | None):
    """``T_eV, Lz_Wm3`` table. Missing path is an empty pair; the caller errors if it is required."""
    import numpy as np
    if not path:
        return np.zeros(1), np.zeros(1)
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        t = np.asarray(raw["T_eV"], dtype=np.float64)
        lz = np.asarray(raw["Lz_Wm3"], dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
        t, lz = arr[:, 0], arr[:, 1]
    if t.size < 2:
        raise ValueError(f"boron Lz table {path} needs at least two temperatures")
    return t, lz
