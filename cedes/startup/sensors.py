"""Synthetic plasma-current sensor.

Inside CEDES ``Ip`` is always the plasma current. The measured IP_EXP is most
likely an in-vessel Rogowski coil that also reads the toroidal current of the
passive conductors its path encloses, with no eddy-current subtraction. The
sensor is therefore

    I_synth = I_p + Σ_j w_j I_pass,j

with one weight per passive conductor. ``w`` is a 0/1 enclosure mask (a
fraction for conductors cut by the path) when the path is known; a single
global ``k`` on the passive sum is the fallback when it is not. Coil circuits
never enter: the VS pair (PF11/PF12) and the stabilising plates (PF13/PF14)
are anti-series and carry no net toroidal current.

The weights are calibrated only on the pre-breakdown window, where I_p = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

PRE_BREAKDOWN_EXP_MS = (-500.0, -192.0)


@dataclass
class IpSensor:
    weights: np.ndarray
    kind: str = "global_k"
    label: str = ""
    meta: dict = field(default_factory=dict)

    def pickup(self, I_pass) -> np.ndarray:
        """Σ_j w_j I_pass,j for one sample (n_pass,) or a series (n_t, n_pass)."""
        return np.asarray(I_pass, dtype=np.float64) @ self.weights

    def synth(self, ip_plasma, I_pass) -> np.ndarray:
        return np.asarray(ip_plasma, dtype=np.float64) + self.pickup(I_pass)

    def plasma_current(self, ip_measured, I_pass) -> np.ndarray:
        return np.asarray(ip_measured, dtype=np.float64) - self.pickup(I_pass)

    def scaled(self, s: float) -> "IpSensor":
        return IpSensor(self.weights * float(s), self.kind, self.label, dict(self.meta, scale=float(s)))


def global_k_sensor(n_pass: int, k: float) -> IpSensor:
    return IpSensor(np.full(int(n_pass), float(k)), "global_k", f"k={k:.4f}", {"k": float(k)})


def mask_sensor(mask, label: str = "mask") -> IpSensor:
    w = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    return IpSensor(w, "mask", label, {"n_enclosed": float(w.sum())})


# ----------------------------------------------------------------------------
# Enclosure masks


def mask_from_indices(n_pass: int, indices) -> np.ndarray:
    m = np.zeros(int(n_pass))
    m[np.asarray(list(indices), dtype=int)] = 1.0
    return m


def mask_from_names(passives, names) -> np.ndarray:
    wanted = set(names)
    m = np.array([1.0 if p.name in wanted else 0.0 for p in passives])
    missing = wanted - {p.name for p in passives}
    if missing:
        raise KeyError(f"unknown passive conductors: {sorted(missing)}")
    return m


def mask_from_contour(passives, contour_R, contour_Z) -> np.ndarray:
    """Fraction of each conductor's filaments inside the closed sensor path."""
    from matplotlib.path import Path as MplPath
    path = MplPath(np.column_stack([np.asarray(contour_R, float), np.asarray(contour_Z, float)]))
    out = np.zeros(len(passives))
    for j, p in enumerate(passives):
        R_f = p.R_fil if p.R_fil.size else np.array([p.R])
        Z_f = p.Z_fil if p.Z_fil.size else np.array([p.Z])
        out[j] = float(np.mean(path.contains_points(np.column_stack([R_f, Z_f]))))
    return out


def passive_groups(passives) -> dict[str, np.ndarray]:
    """Geometric groups of the single-wall vessel (each conductor in exactly one group).

    inner_column: centre-post wall; inner_corner: the step from the centre
    post to the top/bottom plates; plates: horizontal top/bottom walls;
    outer_corner: the slanted outer corners; outer_wall: the vertical outer
    wall. Upper and lower halves are kept together.
    """
    R = np.array([p.R for p in passives])
    Z = np.abs(np.array([p.Z for p in passives]))
    g = {
        "inner_column": (R < 0.26),
        "inner_corner": (R >= 0.26) & (R < 0.43) & (Z > 1.1),
        "plates": (R >= 0.43) & (R < 1.1) & (Z > 1.55),
        "outer_corner": (R >= 1.1) & (R < 1.6) & (Z > 1.1),
        "outer_wall": (R >= 1.6),
    }
    count = sum(v.astype(int) for v in g.values())
    if np.any(count != 1):
        bad = [passives[i].name for i in np.nonzero(count != 1)[0]]
        raise ValueError(f"passive conductors not in exactly one group: {bad}")
    return {k: v.astype(np.float64) for k, v in g.items()}


def mask_from_groups(groups: dict[str, np.ndarray], names) -> np.ndarray:
    names = list(names)
    unknown = set(names) - set(groups)
    if unknown:
        raise KeyError(f"unknown passive groups: {sorted(unknown)}")
    n = len(next(iter(groups.values())))
    m = np.zeros(n)
    for name in names:
        m = np.maximum(m, groups[name])
    return m


# ----------------------------------------------------------------------------
# Calibration on the pre-breakdown window


def r_squared(y, y_fit) -> float:
    y = np.asarray(y, dtype=np.float64)
    r = y - np.asarray(y_fit, dtype=np.float64)
    var = float(np.var(y))
    return float(1.0 - np.var(r) / var) if var > 0 else float("nan")


def fit_global_k(passive_sum, ip) -> tuple[float, float]:
    """Least-squares k through the origin; returns (k, R²)."""
    x = np.asarray(passive_sum, dtype=np.float64)
    y = np.asarray(ip, dtype=np.float64)
    k = float(np.dot(x, y) / max(np.dot(x, x), 1e-300))
    return k, r_squared(y, k * x)


def evaluate_mask(mask, I_pass, ip) -> dict:
    """R² of the mask at unit weight, and the scale a free fit would give it."""
    p = np.asarray(I_pass, dtype=np.float64) @ np.asarray(mask, dtype=np.float64)
    y = np.asarray(ip, dtype=np.float64)
    s, r2_scaled = fit_global_k(p, y)
    return {"r2": r_squared(y, p), "scale": s, "r2_scaled": r2_scaled,
            "rms": float(np.sqrt(np.mean((y - p) ** 2)))}


def scan_group_masks(groups: dict[str, np.ndarray], I_pass, ip, max_groups: int | None = None) -> list[dict]:
    """Every union of groups at unit weight, best R² first."""
    names = list(groups)
    out = []
    for n in range(1, (max_groups or len(names)) + 1):
        for combo in combinations(names, n):
            ev = evaluate_mask(mask_from_groups(groups, combo), I_pass, ip)
            out.append({"groups": list(combo), **ev})
    out.sort(key=lambda d: -d["r2"] if np.isfinite(d["r2"]) else np.inf)
    return out


def pre_breakdown_window(t_ms, t_offset_ms: float = 500.0, window_exp_ms=PRE_BREAKDOWN_EXP_MS) -> np.ndarray:
    t_exp = np.asarray(t_ms, dtype=np.float64) - float(t_offset_ms)
    return (t_exp >= window_exp_ms[0]) & (t_exp <= window_exp_ms[1])


def calibrate(result, experiment, passives=None, sensor_cfg: dict | None = None,
              window_exp_ms=PRE_BREAKDOWN_EXP_MS) -> tuple[IpSensor, dict]:
    """Build the Ip sensor from the configuration and the phase-A passive currents.

    ``sensor_cfg``: ``{"mask": {"indices"|"names"|"groups"|"contour": ...}}``
    selects an enclosure mask (used at unit weight; the free-fit scale is only
    reported). ``{"material": {"k_in": .., "k_out": ..}}`` uses one weight per
    vessel material (``material: fit`` fits them here). Without either the global k is fitted on the pre-breakdown
    window. Shots whose Ip was offset-cleaned are refused: their t_exp < 0
    samples carry no pickup information.
    """
    sensor_cfg = sensor_cfg or {}
    cleaning = getattr(experiment, "ip_cleaning", "none")
    if cleaning != "none":
        raise ValueError(f"pickup calibration needs uncleaned Ip, this shot uses {cleaning!r}")
    t = result.t_ms
    ip = np.interp(t, experiment.t_ms, experiment.Ip)
    w = pre_breakdown_window(t, getattr(experiment, "t_offset_ms", 500.0), window_exp_ms)
    I_pass = result.I_pass
    k, r2_k = fit_global_k(I_pass[w].sum(axis=1), ip[w])
    report = {"window_exp_ms": list(window_exp_ms), "n": int(w.sum()),
              "global_k": k, "global_k_r2": r2_k}
    mcfg = sensor_cfg.get("mask")
    if passives is not None:
        groups = passive_groups(passives)
        report["group_scan"] = scan_group_masks(groups, I_pass[w], ip[w])[:8]
    mat = sensor_cfg.get("material")
    if mat and not mcfg:
        from cedes.startup.vessel import fit_weights, group_sums, material_groups, material_sensor
        if passives is None:
            raise ValueError("the material sensor needs the passive conductors")
        mg = material_groups(passives)
        X = group_sums(I_pass[w], mg)
        if isinstance(mat, dict) and "k_in" in mat:
            k = np.array([float(mat["k_in"]), float(mat["k_out"])])
        else:
            k, _ = fit_weights([X], [ip[w]])
        sensor = material_sensor(mg, *k)
        report["sensor"] = "material"
        report["material"] = {"k_in": float(k[0]), "k_out": float(k[1]), "r2": r_squared(ip[w], X @ k),
                              "fitted": not (isinstance(mat, dict) and "k_in" in mat)}
        return sensor, report
    if not mcfg:
        sensor = global_k_sensor(I_pass.shape[1], k)
        report["sensor"] = "global_k"
        return sensor, report
    if "indices" in mcfg:
        mask, label = mask_from_indices(I_pass.shape[1], mcfg["indices"]), "indices"
    elif "names" in mcfg:
        mask, label = mask_from_names(passives, mcfg["names"]), "names"
    elif "groups" in mcfg:
        mask, label = mask_from_groups(passive_groups(passives), mcfg["groups"]), "+".join(mcfg["groups"])
    elif "contour" in mcfg:
        c = np.asarray(mcfg["contour"], dtype=np.float64)
        mask, label = mask_from_contour(passives, c[:, 0], c[:, 1]), "contour"
    else:
        raise ValueError(f"sensor mask needs indices, names, groups or contour, got {sorted(mcfg)}")
    sensor = mask_sensor(mask, label)
    report["sensor"] = "mask"
    report["mask"] = {"label": label, **evaluate_mask(mask, I_pass[w], ip[w])}
    return sensor, report


def plasma_current(experiment, sensor: IpSensor, result) -> np.ndarray:
    """IP_EXP minus the pickup on ``result.t_ms``. Predictive views refuse it (reads Ip)."""
    ip = np.interp(result.t_ms, experiment.t_ms, experiment.Ip)
    return sensor.plasma_current(ip, result.I_pass)
