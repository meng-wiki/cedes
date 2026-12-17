"""D2 pellet ablation (Parks–Turnbull Neutral Gas Shielding), SI units, no DINA dependency.

Physical model per ``docs/source_term_spec.md`` §5.3 (formulas CN (73)-(74),
the Parks–Turnbull NGS scaling quoted in ``cronos_notes.txt``:628-636)::

    -dr_p/dt = C_NGS · r_p^(-2/3) · n_e^(1/3) · T_e^1.64 · A_p^(-1/3)     [m/s]
    -dN_p/dt = 4π · n_solid · r_p² · (-dr_p/dt)

The adapter layer ``cedes/dmod/m7_pellet.py`` converts these profiles into the
0-D particle source that ``en_01`` consumes (spec §5.2).  This module is pure
physics: no ``cedes.dmod`` import, no DINA COMMON access.

Units (in/out):
    path_rho   : normalised minor radius along the injection path, [1 → rho_min]
    ne         : electron density, m^-3, length n (on uniform rho grid [0,1])
    te, ti     : electron / ion temperature, eV, length n
    n_dep_e/i  : deposited number density increment, m^-3, length n
    p_dep_e/i  : deposited energy density increment, J/m^3, length n
    rho_dep    : deposition peak location, dimensionless
    N_ablated  : total ablated atoms (≤ N_pel)
    t_life     : pellet lifetime, s

C_NGS source: Kuteev (1995), *Nucl. Fusion* 35, 431 — NGS ablation-rate review,
``G = 4.06e-3 · (n_e/1e20)^(1/3) · T_e^1.64 · A^(-1/3) · r_p^(-2/3) [m/s]``
with ``T_e`` in keV.  Re-expressed in SI (``n_e`` in m^-3)::

    C_NGS = 4.06e-3 / (1e20)^(1/3) = 8.75e-10  m^(8/3)/(s·keV^1.64)

First-version scope (spec §5.3): only total/lifetime + the deposition profile,
used to check ``rho_dep`` and to reconcile ``∫Δn dV`` against ``S_pel·Δt``.  The
profile is NOT written back to any 1.5-D density equation (none is ported).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --- physical constants ---
_K_B = 1.380649e-23   # J/K
_E_CHARGE = 1.602176634e-19  # C


@dataclass
class PelletConfig:
    """Input parameters (spec §5.4) plus NGS constants."""

    r_p0: float = 1.99e-3        # initial pellet radius, m (33 mm^3 sphere)
    n_solid: float = 6.0e28      # solid atomic density, m^-3 (D atoms; D2 molecule 2.99e28 × 2)
    A_eff: float = 2.55          # mean mass number (45/55 D/T: 0.45·2 + 0.55·3)
    v_p: float = 300.0           # pellet velocity, m/s (HFS)
    C_NGS: float = 8.75e-10      # Parks–Turnbull NGS constant, m^(8/3)/(s·keV^1.64)
    f_pel: float = 8.0           # repetition rate, Hz

    # --- injection geometry (ITER default, spec §5.4) ---
    R_axis: float = 6.2          # m
    a_minor: float = 2.0         # m
    R_inj: float = 5.6           # m (R_axis - 0.3·a, HFS side)
    Z_inj: float = 0.4           # m (injection elevation)

    # --- composition (45/55 D/T mixture, spec §5.4) ---
    d_D: float = 0.45
    d_T: float = 0.55
    d_H: float = 0.0

    @property
    def N_pel(self) -> float:
        """Total atoms in one pellet (4π/3 · n_solid · r_p0³)."""
        return (4.0 / 3.0) * math.pi * self.n_solid * self.r_p0 ** 3


@dataclass
class PelletDeposition:
    """Deposition profiles on the ``rho`` grid (length n, SI)."""

    n_dep_e: np.ndarray          # m^-3  deposited electron density increment
    n_dep_i: np.ndarray          # m^-3  deposited ion density increment (= n_dep_e)
    p_dep_e: np.ndarray          # J/m^3 deposited energy density -> electrons
    p_dep_i: np.ndarray          # J/m^3 deposited energy density -> ions
    rho_dep: float               # deposition peak location
    N_ablated: float             # total ablated atoms
    t_life: float                # pellet lifetime, s


def injection_path(cfg: PelletConfig, n_path: int = 400) -> np.ndarray:
    """HFS injection path: ``rho`` descending from 1.0 (boundary) to closest approach.

    The closest approach follows the spec geometry (``R_inj = R_axis - 0.3·a``,
    elevation ``Z_inj``)::

        rho_min = hypot(R_inj - R_axis, Z_inj) / a_minor
    """
    rho_min = math.hypot(cfg.R_inj - cfg.R_axis, cfg.Z_inj) / cfg.a_minor
    rho_min = float(np.clip(rho_min, 0.01, 1.0))
    return np.linspace(1.0, rho_min, n_path)


def ablate(cfg: PelletConfig, path_rho, ne, te, ti) -> PelletDeposition:
    """Integrate Parks–Turnbull NGS ablation along the injection path.

    ``ne``/``te``/``ti`` are background profiles on a uniform ``rho`` grid
    ``[0, 1]`` (length n).  The pellet shrinks along ``path_rho`` (descending
    from the boundary); each step's ablated atoms are binned onto the ``rho``
    grid.  The radial-step approximation ``ds = a_minor · |dρ|`` gives the path
    length (HFS injection is near-radial), consistent with the first-version
    scope (``rho_dep`` check only, not fed back).
    """
    path_rho = np.asarray(path_rho, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    te = np.asarray(te, dtype=np.float64)
    ti = np.asarray(ti, dtype=np.float64)
    n = int(ne.size)
    if n < 2 or path_rho.size < 2:
        return PelletDeposition(
            n_dep_e=np.zeros(n), n_dep_i=np.zeros(n),
            p_dep_e=np.zeros(n), p_dep_i=np.zeros(n),
            rho_dep=0.0, N_ablated=0.0, t_life=0.0,
        )

    rho_grid = np.linspace(0.0, 1.0, n)
    ne_p = np.interp(path_rho, rho_grid, ne)
    te_p = np.interp(path_rho, rho_grid, te) / 1.0e3          # eV -> keV
    ti_p = np.interp(path_rho, rho_grid, ti)

    r_p = cfg.r_p0
    N_pel = cfg.N_pel
    deposit = np.zeros(n, dtype=np.float64)   # atoms binned per rho cell

    # volume element per rho cell (cylindrical torus, matches nbi.py)
    drho = 1.0 / (n - 1)
    dV = np.zeros(n, dtype=np.float64)
    for j in range(1, n):
        dV[j] = 4.0 * math.pi ** 2 * cfg.R_axis * cfg.a_minor ** 2 * rho_grid[j] * drho

    t = 0.0
    t_life = 0.0
    A_inv = cfg.A_eff ** (-1.0 / 3.0)
    coef = (5.0 / 3.0) * cfg.C_NGS * A_inv

    for i in range(path_rho.size - 1):
        if r_p <= 0.0:
            break
        ds = cfg.a_minor * abs(float(path_rho[i + 1] - path_rho[i]))
        dt = ds / cfg.v_p
        rho_mid = 0.5 * (float(path_rho[i]) + float(path_rho[i + 1]))

        K = coef * (max(float(ne_p[i]), 0.0) ** (1.0 / 3.0)) * (max(float(te_p[i]), 0.0) ** 1.64)
        if K <= 0.0:
            # no ablation in this cell (e.g. edge ne ~ 0): pass through
            t += dt
            continue

        r_start = r_p
        term = r_start ** (5.0 / 3.0) - K * dt
        if term <= 0.0:
            # pellet fully ablated inside this step
            t_life = t + (r_start ** (5.0 / 3.0)) / K
            r_end = 0.0
        else:
            r_end = term ** (3.0 / 5.0)

        dN = (4.0 / 3.0) * math.pi * cfg.n_solid * (r_start ** 3 - r_end ** 3)
        idx = int(np.argmin(np.abs(rho_grid - rho_mid)))
        deposit[idx] += dN

        r_p = r_end
        t += dt
        if r_p <= 0.0:
            break
    else:
        t_life = t  # reached path end without full ablation

    N_ablated = N_pel - (4.0 / 3.0) * math.pi * cfg.n_solid * r_p ** 3

    n_dep_e = deposit / np.maximum(dV, 1e-30)
    n_dep_i = n_dep_e                                  # quasi-neutrality
    p_dep_e = 1.5 * n_dep_e * _E_CHARGE * te           # J/m^3 (te in eV)
    p_dep_i = 1.5 * n_dep_i * _E_CHARGE * ti
    rho_dep = float(rho_grid[int(np.argmax(deposit))]) if N_ablated > 0.0 else 0.0

    return PelletDeposition(
        n_dep_e=n_dep_e, n_dep_i=n_dep_i, p_dep_e=p_dep_e, p_dep_i=p_dep_i,
        rho_dep=rho_dep, N_ablated=N_ablated, t_life=t_life,
    )
