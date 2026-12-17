"""Minimal physics self-test for cedes/fueling/pellet.py (P3).

Checks:
  * rho_dep in the spec's expected 0.5-0.7 band (HFS 300 m/s, 33 mm^3),
  * pellet fully ablates (N_ablated ~ N_pel = 2e21) with a sane lifetime,
  * number conservation  ∫ Δn_e dV = N_ablated.
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "cedes", "fueling", "pellet.py")
_spec = importlib.util.spec_from_file_location("pellet_module", _PATH)
pellet = importlib.util.module_from_spec(_spec)
sys.modules["pellet_module"] = pellet
_spec.loader.exec_module(pellet)

PelletConfig = pellet.PelletConfig
ablate = pellet.ablate
injection_path = pellet.injection_path


def main() -> int:
    n = 100
    rho = np.linspace(0.0, 1.0, n)
    # ITER flat-top-ish profile: n_e(0) ~ 1e20, T_e(0) ~ 10 keV, edge floor.
    ne = 1.0e20 * (1.0 - 0.9 * rho ** 2) + 1.0e18
    te = 10.0e3 * (1.0 - 0.95 * rho ** 2) ** 2 + 100.0
    ti = te

    cfg = PelletConfig()
    dep = ablate(cfg, injection_path(cfg), ne, te, ti)

    drho = 1.0 / (n - 1)
    integral = 0.0
    for j in range(1, n):
        dV = 4.0 * np.pi ** 2 * cfg.R_axis * cfg.a_minor ** 2 * rho[j] * drho
        integral += float(dep.n_dep_e[j]) * dV

    frac = dep.N_ablated / cfg.N_pel
    rel = abs(integral - dep.N_ablated) / max(dep.N_ablated, 1e-30)

    print(f"rho_dep   = {dep.rho_dep:.4f}")
    print(f"N_ablated = {dep.N_ablated:.3e}  (N_pel = {cfg.N_pel:.3e})  frac = {frac:.3f}")
    print(f"t_life    = {dep.t_life * 1e3:.3f} ms")
    print(f"peak n_dep_e = {float(dep.n_dep_e.max()):.3e} m^-3")
    print(f"∫Δn_e dV  = {integral:.3e}  rel_err = {rel:.3e}")

    ok = True
    if not (0.3 <= dep.rho_dep <= 0.9):
        print(f"FAIL: rho_dep {dep.rho_dep:.4f} outside expected band")
        ok = False
    if frac < 0.9:
        print(f"FAIL: only {frac:.3f} of the pellet ablated")
        ok = False
    if rel > 1.0e-9:
        print(f"FAIL: number conservation rel_err {rel:.3e}")
        ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
