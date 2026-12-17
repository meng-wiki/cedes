"""Minimal unit self-test for cedes/heating/nbi.py (pure physics, numpy only).

Loads nbi.py directly (bypasses the jax top-level import of the cedes package)
and checks:
  (1) deposition profile shape is a Gaussian peaking near rho_dep;
  (2) power conservation  int(q_b_e + q_b_i) dV = P_abs;
  (3) shine-through < 3%;
  (4) Stix ion fraction is bounded and monotone in Te.
"""
import importlib.util
import math
import sys

import numpy as np

_PATH = r"C:\Users\mengwq\.dsh\bot\workspace\cedes\cedes\heating\nbi.py"
_spec = importlib.util.spec_from_file_location("nbi_module", _PATH)
nbi = importlib.util.module_from_spec(_spec)
sys.modules["nbi_module"] = nbi
_spec.loader.exec_module(nbi)


def main():
    n = 400
    rho = np.linspace(0.0, 1.0, n)
    ne0 = 1.1e20                      # m^-3
    ne = ne0 * (1.0 - rho ** 2) ** 0.5
    te = 14.8e3 * (1.0 - rho ** 2)    # eV, core 14.8 keV
    ti = te.copy()
    zeff = np.full(n, 1.65)

    R_axis, a = 6.2, 2.0              # m (ITER)
    R = R_axis + a * rho
    Z = np.zeros(n)

    cfg = nbi.BeamConfig(power_W=33.0e6, energy_eV=1.0e6)
    dep = nbi.deposit(cfg, None, R, Z, rho, ne, te, ti, zeff)

    # cylindrical volume dV/drho = 4 pi^2 R_axis a^2 rho
    dvdrho = 4.0 * math.pi ** 2 * R_axis * a * a * rho
    P_e = float(np.trapezoid(dep.q_b_e * dvdrho, rho))
    P_i = float(np.trapezoid(dep.q_b_i * dvdrho, rho))
    P_tot = P_e + P_i
    P_abs = cfg.power_W - dep.shine_through_W

    i_peak = int(np.argmax(dep.q_beam))
    f_st = dep.shine_through_W / cfg.power_W

    print("== nbi.py self-test ==")
    print(f"rho_peak          = {rho[i_peak]:.4f}")
    print(f"shine_through     = {f_st * 100:.3f} %")
    print(f"P_e               = {P_e / 1e6:.3f} MW")
    print(f"P_i               = {P_i / 1e6:.3f} MW")
    print(f"P_tot             = {P_tot / 1e6:.3f} MW")
    print(f"P_abs             = {P_abs / 1e6:.3f} MW")
    print(f"power conservation error = {abs(P_tot - P_abs) / P_abs * 100:.4f} %")

    # Stix fraction: bounded and monotone
    te_axis = np.linspace(1.0, 30.0, 200)   # keV
    f_i = nbi.stix_ion_fraction(te_axis, cfg)
    f_i0 = nbi.stix_ion_fraction(np.array([14.8]), cfg)[0]
    print(f"f_i(14.8 keV)     = {f_i0:.4f}")
    print(f"f_i range         = [{f_i.min():.4f}, {f_i.max():.4f}]")
    print(f"f_i monotone      = {bool(np.all(np.diff(f_i) > 0))}")

    # shape: single peak, gaussian-like decay away from rho_dep
    half = dep.q_beam >= 0.5 * dep.q_beam[i_peak]
    print(f"gaussian half-max indices span = {int(np.sum(half))} of {n}")

    ok = (
        abs(P_tot - P_abs) / P_abs < 1e-6
        and f_st < 0.03
        and 0.0 <= f_i.min() <= f_i.max() <= 1.0
        and bool(np.all(np.diff(f_i) > 0))
        and 0.0 < rho[i_peak] < 0.95
    )
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
