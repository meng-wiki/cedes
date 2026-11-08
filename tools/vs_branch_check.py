"""Open-loop growth and closed-loop VS tests from a 10.4 s checkpoint.

Transport is frozen. The four cases are the ones in the round-4 plan:
open loop, gain 0.25, gain 1, and a reversed VS output.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np

from cedes.dina.a_dina import _resistances, equil_step, run
from cedes.dina.machine import build_em
from cedes.dina.ptoke import current_center
from cedes.io.adapters.dina_scenario import load_scenario

SCENARIO = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka"
MACHINE = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat"


def _shift(em, j, dz):
    out = np.empty_like(j)
    for i in range(em.nR):
        out[i] = np.interp(em.Z - dz, em.Z, j[i], left=0.0, right=0.0)
    s0 = float(np.sum(np.abs(j)))
    s1 = float(np.sum(np.abs(out)))
    if s1 > 0.0:
        out *= s0 / s1
    return out


def _gamma(t, z, z0):
    dev = np.abs(np.asarray(z) - z0)
    t = np.asarray(t)
    m = dev > 1.0e-4
    if int(np.sum(m)) < 4:
        return 0.0
    return float(np.polyfit(t[m] - t[m][0], np.log(dev[m]), 1)[0])


def _roll(blob, em, sc, seconds, dt, gain_cap, output_sign, dz, use_controller):
    st = copy.deepcopy(blob)
    I = np.array(st["I"], copy=True)
    Ip = float(st["Ip"])
    psi = np.array(st["psi"], copy=True)
    psi_pl = np.array(st["psi_pl"], copy=True)
    geo = st["geo"]
    psi_c = np.array(st["psi_c"], copy=True)
    psi_p = float(st["psi_p"])
    kmc = st["kmc"]
    kmc.vs.gain_cap = gain_cap
    kmc.vs.output_sign = output_sign
    z0 = float(geo.z_cur)
    geo.j = _shift(em, geo.j, dz)
    _r, geo.z_cur = current_center(em, geo.j)
    t = float(st["t"])
    n = int(round(seconds / dt))
    ts, zs, vsat = [], [], 0
    rail = 0.0
    for _k in range(n):
        if use_controller:
            cmd = kmc.step(t + dt, dt, Ip, I, geo.kappa, geo.Rmin, geo.Rmax, np.zeros(4), geo.z_cur)
            V = np.zeros(em.n_cond)
            V[:12] = cmd
            if abs(kmc.vs_out.v_vs3) >= 574.5:
                rail += dt
        else:
            V = np.array(st["V_main"], copy=True)
        I, Ip, psi, psi_pl, geo, psi_c, psi_p, _n, _resid = equil_step(
            em, I, Ip, V, _resistances(em, sc, t + dt), dt, psi, psi_pl, geo,
            st["jprof"], st["rho"], psi_c, psi_p, st["li"], st["rp"], st["ibs"],
        )
        t += dt
        ts.append(t)
        zs.append(float(geo.z_cur))
    dev = np.abs(np.asarray(zs) - z0)
    return {
        "gamma": _gamma(ts, zs, z0),
        "z_end": float(zs[-1]),
        "max_dev": float(np.max(dev)),
        "final_dev": float(dev[-1]),
        "rail_s": rail,
        "i_vs3": float(I[11]),
        "z": np.asarray(zs),
        "t": np.asarray(ts),
    }


def main():
    out = "runs/iter_dina_py_r4_ck"
    run(t_end_s=10.42, out_dir=out, checkpoint_at=10.40)
    blob = pickle.load(open(f"{out}/checkpoint_10.40.pkl", "rb"))
    sc = load_scenario(SCENARIO)
    em = build_em(MACHINE, sc.turns, cache_dir=f"{out}/cache")
    print("checkpoint z", blob["geo"].z_cur, "Ip", blob["Ip"] / 1e6)
    open10 = _roll(blob, em, sc, 0.30, 0.010, None, 0.0, 0.01, False)
    open5 = _roll(blob, em, sc, 0.30, 0.005, None, 0.0, 0.01, False)
    g025 = _roll(blob, em, sc, 0.50, 0.010, 0.25, 1.0, 0.02, True)
    g1 = _roll(blob, em, sc, 0.50, 0.010, 1.0, 1.0, 0.02, True)
    rev = _roll(blob, em, sc, 0.30, 0.010, 0.25, -1.0, 0.02, True)
    print(f"open 10 ms gamma {open10['gamma']:.3f} 1/s  maxdev {open10['max_dev']:.4f}")
    print(f"open 5 ms  gamma {open5['gamma']:.3f} 1/s  maxdev {open5['max_dev']:.4f}")
    if abs(open10["gamma"]) > 1.0e-6:
        print("gamma ratio", open5["gamma"] / open10["gamma"])
    print(f"gain 0.25 final |dz| {g025['final_dev']:.4f} rail {g025['rail_s']:.3f}s Ivs {g025['i_vs3']/1e6:.3f}")
    print(f"gain 1    final |dz| {g1['final_dev']:.4f} rail {g1['rail_s']:.3f}s Ivs {g1['i_vs3']/1e6:.3f}")
    print(f"reversed  maxdev {rev['max_dev']:.4f} final {rev['final_dev']:.4f}")


if __name__ == "__main__":
    main()
