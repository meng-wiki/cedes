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
from cedes.dina.ptoke import current_center, gaps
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
    ts, zs = [], []
    rail = 0.0
    i_max = 0.0
    v1_max = 0.0
    main_rail = np.zeros(11)
    for _k in range(n):
        if use_controller:
            gap = np.nan_to_num(gaps(em, geo, sc.codeparam_gaps_m), nan=0.0)
            before = np.array(kmc.sat_count, copy=True)
            cmd = kmc.step(t + dt, dt, Ip, I, geo.kappa, geo.Rmin, geo.Rmax, gap, geo.z_cur)
            V = np.zeros(em.n_cond)
            V[:12] = cmd
            if abs(kmc.vs_out.v_vs3) >= 574.5:
                rail += dt
            v1_max = max(v1_max, abs(float(kmc.vs_out.v_vs1)))
            main_rail += (kmc.sat_count - before) > 0
        else:
            V = np.array(st["V_main"], copy=True)
        I, Ip, psi, psi_pl, geo, psi_c, psi_p, _n, _resid = equil_step(
            em, I, Ip, V, _resistances(em, sc, t + dt), dt, psi, psi_pl, geo,
            st["jprof"], st["rho"], psi_c, psi_p, st["li"], st["rp"], st["ibs"],
        )
        t += dt
        i_max = max(i_max, abs(float(I[11])))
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
        "i_vs3_max": i_max,
        "v_vs1_max": v1_max,
        "main_rail": main_rail,
        "z": np.asarray(zs),
        "t": np.asarray(ts),
    }


def _report(name, row):
    rails = " ".join(f"{int(v)}" for v in row["main_rail"])
    print(
        f"{name}  gamma {row['gamma']:.3f}/s  final|dz| {row['final_dev']:.4f}  "
        f"VS3rail {row['rail_s']:.3f}s  |I_VS3|max {row['i_vs3_max']/1e6:.3f}  "
        f"|V_VS1|max {row['v_vs1_max']:.0f}  main-rail-counts {rails}"
    )


def _cases(blob, em, sc, tag):
    print(tag, "z", blob["geo"].z_cur, "Ip", blob["Ip"] / 1e6, "tdiv", blob["kmc"].vs.tdiv)
    rows = {
        "open 10 ms": _roll(blob, em, sc, 0.30, 0.010, None, 0.0, 0.01, False),
        "open 5 ms": _roll(blob, em, sc, 0.30, 0.005, None, 0.0, 0.01, False),
        "natural gain": _roll(blob, em, sc, 0.50, 0.010, None, 1.0, 0.02, True),
        "reversed": _roll(blob, em, sc, 0.30, 0.010, None, -1.0, 0.02, True),
        "forced gain 0.25": _roll(blob, em, sc, 0.50, 0.010, 0.25, 1.0, 0.02, True),
    }
    for name, row in rows.items():
        _report(f"{tag} {name}", row)
    if abs(rows["open 10 ms"]["gamma"]) > 1.0e-6:
        print(tag, "gamma ratio", rows["open 5 ms"]["gamma"] / rows["open 10 ms"]["gamma"])


_SHAPE_KEYS = ("g1", "g2", "g3", "g4", "g5", "g6")


def _measure(em, geo, points):
    g = gaps(em, geo, points, signed=True)
    return np.array([g[0], g[1], geo.Rmax, g[2], g[3], geo.Rmin], dtype=np.float64)


def _shape_step(blob, em, sc, k, dref=0.02, seconds=0.5, dt=0.01):
    """Raise one shape reference by ``dref`` metres and roll with the controller on.

    ``k is None`` is the unperturbed control. The reference change lives only
    on this copy of the controller.
    """
    st = copy.deepcopy(blob)
    I = np.array(st["I"], copy=True)
    Ip = float(st["Ip"])
    psi = np.array(st["psi"], copy=True)
    psi_pl = np.array(st["psi_pl"], copy=True)
    geo = st["geo"]
    psi_c = np.array(st["psi_c"], copy=True)
    psi_p = float(st["psi_p"])
    kmc = st["kmc"]
    kmc.vs.gain_cap = None
    kmc.vs.output_sign = 1.0
    if k is not None:
        original = kmc._refs
        key = _SHAPE_KEYS[k]

        def patched(t, _orig=original, _key=key):
            ref = _orig(t)
            ref[_key] = float(ref[_key]) + dref
            return ref

        kmc._refs = patched
    z0 = float(geo.z_cur)
    m0 = _measure(em, geo, sc.codeparam_gaps_m)
    held = np.array([m0[0], m0[1]], dtype=np.float64)
    held = np.where(np.isfinite(held), held, 0.0)
    t = float(st["t"])
    n = int(round(seconds / dt))
    consec = np.zeros(11)
    max_c = np.zeros(11)
    for _i in range(n):
        raw = gaps(em, geo, sc.codeparam_gaps_m, signed=True)
        gap = np.array(raw, dtype=np.float64, copy=True)
        for i in range(2):
            if np.isfinite(gap[i]):
                held[i] = float(gap[i])
            else:
                gap[i] = held[i]
        for i in range(2, 4):
            if not np.isfinite(gap[i]):
                gap[i] = 0.1
        before = np.array(kmc.sat_count, copy=True)
        cmd = kmc.step(t + dt, dt, Ip, I, geo.kappa, geo.Rmin, geo.Rmax, gap, geo.z_cur)
        hit = (kmc.sat_count - before) > 0
        consec = np.where(hit, consec + 1.0, 0.0)
        max_c = np.maximum(max_c, consec)
        V = np.zeros(em.n_cond)
        V[:12] = cmd
        I, Ip, psi, psi_pl, geo, psi_c, psi_p, _n, _resid = equil_step(
            em, I, Ip, V, _resistances(em, sc, t + dt), dt, psi, psi_pl, geo,
            st["jprof"], st["rho"], psi_c, psi_p, st["li"], st["rp"], st["ibs"],
        )
        t += dt
    m1 = _measure(em, geo, sc.codeparam_gaps_m)
    return {
        "dm": m1 - m0,
        "z_dev": abs(float(geo.z_cur) - z0),
        "rail_max_s": float(np.max(max_c)) * dt,
        "m0": m0,
        "m1": m1,
    }


def shape_steps(checkpoint):
    sc = load_scenario(SCENARIO)
    em = build_em(MACHINE, sc.turns, cache_dir="runs/r6_p11/cache")
    blob = pickle.load(open(checkpoint, "rb"))
    names = ("g1", "g2", "Rmax-g3", "g4", "g5", "Rmin-g6", "control")
    rows = []
    for k in list(range(6)) + [None]:
        row = _shape_step(blob, em, sc, k)
        rows.append(row)
        label = names[6 if k is None else k]
        dm = row["dm"][0 if k is None else k]
        print(
            f"{label}  dmeas {dm:.4f}  |dz| {row['z_dev']:.4f}  "
            f"rail_run {row['rail_max_s']:.3f}s"
        )
    return rows


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape-steps", action="store_true")
    parser.add_argument("--checkpoint", default="runs/r6_p11/checkpoint_11.43.pkl")
    args = parser.parse_args(argv)
    if args.shape_steps:
        shape_steps(args.checkpoint)
        return
    out = "runs/r5_p13"
    sc = load_scenario(SCENARIO)
    em = build_em(MACHINE, sc.turns, cache_dir=f"{out}/cache")
    pre_path = f"{out}/checkpoint_10.40.pkl"
    if not __import__("pathlib").Path(pre_path).is_file():
        run(t_end_s=10.42, out_dir=out, checkpoint_at=10.40)
    blob = pickle.load(open(pre_path, "rb"))
    _cases(blob, em, sc, "pre-latch")
    tdiv = blob["kmc"].vs.tdiv
    post_t = 11.43 if tdiv is None else round(float(tdiv) + 0.20, 2)
    post_path = f"{out}/checkpoint_{post_t:.2f}.pkl"
    if not __import__("pathlib").Path(post_path).is_file():
        run(t_end_s=post_t + 0.02, out_dir=out, checkpoint_at=post_t)
    post = pickle.load(open(post_path, "rb"))
    _cases(post, em, sc, "post-latch")


if __name__ == "__main__":
    main()
