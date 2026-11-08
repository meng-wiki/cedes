"""DINA time loop for the ITER 15MA_40ka ramp, in NumPy.

Order, matching ``a_dina.f`` / ``n_matlab_kav2.f``:

1. Vacuum to 1.1 s: voltage on the coils, eddy currents in the vessel, no plasma.
2. ``break_new`` from 1.1 s to ``tt_kavin`` (3.5 s): zero-dimensional energy,
   programmed density, quasineutrality, plasma resistance in the circuit.
3. ``equil2`` after 3.5 s, each step:
   ``ptoke1``, gaps, impurity fractions, ``dens_prog``, edge temperature,
   ``ENERGY`` (Bohm/gyro-Bohm or Coppi–Tang), sawtooth, L–H test, then the
   voltage circuit.

The initial coil currents are the t = 0 row of ``scr_data.dat``. After that
the currents move only under per-turn voltage from ``volt.dat``, the VS3
vertical voltage, and the circuit equation. Conductivity is neoclassical
with scale 1. The electron-cyclotron drive current is zero.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cedes.constants import E_CHARGE
from cedes.dina.circuit import step_conductors, step_with_plasma
from cedes.dina.kmc import VSControl
from cedes.dina.machine import build_em, mutual_plasma
from cedes.dina.ptoke import limited_position, operator_check, ptoke1
from cedes.dina.transport import (
    N_RHO,
    bohm_gyrobohm,
    break_new_energy,
    coppi_tang,
    diffuse_current,
    energy_step,
    hmode_threshold_mw,
    internal_inductance,
    j_of_ienc,
    lp_rp,
    parabolic_ienc,
    q_profile,
    quasineutral,
    rho_grid,
    scale_to_average,
    shell_dV,
    volume_average,
)
from cedes.io.adapters.dina_scenario import load_scenario

SCENARIO = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka"
MACHINE = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/tokamak_config.dat"
IMPURITY = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/imp"


def _fractions(sc, t_s: float, Ip: float) -> dict[str, float]:
    t_ms = t_s * 1.0e3
    be_name = "gamma_z1" if abs(Ip) >= 1.5e6 else "gamma_z"
    out = {}
    for key, name in (("Be", be_name), ("W", "gamma_z2"), ("Ar", "gamma_z3"), ("Ne", "gamma_z4")):
        if name in sc.gamma:
            out[key] = float(sc.gamma_at(name, t_ms))
        else:
            out[key] = 0.0
    return out


def _target_density(sc, t_s: float, name: str) -> float:
    if name not in sc.waveforms:
        return 0.0
    return max(float(sc.waveforms[name].at(t_s)), 0.0) * 1.0e19


def pfres_hold(sc, t_s: float) -> np.ndarray:
    """``pfres.dat`` held from the last node at or before ``t_s``.

    DINA switches the whole row at a node (``shape_pfres``). Neighbouring
    nodes such as 3.000 s and 3.002 s are a step, not a ramp. The file is
    already the single-turn resistance, so it is not divided by N².
    """
    t = np.asarray(sc.t_pfres, dtype=np.float64)
    idx = int(np.searchsorted(t, float(t_s), side="right") - 1)
    idx = min(max(idx, 0), t.size - 1)
    return np.asarray(sc.pfres[idx], dtype=np.float64).copy()


def _resistances(em, sc, t_s: float) -> np.ndarray:
    R = np.zeros(em.n_cond, dtype=np.float64)
    phys = pfres_hold(sc, t_s)
    n = min(phys.size, em.n_active)
    R[:n] = phys[:n]
    R[em.n_active:] = np.maximum(em.R_pass, 1.0e-12)
    return R


def _voltages(em, sc, I, t_s: float, v_vs: float, v_lag: np.ndarray, dt: float,
              dI_ref: np.ndarray, integ: np.ndarray, v_vs1_turn=None) -> np.ndarray:
    """Per-turn coil voltage is ``volt.dat`` plus the KMC current controller.

    The current is still an unknown of the circuit. The controller input is
    the wire-current error; its output is volts per turn and is clipped to
    the supply limit together with the feedforward. VS1 is added on PF2–PF5.
    """
    per = sc.voltage_per_turn(t_s)
    cmd = np.zeros(em.n_active, dtype=np.float64)
    vmax = sc.v_max
    for k in range(min(11, per.size)):
        nturn = max(float(em.turns[k]), 1.0)
        limit = float(vmax[k + 2]) / nturn
        extra = 0.0 if v_vs1_turn is None else float(np.asarray(v_vs1_turn)[k])
        vk = float(np.clip(float(per[k]) + extra, -limit, limit))
        iwire = float(I[k]) / nturn
        imax = float(sc.c_cur_max) * float(sc.i_max_kA[k]) * 1.0e3
        if abs(iwire) > imax and vk * np.sign(iwire) > 0.0:
            vk = 0.0
        cmd[k] = vk
    n_vs = max(float(em.turns[11]), 1.0)
    cmd[11] = float(np.clip(v_vs, -float(vmax[1]) / n_vs, float(vmax[1]) / n_vs))
    tu = max(float(sc.tu_s), 1.0e-3)
    v_lag[:] += float(dt) / tu * (cmd - v_lag)
    V = np.zeros(em.n_cond, dtype=np.float64)
    V[: em.n_active] = v_lag
    return V


def _vs_voltage(*_args, **_kwargs) -> float:
    raise RuntimeError("the axis PD was replaced by cedes.dina.kmc.VSControl")


def _init_profiles(Ip: float, Te: float, Ti: float, n_d: float, n_t: float):
    rho = rho_grid(N_RHO)
    enc = parabolic_ienc(max(Ip, 1.0), rho)
    te = 25.0 + (max(Te, 25.0) - 25.0) * (1.0 - rho ** 2)
    ti = 25.0 + (max(Ti, 25.0) - 25.0) * (1.0 - rho ** 2)
    shape = 1.0 - 0.5 * rho ** 2
    nD = shape * max(n_d, 1.0e16)
    nT = shape * max(n_t, 0.0)
    nHe = np.zeros_like(rho)
    return rho, enc, te, ti, nD, nT, nHe


def _scale_densities(nD, nT, R, kappa, a, rho, n_d, n_t):
    dV = shell_dV(R, kappa, a, rho)
    return scale_to_average(nD, dV, n_d), scale_to_average(nT, dV, n_t)


def _row(t, phase, Ip, Rmin, Rmax, Te0, Te_edge, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined,
         z_cur=float("nan"), v_vs3=float("nan"), i_vs3=float("nan")):
    return {
        "t_s": t, "phase": phase, "Ip_A": Ip, "Rmin_m": Rmin, "Rmax_m": Rmax,
        "Te0_eV": Te0, "Te_edge_eV": Te_edge, "Z_m": Z, "a_m": a, "kappa": kappa,
        "z_cur": z_cur, "V_VS3": v_vs3, "I_VS3": i_vs3,
        "diverted": int(bool(diverted)), "hmode": int(bool(hmode)),
        "qmin": qmin, "zeff": zeff, "ne0_m3": ne0, "confined": int(bool(confined)),
    }


def _save(path: Path, rows: list[dict], meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = list(rows[0].keys())
        with (path / "history.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        np.savez(
            path / "history.npz",
            **{k: np.array([r[k] for r in rows]) for k in keys},
        )
    (path / "summary.json").write_text(json.dumps(meta, indent=2))


def _unit_check(em, sc) -> dict:
    """Compare M dI/dt from scr_data with volt.dat over 0.2–0.8 s. Diagnostic only."""
    t0, t1 = 0.2, 0.8
    dI = (sc.coils_Aturns(t1) - sc.coils_Aturns(t0)) / (t1 - t0)
    v = sc.voltage_per_turn(0.5 * (t0 + t1))
    vind = em.M[:11, :11] @ dI
    ratio = []
    for k in range(11):
        if abs(v[k]) > 0.3:
            ratio.append(float(vind[k] / v[k]))
    return {
        "n": len(ratio),
        "median_vind_over_v": float(np.median(ratio)) if ratio else float("nan"),
        "v_per_turn": [float(x) for x in v],
        "v_from_M_dI": [float(x) for x in vind],
    }


def run(t_end_s: float = 75.0, dt_early: float = 2.0e-3, dt_2d: float = 1.0e-2,
        out_dir: str | Path = "runs/iter_dina_py", scenario: str = SCENARIO,
        machine: str = MACHINE, impurity: str = IMPURITY, nR: int = 49, nZ: int = 97,
        history_dt: float = 0.05, dina_root: str = "/home/nkuai/data/workarea/DINA-IMAS-iter") -> dict:
    out = Path(out_dir)
    sc = load_scenario(scenario)
    print("building conductor response...", flush=True)
    em = build_em(machine, sc.turns, nR=nR, nZ=nZ, cache_dir=out / "cache")
    units = _unit_check(em, sc)
    print(
        f"circuit unit check: median (M dI/dt) / v_per_turn = {units['median_vind_over_v']:.3f} "
        f"on {units['n']} coils (vacuum, no vessel)",
        flush=True,
    )
    err = operator_check(em)
    print(f"Grad–Shafranov operator versus Green's function, axis error {err:.3e}", flush=True)
    t_vac = 1.1
    t_2d = float(sc.codeparam.get("tt_kavin", 3.5))
    t_ramp = float(sc.codeparam.get("tt_rampup", 75.0))
    bt = abs(float(sc.wf.get("bt0", -5.3)))
    I = np.zeros(em.n_cond, dtype=np.float64)
    I[:11] = sc.coils_Aturns(0.0)
    v_lag = np.zeros(em.n_active, dtype=np.float64)
    integ = np.zeros(11, dtype=np.float64)
    rows: list[dict] = []
    rho = rho_grid()
    # Plasma state. Empty until breakdown.
    plasma = None
    next_rec = 0.0
    meta = {
        "t_end_requested_s": t_end_s,
        "dt_early_s": dt_early,
        "dt_2d_s": dt_2d,
        "sigma_scale": 1.0,
        "eccd_current_A": 0.0,
        "coil_drive": "volt.dat feedforward; VS3 and VS1 from KMC VS.contr",
        "unit_check": units,
        "gs_axis_error": err,
        "stopped": None,
    }

    out.mkdir(parents=True, exist_ok=True)
    from tools.dina_kmc_extract import check as kmc_check, extract as kmc_extract
    kmc_mats = kmc_extract(dina_root)
    kmc_check(kmc_mats)
    np.savez(out / "kmc_vs.npz", **kmc_mats)
    vs_ctl = VSControl(kmc_mats["VS_A"], kmc_mats["VS_B"], kmc_mats["VS_C"], kmc_mats["VS_D"], kmc_mats["wz1_Value"])
    z_state = {"z": 0.0, "v": 0.0, "i": 0.0}
    R_vs = _resistances(em, sc, 4.0)
    meta["tau_VS3_s"] = float(em.M[11, 11] / R_vs[11]) if R_vs[11] else float("nan")
    print(f"tau_VS3 = M22/R = {meta['tau_VS3_s']:.4f} s  (R from pfres.dat)", flush=True)

    def record(t, phase, Ip, Rmin, Rmax, Te0, Te_b, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined,
               z_cur=float("nan")):
        nonlocal next_rec
        if t + 1e-9 < next_rec and rows:
            return
        rows.append(_row(
            t, phase, Ip, Rmin, Rmax, Te0, Te_b, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined,
            z_cur=z_cur, v_vs3=z_state["v"], i_vs3=z_state["i"],
        ))
        next_rec = t + history_dt

    def voltages(t, dt, z_cur, vs_on, Ip_now):
        if vs_on and np.isfinite(z_cur):
            dzdt = (float(z_cur) - z_state["z"]) / max(dt, 1.0e-6)
        else:
            dzdt = 0.0
        out = vs_ctl.step(
            dzdt, float(I[11]) / 1.0e6, float(t + dt), float(Ip_now), enabled=bool(vs_on),
        )
        z_state["z"] = float(z_cur) if np.isfinite(z_cur) else z_state["z"]
        z_state["v"] = float(out.v_vs3)
        z_state["i"] = float(I[11])
        return _voltages(
            em, sc, I, t + dt, out.v_vs3, v_lag, dt,
            sc.coils_Aturns(t), integ, out.v_pf_per_turn,
        )

    t = 0.0
    record(0.0, "vacuum", 0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, False, False, np.nan, np.nan, np.nan, False)
    try:
        while t < t_vac - 1e-12:
            dt = min(dt_early, t_vac - t)
            V = voltages(t, dt, float("nan"), False, 0.0)
            I = step_conductors(em.M, _resistances(em, sc, t + dt), I, V, dt)
            t += dt
            record(t, "vacuum", 0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, False, False, np.nan, np.nan, np.nan, False)
        print(f"vacuum {t:.2f}s  max |I_vessel| {np.max(np.abs(I[12:])):.3e} A", flush=True)

        R0, Z0, a0, kappa = limited_position(em, I, 1.0e3)
        Ip = 1.0e3
        Te0 = Ti0 = 2.0
        rho, enc, te, ti, nD, nT, nHe = _init_profiles(Ip, Te0, Ti0, _target_density(sc, t, "n_d"), 0.0)
        Z_prev = Z0
        hmode = False
        W_prev = 0.0
        last_saw = -1.0
        while t < t_2d - 1e-12:
            dt = min(dt_early, t_2d - t)
            R0, Z0, a0, kappa = limited_position(em, I, max(Ip, 1.0e3), li=0.9)
            nD, nT = _scale_densities(nD, nT, R0, kappa, a0, rho, _target_density(sc, t + dt, "n_d"), _target_density(sc, t + dt, "dens"))
            frac = _fractions(sc, t + dt, Ip)
            charge = quasineutral(nD, nT, nHe, te, frac, impurity)
            q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
            pec = 0.0
            if "ech" in sc.waveforms:
                pec = float(sc.waveforms["ech"].at(t + dt)) * 1.0e6
            dV = shell_dV(R0, kappa, a0, rho)
            vol = float(np.sum(dV))
            li = internal_inductance(rho, enc, Ip)
            _lp0, rp0, _ibs0 = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)
            p_oh = rp0 * max(Ip, 1.0) ** 2
            te0, ti0, _tau = break_new_energy(
                float(te[0]), float(ti[0]), float(volume_average(charge.ne, dV)),
                float(volume_average(charge.ni, dV)), float(np.mean(charge.zeff)),
                float(volume_average(charge.q_line, dV)), p_oh, pec, vol,
                a0, R0, kappa, Ip, bt, dt,
            )
            te = 25.0 + (te0 - 25.0) * (1.0 - rho ** 2)
            ti = 25.0 + (ti0 - 25.0) * (1.0 - rho ** 2)
            li = internal_inductance(rho, enc, Ip)
            lp, rp, ibs = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)
            j = j_of_ienc(rho, enc, a0, kappa)
            # Ring mutual from a flat disc at the null: one-cell equivalent via the grid paint.
            from cedes.dina.ptoke import _paint_ellipse
            jg = _paint_ellipse(em, R0, Z0, a0, kappa, j, rho)
            tot = float(np.sum(jg) * em.dR * em.dZ)
            if tot > 0.0:
                jg *= abs(Ip) / tot
            Mp = mutual_plasma(em, jg, Ip)
            V = voltages(t, dt, Z0, False, Ip)
            I, Ip = step_with_plasma(
                em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp, rp, Ip, ibs,
            )
            Ip = float(np.clip(Ip, 0.0, 25.0e6))
            enc = parabolic_ienc(max(Ip, 1.0), rho) if Ip < 5.0e4 else enc * (Ip / max(enc[-1], 1.0))
            Z_prev = Z0
            t += dt
            record(t, "break", Ip, R0 - a0, R0 + a0, float(te[0]), 25.0, Z0, a0, kappa, False, False, float(np.min(q)), float(charge.zeff[0]), float(charge.ne[0]), True, z_cur=Z0)
            if abs(t / 0.5 - round(t / 0.5)) < dt * 1.1:
                print(
                    f"break {t:.2f}s  Ip={Ip/1e6:.3f} MA  Te0={te[0]:.1f} eV  "
                    f"R={R0:.2f} a={a0:.2f} Rp={rp:.3e} Lp={lp:.3e}",
                    flush=True,
                )

        print(f"handover {t:.2f}s  Ip={Ip/1e6:.3f} MA", flush=True)
        jprof = j_of_ienc(rho, enc, max(a0, 1.5), max(kappa, 1.2))
        # A large seed lets ptoke1 find the vessel-filling limited equilibrium.
        # The breakdown circle is the right seed only while Ip is small.
        if Ip > 1.0e6:
            Rs, Zs, a_s, k_s = 6.2, 0.0, 1.85, 1.3
        else:
            Rs, Zs, a_s, k_s = R0, Z0, a0, kappa
        eq = ptoke1(em, I, jprof, rho, Ip, Rs, Zs, a_s, k_s, n_iter=5)
        if eq.confined:
            R0, Z0, a0, kappa = eq.R_axis, eq.Z_axis, eq.a, eq.kappa
            Rmin, Rmax = eq.Rmin, eq.Rmax
            diverted = eq.diverted
        else:
            Rmin, Rmax, diverted = R0 - a0, R0 + a0, False
        Z_prev = Z0
        psi_prev = eq.psi
        z_state["z"] = float(eq.z_cur) if np.isfinite(eq.z_cur) else float(eq.Z_axis)
        print(
            f"ptoke1 R={R0:.3f} Z={Z0:.3f} a={a0:.3f} κ={kappa:.2f} "
            f"Rmin={Rmin:.3f} Rmax={Rmax:.3f} confined={eq.confined}",
            flush=True,
        )

        while t < t_end_s - 1e-12:
            dt = min(dt_2d, t_end_s - t)
            n_d = _target_density(sc, t + dt, "n_d")
            n_t = _target_density(sc, t + dt, "dens")
            nD, nT = _scale_densities(nD, nT, R0, kappa, a0, rho, n_d, n_t)
            frac = _fractions(sc, t + dt, Ip)
            # Edge temperature is applied after the equilibrium says limiter or divertor.
            jprof = j_of_ienc(rho, enc, max(a0, 0.4), max(kappa, 1.0))
            eq = ptoke1(em, I, jprof, rho, max(Ip, 1.0), R0, Z0, a0, kappa, n_iter=5)
            if eq.confined and eq.a >= 0.45:
                R0, Z0, a0, kappa = eq.R_axis, eq.Z_axis, max(eq.a, 0.3), eq.kappa
                Rmin, Rmax = eq.Rmin, eq.Rmax
                diverted = bool(eq.diverted)
                psi_prev = eq.psi
                confined = True
            else:
                Rmin, Rmax, diverted, confined = R0 - a0, R0 + a0, False, False
            if hmode:
                t_edge = 190.0
            elif diverted:
                t_edge = 100.0
            else:
                t_edge = 25.0
            te[-1] = t_edge
            ti[-1] = t_edge
            charge = quasineutral(nD, nT, nHe, te, frac, impurity)
            q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
            p_e = float(sc.waveforms["p_e_mw"].at(t + dt)) * 1.0e6 if "p_e_mw" in sc.waveforms else 0.0
            p_i = float(sc.waveforms["p_i_mw"].at(t + dt)) * 1.0e6 if "p_i_mw" in sc.waveforms else 0.0
            if hmode:
                chi_e, chi_i = coppi_tang(
                    rho, te, charge.ne, float(q[-1]), R0, a0, bt, p_e + p_i, charge.zeff, True,
                )
            else:
                chi_e, chi_i = bohm_gyrobohm(rho, te, charge.ne, q, a0, bt)
            te, ti, p_oh = energy_step(
                rho, te, ti, charge, chi_e, chi_i, enc, Ip, R0, a0, kappa,
                p_e, p_i, dt, t_edge, hmode, q,
            )
            q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
            if float(np.min(q)) <= 0.97 and t - last_saw > 0.05:
                im = int(np.argmax(q <= 1.0)) if np.any(q <= 1.0) else 0
                # argmax of a boolean is the first True. Walk to the last index with q<=1.
                inside = np.where(q <= 1.0)[0]
                if inside.size > 2:
                    im = int(inside[-1])
                    rho_m = max(float(rho[im]), 1e-3)
                    enc[: im + 1] = enc[im] * (rho[: im + 1] / rho_m) ** 2
                    te[: im + 1] *= 0.99
                    ti[: im + 1] *= 0.99
                    last_saw = t
            enc = diffuse_current(rho, enc, te, charge.ne, charge.zeff, q, R0, a0, kappa, Ip, dt)
            dV = shell_dV(R0, kappa, a0, rho)
            ne_bar = volume_average(charge.ne, dV)
            vol = float(np.sum(dV))
            thermal = 1.5 * E_CHARGE * float(np.sum(0.5 * ((charge.ne * te + charge.ni * ti)[:-1] + (charge.ne * te + charge.ni * ti)[1:]) * dV))
            rad = float(np.sum(0.5 * (charge.q_line[:-1] + charge.q_line[1:]) * dV))
            dW = (thermal - W_prev) / dt if W_prev > 0.0 else 0.0
            W_prev = thermal
            p_sep = p_oh + p_e + p_i - rad - dW
            surf = 4.0 * np.pi ** 2 * R0 * a0 * np.sqrt((1.0 + kappa ** 2) / 2.0)
            p_hl = hmode_threshold_mw(ne_bar, surf) * 1.0e6
            if (not hmode) and t > t_ramp + 1.1 and p_hl > 0.0 and p_sep > p_hl:
                hmode = True
            li = internal_inductance(rho, enc, Ip)
            lp, rp, ibs = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)
            if eq.confined and eq.j is not None and float(np.sum(np.abs(eq.j))) > 0.0:
                Mp = mutual_plasma(em, eq.j, max(Ip, 1.0))
            else:
                jg = _paint_safe(em, R0, Z0, a0, kappa, j_of_ienc(rho, enc, a0, kappa), rho, Ip)
                Mp = mutual_plasma(em, jg, max(Ip, 1.0))
            z_meas = float(eq.z_cur) if np.isfinite(eq.z_cur) else float(eq.Z_axis)
            V = voltages(t, dt, z_meas, True, Ip)
            I, Ip_new = step_with_plasma(
                em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp, rp, Ip, ibs,
            )
            if not np.isfinite(Ip_new) or not np.all(np.isfinite(I)):
                raise RuntimeError(f"non-finite circuit state at t={t:.3f}")
            Ip = float(np.clip(Ip_new, 0.0, 25.0e6))
            if enc[-1] > 0.0:
                enc *= Ip / enc[-1]
            enc[0] = 0.0
            enc[-1] = Ip
            Z_prev = Z0
            t += dt
            record(
                t, "equil2", Ip, Rmin, Rmax, float(te[0]), t_edge, Z0, a0, kappa,
                diverted, hmode, float(np.min(q)), float(np.mean(charge.zeff)), float(charge.ne[0]), confined,
                z_cur=z_meas,
            )
            if abs((t / 1.0) - round(t / 1.0)) < dt * 0.6:
                iref = sc.coils_Aturns(t)
                ierr = float(np.max(np.abs(I[:11] - iref)) / 1.0e6)
                print(
                    f"equil2 {t:.2f}s  Ip={Ip/1e6:.3f} MA  Rmin={Rmin:.3f} Rmax={Rmax:.3f} "
                    f"Te0={te[0]:.0f} eV  Z={Z0:.3f} z_cur={z_meas:.3f} κ={kappa:.2f} "
                    f"Vvs={z_state['v']:.0f} Ierr={ierr:.2f} "
                    f"{'H' if hmode else 'L'}",
                    flush=True,
                )
        meta["stopped"] = "completed"
    except Exception as exc:
        meta["stopped"] = f"{type(exc).__name__}: {exc}"
        print("stopped:", meta["stopped"], flush=True)
    meta["t_reached_s"] = t
    meta["Ip_final_A"] = None if plasma is None else None
    if rows:
        meta["Ip_final_A"] = rows[-1]["Ip_A"]
        meta["Te0_final_eV"] = rows[-1]["Te0_eV"]
        meta["Rmin_final_m"] = rows[-1]["Rmin_m"]
        meta["Rmax_final_m"] = rows[-1]["Rmax_m"]
        eqrows = [r for r in rows if r["phase"] == "equil2" and np.isfinite(r["V_VS3"])]
        if eqrows:
            sat = sum(abs(r["V_VS3"]) >= 574.5 for r in eqrows)
            meta["vs3_sat_fraction"] = sat / len(eqrows)
            zabs = [abs(r["z_cur"]) for r in eqrows if np.isfinite(r["z_cur"])]
            meta["z_cur_max_abs_m"] = float(max(zabs)) if zabs else float("nan")
            print(
                f"VS3 at ±575 V for {100.0 * meta['vs3_sat_fraction']:.2f}% of equil2  "
                f"|z_cur| max {meta['z_cur_max_abs_m']:.3f} m  Ip(end)={rows[-1]['Ip_A']/1e6:.3f} MA",
                flush=True,
            )
    _save(out, rows, meta)
    print(f"wrote {out}  t={t:.2f}s  rows={len(rows)}", flush=True)
    return meta


def _paint_safe(em, R0, Z0, a, kappa, jprof, rho, Ip):
    from cedes.dina.ptoke import _paint_ellipse
    jg = _paint_ellipse(em, R0, Z0, a, kappa, jprof, rho)
    tot = float(np.sum(jg) * em.dR * em.dZ)
    if tot > 0.0:
        jg *= abs(Ip) / tot
    return jg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Voltage-driven ITER 15MA_40ka ramp in pure Python.")
    p.add_argument("--end", type=float, default=75.0)
    p.add_argument("--dt-early", type=float, default=2.0e-3)
    p.add_argument("--dt-2d", type=float, default=1.0e-2)
    p.add_argument("--out", type=str, default="runs/iter_dina_py")
    p.add_argument("--scenario", type=str, default=SCENARIO)
    p.add_argument("--machine", type=str, default=MACHINE)
    p.add_argument("--impurity", type=str, default=IMPURITY)
    p.add_argument("--nR", type=int, default=49)
    p.add_argument("--nZ", type=int, default=97)
    p.add_argument("--dina", type=str, default="/home/nkuai/data/workarea/DINA-IMAS-iter")
    args = p.parse_args(argv)
    run(
        t_end_s=args.end, dt_early=args.dt_early, dt_2d=args.dt_2d, out_dir=args.out,
        scenario=args.scenario, machine=args.machine, impurity=args.impurity,
        nR=args.nR, nZ=args.nZ, dina_root=args.dina,
    )


if __name__ == "__main__":
    main()
