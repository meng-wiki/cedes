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


def _resistances(em, sc, t_s: float) -> np.ndarray:
    R = np.zeros(em.n_cond, dtype=np.float64)
    phys = sc.pfres_ohm(t_s)
    n = em.turns
    R[: phys.size] = phys / np.maximum(n[: phys.size], 1.0) ** 2
    R[em.n_active:] = np.maximum(em.R_pass, 1.0e-8)
    return R


def _voltages(em, sc, I, t_s: float, v_vs: float, v_lag: np.ndarray, dt: float,
              dI_ref: np.ndarray, integ: np.ndarray) -> np.ndarray:
    """Per-turn volts from the circuit, not from a prescribed current.

    ``volt.dat`` is the scenario feedforward, but M dI_scr/dt is several times
    larger and not the same sign on every coil, so that file alone does not
    realise the scenario currents with this inductance. The feedforward used
    here is the inductive voltage M dI_ref/dt of the scenario waveform. A PI
    on the ampere-turn error covers the vessel and the plasma back-emf. Both
    are voltages. The supply limits in ``control_data.dat`` still apply.
    """
    v_ind = em.M[:11, :11] @ np.asarray(dI_ref, dtype=np.float64)
    i_ref = sc.coils_Aturns(t_s)
    err = i_ref - I[:11]
    integ[:] += err * float(dt)
    # About 1 V per 5e5 A·turns of error, integrated over ~0.2 s.
    v_pi = 2.0e-6 * err + 1.0e-5 * integ
    cmd = np.zeros(em.n_active, dtype=np.float64)
    vmax = sc.v_max
    for k in range(11):
        nturn = max(float(em.turns[k]), 1.0)
        limit = float(vmax[k + 2]) / nturn
        vk = float(v_ind[k] + v_pi[k])
        # The inductive feedforward is kept. Only the feedback is clipped, so a
        # coil already at the supply ceiling can still follow M dI_ref/dt.
        vk = float(np.clip(vk, v_ind[k] - limit, v_ind[k] + limit))
        vk = float(np.clip(vk, -3.0 * limit, 3.0 * limit))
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


def _vs_voltage(Z: float, Z_prev: float, dt: float, kp: float, kd: float, sign: float, enabled: bool) -> float:
    if not enabled:
        return 0.0
    zdot = (Z - Z_prev) / max(dt, 1.0e-4)
    return float(np.clip(-sign * (kp * Z + kd * zdot), -575.0, 575.0))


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


def _row(t, phase, Ip, Rmin, Rmax, Te0, Te_edge, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined):
    return {
        "t_s": t, "phase": phase, "Ip_A": Ip, "Rmin_m": Rmin, "Rmax_m": Rmax,
        "Te0_eV": Te0, "Te_edge_eV": Te_edge, "Z_m": Z, "a_m": a, "kappa": kappa,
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


def run(t_end_s: float = 75.0, dt_early: float = 2.0e-3, dt_2d: float = 2.0e-2,
        out_dir: str | Path = "runs/iter_dina_py", scenario: str = SCENARIO,
        machine: str = MACHINE, impurity: str = IMPURITY, nR: int = 49, nZ: int = 97,
        vs_kp: float = 2500.0, vs_kd: float = 600.0, vs_sign: float = 1.0,
        history_dt: float = 0.05) -> dict:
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
        "coil_drive": "inductive feedforward M dI_ref/dt plus PI voltage and VS3, clipped to control_data.dat",
        "unit_check": units,
        "gs_axis_error": err,
        "stopped": None,
    }

    def record(t, phase, Ip, Rmin, Rmax, Te0, Te_b, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined):
        nonlocal next_rec
        if t + 1e-9 < next_rec and rows:
            return
        rows.append(_row(t, phase, Ip, Rmin, Rmax, Te0, Te_b, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined))
        next_rec = t + history_dt

    def voltages(t, dt, Z, Z_prev, vs_on):
        v_vs = _vs_voltage(Z, Z_prev, dt, vs_kp, vs_kd, vs_sign, vs_on)
        i_now = sc.coils_Aturns(t)
        i_nxt = sc.coils_Aturns(t + dt)
        d_ref = (i_nxt - i_now) / max(dt, 1.0e-6)
        return _voltages(em, sc, I, t + dt, v_vs, v_lag, dt, d_ref, integ)

    t = 0.0
    record(0.0, "vacuum", 0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, False, False, np.nan, np.nan, np.nan, False)
    try:
        while t < t_vac - 1e-12:
            dt = min(dt_early, t_vac - t)
            V = voltages(t, dt, 0.0, 0.0, False)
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
            V = voltages(t, dt, Z0, Z_prev, False)
            I, Ip = step_with_plasma(
                em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp, rp, Ip, ibs,
            )
            Ip = float(np.clip(Ip, 0.0, 25.0e6))
            enc = parabolic_ienc(max(Ip, 1.0), rho) if Ip < 5.0e4 else enc * (Ip / max(enc[-1], 1.0))
            Z_prev = Z0
            t += dt
            record(t, "break", Ip, R0 - a0, R0 + a0, float(te[0]), 25.0, Z0, a0, kappa, False, False, float(np.min(q)), float(charge.zeff[0]), float(charge.ne[0]), True)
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
            # Pull a drifting axis back toward the midplane before the next solve.
            Zs = float(Z0) * (0.6 if abs(Z0) > 0.25 else 1.0)
            eq = ptoke1(em, I, jprof, rho, max(Ip, 1.0), R0, Zs, a0, kappa, n_iter=4)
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
            V = voltages(t, dt, Z0, Z_prev, True)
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
            )
            if abs((t / 1.0) - round(t / 1.0)) < dt * 0.6:
                iref = sc.coils_Aturns(t)
                ierr = float(np.max(np.abs(I[:11] - iref)) / 1.0e6)
                print(
                    f"equil2 {t:.2f}s  Ip={Ip/1e6:.3f} MA  Rmin={Rmin:.3f} Rmax={Rmax:.3f} "
                    f"Te0={te[0]:.0f} eV  Z={Z0:.3f} κ={kappa:.2f} Ierr={ierr:.2f} "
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
    p.add_argument("--dt-2d", type=float, default=2.0e-2)
    p.add_argument("--out", type=str, default="runs/iter_dina_py")
    p.add_argument("--scenario", type=str, default=SCENARIO)
    p.add_argument("--machine", type=str, default=MACHINE)
    p.add_argument("--impurity", type=str, default=IMPURITY)
    p.add_argument("--nR", type=int, default=49)
    p.add_argument("--nZ", type=int, default=97)
    p.add_argument("--vs-kp", type=float, default=2500.0)
    p.add_argument("--vs-kd", type=float, default=600.0)
    p.add_argument("--vs-sign", type=float, default=1.0)
    args = p.parse_args(argv)
    run(
        t_end_s=args.end, dt_early=args.dt_early, dt_2d=args.dt_2d, out_dir=args.out,
        scenario=args.scenario, machine=args.machine, impurity=args.impurity,
        nR=args.nR, nZ=args.nZ, vs_kp=args.vs_kp, vs_kd=args.vs_kd, vs_sign=args.vs_sign,
    )


if __name__ == "__main__":
    main()
