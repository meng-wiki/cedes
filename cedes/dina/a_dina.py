"""DINA time loop for one ITER scenario, in NumPy.

The default scenario is ``7.5MA_30ka_ohmic``. ``15MA_40ka`` is selected with
``--scenario``. Order, matching ``a_dina.f`` / ``n_matlab_kav2.f``:

1. Vacuum to 1.1 s: voltage on the coils, eddy currents in the vessel, no plasma.
2. ``break_new`` from 1.1 s to ``tt_kavin``: zero-dimensional energy,
   programmed density, quasineutrality, plasma resistance in the circuit.
3. ``equil2`` after ``tt_kavin``, each step:
   ``ptoke1``, gaps, impurity fractions, ``dens_prog``, edge temperature,
   ``ENERGY`` (Bohm/gyro-Bohm or Coppi–Tang), sawtooth, L–H test, then the
   voltage circuit.

The initial coil currents are the t = 0 row of ``scr_data.dat``. After that
the currents move only under per-turn voltage from ``volt.dat``, the VS3
vertical voltage, and the circuit equation. ``--coil-drive scr`` replaces
that voltage step: the eleven coil currents are the ``scr_data.dat`` values
at ``t+dt``, VS3 and the vessel stay passive, and ``Ip`` still comes from
the plasma circuit. Conductivity is neoclassical
with scale 1. The electron-cyclotron drive current is zero.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cedes.constants import E_CHARGE, MU0
from cedes.dina.bdiag import bd_line, beta_parts, bp_line, ext_lines, sread_lines
from cedes.dina.circuit import (
    flux_residual,
    flux_residual_passive,
    step_conductors,
    step_conductors_prescribed,
    step_prescribed_coils,
    step_prescribed_coils_ip,
    step_prescribed_ip,
    step_with_plasma,
)
from cedes.dina.kmc import KMC
from cedes.dina.machine import br_bz, build_em, mutual_plasma, psi_conductors
from cedes.dina.ptoke import VirtualField, boundary_geometry, core_mask, field_null, gaps, operator_check, picard_update, ptoke1, signed_div_pair
from cedes.dina.transport import (
    N_RHO,
    bohm_gyrobohm,
    break_new_energy,
    chi_ohmic_scaled,
    coppi_tang,
    diffuse_current,
    edge_conduction_power,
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
    skin_diffuse,
    tau_conductive,
    tau_ohmic_neo,
    update_zhib,
    volume_average,
)
from cedes.io.adapters.dina_scenario import load_scenario

SCENARIO = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/7.5MA_30ka_ohmic"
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


def _lp(R, a, li) -> float:
    return float(MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1.0e-3)) - 2.0 + 0.5 * float(li)))


def _ellipse_zcur_live(t_next: float, dt_max: float, t_vs_on: float) -> bool:
    # VS reads z and its unit-delayed z_ud, so a value stamped at t_next
    # can enter an open VS input within two steps.
    return t_next + 2.0 * dt_max > t_vs_on


def _one_equil(em, I, Ip, V, resistance, dt, psi, psi_pl, geo, j_of_rho, rho,
               psi_c, psi_p, li, rp, ibs, freeze, frac=False, ip_fixed=None,
               switch=False, I_act=None, p_of_rho=None):
    """One outer iteration with the topology decision held fixed."""
    eps = 1.0e-5
    resid = 0.0
    psi_pl_prev = np.array(psi_pl, copy=True)
    n_outer = 0
    mask_prev = None
    I_hold = None
    # 上游切换循环入口 kzref=1、krref=1，参考点是 read_data_c 的 r0、z0（n_matlab_kav.f:798-799, 2555-2556, 2561-2562, 2689-2692）。
    vfield = VirtualField(em, 5.88, 0.0) if switch else None
    for k in range(200 if switch else 50):
        if k >= 10 and not switch:
            eps *= 1.5
        lp = _lp(geo.R_geo, geo.a, li)
        Mp = mutual_plasma(em, geo.j, max(abs(float(Ip)), 1.0))
        if ip_fixed is None:
            if I_act is None:
                I_new, Ip_new, _pc, _pp = step_with_plasma(
                    em.M, resistance, I, V, dt, Mp, lp, rp, Ip, ibs, psi_c, psi_p,
                )
                rc, r_p = flux_residual(
                    em.M, resistance, I_new, V, dt, Mp, lp, rp, Ip_new, ibs, psi_c, psi_p,
                )
            else:
                I_new, Ip_new, _pc, _pp = step_prescribed_coils(
                    em.M, resistance, I, V, dt, Mp, lp, rp, Ip, ibs, psi_c, psi_p, I_act,
                )
                rc, r_p = flux_residual_passive(
                    em.M, resistance, I_new, V, dt, Mp, lp, rp, Ip_new, ibs, psi_c, psi_p,
                )
            scale = max(float(np.max(np.abs(psi_c))), 1.0)
            resid = max(float(np.max(np.abs(rc))) / scale, abs(r_p) / scale)
        else:
            if I_hold is None:
                if I_act is None:
                    I_new, Ip_new, _pc, _pp = step_prescribed_ip(
                        em.M, resistance, I, V, dt, Mp, lp, float(ip_fixed), psi_c,
                    )
                else:
                    I_new, Ip_new, _pc, _pp = step_prescribed_coils_ip(
                        em.M, resistance, I, V, dt, Mp, lp, float(ip_fixed), psi_c, I_act,
                    )
            else:
                I_new, Ip_new = I_hold, float(ip_fixed)
            if I_act is None:
                rc, _rp = flux_residual(
                    em.M, resistance, I_new, V, dt, Mp, lp, rp, Ip_new, ibs, psi_c, psi_p,
                )
            else:
                rc = flux_residual_passive(
                    em.M, resistance, I_new, V, dt, Mp, lp, rp, Ip_new, ibs, psi_c, psi_p,
                )[0]
            r_p = 0.0
            scale = max(float(np.max(np.abs(psi_c))), 1.0)
            resid = float(np.max(np.abs(rc))) / scale
            if switch and I_hold is None:
                # 上游切换那次 ptoke1 循环里不调 gen，psi_tot 只读 pf、tcam（n_matlab_kav.f:611, 838-872；neq0_sep_lim_32.f:2691, 2697）。
                I_hold = np.array(I_new, copy=True)
        if switch:
            mask = core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)
            if mask is None:
                mask = (psi >= geo.psi_b) & em.inside
        psi, psi_pl, geo, _j = picard_update(
            em, I_new, j_of_rho, rho, Ip_new, psi, psi_pl, geo, freeze, frac,
            vfield=vfield, **({} if p_of_rho is None else {"p_of_rho": p_of_rho}),
        )
        span = np.abs(psi_pl) + 1.0e-3 * float(np.max(np.abs(psi_pl))) + 1.0e-12
        dpsi = float(np.max(np.abs(psi_pl - psi_pl_prev) / span))
        dI = float(np.max(np.abs(I_new - I)) / max(float(np.max(np.abs(I_new))), 1.0))
        if switch:
            from scipy.ndimage import binary_dilation
            i_m, j_m = np.unravel_index(int(np.argmax(np.abs(psi_pl - psi_pl_prev) / span)), psi_pl.shape)
            if mask_prev is None:
                n_in = n_out = near = -1
            else:
                flip = mask ^ mask_prev
                n_in = int(np.count_nonzero(mask & ~mask_prev))
                n_out = int(np.count_nonzero(mask_prev & ~mask))
                near = int(binary_dilation(flip, structure=np.ones((3, 3), dtype=bool))[i_m, j_m])
            loc = (
                f"swloc k={k + 1} R={float(em.R[i_m]):.4f} Z={float(em.Z[j_m]):.4f} i={i_m} j={j_m} "
                f"in={int(mask[i_m, j_m])} near={near} ncell={int(np.count_nonzero(mask))} "
                f"nin={n_in} nout={n_out} limR={float(geo.lim_R):.4f} limZ={float(geo.lim_Z):.4f}"
            )
            mask_prev = mask
        psi_pl_prev = np.array(psi_pl, copy=True)
        I = I_new
        Ip = float(Ip_new)
        n_outer = k + 1
        if switch:
            # 上游切换那次 ptoke1 循环不改 eps2（1e-5），最多 200 次（n_matlab_kav.f:849, 872, 2529）；之后的时间步才放宽（:1601）。
            print(f"switch k={n_outer} dpsi={dpsi:.3e} dI={dI:.3e} eps={eps:.1e}", flush=True)
            print(loc, flush=True)
            print(
                f"swvf k={n_outer} brad={vfield.brad:.6e} bvert={vfield.bvert:.6e} "
                f"g0={vfield.g0:.3e} g4={vfield.g4:.3e} Raxis={float(geo.R_axis):.4f} Zaxis={float(geo.Z_axis):.4f} gb={vfield.gb:.6e}",
                flush=True,
            )
        if k >= 1 and dpsi < eps and dI < eps:
            break
    else:
        raise RuntimeError(f"equilibrium outer iteration did not converge (last eps {eps:.3e})")
    if vfield is not None:
        # 只在切换这一步加；交给下一步的 ψ 只含等离子体和导体。
        geo_v = geo
        psi = psi - vfield.psi
        geo = boundary_geometry(em, psi, prev=geo_v, freeze=freeze)
        if geo is None or not geo.confined:
            raise RuntimeError("free-boundary equilibrium left the vessel without the virtual field")
        geo.j = geo_v.j
        geo.r_cur, geo.z_cur = geo_v.r_cur, geo_v.z_cur
        print(
            f"swvf end Raxis={float(geo_v.R_axis):.4f}->{float(geo.R_axis):.4f} "
            f"Zaxis={float(geo_v.Z_axis):.4f}->{float(geo.Z_axis):.4f} a={float(geo_v.a):.3f}->{float(geo.a):.3f}",
            flush=True,
        )
    return I, float(Ip), psi, psi_pl, geo, n_outer, resid


def equil_step(em, I, Ip, V, resistance, dt, psi, psi_pl, geo, j_of_rho, rho,
               psi_c, psi_p, li, rp, ibs, frac=False, ip_fixed=None, switch=False,
               I_act=None, p_of_rho=None):
    """Circuit solve and one Picard update, repeated until the flux and the current settle.

    The topology (limited or diverted) is taken from the incoming flux and held
    through the outer iteration. If the converged flux would change that
    decision, the step is repeated once with the new decision.
    """
    from cedes.dina.ptoke import boundary_geometry
    snap = (
        np.array(I, copy=True), float(Ip), np.array(psi, copy=True),
        np.array(psi_pl, copy=True), geo,
    )
    seed = boundary_geometry(em, psi, prev=geo)
    diverted = bool(seed.diverted) if seed is not None else bool(geo.diverted)
    x = (float(seed.x_r), float(seed.x_z)) if seed is not None and seed.x_low else None
    topo_redo = 0
    n_outer = 0
    resid = 0.0
    free = False
    for attempt in range(2):
        freeze = None if free else {"diverted": diverted, "x": x}
        try:
            I, Ip, psi, psi_pl, geo, n_outer, resid = _one_equil(
                em, snap[0], snap[1], V, resistance, dt, snap[2], snap[3], snap[4],
                j_of_rho, rho, psi_c, psi_p, li, rp, ibs, freeze, frac, ip_fixed,
                switch=switch, I_act=I_act, p_of_rho=p_of_rho,
            )
        except RuntimeError:
            if attempt == 1:
                raise
            # Frozen contact no longer contains the axis: classify freely once.
            free = True
            topo_redo = 1
            continue
        again = boundary_geometry(em, psi, prev=geo)
        if again is None or again.diverted == diverted or attempt == 1:
            break
        diverted = bool(again.diverted)
        x = (float(again.x_r), float(again.x_z)) if again.x_low else None
        topo_redo = 1
    if not np.isfinite(Ip) or not np.all(np.isfinite(I)):
        raise RuntimeError("non-finite circuit state")
    lp = _lp(geo.R_geo, geo.a, li)
    Mp = mutual_plasma(em, geo.j, max(abs(Ip), 1.0))
    psi_c = em.M @ I + Mp * float(Ip)
    psi_p = lp * float(Ip) + float(Mp @ I)
    geo.topo_redo = topo_redo
    return I, float(Ip), psi, psi_pl, geo, psi_c, psi_p, n_outer, resid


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
         z_cur=float("nan"), v_vs3=float("nan"), i_vs3=float("nan"), dzdt=float("nan"),
         v_vs1=float("nan"), v_vs3_term=float("nan"), vs_gain=float("nan"), tdiv=float("nan"),
         diag=None):
    d = diag or {}
    gaps = np.asarray(d.get("gaps", [float("nan")] * 4), dtype=np.float64)
    rail = np.asarray(d.get("rail", np.zeros(11)), dtype=np.float64)
    row = {
        "t_s": t, "phase": phase, "Ip_A": Ip, "Rmin_m": Rmin, "Rmax_m": Rmax,
        "Te0_eV": Te0, "Te_edge_eV": Te_edge, "Z_m": Z, "a_m": a, "kappa": kappa,
        "z_cur": z_cur, "dzdt": dzdt, "V_VS3": v_vs3_term, "V_VS3_turn": v_vs3,
        "V_VS3_term": v_vs3_term, "V_VS1": v_vs1, "I_VS3": i_vs3,
        "vs_gain": vs_gain, "tdiv": tdiv,
        "diverted": int(bool(diverted)), "hmode": int(bool(hmode)),
        "qmin": qmin, "zeff": zeff, "ne0_m3": ne0, "confined": int(bool(confined)),
        "topo_redo": int(d.get("topo", 0)),
        "lim_R": float(d.get("lim_R", float("nan"))),
        "lim_Z": float(d.get("lim_Z", float("nan"))),
        "psi_x": float(d.get("psi_x", float("nan"))),
        "g1": float(gaps[0]), "g2": float(gaps[1]), "g4": float(gaps[2]), "g5": float(gaps[3]),
        "gap_hold": int(d.get("gap_hold", 0)),
        "sep_n": int(d.get("sep_n", 0)),
    }
    gsep = d.get("g_sep", (float("nan"), float("nan")))
    gup = d.get("g_up", (float("nan"), float("nan")))
    spout = d.get("sp_out", (float("nan"), float("nan")))
    spin = d.get("sp_in", (float("nan"), float("nan")))
    row["g1_sep"] = float(gsep[0])
    row["g2_sep"] = float(gsep[1])
    row["g1_up"] = float(gup[0])
    row["g2_up"] = float(gup[1])
    row["x_r"] = float(d.get("x_r", float("nan")))
    row["x_z"] = float(d.get("x_z", float("nan")))
    row["dpsi_sep"] = float(d.get("dpsi_sep", float("nan")))
    row["sp_out_R"] = float(spout[0])
    row["sp_out_Z"] = float(spout[1])
    row["sp_in_R"] = float(spin[0])
    row["sp_in_Z"] = float(spin[1])
    shape = np.asarray(d.get("u_shape", np.zeros(6)), dtype=np.float64)
    for i in range(6):
        row[f"u_shape{i}"] = float(shape[i]) if i < shape.size else 0.0
    fb_lim = np.asarray(d.get("fb_lim", np.zeros(11)), dtype=np.float64)
    fb_div = np.asarray(d.get("fb_div", np.zeros(11)), dtype=np.float64)
    row["fb_lim_6"] = float(fb_lim[6]) if fb_lim.size > 6 else 0.0
    row["fb_div_6"] = float(fb_div[6]) if fb_div.size > 6 else 0.0
    row["fb_lim_10"] = float(fb_lim[10]) if fb_lim.size > 10 else 0.0
    row["fb_div_10"] = float(fb_div[10]) if fb_div.size > 10 else 0.0
    for i in range(11):
        row[f"rail_{i}"] = int(rail[i]) if i < rail.size else 0
    row["eq_mode"] = str(d.get("eq_mode", ""))
    row["zhib"] = float(d.get("zhib", float("nan")))
    row["tau_e"] = float(d.get("tau_e", float("nan")))
    row["tau_oh"] = float(d.get("tau_oh", float("nan")))
    row["bt"] = float(d.get("bt", float("nan")))
    row["g1_ref"] = float(d.get("g1_ref", float("nan")))
    row["g2_ref"] = float(d.get("g2_ref", float("nan")))
    row["zeff_mean"] = float(d.get("zeff_mean", float("nan")))
    row["P_oh"] = float(d.get("P_oh", float("nan")))
    row["P_ech"] = float(d.get("P_ech", float("nan")))
    row["E_loop"] = float(d.get("E_loop", float("nan")))
    # 55 columns after E_loop. Old names and order stay as they are.
    ff = np.asarray(d.get("last_ff", np.zeros(11)), dtype=np.float64)
    fb = np.asarray(d.get("last_fb", np.zeros(11)), dtype=np.float64)
    term = np.asarray(d.get("last_terminal", np.zeros(11)), dtype=np.float64)
    ffrail = np.asarray(d.get("ff_rail", np.zeros(11)))
    ic = np.asarray(d.get("I_c", np.zeros(11)), dtype=np.float64)
    nturn = np.asarray(d.get("turns11", np.ones(11)), dtype=np.float64)
    for k in range(11):
        row[f"I_c{k}"] = float(ic[k]) if k < ic.size else 0.0
        row[f"Vff_{k}"] = float(nturn[k] * ff[k]) if k < ff.size and k < nturn.size else 0.0
        row[f"Vfb_{k}"] = float(nturn[k] * fb[k]) if k < fb.size and k < nturn.size else 0.0
        row[f"Vterm_{k}"] = float(term[k]) if k < term.size else 0.0
        row[f"ffrail_{k}"] = int(bool(ffrail[k])) if k < ffrail.size else 0
    row["P_cond"] = float(d.get("P_cond", float("nan")))
    row["tau_cond"] = float(d.get("tau_cond", float("nan")))
    return row


def _gap_ref_m(sc, name: str, t_s: float) -> float:
    if name not in sc.waveforms:
        return float("nan")
    return float(sc.waveforms[name].at(float(t_s))) / 100.0


def _psi_at_loop(em, psi, r: float = 6.2, z: float = 0.0) -> float:
    j = int(np.argmin(np.abs(em.Z - z)))
    return float(np.interp(r, em.R, np.asarray(psi, dtype=np.float64)[:, j]))


def _advance_eloop(em, psi, dt: float, prev):
    """Toroidal electric field at R=6.2 m, Z=0 from Δψ/Δt. ψ = R A_φ."""
    val = _psi_at_loop(em, psi)
    if prev is None or dt <= 0.0:
        return float("nan"), val
    return -(val - float(prev)) / float(dt) / 6.2, val


def _breakdown_sample(em, I) -> dict:
    r, z, a_wall = field_null(em, I)
    psi = psi_conductors(em, I)
    br, bz = br_bz(em, psi)
    i = int(np.argmin(np.abs(em.R - r)))
    j = int(np.argmin(np.abs(em.Z - z)))
    return {
        "R_m": float(r),
        "Z_m": float(z),
        "a_wall_m": float(a_wall),
        "Bp_T": float(np.hypot(br[i, j], bz[i, j])),
    }


def _capture_mark(t_prev: float, t_now: float, marks, bucket: dict, payload) -> None:
    for mark in marks:
        key = f"{mark:.1f}"
        if key in bucket:
            continue
        if t_prev < mark <= t_now + 1.0e-8:
            row = payload()
            row["t_s"] = float(t_now)
            bucket[key] = row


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


# read_data_c 的 tpl = 1、tay = 2（n_matlab_kav.f:2610, 2431），t_end = 1200、tt_br = 101.99（:265, 267），tpl_imp = tpl + 100、nsteps = tt_br/tay（:293, 414-416），每步加 d_tpl（:507-514），切换那一步 :690-692，next = 1 时 tpl_cal 再保持一步（ndop1_new2_400.f:434）。
def _upstream_tpl_A(t_new: float) -> float | None:
    k = round((float(t_new) - 1.100) / 0.002) + 1
    if abs(float(t_new) - (1.100 + 0.002 * (k - 1))) >= 1.0e-9:
        return None
    if 1 <= k <= 50:
        return 1000.0 + 2000.0 * (k - 1)
    if k == 51 or k == 52:
        return 101000.0
    return None


def _scr_breakdown_ip_A(t_new: float, ip_end_A: float) -> float | None:
    if t_new <= 1.098 + 1.0e-9 or t_new > 1.200 + 1.0e-9:
        return None
    return float(ip_end_A) * min((float(t_new) - 1.098) / 0.102, 1.0)


def _upstream_seed(em, I, trial, found, jg):
    from cedes.dina.ptoke import current_center
    if found is None:
        return None
    # 上游给定段每步 ptoke0 留下 psi = pspl + psext、psi_g = psi（neqm.f:227, 230），切换那次 ptoke1 从它起步（neq0_sep_lim_32.f:93, 96, 2733, 2736）。
    found.j = jg
    found.confined = True
    found.r_cur, found.z_cur = current_center(em, jg)
    return trial, trial - psi_conductors(em, I), found


def run(t_end_s: float = 75.0, dt_early: float = 2.0e-3, dt_2d: float = 1.0e-2,
        out_dir: str | Path = "runs/iter_dina_py", scenario: str = SCENARIO,
        machine: str = MACHINE, impurity: str = IMPURITY, nR: int = 49, nZ: int = 97,
        history_dt: float = 0.0, dina_root: str = "/home/nkuai/data/workarea/DINA-IMAS-iter",
        checkpoint_at: float | None = None, restart: str | None = None,
        div_gap: str = "upstream", g5_sep: bool = False, paint_frac: bool = False,
        ptoke0_eu_m: float = 0.50, ip_schedule: str = "circuit",
        bnd_motion: bool = False, coil_drive: str = "kmc",
        scr_breakdown_ip: bool = False,
        scr_breakdown_ip_end_A: float | None = None,
        skin_current: bool = False, pff_split: bool = False,
        ff_current: bool = False, ellipse_zcur: bool = False) -> dict:
    if coil_drive not in ("kmc", "scr"):
        raise ValueError(f"coil_drive must be 'kmc' or 'scr', got {coil_drive!r}")
    if coil_drive == "scr":
        if ip_schedule != "circuit":
            raise ValueError("coil_drive scr cannot be combined with --ip-schedule upstream")
        if float(ptoke0_eu_m) not in (0.50, 1.60):
            raise ValueError("coil_drive scr accepts --ptoke0-eu 0.50 or the upstream 1.60 only")
        if checkpoint_at is not None:
            raise ValueError("coil_drive scr cannot be combined with --checkpoint")
        if restart:
            raise ValueError("coil_drive scr cannot be combined with --restart")
    if scr_breakdown_ip and coil_drive != "scr":
        raise ValueError("--scr-breakdown-ip requires --coil-drive scr")
    if scr_breakdown_ip_end_A is not None and not scr_breakdown_ip:
        raise ValueError("--scr-breakdown-ip-end-A requires --scr-breakdown-ip")
    if scr_breakdown_ip_end_A is not None:
        end = float(scr_breakdown_ip_end_A)
        if not np.isfinite(end) or end <= 0.0:
            raise ValueError("--scr-breakdown-ip-end-A must be a finite positive number")
    if pff_split and ff_current:
        raise ValueError("--pff-split and --ff-current are exclusive")
    if ip_schedule not in ("circuit", "upstream"):
        raise ValueError(f"ip_schedule must be 'circuit' or 'upstream', got {ip_schedule!r}")
    if ip_schedule == "upstream" and abs(float(dt_early) - 2.0e-3) > 1.0e-12:
        raise ValueError("ip_schedule upstream requires dt_early of 2 ms")
    if bnd_motion and coil_drive != "scr" and ip_schedule != "upstream":
        raise ValueError("bnd_motion requires ip_schedule='upstream' unless coil_drive is scr")
    out = Path(out_dir)
    sc = load_scenario(scenario)
    ip_end_A = None
    if scr_breakdown_ip:
        table_end = float(sc.ip_A(1.200))
        if scr_breakdown_ip_end_A is None:
            ip_end_A = table_end
        else:
            ip_end_A = float(scr_breakdown_ip_end_A)
            if ip_end_A > table_end:
                raise ValueError("--scr-breakdown-ip-end-A cannot exceed scr_data Ip at 1.200 s")
    if int(sc.bohm_gbohm) == 0 and int(sc.key_t11) != 0:
        raise NotImplementedError(
            f"key_t11={sc.key_t11} with bohm_gbohm=0 is not implemented"
        )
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
    t_vac = 1.098
    t_2d = float(sc.tt_kavin_s)
    t_ramp = float(sc.tt_rampup_s)
    bt = float(sc.bt0_T)
    I = np.zeros(em.n_cond, dtype=np.float64)
    I[:11] = sc.coils_Aturns(0.0)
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
        "coil_drive": (
            "scr_data.dat prescribed, 11 circuits; VS3 and vessel passive; Ip from plasma circuit"
            if coil_drive == "scr"
            else "KMC t15_2: volt.dat feedforward + state-space feedback"
        ),
        "unit_check": units,
        "gs_axis_error": err,
        "stopped": None,
        "history_dt": float(history_dt),
    }
    if scr_breakdown_ip:
        ip_breakdown = {
            "t0_s": 1.098,
            "t1_s": 1.200,
            "ip0_A": 0.0,
            "ip1_A": ip_end_A,
            "source": "scr_data.dat Ip at 1.200 s",
        }
        if scr_breakdown_ip_end_A is not None:
            ip_breakdown["source"] = "fixed end Ip from --scr-breakdown-ip-end-A"
            ip_breakdown["scr_ip1_A"] = float(sc.ip_A(1.200))
        meta["ip_breakdown"] = ip_breakdown
    if ellipse_zcur:
        meta["ellipse_zcur"] = "ellipse branch after 1.200 s: z_cur is the centroid of the painted current"
    if ff_current:
        meta["ff_current"] = "free boundary: j_phi = FF'(psi)/(mu0 R), no pressure term"
    if pff_split:
        meta["pff_split"] = "free boundary: j_phi = R p'(psi) + FF'(psi)/(mu0 R), p = e (ne Te + ni Ti)"
    if skin_current:
        meta["skin_current"] = "break phase after 1.200 s: I_enc diffuses with I_enc(1) = Ip from the circuit"

    out.mkdir(parents=True, exist_ok=True)
    if coil_drive == "scr":
        kmc = None
    else:
        from tools.dina_kmc_extract import check as kmc_check, extract as kmc_extract
        kmc_mats = kmc_extract(dina_root)
        kmc_check(kmc_mats)
        np.savez(out / "kmc_vs.npz", **kmc_mats)
        kmc = KMC(kmc_mats, sc)
    z_state = {"z": 0.0, "v": 0.0, "i": 0.0, "dz": 0.0, "gain": 0.0, "n": 0, "resid": 0.0}
    z_state["last_ff"] = np.zeros(11, dtype=np.float64)
    z_state["last_fb"] = np.zeros(11, dtype=np.float64)
    z_state["last_terminal"] = np.zeros(11, dtype=np.float64)
    z_state["ff_rail"] = np.zeros(11, dtype=bool)
    z_state["I_c"] = np.array(I[:11], copy=True)
    if coil_drive == "scr":
        z_state["v"] = float("nan")
        z_state["v1"] = float("nan")
        z_state["v3t"] = float("nan")
        z_state["turns11"] = np.array(sc.turns[:11], dtype=np.float64)
    else:
        z_state["turns11"] = np.array(kmc.turns, copy=True)
    held_g12 = [0.0, 0.0]
    R_vs = _resistances(em, sc, 4.0)
    meta["tau_VS3_s"] = float(em.M[11, 11] / R_vs[11]) if R_vs[11] else float("nan")
    print(f"tau_VS3 = M22/R = {meta['tau_VS3_s']:.4f} s  (R from pfres.dat)", flush=True)
    zhib = 0.45
    tau_e = float("nan")
    tau_oh = float("nan")
    p_cond = float("nan")
    tau_cond = float("nan")
    e_loop = float("nan")
    eq_mode = "vacuum"
    p_oh_step = float("nan")
    p_ech_step = float("nan")
    zeff_mean = float("nan")
    psi_probe = None
    breakdown = {}
    coil_snap = {}

    def record(t, phase, Ip, Rmin, Rmax, Te0, Te_b, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined,
               z_cur=float("nan")):
        nonlocal next_rec
        if t + 1e-9 < next_rec and rows:
            return
        # The row is stamped after the circuit step, so I_c is the current at t_s.
        z_state["I_c"] = np.array(I[:11], copy=True)
        z_state["eq_mode"] = eq_mode
        z_state["zhib"] = float(zhib)
        z_state["tau_e"] = float(tau_e)
        z_state["tau_oh"] = float(tau_oh)
        z_state["P_cond"] = float(p_cond)
        z_state["tau_cond"] = float(tau_cond)
        z_state["bt"] = float(bt)
        z_state["g1_ref"] = _gap_ref_m(sc, "g1", t)
        z_state["g2_ref"] = _gap_ref_m(sc, "g2", t)
        z_state["zeff_mean"] = float(zeff_mean)
        z_state["P_oh"] = float(p_oh_step)
        z_state["P_ech"] = float(p_ech_step)
        z_state["E_loop"] = float(e_loop)
        rows.append(_row(
            t, phase, Ip, Rmin, Rmax, Te0, Te_b, Z, a, kappa, diverted, hmode, qmin, zeff, ne0, confined,
            z_cur=z_cur, v_vs3=z_state["v"], i_vs3=z_state["i"], dzdt=z_state["dz"],
            v_vs1=z_state.get("v1", float("nan")), v_vs3_term=z_state.get("v3t", float("nan")),
            vs_gain=z_state["gain"], tdiv=z_state.get("tdiv", float("nan")),
            diag=z_state,
        ))
        next_rec = t + history_dt

    def drive(t, dt, Ip_now, kappa, Rmin, Rmax, gap4, z_cur):
        if coil_drive == "scr":
            z_state["gaps"] = np.asarray(gap4, dtype=np.float64)
            z_state["v"] = float("nan")
            z_state["i"] = float(I[11])
            z_state["v1"] = float("nan")
            z_state["v3t"] = float("nan")
            z_state["last_ff"] = np.zeros(11, dtype=np.float64)
            z_state["last_fb"] = np.zeros(11, dtype=np.float64)
            z_state["last_terminal"] = np.zeros(11, dtype=np.float64)
            z_state["I_c"] = np.array(I[:11], copy=True)
            return np.zeros(em.n_cond, dtype=np.float64)
        before = np.array(kmc.sat_count, copy=True)
        cmd = kmc.step(t + dt, dt, Ip_now, I, kappa, Rmin, Rmax, gap4, z_cur)
        z_state["gaps"] = np.asarray(gap4, dtype=np.float64)
        z_state["rail"] = (kmc.sat_count - before) > 0
        z_state["u_shape"] = np.array(getattr(kmc, "last_shape", np.zeros(6)), copy=True)
        z_state["fb_lim"] = np.array(getattr(kmc, "fb_lim", np.zeros(11)), copy=True)
        z_state["fb_div"] = np.array(getattr(kmc, "fb_div", np.zeros(11)), copy=True)
        z_state["v"] = float(cmd[11])
        z_state["i"] = float(I[11])
        z_state["dz"] = float(kmc.vs.last_dzdt)
        z_state["gain"] = float(kmc.last_gain)
        z_state["v1"] = float(kmc.vs_out.v_vs1) if kmc.vs_out is not None else float("nan")
        z_state["v3t"] = float(kmc.vs_out.v_vs3) if kmc.vs_out is not None else float("nan")
        z_state["tdiv"] = float("nan") if kmc.vs.tdiv is None else float(kmc.vs.tdiv)
        z_state["last_ff"] = np.array(kmc.last_ff, copy=True)
        z_state["last_fb"] = np.array(kmc.last_fb, copy=True)
        z_state["last_terminal"] = np.array(kmc.last_terminal, copy=True)
        z_state["ff_rail"] = np.array(kmc.ff_rail, copy=True)
        z_state["I_c"] = np.array(I[:11], copy=True)
        z_state["turns11"] = np.array(kmc.turns, copy=True)
        V = np.zeros(em.n_cond, dtype=np.float64)
        V[:12] = cmd
        return V

    t = 0.0
    restart_blob = None
    if restart:
        import pickle
        with open(restart, "rb") as fh:
            restart_blob = pickle.load(fh)
        t = float(restart_blob["t"])
        I = restart_blob["I"]
        print(f"restart {t:.3f}s from {restart}", flush=True)
    else:
        record(0.0, "vacuum", 0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, False, False, np.nan, np.nan, np.nan, False)
    if checkpoint_at is None:
        pending_ck = []
    elif isinstance(checkpoint_at, (list, tuple)):
        pending_ck = [float(c) for c in checkpoint_at]
    else:
        pending_ck = [float(checkpoint_at)]
    try:
        if restart_blob is None:
          while t < t_vac - 1e-12:
            dt = min(dt_early, t_vac - t)
            t_prev = t
            V = drive(t, dt, 0.0, 1.0, 4.0, 8.0, np.zeros(4), 0.0)
            if coil_drive == "scr":
                I = step_conductors_prescribed(
                    em.M, _resistances(em, sc, t + dt), I, V, dt, sc.coils_Aturns(t + dt),
                )
            else:
                I = step_conductors(em.M, _resistances(em, sc, t + dt), I, V, dt)
            t += dt
            e_loop, psi_probe = _advance_eloop(em, psi_conductors(em, I), dt, psi_probe)
            _capture_mark(t_prev, t, (1.0, 1.1), breakdown, lambda: _breakdown_sample(em, I))
            _capture_mark(t_prev, t, (1.1, 1.3, 2.2, 4.0), coil_snap, lambda: {"I_Aturns": [float(x) for x in I[:11]]})
            record(t, "vacuum", 0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, False, False, np.nan, np.nan, np.nan, False)
        print(f"vacuum {t:.3f}s  max |I_vessel| {np.max(np.abs(I[12:])):.3e} A", flush=True)

        from cedes.dina.ptoke import _paint_ellipse, _solve_painted, boundary_geometry, current_center
        from cedes.dina.ptoke import EqResult
        Ip = 1.0e3
        # 上游 read_data_c 写 r0 = 588、eu = 160 cm（n_matlab_kav.f:2555, 2612），ptoke0 在半径 eu 的圆盘里放电流（neqm.f:53-73）；0.50 是原来的取值，15MA 仍用它。
        R0, Z0, a0 = 5.88, 0.0, float(ptoke0_eu_m)
        rho, enc, te, ti, nD, nT, nHe = _init_profiles(Ip, 2.0, 2.0, _target_density(sc, t, "n_d"), 0.0)
        jg = _paint_ellipse(em, R0, Z0, a0, 1.0, j_of_ienc(rho, enc, a0, 1.0), rho)
        tot = float(np.sum(jg) * em.dR * em.dZ)
        jg *= Ip / max(tot, 1.0)
        psi_ext = psi_conductors(em, I)
        psi = _solve_painted(em, psi_ext, jg)
        geo = boundary_geometry(em, psi)
        if geo is None or geo.a < 0.2:
            rho2 = ((em.RR - R0) / a0) ** 2 + ((em.ZZ - Z0) / a0) ** 2
            psi = np.where(rho2 <= 1.0, 1.0 - rho2, -0.05)
            geo = EqResult(
                psi=psi, R_axis=R0, Z_axis=Z0, Rmin=R0 - a0, Rmax=R0 + a0, a=a0, kappa=1.0,
                R_geo=R0, diverted=False, psi_b=0.0, psi_a=1.0, confined=True, j=jg,
            )
        geo.j = jg
        geo.confined = True
        geo.r_cur, geo.z_cur = current_center(em, jg)
        psi_pl = psi - psi_ext
        li = 0.5
        lp0 = _lp(geo.R_geo, geo.a, li)
        Mp = mutual_plasma(em, geo.j, Ip)
        psi_c = em.M @ I + Mp * Ip
        psi_p = lp0 * Ip + float(Mp @ I)
        hmode = False
        W_prev = 0.0
        last_saw = -1.0
        n_outer_all = []
        flux_max = 0.0
        print(f"plasma in {t:.3f}s  R={geo.R_geo:.3f} a={geo.a:.3f} z={geo.z_cur:.3f}", flush=True)
        _nan_e, psi_probe = _advance_eloop(em, psi, 0.0, None)
        e_loop = float("nan")
        if restart_blob is not None:
            t = float(restart_blob["t"])
            I = restart_blob["I"]
            Ip = restart_blob["Ip"]
            psi = restart_blob["psi"]
            psi_pl = restart_blob["psi_pl"]
            geo = restart_blob["geo"]
            psi_c = restart_blob["psi_c"]
            psi_p = restart_blob["psi_p"]
            enc = restart_blob["enc"]
            te = restart_blob["te"]
            ti = restart_blob["ti"]
            nD = restart_blob["nD"]
            nT = restart_blob["nT"]
            nHe = restart_blob["nHe"]
            rho = restart_blob["rho"]
            hmode = restart_blob["hmode"]
            W_prev = restart_blob["W_prev"]
            last_saw = restart_blob["last_saw"]
            zhib = float(restart_blob.get("zhib", 0.45))
            if restart_blob.get("psi_probe") is not None:
                psi_probe = float(restart_blob["psi_probe"])
            kmc = restart_blob["kmc"]
            z_state.clear()
            z_state.update(restart_blob["z_state"])
            saved_hold = restart_blob.get("held_g12")
            if saved_hold is not None:
                held_g12[0] = float(saved_hold[0])
                held_g12[1] = float(saved_hold[1])
            print(f"restored checkpoint at {t:.3f}s  Ip={Ip/1e6:.3f} MA", flush=True)

        seed_prev = None
        while t < t_end_s - 1e-12:
            if t < t_2d - 1e-12:
                dt = min(dt_early, t_2d - t, t_end_s - t)
                phase = "break"
            else:
                dt = min(dt_2d, t_end_s - t)
                phase = "equil2"
            R0, a0, kappa = geo.R_geo, max(geo.a, 0.05), max(geo.kappa, 0.8)
            nD, nT = _scale_densities(
                nD, nT, R0, kappa, a0, rho,
                _target_density(sc, t + dt, "n_d"), _target_density(sc, t + dt, "dens"),
            )
            frac = _fractions(sc, t + dt, Ip)
            if phase == "break":
                charge = quasineutral(nD, nT, nHe, te, frac, impurity, z4=sc.z_imp4)
                q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
                dV = shell_dV(R0, kappa, a0, rho)
                vol = float(np.sum(dV))
                li = internal_inductance(rho, enc, Ip)
                _lp0, rp0, _ibs0 = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)
                pec = float(sc.waveforms["ech"].at(t + dt)) * 1.0e6 if "ech" in sc.waveforms else 0.0
                p_oh_step = rp0 * max(Ip, 1.0) ** 2
                p_ech_step = pec
                te0, ti0, _tau = break_new_energy(
                    float(te[0]), float(ti[0]), float(volume_average(charge.ne, dV)),
                    float(volume_average(charge.ni, dV)), float(np.mean(charge.zeff)),
                    float(volume_average(charge.q_line, dV)), rp0 * max(Ip, 1.0) ** 2, pec, vol,
                    a0, R0, kappa, Ip, bt, dt,
                )
                te = 25.0 + (te0 - 25.0) * (1.0 - rho ** 2)
                ti = 25.0 + (ti0 - 25.0) * (1.0 - rho ** 2)
                t_edge = 25.0
                tau_e = float(_tau)
                tau_oh = float("nan")
            else:
                if hmode:
                    t_edge = 190.0
                elif geo.diverted:
                    t_edge = 100.0
                else:
                    t_edge = 25.0
                te[-1] = t_edge
                ti[-1] = t_edge
                charge = quasineutral(nD, nT, nHe, te, frac, impurity, z4=sc.z_imp4)
                q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
                p_e = float(sc.waveforms["p_e_mw"].at(t + dt)) * 1.0e6 if "p_e_mw" in sc.waveforms else 0.0
                p_i = float(sc.waveforms["p_i_mw"].at(t + dt)) * 1.0e6 if "p_i_mw" in sc.waveforms else 0.0
                tau_oh_step = float("nan")
                if hmode:
                    chi_e, chi_i = coppi_tang(rho, te, charge.ne, float(q[-1]), R0, a0, bt, p_e + p_i, charge.zeff, True)
                elif int(sc.bohm_gbohm) == 1:
                    chi_e, chi_i = bohm_gyrobohm(rho, te, charge.ne, q, a0, bt)
                elif int(sc.bohm_gbohm) == 0 and int(sc.key_t11) == 0:
                    dV_go = shell_dV(R0, kappa, a0, rho)
                    ne_bar_go = volume_average(charge.ne, dV_go)
                    tau_oh_step = tau_ohmic_neo(ne_bar_go / 1.0e20, Ip, R0, a0, kappa, bt)
                    # ENIT reads tego from /en25/, which DOPP_c fills with teoh (dop_imp_new.f:149, 581-582).
                    chi_e, chi_i = chi_ohmic_scaled(rho, a0, zhib, tau_oh_step)
                else:
                    raise NotImplementedError(
                        f"bohm_gbohm={sc.bohm_gbohm} key_t11={sc.key_t11} is not implemented"
                    )
                te, ti, p_oh = energy_step(
                    rho, te, ti, charge, chi_e, chi_i, enc, Ip, R0, a0, kappa, p_e, p_i, dt, t_edge, hmode, q,
                )
                q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
                if float(np.min(q)) <= 0.97 and t - last_saw > 0.05:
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
                thermal = 1.5 * E_CHARGE * float(np.sum(0.5 * ((charge.ne * te + charge.ni * ti)[:-1] + (charge.ne * te + charge.ni * ti)[1:]) * dV))
                rad = float(np.sum(0.5 * (charge.q_line[:-1] + charge.q_line[1:]) * dV))
                p_oh_step = float(p_oh)
                p_ech_step = 0.0
                if p_oh > 0.0:
                    tau_e = thermal / p_oh
                if int(sc.bohm_gbohm) == 0 and int(sc.key_t11) == 0 and not hmode and np.isfinite(tau_oh_step):
                    tau_oh = float(tau_oh_step)
                    p_ce = edge_conduction_power(rho, te, charge.ne, chi_e, R0, a0, kappa, t_edge)
                    p_ci = edge_conduction_power(rho, ti, charge.ni, chi_i, R0, a0, kappa, t_edge)
                    p_cond = p_ce + p_ci
                    tau_cond = tau_conductive(thermal, p_ce, p_ci, tau_oh)
                    # Upstream updates zhib only for ntay > 1. W_prev stays 0 through break_new.
                    if W_prev > 0.0 and p_oh > 0.0 and tau_oh > 0.0:
                        zhib = update_zhib(zhib, tau_cond, tau_oh)
                dW = (thermal - W_prev) / dt if W_prev > 0.0 else 0.0
                W_prev = thermal
                p_sep = p_oh + p_e + p_i - rad - dW
                surf = 4.0 * np.pi ** 2 * R0 * a0 * np.sqrt((1.0 + kappa ** 2) / 2.0)
                p_hl = hmode_threshold_mw(ne_bar, surf) * 1.0e6
                if (not hmode) and t > t_ramp + 1.1 and p_hl > 0.0 and p_sep > p_hl:
                    hmode = True
            charge = quasineutral(nD, nT, nHe, te, frac, impurity, z4=sc.z_imp4)
            q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)
            li = internal_inductance(rho, enc, Ip)
            _lp0, rp, ibs = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)
            jprof = j_of_ienc(rho, enc, a0, kappa)
            # g1, g2 stay on the unsigned contour until the divertor channel
            # opens, so 0–11.2 s matches the previous round. After that they
            # are the signed separatrix gaps; a missing value keeps the last one.
            if coil_drive == "scr":
                use_signed = float(Ip) > sc.ip_div_A
            else:
                use_signed = kmc.tdiv is not None or float(Ip) > sc.ip_div_A
            pts = sc.codeparam_gaps_m
            raw = gaps(
                em, geo, pts, signed=use_signed,
                mode=div_gap if use_signed else "clip",
                g5_sep=g5_sep,
            )
            gap4 = np.array(raw, dtype=np.float64, copy=True)
            held_now = 0
            for i in range(2):
                if np.isfinite(gap4[i]):
                    held_g12[i] = float(gap4[i])
                else:
                    gap4[i] = held_g12[i]
                    held_now = 1
            for i in range(2, 4):
                if not np.isfinite(gap4[i]):
                    gap4[i] = 0.1
            nan2 = (float("nan"), float("nan"))
            if t >= t_2d - 1e-12:
                s1, s2, sinfo = signed_div_pair(em, geo, pts, "clip")
                u1, u2, _uinfo = signed_div_pair(em, geo, pts, "upstream")
            else:
                s1 = s2 = u1 = u2 = float("nan")
                sinfo = {"sp_out": nan2, "sp_in": nan2}
            z_state["g_sep"] = (s1, s2)
            z_state["g_up"] = (u1, u2)
            z_state["x_r"] = float(getattr(geo, "x_r", float("nan")))
            z_state["x_z"] = float(getattr(geo, "x_z", float("nan")))
            z_state["dpsi_sep"] = float(getattr(geo, "psi_sep", float("nan")) - getattr(geo, "psi_b", float("nan")))
            z_state["sp_out"] = sinfo["sp_out"]
            z_state["sp_in"] = sinfo["sp_in"]
            z_state["gap_hold"] = held_now
            z_state["sep_n"] = int(getattr(geo, "sep_n", 0))
            V = drive(t, dt, Ip, kappa, geo.Rmin, geo.Rmax, gap4, float(geo.z_cur))
            ip_given = _upstream_tpl_A(t + dt) if ip_schedule == "upstream" else (
                _scr_breakdown_ip_A(t + dt, ip_end_A) if scr_breakdown_ip else None
            )
            I_act = sc.coils_Aturns(t + dt) if coil_drive == "scr" else None
            # 1.098–1.2 s is the circular ptoke0. Free boundary starts once a closed surface exists.
            I_step0 = np.array(I, copy=True) if bnd_motion else None
            if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:
                eq_mode = "ellipse"
                lp = _lp(geo.R_geo, geo.a, li)
                Mp = mutual_plasma(em, geo.j, max(abs(Ip), 1.0))
                if ip_given is None:
                    if coil_drive == "scr":
                        I, Ip, psi_c, psi_p = step_prescribed_coils(
                            em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp, rp, Ip, ibs,
                            psi_c, psi_p, I_act,
                        )[:4]
                    else:
                        I, Ip, psi_c, psi_p = step_with_plasma(
                            em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp, rp, Ip, ibs, psi_c, psi_p,
                        )[:4]
                else:
                    if coil_drive == "scr":
                        I, Ip, psi_c, psi_p = step_prescribed_coils_ip(
                            em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp,
                            ip_given, psi_c, I_act,
                        )
                    else:
                        I, Ip, psi_c, psi_p = step_prescribed_ip(
                            em.M, _resistances(em, sc, t + dt), I, V, dt, Mp, lp, ip_given, psi_c,
                        )
                jg = _paint_ellipse(em, geo.R_geo, geo.Z_axis, geo.a, max(geo.kappa, 1.0), np.maximum(jprof, 0.0), rho)
                tot = float(np.sum(jg) * em.dR * em.dZ)
                if tot > 0.0:
                    jg *= abs(Ip) / tot
                trial = _solve_painted(em, psi_conductors(em, I), jg)
                found = boundary_geometry(em, trial)
                if ip_given is not None and t + dt < 1.2 and ip_schedule == "upstream":
                    seed_prev = (trial, found, jg)
                if found is not None and found.a > 0.3 and t + dt >= 1.2:
                    geo = found
                    geo.j = jg
                    psi = trial
                    psi_pl = psi - psi_conductors(em, I)
                else:
                    geo.j = jg
                    n_outer, resid = 1, 0.0
                if found is not None and found.a > 0.3 and t + dt >= 1.2:
                    n_outer, resid = 1, 0.0
                if coil_drive == "scr":
                    t_vs_on = float(sc.t_tran2d_s)
                else:
                    t_vs_on = kmc.vs.t_2d
                if (ellipse_zcur and t + dt >= 1.2) or _ellipse_zcur_live(t + dt, max(dt_early, dt_2d), t_vs_on):
                    geo.r_cur, geo.z_cur = current_center(em, geo.j)
            else:
                eq_mode = "free"
                switch = ip_given is not None and seed_prev is not None
                if ip_given is not None and seed_prev is not None:
                    got = _upstream_seed(em, I, *seed_prev)
                    seed_prev = None
                    if got is not None:
                        psi, psi_pl, geo = got
                        print(
                            f"seed {t + dt:.3f}s  a={geo.a:.3f} Rmin={geo.Rmin:.3f} Rmax={geo.Rmax:.3f} psi_b={geo.psi_b:.4f} diverted={geo.diverted}",
                            flush=True,
                        )
                    else:
                        print(f"seed {t + dt:.3f}s  none", flush=True)
                I, Ip, psi, psi_pl, geo, psi_c, psi_p, n_outer, resid = equil_step(
                    em, I, Ip, V, _resistances(em, sc, t + dt), dt, psi, psi_pl, geo,
                    jprof, rho, psi_c, psi_p, li, rp, ibs, paint_frac, ip_given,
                    switch=switch, I_act=I_act,
                    p_of_rho=(
                        np.zeros_like(rho) if ff_current
                        else E_CHARGE * (charge.ne * te + charge.ni * ti) if pff_split
                        else None
                    ),
                )
            if bnd_motion and 1.2 - 1e-9 <= t + dt <= 1.3 + 1e-9:
                print(bd_line(em, t + dt, I, I_step0, Ip, psi, geo, None, eq_mode), flush=True)
            if bnd_motion and coil_drive == "scr" and (
                abs(t + dt - 1.2) <= 1e-9 or abs(t + dt - 1.202) <= 1e-9
            ):
                r_c, z_c = current_center(em, geo.j)
                for line in ext_lines(em, t + dt, I, geo, r_c, z_c):
                    print(line, flush=True)
            if bnd_motion and abs(t + dt - 1.2) <= 1e-9:
                print(bp_line(
                    t + dt, Ip, li, rho, charge.ne, te, charge.ni, ti, geo.a, geo.kappa,
                ), flush=True)
            if bnd_motion and coil_drive == "scr" and abs(t + dt - 1.2) <= 1e-9:
                part = beta_parts(Ip, li, rho, charge.ne, te, charge.ni, ti, geo.a, geo.kappa)
                r_c, z_c = current_center(em, geo.j)
                for line in sread_lines(
                    em, t + dt, I, r_c, z_c, part["Ip"], part["a"], part["beta_p"], part["li"],
                ):
                    print(line, flush=True)
            if skin_current and phase == "break" and t + dt > 1.2 + 1.0e-9:
                enc = skin_diffuse(rho, enc, te, charge.ne, charge.zeff, q, R0, a0, kappa, Ip, dt)
            elif enc[-1] > 0.0:
                enc *= Ip / enc[-1]
            enc[0] = 0.0
            enc[-1] = Ip
            z_state["z"] = float(geo.z_cur)
            z_state["n"] = n_outer
            z_state["resid"] = resid
            z_state["topo"] = int(getattr(geo, "topo_redo", 0))
            z_state["lim_R"] = float(getattr(geo, "lim_R", float("nan")))
            z_state["lim_Z"] = float(getattr(geo, "lim_Z", float("nan")))
            z_state["psi_x"] = float(getattr(geo, "psi_x", float("nan")))
            n_outer_all.append(n_outer)
            flux_max = max(flux_max, resid)
            dV_z = shell_dV(float(geo.R_geo), max(float(geo.kappa), 0.8), max(float(geo.a), 0.05), rho)
            zeff_mean = float(volume_average(charge.zeff, dV_z))
            t_prev = t
            t += dt
            e_loop, psi_probe = _advance_eloop(em, psi, dt, psi_probe)
            _capture_mark(t_prev, t, (1.0, 1.1), breakdown, lambda: _breakdown_sample(em, I))
            _capture_mark(t_prev, t, (1.1, 1.3, 2.2, 4.0), coil_snap, lambda: {"I_Aturns": [float(x) for x in I[:11]]})
            due = [c for c in pending_ck if t + 1.0e-9 >= c]
            if due:
                import pickle
                v_main = np.array(V, copy=True)
                if kmc.vs_out is not None:
                    v_main[:11] = v_main[:11] - np.asarray(kmc.vs_out.v_pf_per_turn, dtype=np.float64)
                v_main[11] = 0.0
                blob = {
                    "t": t, "I": np.array(I, copy=True), "Ip": float(Ip),
                    "psi": np.array(psi, copy=True), "psi_pl": np.array(psi_pl, copy=True),
                    "geo": geo, "psi_c": np.array(psi_c, copy=True), "psi_p": float(psi_p),
                    "enc": np.array(enc, copy=True), "te": np.array(te, copy=True),
                    "ti": np.array(ti, copy=True), "nD": np.array(nD, copy=True),
                    "nT": np.array(nT, copy=True), "nHe": np.array(nHe, copy=True),
                    "rho": np.array(rho, copy=True), "hmode": bool(hmode),
                    "W_prev": float(W_prev), "last_saw": float(last_saw), "kmc": kmc,
                    "z_state": dict(z_state), "V": np.array(V, copy=True), "V_main": v_main,
                    "jprof": np.array(jprof, copy=True), "li": float(li),
                    "rp": float(rp), "ibs": float(ibs),
                    "held_g12": [float(held_g12[0]), float(held_g12[1])],
                    "zhib": float(zhib),
                    "psi_probe": None if psi_probe is None else float(psi_probe),
                }
                for c in due:
                    ck = out / f"checkpoint_{c:.2f}.pkl"
                    with ck.open("wb") as fh:
                        pickle.dump(blob, fh)
                    print(f"checkpoint {ck}", flush=True)
                pending_ck = [c for c in pending_ck if c not in due]
            record(
                t, phase, Ip, geo.Rmin, geo.Rmax, float(te[0]), float(te[-1]), geo.Z_axis, geo.a, geo.kappa,
                geo.diverted, hmode, float(np.min(q)), float(np.mean(charge.zeff)), float(charge.ne[0]), True,
                z_cur=float(geo.z_cur),
            )
            mark = 0.5 if phase == "break" else 1.0
            if abs(t / mark - round(t / mark)) < dt * 0.6 or abs(t - t_2d) < dt * 0.6:
                print(
                    f"{phase} {t:.2f}s  Ip={Ip/1e6:.3f} MA  Rmin={geo.Rmin:.3f} Rmax={geo.Rmax:.3f} "
                    f"Te0={te[0]:.0f} eV  z_cur={geo.z_cur:.3f} a={geo.a:.3f} n={n_outer} "
                    f"Vvs={z_state['v']:.0f}",
                    flush=True,
                )
        meta["stopped"] = "completed"
        meta["breakdown"] = breakdown
        meta["coils_Aturns"] = coil_snap
        meta["bt_T"] = float(bt)
        meta["zhib_final"] = float(zhib)
        meta["flux_resid_max"] = flux_max
        if n_outer_all:
            meta["n_outer_median"] = float(np.median(n_outer_all))
            meta["n_outer_max"] = int(max(n_outer_all))
        if coil_drive != "scr":
            meta["supply_sat_fraction"] = [float(x) for x in kmc.sat_fraction()]
    except Exception as exc:
        meta["stopped"] = f"{type(exc).__name__}: {exc}"
        print("stopped:", meta["stopped"], flush=True)
    meta["breakdown"] = breakdown
    meta["coils_Aturns"] = coil_snap
    meta["bt_T"] = float(bt)
    meta["zhib_final"] = float(zhib)
    meta["t_reached_s"] = t
    if rows:
        meta["Ip_final_A"] = rows[-1]["Ip_A"]
        meta["Te0_final_eV"] = rows[-1]["Te0_eV"]
        meta["Rmin_final_m"] = rows[-1]["Rmin_m"]
        meta["Rmax_final_m"] = rows[-1]["Rmax_m"]
        eqrows = [r for r in rows if r["phase"] == "equil2" and np.isfinite(r["V_VS3"])]
        if eqrows:
            sat = sum(abs(r["V_VS3"]) >= 574.5 for r in eqrows)
            meta["vs3_sat_fraction"] = sat / len(eqrows)
            zabs = [abs(r["z_cur"]) for r in eqrows if np.isfinite(r["z_cur"]) and r["t_s"] >= 4.0]
            meta["z_cur_max_abs_m"] = float(max(zabs)) if zabs else float("nan")
            print(
                f"VS3 at ±575 V for {100.0 * meta['vs3_sat_fraction']:.2f}% of equil2  "
                f"|z_cur| max {meta['z_cur_max_abs_m']:.3f} m  Ip(end)={rows[-1]['Ip_A']/1e6:.3f} MA",
                flush=True,
            )
    _save(out, rows, meta)
    print(f"wrote {out}  t={t:.2f}s  rows={len(rows)}", flush=True)
    return meta


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="ITER DINA scenario")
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
    p.add_argument("--checkpoint", type=float, nargs="*", default=None)
    p.add_argument("--restart", type=str, default=None)
    p.add_argument("--div-gap", choices=("clip", "upstream"), default="upstream")
    p.add_argument("--g5-sep", action="store_true")
    p.add_argument("--paint-frac", action="store_true")
    p.add_argument("--ptoke0-eu", type=float, default=0.50)
    p.add_argument("--ip-schedule", choices=("circuit", "upstream"), default="circuit")
    p.add_argument("--bnd-motion", action="store_true")
    p.add_argument("--coil-drive", choices=("kmc", "scr"), default="kmc")
    p.add_argument("--scr-breakdown-ip", action="store_true")
    p.add_argument("--scr-breakdown-ip-end-A", type=float, default=None)
    p.add_argument("--skin-current", action="store_true")
    p.add_argument("--pff-split", action="store_true")
    p.add_argument("--ff-current", action="store_true")
    p.add_argument("--ellipse-zcur", action="store_true")
    args = p.parse_args(argv)
    run(
        t_end_s=args.end, dt_early=args.dt_early, dt_2d=args.dt_2d, out_dir=args.out,
        scenario=args.scenario, machine=args.machine, impurity=args.impurity,
        nR=args.nR, nZ=args.nZ, dina_root=args.dina,
        checkpoint_at=args.checkpoint, restart=args.restart,
        div_gap=args.div_gap, g5_sep=args.g5_sep, paint_frac=args.paint_frac,
        ptoke0_eu_m=args.ptoke0_eu, ip_schedule=args.ip_schedule,
        bnd_motion=args.bnd_motion, coil_drive=args.coil_drive,
        scr_breakdown_ip=args.scr_breakdown_ip,
        scr_breakdown_ip_end_A=args.scr_breakdown_ip_end_A,
        skin_current=args.skin_current, pff_split=args.pff_split,
        ff_current=args.ff_current, ellipse_zcur=args.ellipse_zcur,
    )


if __name__ == "__main__":
    main()
