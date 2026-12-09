"""ITER density, sources and the L/H edge, used only when density is programmed.

The host step calls :func:`prepare` once the Thomson density has been built and
discards that density. Nothing here runs for an EXL-50U configuration.
"""

from __future__ import annotations

import numpy as np

from cedes.transport.composition import compose
from cedes.transport.density import ash_step, conserve_then_scale, initial_profiles, volume_average
from cedes.transport.hmode import edge_temperature_eV, p_hl_mw, p_sep_w, update_state
from cedes.transport.sources import auxiliary_and_radiation
from cedes.transport.chi_models import chi_coppi_tang


def zerod_profiles(geo, zd_te, zd_ti, zd_ne, alpha_te, beta_te, te_edge, ne_edge_frac):
    """Fixed shapes whose volume averages are the zero-dimensional scalars.

    The temperature edge is ``min(te_edge, 0.5 zd)`` so a breakdown at a few
    tens of eV is not forced up to the flat-top edge value. Density uses
    ``(α, β) = (2, 1)`` and an edge fraction of the core, then one scale factor.
    """
    from cedes.transport.prescribed import _shape
    rho = np.asarray(geo.rho, dtype=np.float64)
    V = np.asarray(geo.V, dtype=np.float64)

    def temperature(target):
        target = float(target)
        edge = min(float(te_edge), 0.5 * target)
        base = np.maximum(1.0 - np.power(rho, float(alpha_te)), 0.0)
        weight = np.power(base, float(beta_te))
        w = volume_average(weight, V)
        core = edge + (target - edge) / max(w, 1.0e-12)
        return _shape(rho, core, edge, float(alpha_te), float(beta_te))

    Te = temperature(zd_te)
    Ti = temperature(zd_ti)
    frac = float(ne_edge_frac)
    unit = _shape(rho, 1.0, frac, 2.0, 1.0)
    core_n = float(zd_ne) / max(volume_average(unit, V), 1.0e-30)
    ne = _shape(rho, core_n, frac * core_n, 2.0, 1.0)
    return Te, Ti, ne


def prepare(ctx, state, geo, diverted: bool) -> dict:
    """Density, composition and the extra arguments for ``run_energy``."""
    sc = getattr(ctx.cfg, "_scenario_obj", None)
    imp = ctx.cfg.get("scenario", "impurity", default="")
    t_s = float(ctx.t_next) * 1.0e-3
    dt_s = float(ctx.dt_ms) * 1.0e-3
    rho = np.asarray(geo.rho, dtype=np.float64)
    V = np.asarray(geo.V, dtype=np.float64)
    n_d_tgt = float(sc.waveforms["n_d"].at(t_s)) * 1.0e19 if sc is not None else 1.0e19
    n_t_tgt = float(sc.waveforms["dens"].at(t_s)) * 1.0e19 if sc is not None else 0.0
    if state.n_d is None or len(state.n_d) != rho.size:
        edge = float(ctx.cfg.get("transport", "density", "edge_frac", default=0.2))
        expn = float(ctx.cfg.get("transport", "density", "exponent", default=1.0))
        n_d, n_t, n_a = initial_profiles(rho, max(n_d_tgt, 0.0), max(n_t_tgt, 0.0), V, edge, expn)
        V_prev = None
    else:
        n_d = np.asarray(state.n_d, dtype=np.float64)
        n_t = np.asarray(state.n_t, dtype=np.float64)
        n_a = np.asarray(state.n_alpha, dtype=np.float64)
        # Nodal cumulative volume. V_half_c is the energy solver's half-node
        # volumes and is one element shorter, so it cannot rescale n(ρ).
        V_prev = getattr(state, "V_node", None)
        n_d = conserve_then_scale(n_d, V, V_prev, n_d_tgt)
        n_t = conserve_then_scale(n_t, V, V_prev, n_t_tgt)
    tau = float(getattr(state, "tau_e_s", 0.5) or 0.5)
    Ti_guess = np.asarray(state.ti if state.ti is not None else np.full(rho.size, 1000.0))
    if Ti_guess.size != rho.size:
        Ti_guess = np.full(rho.size, float(Ti_guess.reshape(-1)[0]) if Ti_guess.size else 1000.0)
    n_a = ash_step(n_a, n_d, n_t, Ti_guess, rho, tau, dt_s)
    fractions = _fractions(sc, ctx.t_next)
    Te_guess = np.asarray(state.te if state.te is not None else np.full(rho.size, 1000.0))
    if Te_guess.size != rho.size:
        Te_guess = np.interp(rho, np.linspace(0, 1, Te_guess.size), Te_guess)
    comp = compose(n_d, n_t, n_a, fractions, Te_guess, imp, abs(float(state.ip)))
    h_mode = int(getattr(state, "h_mode", 0))
    edge = edge_temperature_eV(bool(diverted), bool(h_mode))
    ctx.temp["te_edge"] = edge
    ctx.temp["ti_edge"] = edge
    chi_model = _chi_choice(ctx.temp, h_mode)
    p_e = p_i = 0.0
    if sc is not None and "p_e_mw" in sc.waveforms:
        p_e = float(sc.waveforms["p_e_mw"].at(t_s)) * 1.0e6
        p_i = float(sc.waveforms["p_i_mw"].at(t_s)) * 1.0e6 if "p_i_mw" in sc.waveforms else 0.0
    dV = np.diff(V, prepend=0.0)
    a_m = 0.5 * (float(geo.R_out) - float(geo.R_in))
    R_m = float(geo.R_out + geo.R_in) * 0.5
    B = abs(float(np.asarray(geo.F)[rho.size // 2]) / max(R_m, 0.05))
    src = auxiliary_and_radiation(
        rho, dV[1:] if dV.size == rho.size else dV, Te_guess, comp, bool(h_mode),
        p_e, p_i, R_m, max(a_m, 0.2), B,
        wall_refl=float(ctx.cfg.get("transport", "temperature", "wall_refl", default=0.0)),
        line_mode=str(ctx.cfg.get("transport", "temperature", "line_density", default="reference")),
    )
    # Cell power densities live on the interior nodes. run_energy multiplies by dV.
    n_cell = rho.size - 1
    q_e = np.asarray(src["q_e"], dtype=np.float64)[:n_cell]
    q_i = np.asarray(src["q_i"], dtype=np.float64)[:n_cell]
    energy = {
        "q_e_src": q_e,
        "q_i_src": q_i,
        "n_i_node": np.asarray(comp.ni, dtype=np.float64),
        "sigma_node": np.asarray(comp.sigma_z, dtype=np.float64),
        "zeff_node": np.asarray(comp.zeff, dtype=np.float64),
        "ft_node": np.asarray(geo.ft, dtype=np.float64) if getattr(geo, "ft", None) is not None else None,
    }
    if chi_model == "coppi_tang":
        chi_e, chi_i = _coppi(geo, comp, src, h_mode, R_m, B, a_m)
        energy["chi_e_fixed"] = np.asarray(chi_e, dtype=np.float64)[:n_cell]
        energy["chi_i_fixed"] = np.asarray(chi_i, dtype=np.float64)[:n_cell]
        energy["chi_model"] = "fixed"
    elif chi_model:
        energy["chi_model"] = chi_model
    ctx.iter_snapshot = {
        "n_d": n_d, "n_t": n_t, "n_alpha": n_a, "comp": comp, "src": src,
        "h_mode": h_mode, "edge": edge, "p_aux": p_e + p_i,
    }
    return {"ne": np.asarray(comp.ne, dtype=np.float64), "energy": energy, "comp": comp}


def commit(state, ctx, geo, kin, p_oh: float, w_th: float, w_old: float, dt_s: float, diverted: bool):
    """Update the L/H flag from this step's powers and write the density onto ``state``."""
    snap = getattr(ctx, "iter_snapshot", None)
    if not snap:
        return
    state.n_d = np.asarray(snap["n_d"])
    state.n_t = np.asarray(snap["n_t"])
    state.n_alpha = np.asarray(snap["n_alpha"])
    state.V_node = np.asarray(geo.V, dtype=np.float64)
    comp = snap["comp"]
    src = snap["src"]
    dV = np.diff(np.asarray(geo.V), prepend=0.0)
    n = min(dV.size, src["q_fus"].size)
    p_alpha = float(np.sum((src["q_alpha_e"][:n] + src["q_alpha_i"][:n]) * dV[:n]))
    p_rad = float(np.sum((src["q_line"][:n] + src["q_cyc"][:n]) * dV[:n]))
    p_fus = float(np.sum(src["q_fus"][:n] * dV[:n]))
    dWdt = (float(w_th) - float(w_old)) / max(float(dt_s), 1e-6)
    psep = p_sep_w(p_oh, snap["p_aux"], p_alpha, p_rad, dWdt)
    area = float(getattr(geo, "area", 0.0) or (4.0 * np.pi ** 2 * float(geo.R_out + geo.R_in) * 0.5
                                                * 0.5 * (float(geo.R_out) - float(geo.R_in))))
    # volume_average differentiates a cumulative volume. dV is already a shell volume.
    nbar = volume_average(comp.ne, np.asarray(geo.V)) / 1.0e19
    phl = p_hl_mw(nbar, max(area, 1.0))
    ratio = psep / max(phl * 1.0e6, 1.0)
    t_ramp = float(ctx.cfg.get("scenario", "tt_rampup_s", default=75.0))
    coef = float(ctx.cfg.get("scenario", "coef_p_lh", default=1.0))
    h, t_h, _entered = update_state(
        int(state.h_mode), float(state.t_lh_ms), float(ctx.t_next), ratio, t_ramp, coef,
        force_l=str(getattr(state, "iter_phase", "")) == "termination",
    )
    state.h_mode = int(h)
    state.t_lh_ms = float(t_h)
    state.iter_diag = {
        "p_alpha": p_alpha, "p_rad_line": p_rad, "p_fus": p_fus, "p_sep": psep,
        "p_hl": phl * 1.0e6, "r_lh": ratio, "zeff": float(np.mean(comp.zeff)),
        "n_d": volume_average(snap["n_d"], np.asarray(geo.V)),
        "n_t": volume_average(snap["n_t"], np.asarray(geo.V)),
        "ne": volume_average(np.asarray(comp.ne), np.asarray(geo.V)),
        "te_edge": float(snap["edge"]), "p_aux": float(snap["p_aux"]),
        "diverted": bool(diverted),
    }


def _fractions(sc, t_ms: float) -> dict:
    if sc is None:
        return {"be_low": 0.01, "be_high": 0.01, "w": 1e-5, "ar": 0.001, "ne": 0.001}
    g = sc.gamma
    def at(name):
        return float(g[name].at(t_ms)) if name in g else 0.0
    return {"be_low": at("gamma_z"), "be_high": at("gamma_z1"), "w": at("gamma_z2"),
            "ar": at("gamma_z3"), "ne": at("gamma_z4")}


def _chi_choice(temp: dict, h_mode: int) -> str:
    mapping = temp.get("chi_map")
    if temp.get("chi_model") == "switch" and isinstance(mapping, dict):
        return str(mapping.get("H" if h_mode else "L", "bgb"))
    return str(temp.get("chi_model", "bgb"))


def _coppi(geo, comp, src, h_mode, R_m, B, a_m):
    rho = np.asarray(geo.rho)
    Phi = float(geo.Phi_b) * rho ** 2
    dV = np.diff(np.asarray(geo.V), prepend=0.0)
    # |∇Φ|² ≈ (dΦ/dρ)² < |∇ρ|² >, and < |∇ρ|² > = (dV/dρ)⁻¹ * metric.
    dphi = np.gradient(Phi, rho)
    # A geometric lower bound keeps the axis finite: use (2 ρ Φ_b)² / a².
    gps = np.maximum(dphi ** 2 / max(a_m, 0.2) ** 2, 1.0e-4)
    qe = np.asarray(src["q_e"])
    qi = np.asarray(src["q_i"])
    # Cumulative heating fraction. Negative radiation is not part of the deposited power.
    pe = np.maximum(np.cumsum(np.maximum(qe, 0.0)[:-1] * dV[1:]), 0.0)
    pi = np.maximum(np.cumsum(np.maximum(qi, 0.0)[:-1] * dV[1:]), 0.0)
    forme = np.ones_like(rho)
    formi = np.ones_like(rho)
    if pe.size:
        forme[:-1] = pe / max(float(pe[-1]), 1.0)
        formi[:-1] = pi / max(float(pi[-1]), 1.0)
    ptot = float(pe[-1] + pi[-1]) if pe.size else 1.0e6
    chi_e, chi_i = chi_coppi_tang(
        rho, Phi, dV, gps, forme, formi, comp.ne, float(geo.q95), R_m, B, a_m, comp.zeff,
        max(ptot, 1.0e5), bool(h_mode),
    )
    # Faces: average adjacent nodes. The energy solver wants one value per face.
    ce = np.asarray(chi_e)
    ci = np.asarray(chi_i)
    return 0.5 * (ce[:-1] + ce[1:]), 0.5 * (ci[:-1] + ci[1:])
