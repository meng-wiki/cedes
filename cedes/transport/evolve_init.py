"""Steady (or fallback) temperature at the first free-boundary equilibrium.

Prescribed runs never call this. A checkpoint that already carries ``te`` is reused.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cedes.transport.temperature_config import temperature_settings


def maybe_init_temperature(state, cfg, ts, tables, geo=None, psi=None, zerod=None):
    """Return ``state`` unchanged unless ``transport.temperature.model`` is ``evolve`` and ``te`` is missing."""
    settings = temperature_settings(cfg, float(state.t_ms))
    if settings["model"] != "evolve":
        return state
    if state.te is not None and state.ti is not None and state.ne_c is not None and state.V_half_c is not None:
        return state
    if geo is None or psi is None:
        geo, psi = _geometry_of_state(state, tables)
    ne, kin_ts, rho_ts = _density(state, cfg, ts, tables, geo, psi)
    init = settings["init"]
    name = init
    if init == "ts":
        Te = np.asarray(kin_ts["Te"], dtype=np.float64).copy()
        Ti = float(cfg.get("transport", "ti_over_te", default=0.6)) * Te
        name = "ts"
    else:
        Te, Ti, name = _steady_or_fallback(state, cfg, geo, ne, settings, zerod, want=init)
    Te = np.asarray(Te, dtype=np.float64).copy()
    Ti = np.asarray(Ti, dtype=np.float64).copy()
    Te[-1] = settings["te_edge"]
    Ti[-1] = settings["ti_edge"]
    floor = settings["floor_eV"]
    Te[:-1] = np.maximum(Te[:-1], floor)
    Ti[:-1] = np.maximum(Ti[:-1], floor)
    return replace(
        state,
        te=Te, ti=Ti, ne_c=np.asarray(ne, dtype=np.float64),
        V_half_c=np.asarray(geo.V_half, dtype=np.float64),
        te0=float(Te[0]), ne0=float(ne[0]),
        chi_amp=1.0 if not np.isfinite(getattr(state, "chi_amp", np.nan)) else float(state.chi_amp),
        t_temp_on_ms=float(state.t_ms),
        temp_init=name,
    )


def _geometry_of_state(state, tables):
    import jax
    import jax.numpy as jnp
    from cedes.coupling.step import _external_flux_jit, _locate_jit
    from cedes.equilibrium.geometry import geometry_from_equilibrium
    from cedes.equilibrium.profiles import make_profile
    ie = np.asarray(state.I_e)
    n_act = int(np.shape(tables.G_circ)[0])
    psi = np.asarray(state.psi_pl) + np.asarray(_external_flux_jit(tables, ie[:n_act], ie[n_act:]))
    loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, float(state.sign_ip)))
    has, R_A, Z_A, psi_A, psi_B, diverted, _mask, _psiN, _lim = loc
    if not bool(has):
        raise RuntimeError("temperature init needs a closed-flux equilibrium")
    ff = np.asarray(state.ffprime, dtype=np.float64)
    geo = geometry_from_equilibrium(
        jnp.asarray(psi), tables.R, tables.Z, float(R_A), float(Z_A),
        float(psi_A), float(psi_B), bool(diverted),
        make_profile(np.asarray(state.s_ff), np.zeros_like(ff), ff, 1.0, float(state.F_edge)),
        1.0,
    )
    return geo, psi


def _density(state, cfg, ts, tables, geo, psi):
    from cedes.coupling.step import _knobs, _rho_ts, chord_on_flux, ts_channels
    from cedes.transport.energy import floor_density
    from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
    from cedes.transport.prescribed import KineticState, kinetic_at
    from cedes.transport.ts import sample_ts
    t_ms = float(state.t_ms)
    knobs = _knobs(cfg, t_ms)
    knobs["zeff"] = zeff_of(coeff_from_cfg(cfg))
    ts_pt = sample_ts(
        ts, t_ms,
        tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)),
        eps_T=float(cfg.get("transport", "ts", "te_rel_err", default=0.10)),
        eps_n=float(cfg.get("transport", "ts", "ne_rel_err", default=0.15)),
        mode=str(cfg.get("transport", "ts", "mode", default="kernel")),
    )
    channels = ts_channels(cfg)
    mapped = None if channels is None else chord_on_flux(
        psi, tables, float(state.sign_ip), np.asarray(state.s_ff), np.asarray(state.ffprime),
        float(state.F_edge), channels,
    )
    rho_ch = None if mapped is None else mapped["rho_ch"]
    kin_knobs = knobs if rho_ch is None else {**knobs, "rho_ch": rho_ch}
    # Locate the Thomson point on this equilibrium. The mask is not required for the chord density.
    from cedes.coupling.step import _locate_jit
    import jax
    import jax.numpy as jnp
    loc = jax.device_get(_locate_jit(jnp.asarray(psi), tables, float(state.sign_ip)))
    _has, R_A, Z_A, psi_A, psi_B, _div, mask, _psiN, _lim = loc
    rho_ts, inside = _rho_ts(psi, tables, float(R_A), float(Z_A), float(psi_A), float(psi_B), mask, geo, cfg)
    kin_state = KineticState(state.alpha_te, state.beta_te, state.te0, state.ne0, state.r0, state.t0_ms)
    kin = kinetic_at(
        geo.rho, geo.s, t_ms, ts_pt, kin_knobs, geo, float(psi_A), float(psi_B), float(state.sign_ip),
        kin_state, (state.s_ck, state.pprime_ck), inside, rho_ts,
    )
    frac = float(temperature_settings(cfg, t_ms)["ne_floor_frac"])
    ne = np.asarray(floor_density(kin["ne"], geo.V, frac))
    return ne, kin, rho_ts


def _sigma_scale(cfg, t_ms, knobs) -> float:
    from cedes.coupling.ip_fit import fit_spec
    spec = None
    try:
        spec = fit_spec(cfg, t_ms)
    except ValueError:
        spec = None
    if spec is not None:
        return float(spec.sigma_base)
    return float(knobs["sigma_scale"])


def _steady_or_fallback(state, cfg, geo, ne, settings, zerod, want: str):
    from cedes.coupling.step import _knobs
    from cedes.transport.energy import steady_init
    from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
    t_ms = float(state.t_ms)
    knobs = _knobs(cfg, t_ms)
    coeff = coeff_from_cfg(cfg)
    knobs["zeff"] = zeff_of(coeff)
    scale = _sigma_scale(cfg, t_ms, knobs)
    if want == "zerod":
        prof = _from_zerod(cfg, zerod, t_ms, geo, settings, state.alpha_te, state.beta_te)
        if prof is not None:
            return prof, 0.6 * prof, "zerod"
        para = _parabola(geo, settings)
        return para, 0.6 * para, "parabola"
    Te, Ti, _sigma, ok, _it = steady_init(
        geo.rho, geo.V, geo.V_half, geo.q, geo.G, geo.F, geo.inv_r2, geo.R_geo_s, geo.eps,
        geo.Phi_b, 0.5 * (float(geo.R_out) - float(geo.R_in)), np.abs(np.asarray(geo.I_enc)), ne,
        settings["te_edge"], settings["ti_edge"], float(knobs["zeff"]), float(knobs["z_imp"]),
        coeff, scale, _solver_settings(settings, knobs),
    )
    if not np.isfinite(Te).all():
        ok = False
    if ok:
        return Te, Ti, "steady"
    prof = _from_zerod(cfg, zerod, t_ms, geo, settings, state.alpha_te, state.beta_te)
    if prof is not None:
        Ti = 0.6 * prof
        return prof, Ti, "zerod"
    Te = _parabola(geo, settings)
    return Te, 0.6 * Te, "parabola"


def _solver_settings(settings, knobs):
    out = dict(settings)
    out["chi_c"] = float(knobs.get("chi_c", 0.0))
    out["ti_ratio"] = float(knobs.get("ti_over_te", 0.6))
    out["chi_amp"] = 1.0
    out["rho_mix"] = 0.0
    return out


def _from_zerod(cfg, zerod, t_ms, geo, settings, alpha, beta):
    from cedes.transport.prescribed import _shape
    if not zerod:
        return None
    prefs = [float(p) for p in (cfg.get("startup", "phase_b", "prefill_pa", default=[1.0e-3]) or [1.0e-3])]
    target = prefs[len(prefs) // 2]
    key = min(zerod, key=lambda k: abs(float(k) - target))
    te0 = float(zerod[key].at(t_ms)["te_eV"])
    te0 = max(te0, settings["te_edge"] + 1.0)
    return np.asarray(_shape(geo.rho, te0, settings["te_edge"], alpha, beta), dtype=np.float64)


def _parabola(geo, settings):
    return settings["te_edge"] + 300.0 * (1.0 - np.asarray(geo.rho) ** 2)
