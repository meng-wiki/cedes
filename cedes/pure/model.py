"""The pure step: ``state_next, record = step(params, state, inp)``.

Mirrors ``coupling.step.advance`` with ``solver.outer: anderson`` and the
run-loop retries (one step, else two half steps, else four quarter steps).
Supported configuration: ``te_shape: ohmic``; ``ip_fit.scalar: chi_shape``
(interpretive) or a ``sigma_corr``/``chi_shape`` closure (predictive);
``sawtooth: off|clamp|kadomtsev``; ``vs_pid.implicit: false|true|newton``;
no EC heating, no non-inductive current, no Te/ne overrides.

All loops are ``lax.while_loop``/``lax.scan``, so the step works under
``jit`` and ``vmap`` and with forward-mode differentiation (``jax.jvp`` /
``jax.jacfwd``). Reverse mode (``jax.grad``) is not available through
``while_loop``; for the few scalar parameters here forward mode is the
efficient choice anyway.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from cedes.cde.solver import dirichlet_u, edge_flux, ffprime_nodes, half_fluxes, linear_response
from cedes.constants import E_CHARGE, MU0, TWOPI
from cedes.equilibrium.boundary import lcfs_and_mask, limiter_rays
from cedes.equilibrium.critical import find_critical
from cedes.equilibrium.interp import sample_psi
from cedes.equilibrium.newton import newton_krylov
from cedes.equilibrium.profiles import ProfileSpec
from cedes.equilibrium.residual import external_flux, make_coupled_eval
from cedes.equilibrium.surfaces import build_surface_geometry
from cedes.pure import ops
from cedes.transport.neoclassical import sauter_sigma

N_S = 65


class PState(NamedTuple):
    t_ms: jax.Array
    psi_pl: jax.Array
    psi_pl_prev: jax.Array
    I_e: jax.Array
    Iy: jax.Array
    Iy_prev: jax.Array
    lam: jax.Array
    u: jax.Array
    Phi_b: jax.Array
    s_ff: jax.Array
    ffprime: jax.Array
    pid: jax.Array
    te0: jax.Array
    ne0: jax.Array
    R_A: jax.Array
    Z_A: jax.Array
    psi_A: jax.Array
    psi_B: jax.Array
    ip: jax.Array
    te_shape: jax.Array
    ne_shape: jax.Array
    ne_has: jax.Array
    fit_x: jax.Array
    fit_err: jax.Array
    fit_has: jax.Array
    rho_mix: jax.Array
    x_prev: jax.Array
    xprev_ok: jax.Array
    dt_prev: jax.Array
    ff_fp: jax.Array
    fp_ok: jax.Array


RECORD_KEYS = (
    "t_ms", "Ip", "Ip_1d", "lam", "R_A", "Z_A", "R_in", "R_out", "a", "kappa", "delta_u", "delta_l",
    "volume", "beta_p", "li1", "li2", "li3", "q0", "q95", "te0", "ne0", "rho_ts", "te_ts", "ne_ts",
    "te_target", "ne_target", "vloop", "p_ohm", "v_vs", "i_vs", "i13", "i_ves", "Phi_b",
    "n_newton", "n_gmres", "converged", "chi_c", "chi0", "te_peak", "tau_e_ms", "p_oh_shape",
    "fit", "fit_err", "sigma_scale", "n_outer", "outer_conv", "outer_res", "picard",
    "n_newton_tot", "saw", "rho_mix", "rho_q1", "s1", "n_sub", "failed",
)


def _lookup(inp, t_ms):
    """Inputs at ``t_ms``: tables on a uniform clock (``inp["t0"]``, ``inp["dt"]``)."""
    j = jnp.clip(jnp.round((t_ms - inp["t0"]) / inp["dt"]).astype(jnp.int32), 0, inp["t"].shape[0] - 1)
    return jax.tree.map(lambda a: a[j], inp["series"])


class Model:
    """Static data and settings of one discharge; ``step`` is a pure function of (params, state, inp)."""

    def __init__(self, static: dict):
        self.c = static

    # ------------------------------------------------------------------ helpers
    def _knobs(self, row):
        kn = dict(self.c["knobs_const"])
        kn.update({k: row["kn_" + k] for k in self.c["knob_series"]})
        return kn

    def _rho_ts(self, psi, R_A, psi_A, psi_B, mask, geo):
        c = self.c
        t = c["tables"]
        psi_ts = sample_psi(psi, t.R, t.Z, c["R_ts"], c["Z_ts"])
        den = psi_B - psi_A
        den = jnp.where(jnp.abs(den) > 1e-12, den, 1e-12)
        psiN = jnp.clip((psi_ts - psi_A) / den, 0.0, 1.0)
        rho = jnp.interp(jnp.sqrt(psiN), geo["s"], geo["rho"])
        inside = mask[c["i_ts"], c["j_ts"]] & (psiN < 0.999)
        return rho, inside

    def _sigma(self, kin, geo, sigma_scale):
        return sauter_sigma(kin["Te"], kin["ne"], geo["q"], geo["R_geo_s"], jnp.maximum(geo["eps"], 1e-3),
                            sigma_scale, self.c["coeff"], kind=self.c["resistivity"])

    def _pack(self, sc, psi_pl, I_unk, s, ff, v):
        ffs = ops.pchip(s, ff, self.c["s_fix"])
        return jnp.concatenate([jnp.ravel(psi_pl), I_unk, ffs, jnp.atleast_1d(v)]) / sc

    def _ff_start(self, st):
        return jnp.where(st.fp_ok, st.ff_fp, ops.pchip(st.s_ff, st.ffprime, self.c["s_fix"]))

    # ------------------------------------------------------------------ prepare
    def prepare(self, params, st, dt_ms, row_now, row):
        c = self.c
        t_next = st.t_ms + dt_ms
        vs = dict(c["vs"], kick=row["vs_kick"] + params.get("vs_kick", 0.0))
        v_phys, pid = ops.vs_voltage(st.pid, st.Z_A, t_next, dt_ms, vs)
        kn = self._knobs(row)
        fit = c["fit"]
        if fit["mode"] == "predictive":
            x = jnp.clip(params["closure_const"] + jnp.dot(params["closure_coef"], row["features"]),
                         fit["lo"], fit["hi"])
            e_f = jnp.asarray(jnp.nan)
        else:
            err = c["sign"] * (row_now["ip_exp"] - st.ip) / jnp.maximum(jnp.abs(row_now["ip_exp"]), 1.0)
            fs = dict(fit, x_init=row["fit_init"])
            x, e_f = ops.fit_update(fs, st.fit_x, st.fit_err, st.fit_has, err, dt_ms)
        if fit["scalar"] == "chi_shape":
            kn["chi_c"] = x
            kn["sigma_scale"] = fit["sigma_base"] + 0.0 * x
        else:
            kn["sigma_scale"] = fit["sigma_base"] * x
        rho = c["rho"]
        target = kn["ne_edge_frac"] + (1.0 - kn["ne_edge_frac"]) * jnp.maximum(
            1.0 - rho ** kn["alpha_ne"], 0.0) ** kn["beta_ne"]
        ne_shape = ops.relax(st.ne_shape, target, dt_ms, c["saw"]["ne_relax_ms"])
        ne_has = st.ne_has & ~(jnp.max(jnp.abs(ne_shape - target)) < 1e-4)
        V_e = jnp.zeros(c["n_e"]).at[11].set(v_phys / c["vs_turns"])
        law = ops.vs_law(st.pid, t_next, dt_ms, vs)
        return {"t_next": t_next, "dt": dt_ms, "v_phys": v_phys, "pid": pid, "pid0": st.pid, "kn": kn,
                "fit_x": x, "fit_e": e_f, "ne_shape": ne_shape, "ne_has": ne_has, "V_e": V_e,
                "law": law, "vs": vs, "I_known": row["I_known"], "ts_te": row["ts_te"], "ts_ne": row["ts_ne"],
                "rho_mix": jnp.where(c["saw"]["mode"] != "off", st.rho_mix, 0.0)}

    # ------------------------------------------------------------------ one pass of the step map
    def frozen(self, st, cx, psi_pl, I_e_it, ff):
        """``_frozen_map``: mask, geometry, profiles, σ and the diffusion response at one point."""
        c = self.c
        t = c["tables"]
        kn = cx["kn"]
        psi = psi_pl + external_flux(t, I_e_it[:13], I_e_it[13:])
        has, R_A, Z_A, psi_A, xpts, valid = find_critical(psi, t.R, t.Z, t.inside_limiter, c["sign"],
                                                          x_search_region=t.x_search_region)
        lim_ok = limiter_rays(psi, t.R, t.Z, t.limiter_samples, R_A, Z_A, psi_A, c["sign"])
        psi_B, diverted, mask, _ = lcfs_and_mask(psi, t.R, t.Z, t.inside_limiter, t.limiter_samples,
                                                 has, R_A, Z_A, psi_A, xpts, valid, c["sign"], lim_ok=lim_ok)
        spec = ProfileSpec(c["s_fix"], jnp.zeros(N_S), ff, 1.0, c["F_edge"])
        raw = build_surface_geometry(psi, t.R, t.Z, R_A, Z_A, psi_A, psi_B, diverted, spec, 1.0)
        geo = ops.geometry_from_raw(raw, psi_A, psi_B)
        rho_ts, inside = self._rho_ts(psi, R_A, psi_A, psi_B, mask, geo)
        args = (geo, cx["t_next"], cx["ts_te"], cx["ts_ne"], kn)
        tail = (cx["ne_shape"], cx["ne_has"], c["s_ck"], c["pprime_ck"], c["t0_ms"], c["sign"], inside, rho_ts)
        kin = ops.kinetic(*args, st.te0, st.ne0, st.te_shape, *tail)
        sigma = self._sigma(kin, geo, kn["sigma_scale"])
        ohm = ops.ohmic_shape(geo, kin["ne"], sigma, kn["chi_c"], kn["f_rad"], cx["rho_mix"], c["saw"]["chi_mix"])
        f_new = ops.relax(st.te_shape, ohm["theta"] / jnp.maximum(ohm["theta"][0], 1e-300), cx["dt"],
                          kn["te_shape_tau_ms"])
        kin = ops.kinetic(*args, st.te0, st.ne0, f_new, *tail)
        sigma = self._sigma(kin, geo, kn["sigma_scale"])
        C = 2.0 * sigma * geo["rho"] * geo["Phi_b"] / jnp.maximum(geo["F"] ** 2, 1e-8)
        beta = ((geo["Phi_b"] - st.Phi_b) / jnp.maximum(cx["dt"] * 1e-3, 1e-6)) / (2.0 * jnp.maximum(st.Phi_b, 1e-12))
        u_old = st.u
        s_src = jnp.zeros_like(u_old)
        a0, a1, w0, w1, mass, a_conv = linear_response(C, geo["K_half"], geo["F"][-1], geo["rho"], u_old,
                                                       cx["dt"] * 1e-3, beta, s_src)
        ff_gs = ops.pchip(c["s_fix"], ff, geo["s"])
        ipsc = jnp.where(jnp.abs(st.ip) > 1.0e3, jnp.abs(st.ip), 1.0e5)
        prof = ProfileSpec(c["s_fix"], ops.pchip(geo["s"], kin["pprime"], c["s_fix"]),
                           ops.pchip(geo["s"], ff_gs, c["s_fix"]), ipsc, c["F_edge"])
        ok = has & geo["monotonic"]
        return {"R_A": R_A, "Z_A": Z_A, "psi_A": psi_A, "psi_B": psi_B, "mask": mask, "diverted": diverted,
                "lim_ok": lim_ok, "geo": geo, "kin": kin, "ohm": ohm, "te_shape": f_new,
                "a0": a0, "a1": a1, "w0": w0, "w1": w1, "mass": mass, "a_conv": a_conv, "u_old": u_old,
                "prof": prof, "ok": ok}

    def solve(self, st, cx, pre, guess, max_iter, V_e):
        """``_solve_frozen``: the coupled Newton with everything slow frozen."""
        c = self.c
        t = c["tables"]
        psi0 = 2.0 * guess["psi"] - guess["psi"]
        Iy_prev_g = 2.0 * st.Iy - guess["Iy"]
        Iy_star = 2.0 * st.Iy - Iy_prev_g
        psi_s = jnp.maximum(MU0 * jnp.abs(pre["prof"].Ip_target) * jnp.maximum(pre["R_A"], 0.3) / TWOPI, 1e-4)
        vs = None if c["vs_mode"] != "newton" else (11, c["vs_turns"], cx["law"])
        eval_fn, pack, predict = make_coupled_eval(
            t, pre["prof"], c["solver"], c["k_idx"], c["u_idx"], c["M_ee"], c["M_ey"],
            st.I_e, cx["I_known"], st.Iy[: c["n_y"]], V_e, c["R_e"],
            psi_s, cx["dt"] * 1e-3, pre["a0"], pre["a1"], c["sign"],
            c["n_U"], 11, c["n_e"], 13, c["n_y"], c["nRi"], c["nZi"],
            pre["R_A"], pre["Z_A"], pre["psi_A"], pre["psi_B"], pre["mask"], pre["diverted"],
            jnp.zeros((4, 3)), vs=vs, lim_ok=pre["lim_ok"],
        )
        x0 = pack(psi0, guess["lam"], predict(Iy_star))
        _x, _F, ex, nrm, k, ng, done, _rh = newton_krylov(eval_fn, x0, c["nRi"] * c["nZi"], max_iter,
                                                          c["tol"], restart=c["restart"])
        rms = nrm / jnp.sqrt(float(c["nRi"] * c["nZi"] + 1 + c["n_U"]))
        finite = jnp.isfinite(ex["Ip"])
        strict = ex["has_axis"] & finite & (done | (rms <= 2.5e-5))
        inexact = (max_iter < c["newton_max_iter"]) & ex["has_axis"] & finite
        u_new = dirichlet_u(pre["w0"], pre["w1"], -c["sign"] * ex["psi_B"])
        geo = pre["geo"]
        ff_new = self._ffprime(u_new, geo, pre, cx["dt"])
        I_new = ex["I_e"].at[:11].set(cx["I_known"])
        out = {"psi_pl": ex["psi_pl"], "Iy": ex["Iy"], "lam": ex["lam"], "Ip": ex["Ip"], "Ip_1d": ex["Ip_1d"],
               "R_A": ex["R_A"], "Z_A": ex["Z_A"], "psi_A": ex["psi_A"], "psi_B": ex["psi_B"],
               "v_vs": ex["v_vs"] if vs is not None else jnp.asarray(0.0),
               "n_newton": k, "n_gmres": ng, "converged": done, "rms": rms}
        return {"out": out, "u_new": u_new, "ff_new": ff_new, "I_new": I_new, "strict": strict,
                "accepted": strict | inexact, "lam_bad": jnp.abs(ex["lam"] - 1.0) > 0.2}

    def _ffprime(self, u, geo, pre, dt_ms):
        q_half = half_fluxes(geo["K_half"], u, geo["h"])
        q_edge = edge_flux(pre["mass"], geo["K_half"], u, pre["u_old"], pre["a_conv"],
                           jnp.zeros_like(u), dt_ms * 1e-3, geo["h"])
        return ffprime_nodes(geo["F"], q_half, q_edge, geo["V"], geo["inv_r2"], pre["kin"]["pprime"], geo["s"])

    # ------------------------------------------------------------------ outer fixed point
    def outer(self, params, st, cx):
        """``_outer_loop``: Anderson, then damped Picard, then the stalled-but-usable fallback."""
        c = self.c
        o = c["outer"]
        n_psi = st.psi_pl.size
        n_cur = c["n_U"]
        n_phys = n_psi + n_cur + N_S
        sc = jnp.concatenate([
            jnp.full(n_psi, jnp.maximum(jnp.abs(st.psi_A - st.psi_B), 1e-6)),
            jnp.full(n_cur, jnp.maximum(jnp.maximum(jnp.sqrt(jnp.mean(st.I_e[11:] ** 2)), 1.0e-2 * jnp.abs(st.ip)), 1.0e2)),
            jnp.full(N_S, jnp.maximum(jnp.sqrt(jnp.mean(st.ffprime ** 2)), 1e-6)),
            jnp.full(1, jnp.maximum(c["vs"]["vmax"], 1.0)),
        ])
        outer_vs = c["vs_mode"] == "outer"

        def unpack(x):
            y = x * sc
            I_e = st.I_e.at[:11].set(cx["I_known"]).at[11:].set(y[n_psi:n_psi + n_cur])
            return y[:n_psi].reshape(st.psi_pl.shape), I_e, y[n_psi + n_cur:n_phys], y[-1]

        def blocks(f):
            f = lax.stop_gradient(f)
            return jnp.maximum(jnp.maximum(jnp.sqrt(jnp.mean(f[:n_psi] ** 2)),
                                           jnp.sqrt(jnp.mean(f[n_psi:n_psi + n_cur] ** 2))),
                               jnp.sqrt(jnp.mean(f[n_psi + n_cur:n_phys] ** 2)))

        x_now = self._pack(sc, st.psi_pl, st.I_e[11:], c["s_fix"], self._ff_start(st),
                           jnp.where(outer_vs, cx["v_phys"], 0.0))
        r = cx["dt"] / jnp.maximum(st.dt_prev, 1e-9)
        ext = st.xprev_ok
        x_start = x_now.at[:n_phys].set(jnp.where(ext, x_now[:n_phys] + r * (x_now[:n_phys] - st.x_prev / sc[:n_phys]),
                                                  x_now[:n_phys]))
        iy_start = jnp.where(ext, st.Iy + r * (st.Iy - st.Iy_prev), st.Iy)

        def sel(cond, a, b):
            return jax.tree.map(lambda u, v: jnp.where(cond, u, v), a, b)

        def evaluate(cr):
            """Exactly one Newton solve: a regular pass at x, or a strict rerun on stored data."""
            regular = (cr["phase"] < 2) & ~cr["pending"]
            psi_pl, I_e_it, ff, v = unpack(cr["x"])
            V_e = jnp.where(outer_vs & regular, cr["V_e"].at[11].set(v / c["vs_turns"]), cr["V_e"])
            stored = sel(cr["pending"], cr["last"], cr["best"])
            pre = lax.cond(regular, lambda: self.frozen(st, cx, psi_pl, I_e_it, ff), lambda: stored["pre"])
            first = cr["k"] == 0
            guess = sel(regular,
                        {"psi": psi_pl, "Iy": jnp.where(first, iy_start, cr["prev"]["Iy"]),
                         "lam": jnp.where(first, st.lam, cr["prev"]["lam"])},
                        {"psi": stored["ev"]["out"]["psi_pl"], "Iy": stored["ev"]["out"]["Iy"],
                         "lam": stored["ev"]["out"]["lam"]})
            max_iter = jnp.where(regular, c["outer_newton_iter"], c["newton_max_iter"])
            ev = self.solve(st, cx, pre, guess, max_iter, V_e)
            vz = ops.vs_voltage(cx["pid0"], ev["out"]["Z_A"], cx["t_next"], cx["dt"], cx["vs"])
            if c["vs_mode"] == "newton":
                ev["vs_v"], ev["vs_pid"] = ev["out"]["v_vs"], vz[1]
                V_e = V_e.at[11].set(ev["out"]["v_vs"] / c["vs_turns"])
                v_next = 0.0
            elif c["vs_mode"] == "outer":
                v_x = jnp.where(regular, v, stored["ev"]["vs_v"])
                ev["vs_v"], ev["vs_pid"] = v_x, vz[1]
                v_next = vz[0]
            else:
                ev["vs_v"], ev["vs_pid"] = cx["v_phys"], cx["pid"]
                v_next = 0.0
            gx = self._pack(sc, ev["out"]["psi_pl"], ev["I_new"][11:], pre["geo"]["s"], ev["ff_new"], v_next)
            return regular, ev, pre, gx, V_e

        def reset(cr, phase):
            return dict(cr, phase=phase, k=jnp.int32(0), x=x_start, prev=prev0)

        def go_final(cr):
            usable = cr["best_valid"] & (cr["best_res"] <= o["accept"])
            strict_best = cr["best"]["ev"]["strict"]
            done = dict(cr, status=jnp.where(usable, 2, 3), result=cr["best"], res_final=cr["best_res"],
                        n_outer=cr["best_n"], picard=cr["best_picard"])
            rerun = dict(cr, phase=jnp.int32(2))
            return sel(usable & ~strict_best, rerun, done)

        def abort_attempt(cr):
            return sel(cr["phase"] == 0, reset(cr, jnp.int32(1)), go_final(cr))

        def body(cr):
            regular, ev, pre, gx, V_e = evaluate(cr)
            item = {"ev": ev, "pre": pre}
            cr = dict(cr, V_e=V_e, n_tot=cr["n_tot"] + ev["out"]["n_newton"], it=cr["it"] + 1)
            hard = regular & (~pre["ok"] | ev["lam_bad"] | ~jnp.isfinite(ev["out"]["Ip"]))
            # Regular pass.
            x, k = cr["x"], cr["k"]
            res = blocks(gx - x)
            prev = cr["prev"]
            d_ip = jnp.abs(ev["out"]["Ip"] - prev["Ip"]) / jnp.maximum(jnp.abs(ev["out"]["Ip"]), 1.0)
            d_ax = jnp.hypot(ev["out"]["R_A"] - prev["R_A"], ev["out"]["Z_A"] - prev["Z_A"])
            conv = (res < o["tol"]) & ((k == 0) | ((d_ip < o["ip_tol"]) & (d_ax < o["axis_tol"])))
            acc_x, acc_new = ops.anderson_step(cr["acc"], x, gx, o["beta"])
            x_next = jnp.where(cr["phase"] == 0, acc_x, x + o["picard_beta"] * (gx - x))
            n_here = k + 1
            conv_done = dict(cr, status=jnp.int32(1), result=item, res_final=res, n_outer=n_here,
                             picard=cr["phase"] == 1, conv=True)
            conv_pending = dict(cr, pending=True, last=item, res_last=res, k_last=n_here)
            moved = dict(cr, x=x_next, k=k + 1, last=item, res_last=res,
                         prev={"Ip": ev["out"]["Ip"], "R_A": ev["out"]["R_A"], "Z_A": ev["out"]["Z_A"],
                               "Iy": ev["out"]["Iy"], "lam": ev["out"]["lam"]},
                         acc=sel(cr["phase"] == 0, acc_new, cr["acc"]))
            better = ~moved["best_valid"] | (res < moved["best_res"])
            ended = dict(moved, best=sel(better, item, moved["best"]), best_res=jnp.where(better, res, moved["best_res"]),
                         best_valid=True, best_n=jnp.where(better, n_here, moved["best_n"]),
                         best_picard=jnp.where(better, moved["phase"] == 1, moved["best_picard"]))
            ended = sel((res <= o["accept"]) | (ended["phase"] == 1), go_final(ended), reset(ended, jnp.int32(1)))
            reg_next = sel(conv, sel(ev["strict"], conv_done, conv_pending),
                           sel(k + 1 >= o["max_it"], ended, moved))
            reg_next = sel(ev["accepted"], reg_next, abort_attempt(cr))
            reg_next = sel(hard, dict(cr, status=jnp.int32(3)), reg_next)
            # Strict rerun of a converged pass.
            strict_next = sel(ev["accepted"],
                              dict(cr, pending=False, status=jnp.int32(1), result=item, res_final=cr["res_last"],
                                   n_outer=cr["k_last"] + 1, picard=cr["phase"] == 1, conv=True),
                              abort_attempt(dict(cr, pending=False)))
            # Strict rerun of the best stalled pass.
            final_next = dict(cr, status=jnp.int32(2), result=sel(ev["accepted"], item, cr["best"]),
                              res_final=cr["best_res"], n_outer=cr["best_n"] + 1, picard=cr["best_picard"])
            return sel(regular, reg_next, sel(cr["pending"], strict_next, final_next))

        psi_pl0, I_e0, ff0, _v0 = unpack(x_start)
        guess0 = {"psi": psi_pl0, "Iy": st.Iy, "lam": st.lam}

        def one(cxx):
            pre = self.frozen(st, cxx, psi_pl0, I_e0, ff0)
            ev = self.solve(st, cxx, pre, guess0, 2, cxx["V_e"])
            ev["vs_v"], ev["vs_pid"] = jnp.asarray(0.0), jnp.zeros(5)
            return {"ev": ev, "pre": pre}

        zeros = lambda s: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), s)
        item0 = zeros(jax.eval_shape(one, cx))
        # Large but finite: an infinite "previous pass" gives NaN tangents in d_ip and d_ax.
        prev0 = {"Ip": jnp.asarray(1e30), "R_A": jnp.asarray(1e30), "Z_A": jnp.asarray(1e30),
                 "Iy": st.Iy, "lam": st.lam}
        carry = {
            "phase": jnp.int32(0), "k": jnp.int32(0), "x": x_start, "pending": False,
            "acc": ops.anderson_init(x_start.size, o["m"]), "V_e": cx["V_e"], "prev": prev0,
            "last": item0, "res_last": jnp.asarray(jnp.inf), "k_last": jnp.int32(0),
            "best": item0, "best_res": jnp.asarray(jnp.inf), "best_valid": False, "best_n": jnp.int32(0),
            "best_picard": False, "result": item0, "res_final": jnp.asarray(jnp.nan), "n_outer": jnp.int32(0),
            "picard": False, "conv": False, "status": jnp.int32(0), "n_tot": jnp.int32(0), "it": jnp.int32(0),
        }
        carry = lax.while_loop(lambda cr: (cr["status"] == 0) & (cr["it"] < 2 * o["max_it"] + 4), body, carry)
        ok = (carry["status"] == 1) | (carry["status"] == 2)
        return carry["result"]["ev"], carry["result"]["pre"], {
            "ok": ok, "conv": carry["conv"], "res": carry["res_final"], "n_outer": carry["n_outer"],
            "picard": carry["picard"], "n_newton_tot": carry["n_tot"]}

    # ------------------------------------------------------------------ commit
    def finish(self, st, cx, ev, pre, info):
        c = self.c
        out, geo, kin, ohm = ev["out"], pre["geo"], pre["kin"], pre["ohm"]
        kn = cx["kn"]
        dt_ms = cx["dt"]
        dt_s = dt_ms * 1e-3
        u_old = st.u
        u_new = ev["u_new"]
        vloop = TWOPI * (u_new[-1] - u_old[-1]) / dt_s
        dI = jnp.diff(geo["I_enc"], prepend=0.0)
        p_ohm = jnp.sum(TWOPI * (u_new - u_old) / dt_s * dI)
        saw = c["saw"]
        rho = geo["rho"]
        te_c, ne_c, ne_has = pre["te_shape"], cx["ne_shape"], cx["ne_has"]
        rho_mix = cx["rho_mix"]
        hit = jnp.asarray(False)
        rho_q1 = jnp.asarray(0.0)
        s1 = jnp.asarray(0.0)
        if saw["mode"] == "clamp":
            u_new, rho_mix, hit = ops.clamp(rho, u_new, geo["Phi_b"], saw["q_thr"], saw["q_after"])
        elif saw["mode"] == "kadomtsev":
            rho_h, q_h = ops.q_half(rho, u_new, geo["Phi_b"])
            s1 = ops.shear_at_q1(rho_h, q_h)
            u_k, rmix, rho_q1, hit = ops.kadomtsev(rho, u_new, geo["Phi_b"], saw["q_thr"], saw["rho1_min"],
                                                   saw["s_crit"])
            u_new = u_k
            rho_mix = jnp.where(hit, rmix, rho_mix)
            te_f = ops.flatten(te_c, geo["V"], rho, rmix)
            te_c = jnp.where(hit, te_f / te_f[0], te_c)
            target = kn["ne_edge_frac"] + (1.0 - kn["ne_edge_frac"]) * jnp.maximum(
                1.0 - rho ** kn["alpha_ne"], 0.0) ** kn["beta_ne"]
            base = jnp.where(ne_has, ne_c, target)
            ne_c = jnp.where(hit, ops.flatten(base, geo["V"], rho, rmix), ne_c)
            ne_has = ne_has | hit
        ff_new = jnp.where(hit, self._ffprime(u_new, geo, pre, dt_ms), ev["ff_new"])
        shape = ops.shape_of_lcfs(geo["lcfs_R"], geo["lcfs_Z"])
        factor = ops.pressure_factor(kn["ti_over_te"], kn["zeff"], kn["z_imp"])
        p_prof = E_CHARGE * factor * kin["ne"] * kin["Te"]
        dV = jnp.diff(geo["V"], prepend=0.0)
        p_avg = jnp.sum(p_prof * dV) / jnp.maximum(jnp.sum(dV), 1e-12)
        w_th = 1.5 * jnp.sum(p_prof * dV)
        tau_e_ms = 1.0e3 * w_th / jnp.maximum(ohm["p_ohm"], 1.0)
        chi0 = ops.chi_amplitude(ohm["theta"], rho, kin["rho_ts"], kin["Te_ts"], kn["te_edge"])
        te_peak = ops.peaking(geo["V"], kin["Te"])
        bp = ops.beta_poloidal(p_avg, geo["L"], out["Ip"])
        li1, li2, li3 = ops.internal_inductance(geo["Bp2_vol"], geo["Bp2_vol"] * jnp.maximum(geo["volume"], 0.0),
                                                geo["L"], out["Ip"], out["R_A"], shape["R_geo"])
        ff_old = ops.pchip(st.s_ff, st.ffprime, geo["s"])
        kad_hit = hit & (saw["mode"] == "kadomtsev")
        I_new = ev["I_new"]
        new = PState(
            t_ms=jnp.asarray(cx["t_next"], jnp.float64), psi_pl=out["psi_pl"], psi_pl_prev=st.psi_pl,
            I_e=I_new.at[11:].set(0.0 * st.I_e[11:] + 1.0 * I_new[11:]), Iy=out["Iy"], Iy_prev=st.Iy,
            lam=out["lam"], u=u_new, Phi_b=geo["Phi_b"], s_ff=geo["s"], ffprime=ff_old + 1.0 * (ff_new - ff_old),
            pid=ev["vs_pid"], te0=kin["te0"], ne0=kin["ne0"], R_A=out["R_A"], Z_A=out["Z_A"],
            psi_A=out["psi_A"], psi_B=out["psi_B"], ip=out["Ip"], te_shape=te_c, ne_shape=ne_c, ne_has=ne_has,
            fit_x=cx["fit_x"], fit_err=jnp.where(jnp.isfinite(cx["fit_e"]), cx["fit_e"], 0.0),
            fit_has=jnp.asarray(True), rho_mix=rho_mix,
            x_prev=jnp.concatenate([jnp.ravel(st.psi_pl), st.I_e[11:], self._ff_start(st)]),
            xprev_ok=~kad_hit, dt_prev=dt_ms,
            ff_fp=ops.pchip(geo["s"], ev["ff_new"], c["s_fix"]), fp_ok=~kad_hit,
        )
        new = PState(*[jnp.asarray(a, dtype=b.dtype) for a, b in zip(new, st)])
        rec = {
            "t_ms": cx["t_next"], "Ip": out["Ip"], "Ip_1d": out["Ip_1d"], "lam": out["lam"],
            "R_A": out["R_A"], "Z_A": out["Z_A"], "R_in": shape["R_in"], "R_out": shape["R_out"],
            "a": shape["a"], "kappa": shape["kappa"], "delta_u": shape["delta_u"], "delta_l": shape["delta_l"],
            "volume": geo["volume"], "beta_p": bp, "li1": li1, "li2": li2, "li3": li3,
            "q0": geo["q0"], "q95": geo["q95"], "te0": kin["te0"], "ne0": kin["ne0"], "rho_ts": kin["rho_ts"],
            "te_ts": kin["Te_ts"], "ne_ts": kin["ne_ts"], "te_target": kin["te_target"], "ne_target": kin["ne_target"],
            "vloop": vloop, "p_ohm": p_ohm, "v_vs": ev["vs_v"], "i_vs": I_new[11], "i13": I_new[12],
            "i_ves": jnp.sum(jnp.abs(I_new[13:])), "Phi_b": geo["Phi_b"],
            "n_newton": out["n_newton"], "n_gmres": out["n_gmres"], "converged": out["converged"],
            "chi_c": kn["chi_c"], "chi0": chi0, "te_peak": te_peak, "tau_e_ms": tau_e_ms, "p_oh_shape": ohm["p_ohm"],
            "fit": cx["fit_x"], "fit_err": cx["fit_e"], "sigma_scale": kn["sigma_scale"],
            "n_outer": info["n_outer"], "outer_conv": info["conv"], "outer_res": info["res"],
            "picard": info["picard"], "n_newton_tot": info["n_newton_tot"], "saw": hit,
            "rho_mix": jnp.where(hit | (saw["mode"] == "clamp"), rho_mix, 0.0), "rho_q1": rho_q1, "s1": s1,
        }
        bad = (jnp.abs(out["Ip"]) < 5.0e4) | (jnp.abs(out["Ip"]) > 8.0e5)
        return new, rec, bad

    # ------------------------------------------------------------------ one step with retries
    def substep(self, params, st, dt_ms, inp):
        row_now = _lookup(inp, st.t_ms)
        row = _lookup(inp, st.t_ms + dt_ms)
        cx = self.prepare(params, st, dt_ms, row_now, row)
        ev, pre, info = self.outer(params, st, cx)
        new, rec, bad = self.finish(st, cx, ev, pre, info)
        return new, rec, info["ok"] & ~bad

    def step(self, params, st, inp):
        """One ``dt`` step; on failure two half steps, then four quarter steps (as the host run loop)."""
        dt = self.c["dt_ms"]
        rec_shape = jax.eval_shape(lambda: self.substep(params, st, dt, inp)[1])
        rec0 = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), rec_shape)

        def cond(cr):
            return ~cr["done"]

        def body(cr):
            n_sub = jnp.array([1, 2, 4], dtype=jnp.int32)[cr["attempt"]]
            s1, r1, ok = self.substep(params, cr["cur"], dt / n_sub, inp)
            j_next = cr["j"] + 1
            sub_done = ok & (j_next >= n_sub)
            fail = ~ok
            last = cr["attempt"] >= 2
            new = dict(cr)
            new["cur"] = jax.tree.map(lambda a, b, s0: jnp.where(ok, a, jnp.where(fail, s0, b)),
                                      s1, cr["cur"], st)
            new["j"] = jnp.where(ok & ~sub_done, j_next, 0)
            new["attempt"] = jnp.where(fail & ~last, cr["attempt"] + 1, cr["attempt"])
            new["rec"] = jax.tree.map(lambda a, b: jnp.where(ok, a, b), r1, cr["rec"])
            new["done"] = sub_done | (fail & last)
            new["failed"] = fail & last
            new["n_sub"] = n_sub
            return new

        cr = {"cur": st, "j": jnp.int32(0), "attempt": jnp.int32(0), "rec": rec0, "done": False,
              "failed": False, "n_sub": jnp.int32(1)}
        cr = lax.while_loop(cond, body, cr)
        rec = dict(cr["rec"], n_sub=cr["n_sub"], failed=cr["failed"])
        out = jax.tree.map(lambda a, b: jnp.where(cr["failed"], b, a), cr["cur"], st)
        return out, rec

    def run(self, params, st, inp, n_steps: int, n_valid=None):
        """``lax.scan`` of ``step`` over ``n_steps`` steps; failed steps freeze the state.

        Steps at index ≥ ``n_valid`` are skipped (state unchanged), so windows of
        one length can end anywhere without a recompile.
        """
        n_valid = n_steps if n_valid is None else n_valid
        rec_shape = jax.eval_shape(lambda: self.step(params, st, inp)[1])
        rec0 = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), rec_shape)

        def body(s, i):
            return lax.cond(i < n_valid, lambda: self.step(params, s, inp), lambda: (s, rec0))
        return lax.scan(body, st, jnp.arange(n_steps))
