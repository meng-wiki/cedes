"""Start-up driver: phase A/B circuits, switch 1, C0 handover and the ramp-up time loop.

    python -m cedes.startup.rampup configs/14795.yaml --out runs/rampup_14795 [--t-end 800]
    python -m cedes.startup.rampup configs/14795.yaml --out runs/rd_14795 --resume-from runs/rampup_14795/checkpoint_flattop

The flat-top step (``coupling.step.advance``) is used unchanged after switch
1; the ramp-up differs only in configuration (``rampup.step`` is merged into
the shot configuration for the step), in the adaptive time step and in the
switch logic, which lives here in the host loop so that it can fall back.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.constants import E_CHARGE
from cedes.coupling.step import StepError, advance
from cedes.equilibrium.static import solver_for
from cedes.startup import initial_eq as ie
from cedes.startup import switching as sw
from cedes.startup.handover import state_from_equilibrium


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def step_config(cfg: Config) -> Config:
    """The shot configuration with ``rampup.step`` merged in, as the step sees it during the ramp-up."""
    extra = cfg.get("rampup", "step", default={}) or {}
    return Config(raw=_merge(cfg.raw, extra), root=cfg.root)


def flattop_config(cfg: Config) -> Config:
    extra = cfg.get("rampup", "flattop", default={}) or {}
    return Config(raw=_merge(cfg.raw, extra), root=cfg.root)


def prepare(cfg: Config, t1_ms: float) -> dict:
    """Phase A and B up to ``t1_ms`` (CEDES ms), plus tables, solver and Thomson data."""
    from cedes.startup.__main__ import run as run_ab
    from cedes.transport.ts import load_ts
    dt = float(cfg.get("rampup", "ab_dt_ms", default=0.5))
    c = Config(raw=_merge(cfg.raw, {"startup": {"t1_ms": float(t1_ms), "dt_ms": dt}}), root=cfg.root)
    tic = time.perf_counter()
    ab = run_ab(c)
    tables = ab["tables"]
    tj = tables.to_jax()
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot,
                 cfg.get("transport", "ts", "te_drop_ms", default=None))
    R_phys = np.asarray(tables.R_e, dtype=np.float64).copy()
    from cedes.startup.__main__ import vessel_r_scale
    r = vessel_r_scale(cfg.get("startup", default={}) or {}, ab["machine"].passives)
    if r is not None:
        R_phys[13:] = R_phys[13:] * np.asarray(r)
    return {**ab, "tj": tj, "solver": solver_for(tj), "ts": ts, "R_phys": R_phys,
            "wall_ab_s": time.perf_counter() - tic}


def kinetic_p0(cfg: Config, ts, t_ms: float) -> tuple[float, dict]:
    """Axis-pressure estimate for C0 from the Thomson point (n_e T_e (1 + T_i/T_e) with dilution)."""
    from cedes.transport.neoclassical import coeff_from_cfg, zeff_of
    from cedes.transport.prescribed import pressure_factor
    from cedes.transport.ts import sample_ts
    pt = sample_ts(ts, t_ms, tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)))
    f = pressure_factor(float(cfg.get("transport", "ti_over_te", default=0.6)), zeff_of(coeff_from_cfg(cfg)),
                        float(cfg.get("transport", "impurity_z", default=5)))
    return float(E_CHARGE * f * pt["ne"] * pt["Te_eV"]), pt


def find_switch1(ctx: dict, cfg: Config, t_from: float, sw1: sw.Switch1Params, c0: ie.C0Params,
                 log: list | None = None) -> sw.Probe:
    """Probe every phase-B sample from ``t_from`` until the hold count is met or a guard forces the switch."""
    pb, exp = ctx["phase_b"], ctx["experiment"]
    tj, solver = ctx["tj"], ctx["solver"]
    t_off = float(getattr(exp, "t_offset_ms", 500.0))
    F_edge = exp.F_edge(t_off, t_off + 40.0, n_tf=int(cfg.get("machine", "n_tf_turns", default=24)))
    sign = float(pb.meta.get("sign_ip", 1.0))
    hold = sw.HoldCounter(int(sw1.hold))
    prev, last_ok, I_crit = None, None, None
    t_last = t_off + sw1.latest_exp_ms
    for i in np.flatnonzero((pb.t_ms >= float(t_from) - 1e-9) & (pb.t_ms <= t_last + 1e-9)):
        t = float(pb.t_ms[i])
        Ip = float(pb.Ip[i])
        forced = abs(Ip) >= sw1.latest_Ip
        if abs(Ip) >= sw1.probe_from_frac * sw1.I_min:
            p0, _ = kinetic_p0(cfg, ctx["ts"], t)
            rp_ok = sw.rp_valid_for(exp, t)
            pr = sw.probe(tj, solver, pb.I_e[i], Ip, t, float(pb.R0[i]), float(pb.Z0[i]), F_edge, c0, sw1,
                          prev=prev, rp=float(np.interp(t, exp.t_ms, exp.Rp)), rp_ok=rp_ok, p0=p0,
                          I_crit_guess=I_crit, sign_ip=sign)
            if np.isfinite(pr.I_crit):
                I_crit = pr.I_crit
            if pr.checks.get("solved"):
                prev = pr.result
                last_ok = pr
            if log is not None:
                log.append({"t_ms": t, "Ip": Ip, "I_crit": pr.I_crit, "ok": pr.ok, **pr.checks,
                            **{k: v for k, v in pr.meta.items() if k != "ladder"}})
            if hold.update(pr.ok):
                pr.meta["trigger"] = "criteria"
                return pr
            if forced and last_ok is not None:
                last_ok.meta["trigger"] = "forced_Ip"
                return last_ok
    if last_ok is None:
        raise RuntimeError("switch 1: no static equilibrium found before the latest time")
    last_ok.meta["trigger"] = "forced_time"
    return last_ok


def handover(ctx: dict, cfg: Config, pr: sw.Probe):
    """C0 → State at the probe time, with the conservation table."""
    from cedes.run import _hash_tables
    from cedes.transport.ts import sample_ts
    pb, exp = ctx["phase_b"], ctx["experiment"]
    i = pb.at(pr.t_ms)
    res = pr.result
    scfg = step_config(cfg)
    pt = sample_ts(ctx["ts"], pr.t_ms, tau_ms=float(cfg.get("transport", "ts", "tau_ms", default=12.0)))
    t_off = float(getattr(exp, "t_offset_ms", 500.0))
    F_edge = exp.F_edge(t_off, t_off + 40.0, n_tf=int(cfg.get("machine", "n_tf_turns", default=24)))
    # Flux-conserving C0 solves the vessel currents; a fixed-conductor C0 keeps the phase-B values.
    I_cond = pb.I_e[i] if getattr(res.eq, "I_e", None) is None else np.asarray(res.eq.I_e)
    state, geo = state_from_equilibrium(scfg, ctx["tj"], res.eq, res.spec, I_cond, float(pb.t_ms[i]),
                                        F_edge, pt["Te_eV"], pt["ne"], _hash_tables(ctx["tables"]))
    Iy = np.asarray(res.eq.Iy)
    RR = np.asarray(ctx["tables"].RR)[1:-1, 1:-1].ravel()
    ZZ = np.asarray(ctx["tables"].ZZ)[1:-1, 1:-1].ravel()
    Rc = float(np.sum(RR * Iy) / np.sum(Iy))
    Zc = float(np.sum(ZZ * Iy) / np.sum(Iy))
    zd = ctx.get("zerod") or {}
    table = {
        "t_ms": float(pb.t_ms[i]),
        "Ip_seed_A": float(pb.Ip[i]), "Ip_eq_A": float(res.eq.Ip),
        "Ip_rel": float(abs(res.eq.Ip - pb.Ip[i]) / max(abs(pb.Ip[i]), 1.0)),
        "R_cur_m": Rc, "Z_cur_m": Zc, "R_seed_m": float(pb.R0[i]), "Z_seed_m": float(pb.Z0[i]),
        "dR_cur_seed_m": Rc - float(pb.R0[i]), "dZ_cur_seed_m": Zc - float(pb.Z0[i]),
        "R_mid_m": res.R_mid, "RP_m": float(np.interp(pr.t_ms, exp.t_ms, exp.Rp)),
        "Z_exp_m": float(np.interp(pr.t_ms, exp.t_ms, exp.Z)),
        "passive_identical": bool(np.array_equal(state.I_e[13:], pb.I_e[i, 13:])),
        "passives": str(res.meta.get("passives", "fixed")),
        "Ip_target_A": float(res.meta.get("Ip_target_A", res.Ip)),
        "area_m2": res.area, "gamma": res.gamma, "lam": float(res.eq.lam), "p0_Pa": ie.axis_pressure(res),
        "te_ts_eV": pt["Te_eV"], "ne_ts": pt["ne"],
        "zerod": {f"{p:g}": r.at(pr.t_ms) for p, r in zd.items()},
        "breakdown": {
            "ip_mode": pb.meta.get("ip_mode", "measured"),
            "I_target_A": pb.meta.get("I_target_A"),
            "I_bar_exp_A": pb.meta.get("I_bar_exp_A"),
            "pickup_tb_A": pb.meta.get("pickup_tb_A"),
            "k_pickup": pb.meta.get("k_pickup"),
            "target_residual_A": pb.meta.get("target_residual_A"),
            "start_A": pb.meta.get("start_A"),
            "pickup_c0_A": res.meta.get("pickup_c0_A"),
            "synthetic_gap_A": res.meta.get("synthetic_gap_A"),
        },
    }
    return state, geo, table


def _sensor_pickup(ctx, I_e) -> float:
    return float(ctx["sensor"].pickup(np.asarray(I_e)[13:]))


def _rescue_at_floor(state, ctx, scfg, dt, drive, rescue_accept, rescue_lam_tol, first_exc, exc,
                     rescue_hold: str = "", rescue_ptc: bool = False):
    """At ``dt_min``: frozen Picard, then one optional input hold, then one relaxed accept.

    The step is not halved any further. A relaxed step whose Ip or R_out jumps is rejected
    inside ``advance`` (``solver.continuity_check``). ``rescue_min_ms`` is unused: flipping
    the limiter contact is discrete, and a shorter step does not get past it.
    ``rescue_hold`` is empty on a normal rescue and skips the middle attempt.
    """
    if rescue_accept is None:
        raise StepError(f"failed at dt={dt:.3f} ms: {exc}; first attempt: {first_exc}") from exc
    frozen = _merge(scfg.raw, {"solver": {"freeze_mask": True, "picard_only": True}})
    rescue_notes = []
    try:
        st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"],
                          Config(raw=frozen, root=scfg.root), ctx["R_phys"], dt, **drive)
        return st, [rec], "rescued", "picard"
    except StepError as picard_exc:
        rescue_notes.append(f"frozen Picard: {picard_exc}")
    hold = str(rescue_hold or "").strip().lower()
    if hold:
        held = _merge(scfg.raw, {"solver": {
            "freeze_mask": True, "picard_only": True, "rescue_hold": hold,
        }})
        old_ck = getattr(state, "ff_ck", None)
        try:
            st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"],
                              Config(raw=held, root=scfg.root), ctx["R_phys"], dt, **drive)
            return st, [rec], "rescued", hold
        except StepError as hold_exc:
            if hasattr(state, "ff_ck"):
                state.ff_ck = old_ck
            rescue_notes.append(f"rescue hold {hold}: {hold_exc}")
    if rescue_ptc:
        ptc_raw = _merge(scfg.raw, {"solver": {"newton_mode": "ptc"}})
        try:
            st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"],
                              Config(raw=ptc_raw, root=scfg.root), ctx["R_phys"], dt, **drive)
            return st, [rec], "rescued", "ptc"
        except StepError as ptc_exc:
            rescue_notes.append(f"pseudo-transient continuation: {ptc_exc}")
    relax = {"outer_accept": float(rescue_accept), "continuity_check": True}
    if rescue_lam_tol is not None:
        relax["lam_tol"] = max(float(rescue_lam_tol),
                               float(scfg.get("solver", "lam_tol", default=0.2)))
    raw = _merge(scfg.raw, {"solver": relax})
    try:
        st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"],
                          Config(raw=raw, root=scfg.root), ctx["R_phys"], dt, **drive)
        return st, [rec], "rescued", "relaxed"
    except StepError as relax_exc:
        rescue_notes.append(f"relaxed accept: {relax_exc}")
    detail = "; ".join(rescue_notes)
    raise StepError(
        f"failed at dt={dt:.3f} ms: {exc}; first attempt: {first_exc}; {detail}"
    ) from exc


def step_adaptive(state, ctx, scfg, dt_ms: float, dt_min: float = 0.25, rescue_accept: float | None = None,
                  rescue_min_ms: float | None = None, rescue_lam_tol: float | None = None,
                  voltages=None, rescue_hold: str = "", rescue_ptc: bool = False):
    """``advance`` by ``dt_ms``; on failure halve down to ``dt_min``. Returns (state, records, halved, kind).

    A failed step longer than ``dt_min`` is retried at ``max(dt/2, dt_min)``, so a step
    only slightly above the floor (for example 0.499 ms) is still attempted at ``dt_min``
    before rescue. Rescue (``halved`` is then ``"rescued"``), in order, all at ``dt_min``:

    1. freeze the limiter contact and the mask, and iterate with Picard only;
    2. the same freeze, with ``solver.rescue_hold`` set, when that name is non-empty;
    3. the same freeze, with ``solver.outer_accept`` raised to ``rescue_accept``
       (and ``solver.lam_tol`` to ``rescue_lam_tol`` when given) and a continuity check.

    ``kind`` is ``""`` on a step that did not need rescue, otherwise ``picard``,
    the hold name, or ``relaxed``. ``rescue_min_ms`` is accepted for callers and ignored.
    The step is not halved below ``dt_min``.
    """
    del rescue_min_ms
    dt = float(dt_ms)
    halved = False
    first_exc = None
    drive = {} if voltages is None else {"voltages": voltages}
    while True:
        try:
            st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"], scfg,
                              ctx["R_phys"], dt, **drive)
            return st, [rec], halved, ""
        except StepError as exc:
            if first_exc is None:
                first_exc = exc
            floor = float(dt_min)
            # Halving 0.499 ms would land at 0.2495 and used to skip the configured floor.
            if dt > floor + 1e-9:
                dt = max(dt / 2.0, floor)
                halved = True
                continue
            return _rescue_at_floor(state, ctx, scfg, dt, drive, rescue_accept, rescue_lam_tol,
                                    first_exc, exc, rescue_hold, rescue_ptc)


class PlasmaIpTarget:
    """Experiment view whose ``Ip`` is IP_EXP − pickup, so that ``ip_fit`` tracks the synthetic Ip.

    ``offset`` is the sensor pickup of the current passive currents; the host sets it before each step.
    """

    def __init__(self, experiment):
        self._exp = experiment
        self.offset = 0.0

    def __copy__(self):
        twin = type(self)(self._exp)
        twin.offset = self.offset
        return twin

    def __getattr__(self, name):
        exp = self.__dict__.get("_exp")
        if exp is None:
            raise AttributeError(name)
        return getattr(exp, name)

    def scalar(self, name: str, t_ms: float) -> float:
        v = self._exp.scalar(name, t_ms)
        return v - self.offset if name == "Ip" else v


def blend_config(a: dict, b: dict, w: float) -> dict:
    """(1 − w)·a + w·b on numeric leaves (ints rounded, equal-length numeric lists element-wise); others switch at w = ½."""
    w = float(np.clip(w, 0.0, 1.0))

    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def rec(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            out = {}
            for k in list(x) + [k for k in y if k not in x]:
                if k in x and k in y:
                    out[k] = rec(x[k], y[k])
                elif k in (y if w >= 0.5 else x):
                    out[k] = copy.deepcopy((y if w >= 0.5 else x)[k])
            return out
        if num(x) and num(y):
            v = (1.0 - w) * x + w * y
            return int(round(v)) if isinstance(x, int) and isinstance(y, int) else v
        if (isinstance(x, list) and isinstance(y, list) and len(x) == len(y)
                and all(num(u) for u in x + y)):
            return [rec(u, v) for u, v in zip(x, y)]
        return copy.deepcopy(y if w >= 0.5 else x)

    return rec(a, b)


class Stepper:
    """One ramp-up step: the I_NI model (one step lag) → ``ni_source`` → ``advance`` with halving → W_EE update."""

    def __init__(self, ctx: dict, scfg: Config, ni=None, rec0=None, target: PlasmaIpTarget | None = None):
        self.ctx, self.scfg, self.ni, self.rec, self.target = ctx, scfg, ni, rec0, target
        self.rows, self.synth, self.halved, self.ni_log = [], [], [], []
        # (t_ms, I_ni, {rho, S, I_enc}) about every 10 ms, for the deposition-profile figure.
        self.profiles = []
        self.rescue_accept = None
        self.rescue_min_ms = None
        self.rescue_lam_tol = None
        self.rescue_hold = ""
        self.rescue_ptc = False
        self.rescue_run = 0
        self.kinds: list[str] = []

    def shapes(self, t_ms: float) -> dict:
        c = self.scfg
        return {k: float(c.at("transport", k, t_ms=t_ms, default=d))
                for k, d in (("alpha_te", 2.0), ("beta_te", 1.0), ("alpha_ne", 2.0), ("beta_ne", 1.0))}

    def step(self, state, dt_ms: float, dt_min: float, voltages=None):
        comps = []
        if self.ni is not None and self.rec is not None:
            comps = self.ni.components(state.t_ms, self.rec, state.F_edge, **self.shapes(state.t_ms))
        applied = comps if (self.ni is None or self.ni.par.apply) else []
        cfg_i = self.scfg if not applied else Config(raw={**self.scfg.raw, "ni_source": applied}, root=self.scfg.root)
        ctx = self.ctx
        if self.target is not None:
            self.target.offset = _sensor_pickup(self.ctx, state.I_e)
            ctx = {**self.ctx, "experiment": self.target}
        st, recs, halved, kind = step_adaptive(
            state, ctx, cfg_i, dt_ms, dt_min, self.rescue_accept,
            self.rescue_min_ms, self.rescue_lam_tol, voltages=voltages,
            rescue_hold=self.rescue_hold, rescue_ptc=self.rescue_ptc)
        if halved == "rescued":
            self.rescue_run += 1
        else:
            self.rescue_run = 0
        if self.rescue_run > 3:
            raise StepError(
                f"failed at t={float(st.t_ms):.3f} ms: more than 3 consecutive rescues ({kind})"
            )
        r = recs[-1]
        if self.ni is not None:
            sh = self.shapes(st.t_ms)
            self.ni.update(state.t_ms, st.t_ms, r, sh["alpha_ne"], sh["beta_ne"])
        self.rec = r
        self.rows.extend(recs)
        for x in recs:
            p = getattr(x, "profile", None)
            if p is not None and (not self.profiles or np.floor(x.t_ms / 10.0 + 1e-9) > np.floor(self.profiles[-1][0] / 10.0 + 1e-9)):
                self.profiles.append((float(x.t_ms), float(x.i_ni), p))
        self.synth.extend([x.Ip + _sensor_pickup(self.ctx, st.I_e) for x in recs])
        self.halved.extend([halved] * len(recs))
        self.kinds.extend([kind] * len(recs))
        ec = [c for c in comps if c.get("channel") != "ee"]
        self.ni_log.append({
            "I_eccd": float(sum(c["I_A"] for c in ec)),
            "I_ee": float(sum(c["I_A"] for c in comps if c.get("channel") == "ee")),
            "W_ee": float(self.ni.st.W_J) if self.ni is not None else 0.0,
            "rho_eccd": (float(sum(c["I_A"] * c["rho0"] for c in ec) / sum(c["I_A"] for c in ec))
                         if ec and sum(c["I_A"] for c in ec) != 0.0 else float("nan")),
        })
        return st, r


def ni_model(cfg: Config, ctx: dict, rec0, t_ms: float):
    """The I_NI model from ``ni_current`` (None when absent or disabled), W_EE initialised at ``t_ms``."""
    from cedes.transport.ni_current import NIModel, NIParams
    block = cfg.get("ni_current", default=None)
    if not block or not bool(block.get("enabled", True)):
        return None
    m = NIModel(NIParams.from_cfg(block), ctx["experiment"])
    m.t_start = float(t_ms)
    if str(block.get("ee_init", "steady")) == "steady":
        m.init_steady(t_ms, rec0, float(cfg.at("transport", "alpha_ne", t_ms=t_ms, default=2.0)),
                      float(cfg.at("transport", "beta_ne", t_ms=t_ms, default=1.0)))
    return m


def handover_record(state, res):
    """The fields of a step record that the I_NI model reads, from the C0 solution."""
    from types import SimpleNamespace
    a = 0.5 * (res.R_out - res.R_in)
    return SimpleNamespace(t_ms=float(state.t_ms), Ip=float(res.eq.Ip), R_A=float(res.eq.R_A), R_in=res.R_in,
                           R_out=res.R_out, a=a, kappa=max(res.area / (np.pi * a * a), 1.0),
                           te0=float(state.te0), ne0=float(state.ne0))


def adaptive_dt(rows: list, dt_max: float = 1.0, dt_min: float = 0.25, frac: float = 0.02) -> float:
    """Δt = min(dt_max, frac · Ip / |dIp/dt|), at least dt_min [ms]."""
    if len(rows) < 2:
        return dt_min
    a, b = rows[-2], rows[-1]
    dt = max(b.t_ms - a.t_ms, 1e-6)
    rate = abs(b.Ip - a.Ip) / dt
    if rate <= 0:
        return dt_max
    return float(np.clip(frac * abs(b.Ip) / rate, dt_min, dt_max))


def next_dt(t_ms: float, t_end_ms: float, rows: list, *, in_flattop: bool, in_rampdown: bool,
            flattop_ms: float | None, rampdown_ms: float | None,
            dt_max: float, dt_min: float, frac: float, dt_flat: float) -> float:
    """Step length [ms]. Flat-top is fixed; ramp-down follows the Ip change and lands on its start.

    The ramp-down does not prescribe Ip. A shorter step is only there because the
    measured coil currents (CS in particular) change the loop voltage quickly.
    """
    if in_rampdown and len(rows) < 2:
        # No rate yet (a resume). Keep the flat-top clock so the first step stays on the same grid.
        dt = float(dt_flat)
    elif in_rampdown or not in_flattop:
        dt = adaptive_dt(rows, dt_max, dt_min, frac)
    else:
        dt = float(dt_flat)
    # Land on a phase boundary when the gap is at least one minimum step. A shorter
    # remainder is taken by the following step: dt much smaller than dt_min makes M/dt ill-conditioned.
    if flattop_ms is not None and not in_flattop and t_ms < flattop_ms - 1e-9:
        gap = flattop_ms - t_ms
        if gap >= dt_min - 1e-9:
            dt = min(dt, gap)
    if rampdown_ms is not None and t_ms < rampdown_ms - 1e-9:
        gap = rampdown_ms - t_ms
        if gap >= dt_min - 1e-9:
            dt = min(dt, gap)
    remain = t_end_ms - t_ms
    if remain < dt_min - 1e-9:
        return float(remain)
    return float(min(dt, remain))


def host_context(cfg: Config) -> dict:
    """Tables, the shot file, Thomson data and the Ip sensor, without integrating from 0 ms.

    The sensor weights are the configured material weights. Building them does not
    rerun phase A. Resistance scaling of the passive conductors matches ``prepare``.
    """
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.io.experiment import load_experiment, load_turns
    from cedes.machine.tables import build_tables
    from cedes.startup.__main__ import vessel_r_scale
    from cedes.startup.vessel import material_groups, material_sensor
    from cedes.transport.ts import load_ts
    st = cfg.get("startup", default={}) or {}
    machine = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    tables = build_tables(machine, cache_dir=cfg.path(cfg.get("machine", "tables_cache", default="data/exl50u/tables_cache")))
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    t_off = float(cfg.get("experiment", "t_offset_ms", default=500.0))
    exp = load_experiment(
        cfg.path(cfg.get("experiment", "csv")), turns, t_offset_ms=t_off,
        disconnected=tuple(cfg.get("experiment", "disconnected_circuits", default=[4, 5])),
        ip_cleaning=str(cfg.get("experiment", "ip_cleaning", default="none")),
        held_samples=str(cfg.get("experiment", "held_samples", default="keep")),
    )
    ts = load_ts(cfg.path(cfg.get("transport", "ts", "csv")), cfg.shot,
                 cfg.get("transport", "ts", "te_drop_ms", default=None))
    mat = (st.get("sensor") or {}).get("material") or {}
    if "k_in" not in mat or "k_out" not in mat:
        raise ValueError("resuming needs startup.sensor.material.k_in and k_out")
    sensor = material_sensor(material_groups(machine.passives), float(mat["k_in"]), float(mat["k_out"]))
    tj = tables.to_jax()
    R_phys = np.asarray(tables.R_e, dtype=np.float64).copy()
    r = vessel_r_scale(st, machine.passives)
    if r is not None:
        R_phys[13:] = R_phys[13:] * np.asarray(r)
    return {"tables": tables, "tj": tj, "solver": solver_for(tj), "experiment": exp, "ts": ts,
            "R_phys": R_phys, "sensor": sensor, "machine": machine, "wall_ab_s": 0.0}


def _arm_rescue(stp: Stepper, dt_cfg: dict) -> None:
    ra = dt_cfg.get("rescue_accept")
    stp.rescue_accept = None if ra in (None, False) else float(ra)
    rm = dt_cfg.get("rescue_min_ms")
    stp.rescue_min_ms = None if rm in (None, False) else float(rm)
    rl = dt_cfg.get("rescue_lam_tol")
    stp.rescue_lam_tol = None if rl in (None, False) else float(rl)
    rh = dt_cfg.get("rescue_hold")
    stp.rescue_hold = "" if rh in (None, False, "") else str(rh).strip().lower()
    stp.rescue_ptc = bool(dt_cfg.get("rescue_ptc", False))


def _phase_b_ip(cfg: Config) -> dict:
    return ((cfg.get("startup", "phase_b", default=None) or {}).get("ip") or {})


def _linear_breakdown(cfg: Config) -> bool:
    return str(_phase_b_ip(cfg).get("mode", "measured")) == "linear"


def _reject_predictive_linear(cfg: Config) -> None:
    """Predictive runs have no IP_EXP, so a linear I_T has to be given."""
    from cedes.coupling.step import run_mode
    if run_mode(cfg) != "predictive" or not _linear_breakdown(cfg):
        return
    target = _phase_b_ip(cfg).get("target") or {}
    if target.get("target_A") is None:
        raise ValueError(
            "predictive mode cannot read IP_EXP; linear breakdown needs "
            "startup.phase_b.ip.target.target_A")


def run_manual(cfg: Config, ph, t_end_ms: float, out_dir: Path | None = None, verbose: bool = True,
               save_at=()) -> dict:
    """Configured phase times: phase A to ``breakdown_ms``, phase B to ``rampup_ms``, the disk C0, then the loop.

    The switch-1 and switch-2 criteria are not evaluated; see ``cedes.startup.disk_start``.
    """
    from cedes.startup import disk_start as ds
    _reject_predictive_linear(cfg)
    tic0 = time.perf_counter()
    ru = cfg.get("rampup", default={}) or {}
    c0 = ie.C0Params.from_cfg(ru.get("c0"))
    disk = ds.DiskParams.from_cfg(ru.get("disk"))
    cfg_ab = Config(raw=_merge(cfg.raw, {"startup": {"phase_b": {
        "t_bd_ms": ph.breakdown_ms, "t_end_ms": ph.rampup_ms}}}), root=cfg.root)
    ctx = prepare(cfg_ab, ph.rampup_ms)
    scfg = step_config(cfg)
    dt_cfg = ru.get("dt", {}) or {}
    dt_max = float(dt_cfg.get("max_ms", 1.0))
    dt_min = float(dt_cfg.get("min_ms", 0.25))
    frac = float(dt_cfg.get("frac", 0.02))
    tic = time.perf_counter()
    res, info = ds.c0_from_disk(ctx, cfg, scfg, ph.rampup_ms, c0, disk)
    wall_c0 = time.perf_counter() - tic
    pr = sw.Probe(float(ctx["phase_b"].t_ms[ctx["phase_b"].at(ph.rampup_ms)]), float(res.Ip), float("nan"),
                  res, {"manual": True}, True, {"trigger": "manual"})
    state, geo, table = handover(ctx, cfg, pr)
    if _linear_breakdown(cfg):
        i0 = float(_phase_b_ip(cfg).get("start_A", 0.0) or 0.0)
        state.ip_tgt = abs(float(state.ip))
        state.ip_tgt_dot = (abs(float(state.ip)) - abs(i0)) / max(ph.rampup_ms - ph.breakdown_ms, 1e-6)
    table["disk"] = {k: info[k] for k in ("R_c", "Z_c", "radius_m", "j_disk_A_m2", "ladder", "direct")}
    table["disk"]["passes"] = info["passes"]
    if verbose:
        print(f"manual phases: breakdown {ph.breakdown_ms:g}, ramp-up {ph.rampup_ms:g}, flat-top {ph.flattop_ms:g}, "
              f"end {ph.end_ms:g} ms")
        print(f"C0 from disk at {pr.t_ms:.1f} ms: Ip={res.Ip/1e3:.1f} kA disk=({info['R_c']:.3f}, {info['Z_c']:.3f}) "
              f"a={info['radius_m']:.3f} m direct={info['direct']} area={res.area:.2f} m² R_in={res.R_in:.3f} "
              f"R_out={res.R_out:.3f} γ={res.gamma:.2f} λ={res.eq.lam:.3f} ({wall_c0:.1f} s)")
    target = PlasmaIpTarget(ctx["experiment"]) if str(ru.get("ip_target", "synthetic")) == "synthetic" else None
    rec0 = handover_record(state, res)
    stp = Stepper(ctx, scfg, ni_model(scfg, ctx, rec0, state.t_ms), rec0, target)
    _arm_rescue(stp, dt_cfg)
    out = {"ctx": ctx, "switch1": pr, "handover": table, "probes": [], "fallbacks": [],
           "state": state, "stepper": stp, "t_switch1": state.t_ms, "disk": info, "phases": ph.__dict__,
           "wall_ab_s": ctx["wall_ab_s"], "wall_switch_s": wall_c0}
    ckpt = None if out_dir is None else Path(out_dir) / "checkpoint_flattop"
    out = loop(out, cfg, scfg, t_end_ms, dt_max, dt_min, frac, verbose, manual=ph, checkpoint_dir=ckpt,
               save_at=save_at, save_dir=None if out_dir is None else Path(out_dir))
    out["wall_total_s"] = time.perf_counter() - tic0
    if out_dir is not None:
        write_outputs(out, cfg, Path(out_dir))
    return out


def run(cfg: Config, t_end_ms: float, out_dir: Path | None = None, verbose: bool = True, save_at=()) -> dict:
    """Phase A/B, switch 1 with fallback, then the ramp-up loop to ``t_end_ms``.

    ``rampup.phases.mode: manual`` uses the configured phase times instead (``run_manual``).
    """
    from cedes.startup.disk_start import ManualPhases
    ph = ManualPhases.from_cfg(cfg)
    if ph is not None:
        return run_manual(cfg, ph, t_end_ms, out_dir, verbose, save_at=save_at)
    if _linear_breakdown(cfg):
        raise ValueError("linear breakdown Ip needs rampup.phases.mode: manual")
    tic0 = time.perf_counter()
    ru = cfg.get("rampup", default={}) or {}
    sw1 = sw.Switch1Params.from_cfg(ru.get("switch1"))
    c0 = ie.C0Params.from_cfg(ru.get("c0"))
    t_off = float(cfg.get("experiment", "t_offset_ms", default=500.0))
    t_ab = t_off + sw1.latest_exp_ms + (sw1.max_fallback + 1) * sw1.fallback_ms + 2.0
    ctx = prepare(cfg, t_ab)
    scfg = step_config(cfg)
    dt_cfg = ru.get("dt", {}) or {}
    dt_max = float(dt_cfg.get("max_ms", 1.0))
    dt_min = float(dt_cfg.get("min_ms", 0.25))
    frac = float(dt_cfg.get("frac", 0.02))
    probes: list = []
    fallbacks = []
    t_from = float(ru.get("probe_from_ms", ctx["summary"]["events"]["cs_swing_ms"]))
    n_fb = 0
    while True:
        tic = time.perf_counter()
        pr = find_switch1(ctx, cfg, t_from, sw1.raised(n_fb), c0, probes)
        wall_sw = time.perf_counter() - tic
        state, geo, table = handover(ctx, cfg, pr)
        if verbose:
            print(f"switch 1 at {pr.t_ms:.1f} ms ({pr.meta.get('trigger')}): Ip={pr.Ip/1e3:.1f} kA "
                  f"area={pr.result.area:.2f} m² R_mid={pr.result.R_mid:.3f} RP={table['RP_m']:.3f} "
                  f"γ={pr.result.gamma:.2f} ({wall_sw:.1f} s)")
        ok = True
        reason = ""
        t_sw = state.t_ms
        rec0 = handover_record(state, pr.result)
        target = None
        if str(ru.get("ip_target", "synthetic")) == "synthetic":
            target = PlasmaIpTarget(ctx["experiment"])
        stp = Stepper(ctx, scfg, ni_model(scfg, ctx, rec0, t_sw), rec0, target)
        _arm_rescue(stp, dt_cfg)
        try:
            while state.t_ms < t_sw + sw1.watch_ms - 1e-9:
                state, r = stp.step(state, adaptive_dt(stp.rows, dt_max, dt_min, frac), dt_min)
                if r.volume <= 0 or r.R_out - r.R_in <= 0:
                    raise StepError("lost the plasma")
                area = np.pi * r.a * r.a * r.kappa
                if area < sw1.area_fail:
                    raise StepError(f"closed area {area:.2f} m² below {sw1.area_fail}")
        except StepError as exc:
            ok, reason = False, str(exc)
        if ok:
            break
        fallbacks.append({"t_ms": pr.t_ms, "reason": reason})
        n_fb += 1
        if verbose:
            print(f"switch 1 fallback {n_fb}: {reason}")
        if n_fb > sw1.max_fallback:
            raise RuntimeError(f"switch 1 failed {n_fb} times: {reason}")
        t_from = pr.t_ms + sw1.fallback_ms
    out = {"ctx": ctx, "switch1": pr, "handover": table, "probes": probes, "fallbacks": fallbacks,
           "state": state, "stepper": stp, "t_switch1": t_sw,
           "wall_ab_s": ctx["wall_ab_s"], "wall_switch_s": wall_sw}
    out = loop(out, cfg, scfg, t_end_ms, dt_max, dt_min, frac, verbose,
               save_at=save_at, save_dir=None if out_dir is None else Path(out_dir))
    out["wall_total_s"] = time.perf_counter() - tic0
    if out_dir is not None:
        write_outputs(out, cfg, Path(out_dir))
    return out


def _save_flattop_checkpoint(state, directory: Path) -> Path:
    """Write a copy of the flat-top-end state. The live state keeps evolving afterwards."""
    snap = copy.deepcopy(state)
    path = snap.save(directory)
    return path


def loop(out: dict, cfg: Config, scfg: Config, t_end_ms: float, dt_max: float, dt_min: float, frac: float,
         verbose: bool = True, manual=None, checkpoint_dir: Path | None = None,
         resume_flat: bool = False, save_at=(), save_dir: Path | None = None) -> dict:
    """Ramp-up steps from the handover to ``t_end_ms``: adaptive step, switch 2, then the blend to flat-top settings.

    ``manual`` (``ManualPhases``): the flat-top starts at ``flattop_ms`` (steps land on it), no criteria.
    From ``rampdown_ms`` the step length follows the Ip change again, ``rampup.rampdown`` is merged
    onto the flat-top settings, and the state at that time is saved when ``checkpoint_dir`` is set.
    Coil currents stay the measured ones. Plasma current is not set to the experimental curve.
    ``resume_flat``: the loaded state is already on the flat-top, so the blend is not repeated.
    """
    ctx = out["ctx"]
    state = out["state"]
    stp = out["stepper"]
    ru = cfg.get("rampup", default={}) or {}
    sw2 = sw.Switch2Params.from_cfg(ru.get("switch2"))
    newton_ref = float((ru.get("switch2") or {}).get("newton_ref", 2.0))
    # Insensitivity tests only: switch at this CEDES time regardless of the criteria.
    force_ms = (ru.get("switch2") or {}).get("force_ms")
    force_ms = None if force_ms is None else float(force_ms)
    rampdown_ms = None
    if manual is not None:
        force_ms = float(manual.flattop_ms)
        rampdown_ms = float(manual.rampdown_ms)
        sw2.blend_ms = float(manual.flattop_blend_ms)
    fcfg_raw = _merge(scfg.raw, ru.get("flattop", {}) or {})
    rd_raw = _merge(fcfg_raw, ru.get("rampdown", {}) or {})
    dt_flat = float((ru.get("dt") or {}).get("flattop_ms", 1.0))
    I_flat, t_plateau = sw.ip_flat(ctx["experiment"])
    t_latest = t_plateau + sw2.latest_after_plateau_ms
    hist, walls = [], []
    t_true = None
    if resume_flat:
        s2 = {"t_ms": float(force_ms if force_ms is not None else state.t_ms), "trigger": "resume",
              "conditions": None}
    else:
        s2 = {"t_ms": None, "trigger": None, "conditions": None}
    # Already at or past the ramp-down start: this process did not cross it, so it does not rewrite the checkpoint.
    crossed = rampdown_ms is not None and state.t_ms >= rampdown_ms - 1e-9
    while state.t_ms < t_end_ms - 1e-9:
        in_flat = s2["t_ms"] is not None
        in_rd = rampdown_ms is not None and state.t_ms >= rampdown_ms - 1e-9
        if in_rd:
            stp.scfg = Config(raw=rd_raw, root=scfg.root)
        elif in_flat:
            w = (state.t_ms - s2["t_ms"]) / max(sw2.blend_ms, 1e-9)
            stp.scfg = Config(raw=blend_config(scfg.raw, fcfg_raw, w), root=scfg.root)
        dt = next_dt(state.t_ms, t_end_ms, stp.rows, in_flattop=in_flat, in_rampdown=in_rd,
                     flattop_ms=force_ms if manual is not None else None, rampdown_ms=rampdown_ms,
                     dt_max=dt_max, dt_min=dt_min, frac=frac, dt_flat=dt_flat)
        tic = time.perf_counter()
        t_prev = state.t_ms
        try:
            state, r = stp.step(state, dt, dt_min)
        except StepError as exc:
            out["failed"] = {"t_ms": float(state.t_ms), "dt_ms": float(dt), "reason": str(exc),
                             "phase": "rampdown" if in_rd else ("flattop" if in_flat else "rampup")}
            if save_dir is not None:
                path = _save_flattop_checkpoint(state, save_dir / "state_fail")
                (path.parent / "fail.json").write_text(json.dumps({
                    "t_ms": float(state.t_ms), "dt_ms": float(dt), "reason": str(exc),
                }, ensure_ascii=False))
                out["state_fail"] = str(path.parent)
            if verbose:
                print(f"step failed at {state.t_ms:.2f} ms: {exc}", flush=True)
            break
        walls.append(time.perf_counter() - tic)
        r.t_step_ms = walls[-1] * 1.0e3
        if save_dir is not None:
            for t_s in save_at:
                if t_prev < float(t_s) <= state.t_ms + 1e-9:
                    _save_flattop_checkpoint(state, save_dir / f"state_{state.t_ms:.2f}")
        hist.append({"t_ms": r.t_ms, "Ip": r.Ip, "li": r.li1, "q95": r.q95, "n_newton": r.n_newton,
                     "lam": r.lam, "halved": stp.halved[-1]})
        if rampdown_ms is not None and not crossed and state.t_ms >= rampdown_ms - 1e-9:
            crossed = True
            out["rampdown_ms"] = float(state.t_ms)
            if checkpoint_dir is not None:
                path = _save_flattop_checkpoint(state, checkpoint_dir)
                out["checkpoint_flattop"] = str(path.parent)
                if verbose:
                    print(f"flat-top checkpoint at {state.t_ms:.1f} ms → {path.parent}", flush=True)
            elif verbose:
                print(f"ramp-down from {state.t_ms:.1f} ms", flush=True)
        if s2["t_ms"] is None and manual is not None:
            if r.t_ms >= force_ms - 1e-9:
                s2 = {"t_ms": r.t_ms, "trigger": "manual", "conditions": None}
                if verbose:
                    print(f"flat-top at {r.t_ms:.1f} ms (manual), Ip={r.Ip/1e3:.1f} kA")
        elif s2["t_ms"] is None:
            c = sw.switch2_conditions(hist, r.t_ms, I_flat, sw2, newton_ref)
            t_true = (t_true if t_true is not None else r.t_ms) if c["all"] else None
            if force_ms is not None:
                if r.t_ms >= force_ms - 1e-9:
                    s2 = {"t_ms": r.t_ms, "trigger": "forced_cfg", "conditions": c}
            elif t_true is not None and r.t_ms - t_true >= sw2.hold_ms - 1e-9:
                s2 = {"t_ms": r.t_ms, "trigger": "criteria", "conditions": c}
            elif r.t_ms >= t_latest:
                s2 = {"t_ms": r.t_ms, "trigger": "forced_time", "conditions": c}
            if s2["t_ms"] is not None and verbose:
                print(f"switch 2 at {r.t_ms:.1f} ms ({s2['trigger']}), Ip={r.Ip/1e3:.1f} kA")
        if verbose and (np.floor(r.t_ms / 10.0 + 1e-9) > np.floor(t_prev / 10.0 + 1e-9) or r.t_ms >= t_end_ms - 1e-9):
            ip_exp = float(np.interp(r.t_ms, ctx["experiment"].t_ms, ctx["experiment"].Ip))
            ni = stp.ni_log[-1]
            print(f"t={r.t_ms:.1f} Ip={r.Ip/1e3:.1f} synth={stp.synth[-1]/1e3:.1f} exp={ip_exp/1e3:.1f} kA "
                  f"NI={ni['I_eccd']/1e3:.1f}+{ni['I_ee']/1e3:.1f} kA fit={r.fit:.3f} "
                  f"I_ni={r.i_ni/1e3:.1f} kA j_ni={r.i_ni/max(r.s_pol, 1e-6)/1e3:.0f} kA/m² "
                  f"R_in={r.R_in:.3f} R_out={r.R_out:.3f} Z={r.Z_A*1e3:.1f} mm dt={dt:.2f} {walls[-1]:.2f}s", flush=True)
    out["state"] = state
    out["wall_loop_s"] = float(np.sum(walls))
    out["switch2"] = {**s2, "I_flat_A": I_flat, "t_plateau_ms": t_plateau}
    df_acc = table_of(out)
    # The 800 ms window is only meaningful when this process actually stepped through it.
    # A ramp-down resume starts later; interpolating that table back to 800 ms clamps to the checkpoint.
    if (len(df_acc) and float(df_acc.t_ms.iloc[0]) <= 790.0 and float(state.t_ms) >= 810.0 - 1e-6):
        from cedes.compare import efit_for
        out["acceptance"] = acceptance(df_acc, ctx["experiment"], efit_for(ctx["experiment"], cfg))
    return out


def _efit_at(efit: dict | None, key: str, t_ms: float, max_gap_ms: float = 5.0) -> float:
    """``efit[key]`` at the aligned EFIT time nearest ``t_ms`` (NaN beyond ``max_gap_ms``)."""
    if not efit or len(efit.get("t_ms", ())) == 0:
        return float("nan")
    t = np.asarray(efit["t_ms"], dtype=np.float64)
    j = int(np.argmin(np.abs(t - t_ms)))
    return float(np.asarray(efit[key])[j]) if abs(t[j] - t_ms) <= max_gap_ms else float("nan")


ACCEPT = {"ip_rel": 0.03, "rmin_m": 0.10, "rmax_m": 0.05}


def acceptance(df, experiment, efit: dict | None, t_ms: float = 800.0, window_ms: float = 20.0,
               times=(790.0, 800.0, 810.0), tol: dict = ACCEPT) -> dict:
    """800 ms against the experiment: synthetic Ip (``window_ms`` average and instantaneous), R_in/R_out vs EFIT.

    ``efit`` is the aligned table of ``compare.efit_for`` (t_ms, R_in, R_out, kappa).
    """
    tg = np.arange(t_ms - 0.5 * window_ms, t_ms + 0.5 * window_ms + 1e-9, 0.25)
    sim = float(np.mean(np.interp(tg, df.t_ms, df.Ip_synth)))
    exp = float(np.mean(np.interp(tg, experiment.t_ms, experiment.Ip)))
    out = {"t_ms": t_ms, "window_ms": window_ms, "tol": dict(tol),
           "ip_synth_avg_A": sim, "ip_exp_avg_A": exp, "ip_rel_avg": sim / exp - 1.0,
           "ip_synth_A": float(np.interp(t_ms, df.t_ms, df.Ip_synth)),
           "ip_exp_A": float(np.interp(t_ms, experiment.t_ms, experiment.Ip)),
           "ip_plasma_A": float(np.interp(t_ms, df.t_ms, df.Ip))}
    out["ip_rel"] = out["ip_synth_A"] / out["ip_exp_A"] - 1.0
    rows = []
    for t in times:
        rows.append({"t_ms": t, "R_in": float(np.interp(t, df.t_ms, df.R_in)),
                     "R_out": float(np.interp(t, df.t_ms, df.R_out)),
                     "kappa": float(np.interp(t, df.t_ms, df.kappa)),
                     "efit_Rmin": _efit_at(efit, "R_in", t), "efit_Rmax": _efit_at(efit, "R_out", t),
                     "efit_kappa": _efit_at(efit, "kappa", t)})
        rows[-1]["dRmin"] = rows[-1]["R_in"] - rows[-1]["efit_Rmin"]
        rows[-1]["dRmax"] = rows[-1]["R_out"] - rows[-1]["efit_Rmax"]
    out["shape"] = rows
    at = next(r for r in rows if abs(r["t_ms"] - t_ms) < 1e-9)
    out["pass"] = {"ip": bool(abs(out["ip_rel_avg"]) < tol["ip_rel"]),
                   "rmin": bool(abs(at["dRmin"]) < tol["rmin_m"]),
                   "rmax": bool(abs(at["dRmax"]) < tol["rmax_m"])}
    out["pass"]["all"] = all(out["pass"].values())
    return out


def table_of(out: dict):
    import pandas as pd
    ctx = out["ctx"]
    exp = ctx["experiment"]
    stp = out["stepper"]
    df = pd.DataFrame([asdict(r) for r in stp.rows])
    # The first free-boundary step can fail before any row is stored.
    if df.empty:
        return df
    df["Ip_synth"] = stp.synth
    df["ip_exp"] = np.interp(df.t_ms, exp.t_ms, exp.Ip)
    df["halved"] = stp.halved
    df["rescue_kind"] = stp.kinds if len(stp.kinds) == len(df) else [""] * len(df)
    df["j_ni"] = df.i_ni / df.s_pol.where(df.s_pol > 0)
    for k in ("I_eccd", "I_ee", "W_ee", "rho_eccd"):
        df[k] = [x[k] for x in stp.ni_log]
    return df


def write_outputs(out: dict, cfg: Config, od: Path) -> None:
    od.mkdir(parents=True, exist_ok=True)
    df = table_of(out)
    df.to_csv(od / "rampup.csv", index=False)
    traces = [(float(r.t_ms), getattr(r, "outer_trace", None)) for r in out["stepper"].rows]
    traces = [(t, tr) for t, tr in traces if tr is not None]
    if traces:
        extra = "res_psi" in traces[0][1]
        lines = ["t_ms,k,res,d_ip,d_ax,n_mask" + (
            ",res_psi,res_cur,res_ff,n_flip,lim_idx,strict" if extra else "")]
        for t_ms, tr in traces:
            res = np.asarray(tr["res"])
            for k in range(res.size):
                if not np.isfinite(res[k]):
                    continue
                row = (
                    f"{t_ms:.6g},{k},{res[k]:.6e},{float(tr['d_ip'][k]):.6e},"
                    f"{float(tr['d_ax'][k]):.6e},{int(tr['n_mask'][k])}"
                )
                if extra:
                    row += (
                        f",{float(tr['res_psi'][k]):.6e},{float(tr['res_cur'][k]):.6e},"
                        f"{float(tr['res_ff'][k]):.6e},{int(tr['n_flip'][k])},"
                        f"{int(tr['lim_idx'][k])},{int(tr['strict'][k])}"
                    )
                lines.append(row)
        (od / "outer_trace.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import pandas as pd
    pb = out["ctx"].get("phase_b")
    exp = out["ctx"]["experiment"]
    if pb is not None and out.get("t_switch1") is not None:
        keep = pb.t_ms <= out["t_switch1"] + 1e-9
        pd.DataFrame({"t_ms": pb.t_ms[keep], "Ip": pb.Ip[keep], "pickup": pb.pickup[keep],
                      "R0": pb.R0[keep], "Z0": pb.Z0[keep],
                      "ip_exp": np.interp(pb.t_ms[keep], exp.t_ms, exp.Ip),
                      "rp_exp": np.interp(pb.t_ms[keep], exp.t_ms, exp.Rp)}).to_csv(od / "phase_b_tail.csv", index=False)
    from cedes.startup.__main__ import _jsonable
    summary = {
        "shot": cfg.shot, "t_switch1_ms": out.get("t_switch1"),
        "switch1_trigger": (out.get("switch1").meta.get("trigger") if out.get("switch1") is not None else "resume"),
        "handover": out.get("handover") or {}, "fallbacks": out.get("fallbacks") or [],
        "probes": out.get("probes") or [],
        "wall_s": {"phase_ab": out.get("wall_ab_s", 0.0), "switch1": out.get("wall_switch_s", 0.0),
                   "loop": out.get("wall_loop_s", 0.0), "total": out.get("wall_total_s", 0.0)},
        "n_steps": int(len(df)),
        "resumed": bool(out.get("resumed")),
    }
    summary["n_rescued"] = int(sum(1 for h in out["stepper"].halved if h == "rescued"))
    rows_rec = out["stepper"].rows
    summary["n_lam_reject"] = int(sum(int(getattr(r, "n_lam_reject", 0) or 0) for r in rows_rec))
    summary["n_geom_reject"] = int(sum(int(getattr(r, "n_geom_reject", 0) or 0) for r in rows_rec))
    summary["n_outer_stall"] = int(sum(1 for r in rows_rec if not bool(getattr(r, "outer_conv", True))))
    ip_bc_t = [float(r.t_ms) for r in rows_rec if getattr(r, "ip_bc", False)]
    summary["ip_bc_window"] = None if not ip_bc_t else {
        "t0_ms": ip_bc_t[0], "t1_ms": ip_bc_t[-1], "n": len(ip_bc_t),
    }
    summary["t_cq_ms"] = float(getattr(out["state"], "t_cq_ms", float("nan")))
    scfg = step_config(cfg)
    fit_block = scfg.get("ip_fit", default=None)
    if isinstance(fit_block, dict):
        summary["fit_scalar"] = str(fit_block.get("scalar", ""))
        summary["eccd_profile"] = fit_block.get("eccd_profile")
        if str(fit_block.get("eccd_profile", "")) == "sigma":
            summary["fit_label"] = "拟合附加电流（欧姆形状）"
        elif str(fit_block.get("eccd_profile", "")) == "current":
            summary["fit_label"] = "拟合附加电流（上一步电流形状）"
    vmiss = np.array([float(getattr(r, "v_miss", 0.0) or 0.0) for r in rows_rec], dtype=np.float64)
    summary["V_miss"] = {
        "max_abs_V": float(np.max(np.abs(vmiss))) if vmiss.size else 0.0,
        "rms_V": float(np.sqrt(np.mean(vmiss ** 2))) if vmiss.size else 0.0,
    }
    hold_rows = [r for r in rows_rec if getattr(r, "vs_hold", False)]
    v_hold = np.array([abs(float(r.v_vs)) for r in hold_rows], dtype=np.float64)
    summary["vs_hold"] = {
        "n": len(hold_rows),
        "n_over_150": int(np.sum(v_hold > 150.0)) if v_hold.size else 0,
        "max_abs_V": float(np.max(v_hold)) if v_hold.size else 0.0,
    }
    for k in ("switch2", "acceptance", "failed", "phases", "checkpoint_flattop", "checkpoint_from", "rampdown_ms"):
        if k in out and out[k] is not None:
            summary[k] = out[k]
    if "disk" in out:
        d = out["disk"]
        np.savez(od / "disk_start.npz", psi_disk=d["psi_disk"], psi_c0=d["psi_c0"], Iy_disk=d["Iy_disk"],
                 disk_mask=d["disk_mask"], c0_mask=d["c0_mask"], R_ch=d["channels"][0], Z_ch=d["channels"][1],
                 rho_disk=d["passes"][0]["rho_ch"], rho_c0=d["passes"][-1]["rho_ch"],
                 disk=np.array([d["R_c"], d["Z_c"], d["radius_m"], d["Ip_A"], d["t_ms"]]),
                 disk_axis=np.array(d["disk_axis"]), disk_psi_AB=np.array(d["disk_psi_AB"]),
                 c0_axis=np.array(d["c0_axis"]), c0_psi_AB=np.array(d["c0_psi_AB"]))
    (od / "rampup_summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    pr = out["stepper"].profiles
    if pr:
        np.savez(od / "profiles.npz", t_ms=np.array([p[0] for p in pr]), i_ni=np.array([p[1] for p in pr]),
                 rho=np.stack([p[2]["rho"] for p in pr]), S=np.stack([p[2]["S"] for p in pr]),
                 I_enc=np.stack([p[2]["I_enc"] for p in pr]),
                 **{k: np.stack([p[2][k] for p in pr]) for k in ("s", "Te", "ne", "s_ch", "rho_ch")
                    if all(k in p[2] for p in pr)})
    out["state"].save(od / f"checkpoint_{int(round(out['state'].t_ms))}ms")


def run_resume(cfg: Config, checkpoint: Path, t_end_ms: float, out_dir: Path | None = None,
               verbose: bool = True, save_at=()) -> dict:
    """Continue from a flat-top checkpoint. Phase A/B and the ramp to ``rampdown_ms`` are not repeated.

    The checkpoint is the state written at ``rampdown_ms`` (time, flux, conductor currents,
    profiles, VS controller, k_σ). Coil currents after that time still come from the shot file.
    Plasma current is not replaced by the experimental curve.
    """
    from cedes.coupling.state import State
    from cedes.run import _hash_tables
    from cedes.startup.disk_start import ManualPhases
    tic0 = time.perf_counter()
    state = State.load(checkpoint)
    ctx = host_context(cfg)
    if state.table_hash:
        digest = _hash_tables(ctx["tables"])
        if digest != state.table_hash:
            raise SystemExit(f"table hash {digest} does not match checkpoint {state.table_hash}")
    ph = ManualPhases.from_cfg(cfg)
    ru = cfg.get("rampup", default={}) or {}
    scfg = step_config(cfg)
    dt_cfg = ru.get("dt", {}) or {}
    dt_max = float(dt_cfg.get("max_ms", 1.0))
    dt_min = float(dt_cfg.get("min_ms", 0.25))
    frac = float(dt_cfg.get("frac", 0.02))
    target = PlasmaIpTarget(ctx["experiment"]) if str(ru.get("ip_target", "synthetic")) == "synthetic" else None
    # The non-inductive diagnostic does not enter the equations (apply: false) and is not in the checkpoint.
    stp = Stepper(ctx, scfg, None, None, target)
    _arm_rescue(stp, dt_cfg)
    if verbose:
        fitted = str(getattr(state, "fit_scalar", "") or "sigma_corr")
        fit_label = "x_ECCD" if fitted == "eccd" else "k_σ"
        print(f"resume at {state.t_ms:.1f} ms from {checkpoint}, Ip={state.ip/1e3:.1f} kA, "
              f"{fit_label}={state.fit_x:.3f}, to {t_end_ms:g} ms", flush=True)
    out = {
        "ctx": ctx, "state": state, "stepper": stp, "resumed": True,
        "t_switch1": None, "switch1": None, "handover": {}, "probes": [], "fallbacks": [],
        "wall_ab_s": 0.0, "wall_switch_s": 0.0,
        "phases": None if ph is None else ph.__dict__,
        "checkpoint_from": str(checkpoint),
    }
    out = loop(out, cfg, scfg, t_end_ms, dt_max, dt_min, frac, verbose, manual=ph, resume_flat=True,
               save_at=save_at, save_dir=None if out_dir is None else Path(out_dir))
    out["wall_total_s"] = time.perf_counter() - tic0
    if out_dir is not None:
        write_outputs(out, cfg, Path(out_dir))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-end", type=float, default=None, help="end time [CEDES ms]")
    ap.add_argument("--resume-from", default=None,
                    help="flat-top checkpoint directory; continue without replaying from 0 ms")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--save-at", type=float, action="append", default=[],
                    help="after a step that crosses this time [ms], write state_<t>")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.sets)
    from cedes.startup.disk_start import ManualPhases
    ph = ManualPhases.from_cfg(cfg)
    t_end = args.t_end if args.t_end is not None else (
        ph.end_ms if ph is not None else float(cfg.get("rampup", "t_end_ms", default=800.0)))
    if args.resume_from:
        run_resume(cfg, Path(args.resume_from), t_end, Path(args.out), save_at=args.save_at)
    else:
        run(cfg, t_end, Path(args.out), save_at=args.save_at)


if __name__ == "__main__":
    main()
