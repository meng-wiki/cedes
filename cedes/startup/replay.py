"""Replay one step from a saved state with one input frozen.

    python -m cedes.startup.replay configs/14793.yaml --state runs/x/state_fail --dt 0.25 --ablate all

Patches live only in this process. A geometry failure inside ``advance`` still
rejects the current trial and does not change the production step.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cedes.config import Config, apply_set
from cedes.coupling.state import State
from cedes.coupling.step import StepError

ABLATIONS = ("none", "ip_hold", "pickup_hold", "coils_hold", "vs_off", "vs_soft",
             "ff_hold", "kin_hold", "unpin", "fit_hold")

_FIELDS = ("ablation", "converged", "outer_res", "n_outer", "n_geom_reject",
           "lam", "Ip", "R_out", "Z_A", "v_vs", "R_in", "area", "diverted", "Ip_1d",
           "message")


class _FrozenView:
    """Experiment view that holds coil currents, the VS current, or the pickup."""

    def __init__(self, experiment, coils=None, vs_current=None):
        self._exp = experiment
        self._coils = None if coils is None else np.asarray(coils, dtype=np.float64)
        if vs_current is not None:
            self.vs_current = np.asarray(vs_current, dtype=np.float64)

    def coils_at(self, t_ms: float):
        if self._coils is not None:
            return self._coils
        return self._exp.coils_at(t_ms)

    def scalar(self, name: str, t_ms: float) -> float:
        return self._exp.scalar(name, t_ms)

    def __getattr__(self, name):
        return getattr(self.__dict__["_exp"], name)


def parse_coil_bias(items) -> list[tuple[int, float]]:
    """``k:frac`` with k the 1-indexed measurement coil. Current is multiplied by 1+frac."""
    out = []
    for item in items or []:
        k, _, frac = str(item).partition(":")
        if not frac:
            raise ValueError(f"--coil-bias expects k:frac, got {item!r}")
        out.append((int(k), float(frac)))
    return out


class _CoilBias:
    """Experiment view that scales selected measurement-coil currents. Passive currents are untouched."""

    def __init__(self, experiment, biases):
        self._exp = experiment
        self._bias = tuple(biases)

    def coils_at(self, t_ms: float):
        I = np.array(self._exp.coils_at(t_ms), copy=True, dtype=np.float64)
        for k, frac in self._bias:
            I[int(k) - 1] *= 1.0 + float(frac)
        return I

    def __getattr__(self, name):
        return getattr(self._exp, name)


def _with_sets(cfg: Config, sets) -> Config:
    raw = copy.deepcopy(cfg.raw)
    for item in sets:
        key, _, val = item.partition("=")
        apply_set(raw, key.strip(), val.strip())
    return Config(raw=raw, root=cfg.root)


def _prepare_ablation(name: str, state, experiment, cfg: Config, pickup: float | None):
    """Return (state, experiment, cfg, list of (object, attr, value) patches)."""
    import cedes.coupling.step as stepmod

    sets: list[str] = []
    patches = []
    exp = experiment
    if name == "none":
        return state, exp, cfg, patches
    if name == "ip_hold":
        real = stepmod._ip_bc_setup

        def wrapped(*args, **kwargs):
            out = real(*args, **kwargs)
            if out is None:
                return out
            ip = abs(float(state.ip))
            return {**out, "i_target": ip, "i_target_prev": ip}

        patches.append((stepmod, "_ip_bc_setup", wrapped))
    elif name == "pickup_hold":
        if pickup is None:
            raise ValueError("pickup_hold needs --state-ref or --pickup")
        exp = copy.copy(exp)
        exp.offset = float(pickup)
    elif name == "coils_hold":
        coils = np.asarray(experiment.coils_at(float(state.t_ms)), dtype=np.float64)
        vs = np.asarray(experiment.vs_current, dtype=np.float64)
        t = np.asarray(experiment.t_ms, dtype=np.float64)
        held = float(np.interp(float(state.t_ms), t, vs))
        exp = _FrozenView(exp, coils=coils, vs_current=np.full_like(vs, held))
    elif name == "vs_off":
        sets.extend([
            "vs_pid.implicit=false", "vs_pid.kp=0", "vs_pid.ki=0", "vs_pid.kd=0",
            f"vs_pid.kick_v={float(state.pid.voltage)}",
        ])
    elif name == "vs_soft":
        scale = abs(float(state.ip)) / 5.0e5
        block = cfg.get("vs_pid", default={}) or {}
        for key in ("kp", "ki", "kd"):
            sets.append(f"vs_pid.{key}={float(block.get(key, 0.0)) * scale}")
    elif name == "ff_hold":
        src = state.ff_fp if state.ff_fp is not None else state.ffprime
        state.ff_ck = np.asarray(src, dtype=np.float64)
        patches.append((stepmod, "_handover_weight", lambda *a, **k: 0.0))
    elif name == "kin_hold":
        real = stepmod._cq_setup

        def wrapped(*args, **kwargs):
            t_cq, post, _t_kin = real(*args, **kwargs)
            return t_cq, post, float(state.t_ms)

        patches.append((stepmod, "_cq_setup", wrapped))
    elif name == "unpin":
        patches.append((stepmod, "_contact_pin", lambda *a, **k: None))
    elif name == "fit_hold":
        from cedes.coupling.ip_fit import FitState
        x_hold = float(getattr(state, "fit_x", float("nan")))
        real_update = stepmod.fit_update
        real_hold = stepmod._hold_fit

        def wrapped_update(spec, prev, err, dt_ms, _real=real_update, _x=x_hold):
            updated = _real(spec, prev, err, dt_ms)
            if not np.isfinite(_x):
                return updated
            return FitState(x=_x, e_f=updated.e_f)

        def wrapped_hold(fit_st, prev, spec, _real=real_hold, _x=x_hold):
            if not np.isfinite(_x):
                return _real(fit_st, prev, spec)
            return FitState(x=_x, e_f=fit_st.e_f)

        patches.append((stepmod, "fit_update", wrapped_update))
        patches.append((stepmod, "_hold_fit", wrapped_hold))
    else:
        raise ValueError(f"unknown ablation {name!r}; choose from {ABLATIONS}")
    if sets:
        cfg = _with_sets(cfg, sets)
    return state, exp, cfg, patches


def replay_advance(state, tables, solver, experiment, ts, cfg, R_phys, dt, ablation,
                   pickup: float | None = None):
    """One ``advance`` with ``ablation`` applied. ``ablation`` may be ``a+b``."""
    import cedes.coupling.step as stepmod

    names = [ablation] if isinstance(ablation, str) else list(ablation)
    if isinstance(ablation, str) and "+" in ablation:
        names = [n for n in ablation.split("+") if n]
    st = copy.deepcopy(state)
    exp, cfg_i = experiment, cfg
    patches = []
    for name in names:
        st, exp, cfg_i, extra = _prepare_ablation(name, st, exp, cfg_i, pickup)
        patches.extend(extra)
    with ExitStack() as stack:
        for obj, attr, value in patches:
            stack.enter_context(patch.object(obj, attr, value))
        return stepmod.advance(st, tables, solver, exp, ts, cfg_i, R_phys, float(dt))


def _geom(rec=None, diag=None) -> dict:
    """Rmin, cross-section, configuration and 1D current of a replay row.

    A rejected step has no record; its geometry is the ``diag`` dict on ``StepError``.
    """
    src = diag or {}
    if rec is not None:
        return {
            "R_in": float(rec.R_in),
            "area": float(rec.s_pol),
            "diverted": bool(getattr(rec, "diverted", src.get("diverted", False))),
            "Ip_1d": float(rec.Ip_1d),
        }
    return {
        "R_in": float(src.get("R_in", float("nan"))),
        "area": float(src.get("area", float("nan"))),
        "diverted": "" if "diverted" not in src else bool(src["diverted"]),
        "Ip_1d": float(src.get("Ip_1d", float("nan"))),
    }


def _row(name: str, rec=None, message: str = "", diag=None) -> dict:
    geo = _geom(rec, diag)
    if rec is None:
        return {"ablation": name, "converged": False, "outer_res": float("nan"),
                "n_outer": "", "n_geom_reject": "", "lam": float("nan"), "Ip": float("nan"),
                "R_out": float("nan"), "Z_A": float("nan"), "v_vs": float("nan"),
                **geo, "message": message}
    return {
        "ablation": name, "converged": bool(rec.converged), "outer_res": float(rec.outer_res),
        "n_outer": int(rec.n_outer), "n_geom_reject": int(rec.n_geom_reject),
        "lam": float(rec.lam), "Ip": float(rec.Ip), "R_out": float(rec.R_out),
        "Z_A": float(rec.Z_A), "v_vs": float(rec.v_vs),
        **geo, "message": message,
    }


def replay_one(state, tables, solver, experiment, ts, cfg, R_phys, dt, ablation, pickup=None) -> dict:
    try:
        _st, rec = replay_advance(state, tables, solver, experiment, ts, cfg, R_phys, dt, ablation, pickup)
    except StepError as exc:
        return _row("+".join(ablation) if not isinstance(ablation, str) else ablation,
                    message=str(exc), diag=getattr(exc, "diag", None))
    key = "+".join(ablation) if not isinstance(ablation, str) else ablation
    return _row(key, rec)


def _names(spec: str):
    if spec == "all":
        return list(ABLATIONS)
    if spec == "pairs":
        return ["+".join(pair) for pair in itertools.combinations(ABLATIONS, 2)]
    return [s.strip() for s in spec.split(",") if s.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(_FIELDS))
        w.writeheader()
        for row in rows:
            w.writerow(row)


def phase_config(cfg: Config, phase: str = "step") -> Config:
    """Step settings for a replay.

    ``step`` is the ramp-up merge. ``rampdown`` is ``_merge(_merge(step, flattop), rampdown)``,
    the same stack the time loop uses once ``rampdown_ms`` has been crossed.
    """
    from cedes.startup.rampup import _merge, step_config

    scfg = step_config(cfg)
    if phase in (None, "", "step"):
        return scfg
    if phase != "rampdown":
        raise ValueError(f"--phase must be step or rampdown, got {phase!r}")
    ru = cfg.get("rampup", default={}) or {}
    raw = _merge(_merge(scfg.raw, ru.get("flattop", {}) or {}), ru.get("rampdown", {}) or {})
    return Config(raw=raw, root=cfg.root)


def main(argv=None) -> None:
    from cedes.startup.rampup import PlasmaIpTarget, _sensor_pickup, host_context

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--state", required=True)
    ap.add_argument("--state-ref", default=None, help="state whose pickup pickup_hold freezes")
    ap.add_argument("--pickup", type=float, default=None, help="frozen pickup [A] for pickup_hold")
    ap.add_argument("--dt", type=float, default=None, help="step [ms]; default: fail.json or 0.25")
    ap.add_argument("--ablate", default="all")
    ap.add_argument("--phase", default="step", choices=("step", "rampdown"),
                    help="step: ramp-up settings; rampdown: flat-top merged, then ramp-down")
    ap.add_argument("--out", default=None)
    ap.add_argument("--coil-bias", action="append", default=[],
                    help="k:frac multiplies measurement coil k (1-indexed) by 1+frac")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.sets)
    scfg = phase_config(cfg, args.phase)
    ctx = host_context(cfg)
    state = State.load(args.state)
    target = PlasmaIpTarget(ctx["experiment"])
    target.offset = _sensor_pickup(ctx, state.I_e)
    biases = parse_coil_bias(args.coil_bias)
    if biases:
        target = _CoilBias(target, biases)
    pickup = args.pickup
    if args.state_ref:
        ref = State.load(args.state_ref)
        pickup = _sensor_pickup(ctx, ref.I_e)
    dt = args.dt
    if dt is None:
        fail = Path(args.state) / "fail.json"
        dt = float(json.loads(fail.read_text())["dt_ms"]) if fail.is_file() else 0.25
    rows = []
    for name in _names(args.ablate):
        row = replay_one(state, ctx["tj"], ctx["solver"], target, ctx["ts"], scfg, ctx["R_phys"],
                         dt, name, pickup)
        rows.append(row)
        flag = "ok" if row["converged"] and not row["message"] else "FAIL"
        print(f"{flag} {name}: Ip={row['Ip']} R_in={row['R_in']} area={row['area']} "
              f"diverted={row['diverted']} Ip_1d={row['Ip_1d']} R_out={row['R_out']} "
              f"Z_A={row['Z_A']} v_vs={row['v_vs']} resid={row['outer_res']} {row['message']}",
              flush=True)
    out = Path(args.out) if args.out else Path(args.state).resolve().parent / "replay.csv"
    _write(out, rows)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
