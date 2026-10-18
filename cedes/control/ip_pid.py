"""Flat-top Ip controller for 14795, 800–1200 ms, through the six supply voltages.

The simulator advances CS and PF1–PF10 from the six voltages this controller
returns. It does not prescribe those coil currents. Each channel is a PI on
per-turn current. The PF references are the measured currents (PF3+PF4 are
open on this shot, so that reference is 0 and the first voltage on that
channel is 0). The CS reference is the measured CS current plus a slow offset
from (Ip − 500 kA): Ip below the target pulls the CS current down. If R_min
or R_max crosses the guard, the PF9+PF10 current reference is pulled down as
well, and that pair's voltage follows.

The first voltage is the measured supply voltage at the checkpoint. After
that the loops move the voltage; the recorded supply waveform is not replayed,
because on this circuit it ramps the solenoid faster than the shot.

    python -m cedes.control.ip_pid configs/14795.yaml \\
        --checkpoint runs/flattop_14795_800/checkpoint_800ms --t-end 1200 \\
        --out runs/ip_control_14795
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cedes.control.drive import N_SUPPLY, SUPPLY_COILS, SUPPLY_NAMES
from cedes.control.interface import Observation, Session

# Outer loop: amperes of CS-current reference per kA of (Ip − 500 kA).
# Positive Ip error raises the CS current reference (less solenoid ramp, less drive).
# The integral stops inside IP_DEAD_A.
KP_SHIFT = 2.0
KI_SHIFT = 0.20
IP_DEAD_A = 4.0e3
I_SHIFT_A = 2000.0
# Inner loop: volts per ampere of per-turn current. Too much current lowers the voltage.
KP_CS = 0.15
KI_CS = 0.04
KP_I = 0.20
KI_I = 0.02
# Outer-gap guard. Excess of R_max or R_min pulls the PF9+PF10 current reference down
# (more negative), and the voltage loop follows that reference.
RMAX_GUARD_M = 1.31
RMIN_GUARD_M = 0.33
SHAPE_A_PER_M = 1500.0
SHAPE_A = 800.0
CLIP = np.array([[-1600.0, 400.0]] + [[-500.0, 500.0]] * 5)
SLEW_V_PER_MS = 40.0


def _pair_error(i_coil, i_ref) -> np.ndarray:
    i_coil = np.asarray(i_coil, dtype=np.float64)
    i_ref = np.asarray(i_ref, dtype=np.float64)
    out = np.zeros(5)
    for k, coils in enumerate(SUPPLY_COILS[1:]):
        out[k] = float(np.mean([i_coil[j] - i_ref[j] for j in coils]))
    return out


def _supply_error(i_coil, i_ref) -> np.ndarray:
    """CS, then the mean error of each PF pair. Positive means the current is high."""
    e = np.zeros(N_SUPPLY)
    e[0] = float(np.asarray(i_coil)[0] - np.asarray(i_ref)[0])
    e[1:] = _pair_error(i_coil, i_ref)
    return e


class FlattopPid:
    """Incremental voltage PI on coil current, with a slow CS-current offset from Ip.

    The first call returns ``bias`` and does not integrate. ``current_reference(t_ms)``
    is the eleven per-turn currents [A]. Without it, the reference is the coil
    current in the first observation. The CS entry of that reference is then
    shifted by the Ip loop, and PF9/PF10 by the outer-gap guard.
    """

    def __init__(self, bias_V, current_reference=None):
        self.bias = np.asarray(bias_V, dtype=np.float64).reshape(N_SUPPLY).copy()
        self.current_reference = current_reference
        self.u = None
        self.I_ref = None
        self.e = np.zeros(N_SUPPLY)
        self.e_ip = 0.0
        self.i_shift = 0.0

    def _base_current(self, obs: Observation) -> np.ndarray:
        if self.current_reference is None:
            return np.asarray(self.I_ref, dtype=np.float64).copy()
        return np.asarray(self.current_reference(float(obs.t_ms)), dtype=np.float64).reshape(11)

    def _reference(self, obs: Observation, shift: bool) -> np.ndarray:
        i_ref = self._base_current(obs)
        if not shift:
            return i_ref
        i_ref[0] = i_ref[0] + self.i_shift
        excess = max(0.0, float(obs.Rmax_m) - RMAX_GUARD_M) + max(0.0, float(obs.Rmin_m) - RMIN_GUARD_M)
        shape = float(np.clip(-SHAPE_A_PER_M * excess, -SHAPE_A, 0.0))
        i_ref[9] += shape
        i_ref[10] += shape
        return i_ref

    def __call__(self, obs: Observation, dt_ms: float) -> np.ndarray:
        if self.u is None:
            if self.current_reference is None:
                self.I_ref = np.asarray(obs.I_coil_A, dtype=np.float64).copy()
            self.u = np.clip(self.bias, CLIP[:, 0], CLIP[:, 1])
            self.e_ip = float(obs.ip_error_A)
            self.e = _supply_error(obs.I_coil_A, self._reference(obs, shift=False))
            return self.u.copy()
        e_ip = float(obs.ip_error_A)
        e_i = 0.0 if abs(e_ip) <= IP_DEAD_A else e_ip
        self.i_shift += KP_SHIFT * ((e_ip - self.e_ip) / 1.0e3) + KI_SHIFT * (e_i / 1.0e3) * float(dt_ms)
        self.i_shift = float(np.clip(self.i_shift, -I_SHIFT_A, I_SHIFT_A))
        e = _supply_error(obs.I_coil_A, self._reference(obs, shift=True))
        step = np.zeros(N_SUPPLY)
        step[0] = -KP_CS * (e[0] - self.e[0]) - KI_CS * e[0] * float(dt_ms)
        step[1:] = -KP_I * (e[1:] - self.e[1:]) - KI_I * e[1:] * float(dt_ms)
        proposed = self.u + step
        du = SLEW_V_PER_MS * float(dt_ms)
        proposed = np.clip(proposed, self.u - du, self.u + du)
        self.u = np.clip(proposed, CLIP[:, 0], CLIP[:, 1])
        self.e = e
        self.e_ip = e_ip
        return self.u.copy()


def bias_from_shot(experiment, t_ms: float) -> np.ndarray:
    """One supply voltage per channel: CS, then the mean of each PF pair, at ``t_ms``."""
    u = np.asarray(experiment.uout, dtype=np.float64)
    out = np.zeros(N_SUPPLY)
    for k, coils in enumerate(SUPPLY_COILS):
        cols = [float(np.interp(t_ms, experiment.t_ms, u[:, j])) for j in coils]
        out[k] = float(np.mean(cols))
    return out


def _current_program(experiment, t0_ms: float, win_ms: float = 21.0):
    """Per-turn current the loops track.

    Open circuits are already 0. The reference equals the shot current at ``t0_ms``
    and then follows a moving average of the sample-to-sample change, so a 100 A
    step in the file is spread over ``win_ms`` instead of one controller step.
    """
    n = np.asarray(experiment.turns[:11], dtype=np.float64)
    series = np.asarray(experiment.coils_series(include_vs=False), dtype=np.float64)
    series = series / np.maximum(n, 1.0)
    t = np.asarray(experiment.t_ms, dtype=np.float64)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    win = max(1, int(round(float(win_ms) / max(dt, 1e-6))))
    if win % 2 == 0:
        win += 1
    i0 = int(np.argmin(np.abs(t - float(t0_ms))))
    change = np.diff(series, axis=0, prepend=series[:1])
    kernel = np.ones(win) / win
    pad = win // 2
    smooth = np.empty_like(change)
    for j in range(change.shape[1]):
        smooth[:, j] = np.convolve(np.pad(change[:, j], pad, mode="edge"), kernel, mode="valid")
    ref = np.cumsum(smooth, axis=0)
    ref = series[i0] + (ref - ref[i0])

    def current_at(t_ms: float) -> np.ndarray:
        return np.array([float(np.interp(t_ms, t, ref[:, j])) for j in range(ref.shape[1])])

    return current_at


def run(config, checkpoint, t_end_ms: float, out_dir: Path, target_A: float = 500.0e3) -> Path:
    """Restart at the checkpoint and step until ``t_end_ms``. Writes ``control.csv``."""
    import pandas as pd
    session = Session()
    session.init(config, target_A=target_A)
    obs = session.restart(checkpoint)
    experiment = session.ctx["experiment"]
    # Open pair: the measured UOUT is not a voltage on a connected supply.
    bias = bias_from_shot(experiment, obs.t_ms)
    bias[2] = 0.0
    pid = FlattopPid(bias, current_reference=_current_program(experiment, obs.t_ms))
    rows = [_row(obs)]
    rows[0]["lam"] = float(session.state.lam)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "control.csv"
    print(f"restart at {obs.t_ms:.1f} ms, Ip={obs.Ip_A/1e3:.2f} kA, "
          f"k_σ={session.k_sigma}, target={target_A/1e3:.0f} kA", flush=True)
    next_report = obs.t_ms + 10.0
    try:
        while obs.t_ms < float(t_end_ms) - 1e-9:
            voltage = pid(obs, session.dt_ms)
            prev_ip, prev_k = obs.Ip_A, obs.kappa
            obs = session.step(voltage)
            # A rescued microstep can converge to a different boundary. Stop rather than follow it.
            if abs(obs.Ip_A - prev_ip) > 0.12 * max(abs(prev_ip), 1.0) or abs(obs.kappa - prev_k) > 0.15:
                raise RuntimeError(
                    f"step at {obs.t_ms:.3f} ms jumped Ip {prev_ip/1e3:.2f}→{obs.Ip_A/1e3:.2f} kA, "
                    f"κ {prev_k:.3f}→{obs.kappa:.3f}"
                )
            row = _row(obs)
            row["lam"] = float(session.state.lam)
            rows.append(row)
            if obs.t_ms + 1e-6 >= next_report or obs.t_ms >= t_end_ms - 1e-9:
                print(f"t={obs.t_ms:.1f} Ip={obs.Ip_A/1e3:.2f} err={obs.ip_error_A/1e3:.2f} kA "
                      f"Rmin={obs.Rmin_m:.3f} Rmax={obs.Rmax_m:.3f} κ={obs.kappa:.3f} "
                      f"λ={session.state.lam:.3f} "
                      f"Vcs={obs.voltage_V[0]:.0f} Ishift={pid.i_shift:.0f} A "
                      f"Vpf9={obs.voltage_V[5]:.0f} V", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)
                while next_report <= obs.t_ms + 1e-6:
                    next_report += 10.0
    finally:
        pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row(obs: Observation) -> dict:
    row = {
        "t_ms": obs.t_ms, "Ip_A": obs.Ip_A, "ip_error_A": obs.ip_error_A,
        "Rmin_m": obs.Rmin_m, "Rmax_m": obs.Rmax_m, "kappa": obs.kappa,
    }
    for name, volts in zip(SUPPLY_NAMES, obs.voltage_V):
        row[f"V_{name}_V"] = float(volts)
    for i, amps in enumerate(obs.I_coil_A):
        row["I_CS_A" if i == 0 else f"I_PF{i}_A"] = float(amps)
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--t-end", type=float, default=1200.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-kA", type=float, default=500.0)
    args = ap.parse_args(argv)
    path = run(args.config, args.checkpoint, args.t_end, Path(args.out), target_A=args.target_kA * 1.0e3)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
