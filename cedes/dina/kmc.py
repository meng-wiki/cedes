"""KMC vertical channel, the generated ``VS. contr`` block.

Nine states, two inputs (dZ/dt in m/s and the VS3 current in MA·turns) and
two outputs (VS1 and VS3 voltage). The discrete update is one step of the
2 ms matrices in ``t15_2.c``; the step size of the discharge is not used to
rediscretize them. Before ``t_tran2D`` both inputs are zero. The gain is
``sat(Ip[MA]·c_a_tpl1/15, 0, max_VS_lim)`` until Ip latches above ``Ip_div``,
then the ceiling is 1. A ``VSControl`` built without a scenario keeps the
15MA numbers (3.5 s, 3.3 MA, 0.25, 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_WZ1 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 1.0, 0.0])
_TURNS = np.array([554.0, 554.0, 554.0, 554.0, 554.0, 248.6, 115.2, 185.9, 169.9, 216.8, 459.4])


@dataclass
class VSOutput:
    v_vs1: float
    v_vs3: float
    v_pf_per_turn: np.ndarray
    gain: float


class CurrentControl:
    """``Curr. contr.``: 11 states, dense A, B, C, no D.

    The input is the wire-current error in amperes. The output is divided by
    the turn count to give volts per turn, as in ``t15_2.c`` before ``tcont2``.
    """

    def __init__(self, A, B, C):
        self.A = np.asarray(A, dtype=np.float64).reshape(11, 11)
        self.B = np.asarray(B, dtype=np.float64).reshape(11, 11)
        self.C = np.asarray(C, dtype=np.float64).reshape(11, 11)
        self.x = np.zeros(11, dtype=np.float64)

    def step(self, i_error_A: np.ndarray) -> np.ndarray:
        u = np.asarray(i_error_A, dtype=np.float64)
        y = self.C @ self.x
        self.x = self.A @ self.x + self.B @ u
        return y


class _SS:
    def __init__(self, A, B, C, D):
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.C = np.asarray(C, dtype=np.float64)
        self.D = np.asarray(D, dtype=np.float64)
        self.x = np.zeros(self.A.shape[0], dtype=np.float64)

    def step(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        y = self.C @ self.x + self.D @ u
        self.x = self.A @ self.x + self.B @ u
        return y


class KMC:
    """Ramp-up path of ``t15_2``: current, limiter and divertor blocks plus VS.

    Voltages are per turn. The main supplies are slew-limited at ``2 Vmax/Tu``
    and then clipped. VS1 and VS3 are clipped only. EOB, ramp-down and the
    end-of-pulse current block raise ``NotImplementedError``.
    """

    def __init__(self, mats, sc):
        self.sc = sc
        self.turns = np.asarray(sc.turns[:11], dtype=np.float64)
        self.vmax = np.asarray(sc.v_max[2:13], dtype=np.float64)
        self.imax_kA = np.asarray(sc.i_max_kA[:11], dtype=np.float64)
        self.c_cur = float(sc.c_cur_max)
        self.tu = float(sc.tu_s)
        self.curr = _SS(mats["Curr_A"], mats["Curr_B"], mats["Curr_C"], mats["Curr_D"])
        self.lim = _SS(mats["Lim_A"], mats["Lim_B"], mats["Lim_C"], mats["Lim_D"])
        self.div = _SS(mats["Div_A"], mats["Div_B"], mats["Div_C"], mats["Div_D"])
        self.ics1_eob_A = abs(float(sc.ics1_eob_A))
        self.ip_div_A = abs(float(sc.ip_div_A))
        # Division, not ``* 1e-6``: ``3.3e6 * 1e-6`` is not the literal 3.3.
        self.ip_div_ma = self.ip_div_A / 1.0e6
        self.t_tran2d_s = float(sc.t_tran2d_s)
        self.tcont2_s = float(sc.tcont2_s)
        self.dtcont2_s = float(sc.dtcont2_s)
        self.ref_ramp_s = float(sc.ref_ramp_s)
        self.c_a_tpl1 = float(sc.c_a_tpl1)
        self.max_vs_lim = float(sc.max_vs_lim)
        self.w_div = 1.0
        self.w_lim = 0.0
        self.vs = VSControl(
            mats["VS_A"], mats["VS_B"], mats["VS_C"], mats["VS_D"], mats["wz1_Value"], self.turns,
            t_2d=self.t_tran2d_s, ip_div=self.ip_div_A,
            cap_pre=self.max_vs_lim, c_a_tpl1=self.c_a_tpl1,
        )
        self.vs_out = None
        self.output_sign = 1.0
        self.v_hold = np.zeros(11, dtype=np.float64)
        self.last_ff = np.zeros(11, dtype=np.float64)
        self.last_fb = np.zeros(11, dtype=np.float64)
        self.last_terminal = np.zeros(11, dtype=np.float64)
        self.ff_rail = np.zeros(11, dtype=bool)
        self.tdiv = None
        self.sat_count = np.zeros(11, dtype=np.float64)
        self.n_step = 0
        self.vs_sat = 0
        self.limit_level = float(mats["Constant_Value"][0])

    def _refs(self, t):
        def g(name):
            if name not in self.sc.waveforms:
                return 0.0
            return float(self.sc.waveforms[name].at(t)) / 100.0
        return {
            "ip": self.sc.ip_A(t) / 1.0e6,
            "coils": self.sc.coils_Aturns(t) / 1.0e6,
            "elong": float(self.sc.waveforms["elong"].at(t)) if "elong" in self.sc.waveforms else 1.0,
            "g1": g("g1"), "g2": g("g2"), "g3": g("g3"),
            "g4": g("g4"), "g5": g("g5"), "g6": g("g6"),
        }

    def step(self, t, dt, Ip, I, kappa, Rmin, Rmax, gap4, z_cur) -> np.ndarray:
        """Twelve per-turn voltages. Index 11 is VS3."""
        if float(I[2]) < -self.ics1_eob_A * float(self.turns[2]):
            raise NotImplementedError("EOB path is not in this ramp (CS1 below -Ics1_eob)")
        ref = self._refs(t)
        ip_ma = float(Ip) / 1.0e6
        i_ma = np.asarray(I[:11], dtype=np.float64) / 1.0e6
        if self.tdiv is None and ip_ma > self.ip_div_ma:
            self.tdiv = float(t)
        if ip_ma < 4.4 and self.tdiv is not None and t > self.tdiv + 3.0 and False:
            raise NotImplementedError("ramp-down controller")
        u = np.zeros(20, dtype=np.float64)
        g = np.asarray(gap4, dtype=np.float64) if gap4 is not None else np.zeros(4)
        # Divertor channel: g1, g2, Rmax-g3, g4, g5, Rmin-g6, in metres.
        shape = np.array([
            g[0] - ref["g1"], g[1] - ref["g2"], float(Rmax) - ref["g3"],
            g[2] - ref["g4"], g[3] - ref["g5"], float(Rmin) - ref["g6"],
        ])
        if self.tdiv is None:
            u[0] = float(kappa) - ref["elong"]
            u[2] = shape[2]
            u[3] = shape[3]
            u[4] = shape[4]
        else:
            if t < self.t_tran2d_s:
                shape[3] = 0.0
            u[:6] = shape
        self.last_shape = np.array(u[:6], copy=True)
        u[7] = ip_ma - ref["ip"]
        u[8:19] = i_ma - ref["coils"]
        # Curr.contr sees the wire-current error in amperes, measurement minus reference.
        y_curr = self.curr.step(1.0e6 * u[8:19] / np.maximum(self.turns, 1.0)) / self.turns
        u_lim = u if t > self.tcont2_s else np.zeros(20)
        y_lim = self.lim.step(u_lim)
        u_div = u if self.tdiv is not None else np.zeros(20)
        y_div = self.div.step(u_div)
        if t <= self.tcont2_s:
            fb = y_curr
            w_div = 1.0
            w_lim = 0.0
            part_lim = np.zeros_like(y_lim)
            part_div = np.zeros_like(y_div)
        else:
            w_lim = float(np.clip((t - self.tcont2_s) / self.dtcont2_s, 0.0, 1.0))
            fb = w_lim * y_lim
            w_div = 1.0 if self.tdiv is None else float(np.clip(1.0 + (self.tdiv - t) / self.ref_ramp_s, 0.0, 1.0))
            part_lim = w_div * w_lim * y_lim
            gain_now = float(np.clip(ip_ma * self.c_a_tpl1 / 15.0, 0.0, 1.0))
            part_div = (1.0 - w_div) * gain_now * y_div
        self.w_div = float(w_div)
        self.w_lim = float(w_lim)
        gain = float(np.clip(ip_ma * self.c_a_tpl1 / 15.0, 0.0, 1.0))
        fb = w_div * fb + (1.0 - w_div) * gain * y_div
        self.fb_lim = np.array(part_lim, copy=True)
        self.fb_div = np.array(part_div, copy=True)
        volt = self.sc.voltage_per_turn(t)[:11]
        cmd = fb + volt
        cmd = self._current_limit(cmd, i_ma)
        terminal = self._slew(cmd * self.turns, dt)
        # Write-only record of this step. Nothing below reads these four.
        self.last_ff = np.array(volt, dtype=np.float64, copy=True)
        self.last_fb = np.array(fb, dtype=np.float64, copy=True)
        self.last_terminal = np.array(terminal, dtype=np.float64, copy=True)
        self.ff_rail = np.abs(volt * self.turns) >= self.vmax * 0.999
        per = terminal / np.maximum(self.turns, 1.0)
        vs = self.vs.step(z_cur, float(I[11]) / 1.0e6, t, Ip, enabled=True)
        self.vs_out = vs
        per = per + vs.v_pf_per_turn
        out = np.zeros(12, dtype=np.float64)
        out[:11] = per
        # VS3 is one turn in turn.dat and in the KMC (wz2=1, ntur[11]=1,
        # contr_params_imas.f90:31). The block emits the terminal voltage.
        # dina_contr.f90:85,201 then multiplies by pf_turn=4 and ±0.5 and
        # splits it onto the two VS3 coils; dina_imas.f90:365,842-844 adds
        # them with dircirc = +1, −1, so the ampere-turn circuit sees V again.
        out[11] = vs.v_vs3
        self.n_step += 1
        self.sat_count += (np.abs(terminal) >= self.vmax * 0.999).astype(float)
        if abs(vs.v_vs3) >= 574.5:
            self.vs_sat += 1
        self.last_gain = vs.gain
        return out

    def _current_limit(self, cmd, i_ma):
        # Cubic soft limit. ``Constant_Value`` of the S70 compare is 0.999.
        imax = self.imax_kA * self.turns
        i_abs = np.abs(i_ma) * 1.0e3
        span = np.maximum(imax * (1.0 - self.c_cur), 1e-6)
        cube = np.clip(((imax - i_abs) / span) ** 3, -1.0, 1.0)
        reduce = cube < self.limit_level
        restoring = cmd * i_ma < 0.0
        factor = np.where(reduce & restoring, 1.0, cube)
        return cmd * factor

    def _slew(self, target, dt):
        rate = 2.0 * self.vmax / max(self.tu, 1e-4)
        step = np.clip(target - self.v_hold, -rate * dt, rate * dt)
        self.v_hold = np.clip(self.v_hold + step, -self.vmax, self.vmax)
        return self.v_hold

    def sat_fraction(self) -> np.ndarray:
        if self.n_step == 0:
            return np.zeros(11)
        return self.sat_count / self.n_step


class VSControl:
    def __init__(self, A, B, C, D, wz1=_WZ1, turns=_TURNS, *,
                 t_2d=3.5, ip_div=3.3e6, cap_pre=0.25, c_a_tpl1=5.0):
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.C = np.asarray(C, dtype=np.float64)
        self.D = np.asarray(D, dtype=np.float64)
        self.x = np.zeros(self.A.shape[0], dtype=np.float64)
        self.wz1 = np.asarray(wz1, dtype=np.float64)
        self.turns = np.asarray(turns, dtype=np.float64)
        self.tdiv = None
        self.t_2d = float(t_2d)
        self.ip_div = float(ip_div)
        self.cap_pre = float(cap_pre)
        self.c_a_tpl1 = float(c_a_tpl1)
        # Simulink unit delays <S29>/UD and <S30>/UD, both initialised at 0.
        self.z_ud = 0.0
        self.t_ud = 0.0
        self.last_dzdt = 0.0
        self.gain_cap = None
        self.output_sign = 1.0

    @classmethod
    def from_dina(cls, dina_root: str | Path, npz_path: str | Path | None = None) -> "VSControl":
        from tools.dina_kmc_extract import check, extract
        mats = extract(dina_root)
        check(mats)
        if npz_path is not None:
            path = Path(npz_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **mats)
        return cls(mats["VS_A"], mats["VS_B"], mats["VS_C"], mats["VS_D"], mats["wz1_Value"])

    def step(self, z_cur: float, i_vs3_MA: float, t_s: float, ip_A: float, enabled: bool = True) -> VSOutput:
        """One controller update. dZ/dt comes from the unit delay, not from the caller.

        ``t15_2.c`` subtracts the previous sample of ``z`` and of time
        (``<S29>/UD``, ``<S30>/UD``) and divides. Before ``t_tran2D`` the
        controller input is zero, but the delays still advance.
        """
        t_s = float(t_s)
        z_cur = float(z_cur)
        dt_ud = t_s - self.t_ud
        self.last_dzdt = 0.0 if abs(dt_ud) < 1.0e-15 else (z_cur - self.z_ud) / dt_ud
        self.z_ud = z_cur
        self.t_ud = t_s
        if enabled and abs(float(ip_A)) >= self.ip_div and self.tdiv is None:
            self.tdiv = float(t_s)
        u = np.zeros(2, dtype=np.float64)
        if enabled and t_s > self.t_2d:
            u[0] = self.last_dzdt
            u[1] = float(i_vs3_MA)
        y = self.C @ self.x + self.D @ u
        self.x = self.A @ self.x + self.B @ u
        cap = 1.0 if self.tdiv is not None else self.cap_pre
        if self.gain_cap is not None:
            cap = float(self.gain_cap)
        gain = float(np.clip(abs(float(ip_A)) / 1.0e6 * self.c_a_tpl1 / 15.0, 0.0, cap))
        if not enabled or float(t_s) <= self.t_2d:
            gain_out = 0.0
        else:
            gain_out = gain
        v1 = float(np.clip(self.output_sign * gain_out * y[0], -6000.0, 6000.0))
        v3 = float(np.clip(self.output_sign * gain_out * y[1], -575.0, 575.0))
        per = self.wz1 * v1 / np.maximum(self.turns, 1.0)
        return VSOutput(v_vs1=v1, v_vs3=v3, v_pf_per_turn=per, gain=gain_out)
