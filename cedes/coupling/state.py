"""Discharge state and the npz checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cedes import __version__
from cedes.control.vs_pid import PidState


@dataclass
class State:
    t_ms: float
    psi_pl: np.ndarray
    psi_pl_prev: np.ndarray
    I_e: np.ndarray
    Iy: np.ndarray
    Iy_prev: np.ndarray
    lam: float
    u: np.ndarray
    Phi_b: float
    s_ff: np.ndarray
    ffprime: np.ndarray
    s_ck: np.ndarray
    pprime_ck: np.ndarray
    pid: PidState
    alpha_te: float
    beta_te: float
    te0: float
    ne0: float
    r0: float
    t0_ms: float
    R_A: float
    Z_A: float
    psi_A: float
    psi_B: float
    sign_ip: float
    F_edge: float
    ip: float = 0.0
    yaml_text: str = ""
    table_hash: str = ""
    te_shape: np.ndarray | None = None
    ne_shape: np.ndarray | None = None
    fit_x: float = float("nan")
    fit_err: float = 0.0
    rho_mix: float = 0.0
    # Previous committed step map variables, for the time extrapolation of the outer iteration.
    x_prev: np.ndarray | None = None
    dt_prev: float = 1.0
    # FF' of the outer fixed point before the sawtooth clamp, on a uniform s mesh.
    # The next step's outer iteration converges back to it, so it starts there.
    ff_fp: np.ndarray | None = None
    # Gauge offset of the current-diffusion edge value, u_b − (−σ ψ_B). Kept after the
    # ramp-up Ip boundary closes so the plasma current does not jump at the window edge.
    ip_bc_delta: float = 0.0
    # Limiter sample (logsumexp weight) of the last accepted equilibrium, and the
    # ray-monotonic set that produced it. −1 until the first accepted step.
    lim_idx: int = -1
    lim_ok: np.ndarray | None = None
    # No sawtooth crash is tested while the time is below this (physical ms).
    saw_until_ms: float = -1.0
    # First current-quench time [ms]. NaN until the shot trace or the live gap sets it.
    t_cq_ms: float = float("nan")
    # Which ip_fit scalar ``fit_x`` belongs to. Empty until the first fitted step.
    # Old checkpoints have no key and are loaded as ``sigma_corr``.
    fit_scalar: str = ""
    # C0 FF' (already × λ) on the fixed s mesh, and the handover time. Absent on
    # old checkpoints, which then take the current-diffusion FF' at once.
    ff_ck: np.ndarray | None = None
    t_handover_ms: float = float("nan")
    # Handover tracking filter of the Ip target [A] and its rate [A/ms]. NaN when off or settled.
    ip_tgt: float = float("nan")
    ip_tgt_dot: float = float("nan")
    # Evolved temperature. Absent on prescribed runs and on checkpoints written before it.
    te: np.ndarray | None = None
    ti: np.ndarray | None = None
    ne_c: np.ndarray | None = None
    V_half_c: np.ndarray | None = None
    chi_amp: float = float("nan")
    t_temp_on_ms: float = float("nan")
    temp_init: str = ""
    # ITER programmed density and the L/H flag. Absent on an EXL-50U run.
    n_d: np.ndarray | None = None
    n_t: np.ndarray | None = None
    n_alpha: np.ndarray | None = None
    h_mode: int = 0
    t_lh_ms: float = float("nan")
    iter_phase: str = ""
    # Phase-C zero-dimensional volume averages [eV, eV, m^-3]. NaN outside that path.
    zd_te: float = float("nan")
    zd_ti: float = float("nan")
    zd_ne: float = float("nan")
    zd_zeff: float = float("nan")

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "state.npz"
        pid = self.pid.as_array()
        np.savez(
            path,
            t_ms=self.t_ms, psi_pl=self.psi_pl, psi_pl_prev=self.psi_pl_prev,
            I_e=self.I_e, Iy=self.Iy, Iy_prev=self.Iy_prev, lam=self.lam,
            u=self.u, Phi_b=self.Phi_b, s_ff=self.s_ff, ffprime=self.ffprime,
            s_ck=self.s_ck, pprime_ck=self.pprime_ck, pid=pid,
            alpha_te=self.alpha_te, beta_te=self.beta_te, te0=self.te0, ne0=self.ne0,
            r0=self.r0, t0_ms=self.t0_ms, R_A=self.R_A, Z_A=self.Z_A,
            psi_A=self.psi_A, psi_B=self.psi_B, sign_ip=self.sign_ip, F_edge=self.F_edge,
            ip=self.ip,
            yaml_text=np.array(self.yaml_text), table_hash=np.array(self.table_hash),
            version=np.array(__version__),
            fit_x=self.fit_x, fit_err=self.fit_err, rho_mix=self.rho_mix, dt_prev=self.dt_prev,
            ip_bc_delta=self.ip_bc_delta, lim_idx=int(self.lim_idx),             saw_until_ms=self.saw_until_ms,
            t_cq_ms=self.t_cq_ms,
            fit_scalar=np.array(self.fit_scalar),
            t_handover_ms=self.t_handover_ms,
            ip_tgt=self.ip_tgt, ip_tgt_dot=self.ip_tgt_dot,
            **({} if self.ff_ck is None else {"ff_ck": np.asarray(self.ff_ck)}),
            **({} if self.x_prev is None else {"x_prev": self.x_prev}),
            **({} if self.ff_fp is None else {"ff_fp": self.ff_fp}),
            **({} if self.te_shape is None else {"te_shape": self.te_shape}),
            **({} if self.ne_shape is None else {"ne_shape": self.ne_shape}),
            **({} if self.lim_ok is None else {"lim_ok": np.asarray(self.lim_ok)}),
            **({} if self.te is None else {"te": np.asarray(self.te)}),
            **({} if self.ti is None else {"ti": np.asarray(self.ti)}),
            **({} if self.ne_c is None else {"ne_c": np.asarray(self.ne_c)}),
            **({} if self.V_half_c is None else {"V_half_c": np.asarray(self.V_half_c)}),
            **({} if not np.isfinite(self.chi_amp) else {"chi_amp": self.chi_amp}),
            **({} if not np.isfinite(self.t_temp_on_ms) else {"t_temp_on_ms": self.t_temp_on_ms}),
            **({} if not self.temp_init else {"temp_init": np.array(self.temp_init)}),
            **({} if self.n_d is None else {"n_d": np.asarray(self.n_d)}),
            **({} if self.n_t is None else {"n_t": np.asarray(self.n_t)}),
            **({} if self.n_alpha is None else {"n_alpha": np.asarray(self.n_alpha)}),
            **({} if not self.h_mode else {"h_mode": int(self.h_mode)}),
            **({} if not np.isfinite(self.t_lh_ms) else {"t_lh_ms": self.t_lh_ms}),
            **({} if not self.iter_phase else {"iter_phase": np.array(self.iter_phase)}),
            **({"zd_te": float(self.zd_te), "zd_ti": float(self.zd_ti), "zd_ne": float(self.zd_ne),
                "zd_zeff": float(self.zd_zeff)}
               if (np.isfinite(self.zd_te) or np.isfinite(self.zd_ti) or np.isfinite(self.zd_ne)
                   or np.isfinite(self.zd_zeff)) else {}),
        )
        return path

    @classmethod
    def load(cls, directory: Path) -> "State":
        path = Path(directory)
        if path.is_dir():
            path = path / "state.npz"
        z = np.load(path, allow_pickle=False)
        return cls(
            t_ms=float(z["t_ms"]), psi_pl=z["psi_pl"], psi_pl_prev=z["psi_pl_prev"],
            I_e=z["I_e"], Iy=z["Iy"], Iy_prev=z["Iy_prev"], lam=float(z["lam"]),
            u=z["u"], Phi_b=float(z["Phi_b"]), s_ff=z["s_ff"], ffprime=z["ffprime"],
            s_ck=z["s_ck"], pprime_ck=z["pprime_ck"], pid=PidState.from_array(z["pid"]),
            alpha_te=float(z["alpha_te"]), beta_te=float(z["beta_te"]),
            te0=float(z["te0"]), ne0=float(z["ne0"]), r0=float(z["r0"]),
            t0_ms=float(z["t0_ms"]), R_A=float(z["R_A"]), Z_A=float(z["Z_A"]),
            psi_A=float(z["psi_A"]), psi_B=float(z["psi_B"]),
            sign_ip=float(z["sign_ip"]), F_edge=float(z["F_edge"]),
            ip=float(z["ip"]) if "ip" in z.files else 0.0,
            yaml_text=str(z["yaml_text"]), table_hash=str(z["table_hash"]),
            te_shape=z["te_shape"] if "te_shape" in z.files else None,
            ne_shape=z["ne_shape"] if "ne_shape" in z.files else None,
            fit_x=float(z["fit_x"]) if "fit_x" in z.files else float("nan"),
            fit_err=float(z["fit_err"]) if "fit_err" in z.files else 0.0,
            rho_mix=float(z["rho_mix"]) if "rho_mix" in z.files else 0.0,
            x_prev=z["x_prev"] if "x_prev" in z.files else None,
            dt_prev=float(z["dt_prev"]) if "dt_prev" in z.files else 1.0,
            ff_fp=z["ff_fp"] if "ff_fp" in z.files else None,
            ip_bc_delta=float(z["ip_bc_delta"]) if "ip_bc_delta" in z.files else 0.0,
            lim_idx=int(z["lim_idx"]) if "lim_idx" in z.files else -1,
            lim_ok=np.asarray(z["lim_ok"]) if "lim_ok" in z.files else None,
            saw_until_ms=float(z["saw_until_ms"]) if "saw_until_ms" in z.files else -1.0,
            t_cq_ms=float(z["t_cq_ms"]) if "t_cq_ms" in z.files else float("nan"),
            fit_scalar=str(z["fit_scalar"]) if "fit_scalar" in z.files else "sigma_corr",
            ff_ck=np.asarray(z["ff_ck"]) if "ff_ck" in z.files else None,
            t_handover_ms=float(z["t_handover_ms"]) if "t_handover_ms" in z.files else float("nan"),
            ip_tgt=float(z["ip_tgt"]) if "ip_tgt" in z.files else float("nan"),
            ip_tgt_dot=float(z["ip_tgt_dot"]) if "ip_tgt_dot" in z.files else float("nan"),
            te=np.asarray(z["te"]) if "te" in z.files else None,
            ti=np.asarray(z["ti"]) if "ti" in z.files else None,
            ne_c=np.asarray(z["ne_c"]) if "ne_c" in z.files else None,
            V_half_c=np.asarray(z["V_half_c"]) if "V_half_c" in z.files else None,
            chi_amp=float(z["chi_amp"]) if "chi_amp" in z.files else float("nan"),
            t_temp_on_ms=float(z["t_temp_on_ms"]) if "t_temp_on_ms" in z.files else float("nan"),
            temp_init=str(z["temp_init"]) if "temp_init" in z.files else "",
            n_d=np.asarray(z["n_d"]) if "n_d" in z.files else None,
            n_t=np.asarray(z["n_t"]) if "n_t" in z.files else None,
            n_alpha=np.asarray(z["n_alpha"]) if "n_alpha" in z.files else None,
            h_mode=int(z["h_mode"]) if "h_mode" in z.files else 0,
            t_lh_ms=float(z["t_lh_ms"]) if "t_lh_ms" in z.files else float("nan"),
            iter_phase=str(z["iter_phase"]) if "iter_phase" in z.files else "",
            zd_te=float(z["zd_te"]) if "zd_te" in z.files else float("nan"),
            zd_ti=float(z["zd_ti"]) if "zd_ti" in z.files else float("nan"),
            zd_ne=float(z["zd_ne"]) if "zd_ne" in z.files else float("nan"),
            zd_zeff=float(z["zd_zeff"]) if "zd_zeff" in z.files else float("nan"),
        )
