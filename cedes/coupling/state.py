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
    # Inner-gap coil bias. Defaults leave an old checkpoint unchanged: b = 0, no bias vector.
    gap_b: float = 0.0
    gap_e: float = 0.0
    gap_in: float = float("nan")
    gap_frozen: float = 0.0
    gap_bias: np.ndarray | None = None
    gap_hist: np.ndarray | None = None
    # After a contact remap, keep that contact until this time unless g_in drops below the threshold.
    contact_hold_until_ms: float = float("nan")
    contact_hold_gap: float = float("nan")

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
            gap_b=self.gap_b, gap_e=self.gap_e, gap_in=self.gap_in, gap_frozen=self.gap_frozen,
            contact_hold_until_ms=self.contact_hold_until_ms,
            contact_hold_gap=self.contact_hold_gap,
            **({} if self.ff_ck is None else {"ff_ck": np.asarray(self.ff_ck)}),
            **({} if self.gap_bias is None else {"gap_bias": np.asarray(self.gap_bias)}),
            **({} if self.gap_hist is None else {"gap_hist": np.asarray(self.gap_hist)}),
            **({} if self.x_prev is None else {"x_prev": self.x_prev}),
            **({} if self.ff_fp is None else {"ff_fp": self.ff_fp}),
            **({} if self.te_shape is None else {"te_shape": self.te_shape}),
            **({} if self.ne_shape is None else {"ne_shape": self.ne_shape}),
            **({} if self.lim_ok is None else {"lim_ok": np.asarray(self.lim_ok)}),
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
            gap_b=float(z["gap_b"]) if "gap_b" in z.files else 0.0,
            gap_e=float(z["gap_e"]) if "gap_e" in z.files else 0.0,
            gap_in=float(z["gap_in"]) if "gap_in" in z.files else float("nan"),
            gap_frozen=float(z["gap_frozen"]) if "gap_frozen" in z.files else 0.0,
            gap_bias=np.asarray(z["gap_bias"]) if "gap_bias" in z.files else None,
            gap_hist=np.asarray(z["gap_hist"]) if "gap_hist" in z.files else None,
            contact_hold_until_ms=(float(z["contact_hold_until_ms"])
                                   if "contact_hold_until_ms" in z.files else float("nan")),
            contact_hold_gap=(float(z["contact_hold_gap"])
                              if "contact_hold_gap" in z.files else float("nan")),
        )
