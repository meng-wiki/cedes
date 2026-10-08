"""Anderson acceleration of a fixed-point map x = G(x).

The update follows Walker and Ni, SIAM J. Numer. Anal. 49 (2011) 1715: with
residual f = G(x) - x and the last m differences ΔF, ΔG,

    γ = argmin ||f - ΔF γ||,   x⁺ = G(x) - ΔG γ - (1 - β)(f - ΔF γ).

β = 1 is the undamped form. The history is dropped when the residual grows
by more than ``restart_growth`` over the best seen, or when the least-squares
problem becomes ill-conditioned.
"""

from __future__ import annotations

import numpy as np


class Anderson:
    def __init__(self, m: int = 4, beta: float = 1.0, restart_growth: float = 4.0, cond_max: float = 1e10):
        self.m = int(m)
        self.beta = float(beta)
        self.restart_growth = float(restart_growth)
        self.cond_max = float(cond_max)
        self.reset()
        self.best = np.inf
        self.n_restart = 0

    def reset(self) -> None:
        self.dF: list[np.ndarray] = []
        self.dG: list[np.ndarray] = []
        self.f_prev = None
        self.g_prev = None

    def step(self, x, gx) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        gx = np.asarray(gx, dtype=np.float64)
        f = gx - x
        nf = float(np.linalg.norm(f))
        if nf > self.restart_growth * self.best:
            self.reset()
            self.n_restart += 1
        self.best = min(self.best, nf)
        if self.f_prev is not None:
            self.dF.append(f - self.f_prev)
            self.dG.append(gx - self.g_prev)
            if len(self.dF) > self.m:
                self.dF.pop(0)
                self.dG.pop(0)
        self.f_prev, self.g_prev = f, gx
        if self.m <= 0 or not self.dF:
            return x + self.beta * f
        F = np.stack(self.dF, axis=1)
        G = np.stack(self.dG, axis=1)
        sv = np.linalg.svd(F, compute_uv=False)
        if sv[-1] <= 0.0 or sv[0] / sv[-1] > self.cond_max:
            # Keep only the newest difference.
            self.dF, self.dG = self.dF[-1:], self.dG[-1:]
            F, G = F[:, -1:], G[:, -1:]
        gamma, *_ = np.linalg.lstsq(F, f, rcond=None)
        return gx - G @ gamma - (1.0 - self.beta) * (f - F @ gamma)
