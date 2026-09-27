"""Lackner DST-I factorisation of the discrete Grad–Shafranov operator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cedes.constants import MU0


def _dst_matrix(n: int) -> np.ndarray:
    j = np.arange(1, n + 1, dtype=np.float64)
    k = j[:, None]
    return np.sqrt(2.0 / (n + 1)) * np.sin(k * j[None, :] * np.pi / (n + 1))


def _register(cls):
    try:
        from jax.tree_util import register_dataclass
        return register_dataclass(cls)
    except Exception:
        return cls


@_register
@dataclass(frozen=True)
class PoissonSolver:
    """Invert Δ* with a homogeneous Dirichlet correction on a fixed grid.

    The Z direction is diagonalised by a DST-I. Each modal R-operator is a
    tridiagonal matrix whose inverse is stored densely.
    """

    Q: np.ndarray
    Tinv: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    R_in: np.ndarray
    c: float
    dR: float
    dZ: float
    nR: int = field(default=0, metadata={"static": True})
    nZ: int = field(default=0, metadata={"static": True})

    @classmethod
    def build(cls, R: np.ndarray, Z: np.ndarray) -> "PoissonSolver":
        R = np.asarray(R, dtype=np.float64)
        Z = np.asarray(Z, dtype=np.float64)
        nR, nZ = int(R.size), int(Z.size)
        dR = float(R[1] - R[0])
        dZ = float(Z[1] - Z[0])
        R_in = R[1:-1]
        nRi, nZi = nR - 2, nZ - 2
        c = (dR / dZ) ** 2
        alpha = 1.0 + dR / (2.0 * R_in)
        beta = 1.0 - dR / (2.0 * R_in)
        Q = _dst_matrix(nZi)
        lam = 2.0 - 2.0 * np.cos(np.arange(1, nZi + 1) * np.pi / (nZi + 1))
        Tinv = np.zeros((nZi, nRi, nRi), dtype=np.float64)
        for k in range(nZi):
            T = np.zeros((nRi, nRi), dtype=np.float64)
            np.fill_diagonal(T, -(2.0 + c * lam[k]))
            if nRi > 1:
                T[np.arange(1, nRi), np.arange(0, nRi - 1)] = alpha[1:]
                T[np.arange(0, nRi - 1), np.arange(1, nRi)] = beta[:-1]
            Tinv[k] = np.linalg.inv(T)
        return cls(
            Q=Q, Tinv=Tinv, alpha=alpha, beta=beta, R_in=R_in,
            c=c, dR=dR, dZ=dZ, nR=nR, nZ=nZ,
        )

    def rhs_from_current(self, j_phi_int):
        """Right-hand side -dR² μ0 R j_φ on the interior nodes."""
        import jax.numpy as jnp
        return -self.dR ** 2 * MU0 * jnp.asarray(self.R_in)[:, None] * jnp.asarray(j_phi_int)

    def solve_dirichlet(self, b_int, psi_edges):
        """Interior solution of the discrete operator given boundary values."""
        import jax.numpy as jnp
        b = jnp.asarray(b_int)
        edges = jnp.asarray(psi_edges)
        alpha = jnp.asarray(self.alpha)
        beta = jnp.asarray(self.beta)
        b = b.at[0, :].add(-alpha[0] * edges[0, 1:-1])
        b = b.at[-1, :].add(-beta[-1] * edges[-1, 1:-1])
        b = b.at[:, 0].add(-self.c * edges[1:-1, 0])
        b = b.at[:, -1].add(-self.c * edges[1:-1, -1])
        Q = jnp.asarray(self.Q)
        Tinv = jnp.asarray(self.Tinv)
        bhat = b @ Q
        psihat = jnp.einsum("kab,bk->ak", Tinv, bhat)
        return psihat @ Q

    def assemble(self, psi_int, psi_edges):
        import jax.numpy as jnp
        return jnp.asarray(psi_edges).at[1:-1, 1:-1].set(psi_int)

    def apply(self, psi):
        """Discrete Δ* on interior nodes, divided by dR² so the result is Δ*ψ."""
        import jax.numpy as jnp
        psi = jnp.asarray(psi)
        a = jnp.asarray(self.alpha)
        b = jnp.asarray(self.beta)
        i = slice(1, -1)
        term = (
            a[:, None] * psi[:-2, i]
            + b[:, None] * psi[2:, i]
            - 2.0 * (1.0 + self.c) * psi[i, i]
            + self.c * (psi[i, 2:] + psi[i, :-2])
        )
        return term / self.dR ** 2
