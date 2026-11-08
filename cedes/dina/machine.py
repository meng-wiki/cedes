"""Conductor inductance and the ψ response on the ITER grid.

Currents of the twelve active circuits are ampere-turns. Each coil block in
``tokamak_config.dat`` has ``turns_signed`` ±1, so those weights already sum to
one ampere-turn per block. Passive currents are amperes. ``M`` and ``G`` use
ψ = R A_φ (Wb/rad) for ``G`` and flux linkage in weber for ``M``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from cedes.constants import MU0, TWOPI
from cedes.io.adapters.tokamak_config import load_machine
from cedes.machine.greens import greens_psi, self_inductance
from cedes.machine.tables import _conductors

_CACHE = "em-iter-v1"


@dataclass
class EMModel:
    R: np.ndarray
    Z: np.ndarray
    dR: float
    dZ: float
    RR: np.ndarray
    ZZ: np.ndarray
    inside: np.ndarray
    limiter_R: np.ndarray
    limiter_Z: np.ndarray
    M: np.ndarray
    R_pass: np.ndarray
    G: np.ndarray
    n_active: int
    turns: np.ndarray
    weights: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    lu: object
    ii: np.ndarray
    jj: np.ndarray
    k_of: np.ndarray
    bnd_i: np.ndarray
    bnd_j: np.ndarray
    G_b: np.ndarray
    B_bnd: object

    @property
    def n_cond(self) -> int:
        return int(self.M.shape[0])

    @property
    def nR(self) -> int:
        return int(self.R.size)

    @property
    def nZ(self) -> int:
        return int(self.Z.size)


def _limiter_mask(RR, ZZ, lim_R, lim_Z) -> np.ndarray:
    from matplotlib.path import Path as MplPath
    poly = MplPath(np.column_stack([lim_R, lim_Z]))
    pts = np.column_stack([RR.ravel(), ZZ.ravel()])
    return poly.contains_points(pts, radius=1e-6).reshape(RR.shape)


def _pair_mutual(Ra, Za, wa, Rb, Zb, wb, dRa, dZa) -> float:
    G = greens_psi(Ra[:, None], Za[:, None], Rb[None, :], Zb[None, :])
    return float(TWOPI * np.sum((wa[:, None] * wb[None, :]) * G))


def _self_mutual(R, Z, w, dR, dZ) -> float:
    G = greens_psi(R[:, None], Z[:, None], R[None, :], Z[None, :])
    G = np.array(G, copy=True)
    np.fill_diagonal(G, 0.0)
    diag = float(np.sum(w * w * self_inductance(R, dR, dZ)))
    return diag + float(TWOPI * np.sum((w[:, None] * w[None, :]) * G))


def _response(R, Z, w, Rg, Zg) -> np.ndarray:
    """ψ on the grid for a unit conductor current."""
    acc = np.zeros(Rg.size, dtype=np.float64)
    step = 64
    for s in range(0, R.size, step):
        e = min(s + step, R.size)
        G = greens_psi(Rg[None, :], Zg[None, :], R[s:e, None], Z[s:e, None])
        acc += w[s:e] @ G
    return acc


def _gs_operator(R, Z, dR, dZ):
    """Factor R ∂_R((1/R)∂_R ψ) + ∂_ZZ ψ on the interior, Dirichlet boundary."""
    nR, nZ = R.size, Z.size
    ii, jj = np.meshgrid(np.arange(1, nR - 1), np.arange(1, nZ - 1), indexing="ij")
    ii = ii.ravel()
    jj = jj.ravel()
    n_int = ii.size
    k_of = -np.ones((nR, nZ), dtype=np.int32)
    k_of[ii, jj] = np.arange(n_int, dtype=np.int32)
    rows, cols, data = [], [], []
    inv_dR2 = 1.0 / dR ** 2
    inv_dZ2 = 1.0 / dZ ** 2
    for k in range(n_int):
        i = int(ii[k])
        j = int(jj[k])
        Ri = float(R[i])
        Rm = 0.5 * (R[i] + R[i - 1])
        Rp = 0.5 * (R[i] + R[i + 1])
        c_w = Ri * (1.0 / Rm) * inv_dR2
        c_e = Ri * (1.0 / Rp) * inv_dR2
        c_z = inv_dZ2
        c_c = -(c_w + c_e) - 2.0 * c_z
        for di, dj, coef in (
            (0, 0, c_c), (-1, 0, c_w), (1, 0, c_e), (0, -1, c_z), (0, 1, c_z),
        ):
            q = int(k_of[i + di, j + dj])
            if q >= 0:
                rows.append(k)
                cols.append(q)
                data.append(coef)
    mat = csc_matrix((data, (rows, cols)), shape=(n_int, n_int))
    return splu(mat), ii, jj, k_of


def _boundary_coupling(R, dR, dZ, ii, jj, k_of, bnd_i, bnd_j):
    """Sparse map from boundary ψ onto the interior right-hand side."""
    nR = R.size
    nZ = k_of.shape[1]
    bnd_of = -np.ones((nR, nZ), dtype=np.int32)
    bnd_of[bnd_i, bnd_j] = np.arange(bnd_i.size, dtype=np.int32)
    inv_dR2 = 1.0 / dR ** 2
    inv_dZ2 = 1.0 / dZ ** 2
    rows, cols, data = [], [], []
    for k in range(ii.size):
        i = int(ii[k])
        j = int(jj[k])
        Ri = float(R[i])
        Rm = 0.5 * (R[i] + R[i - 1])
        Rp = 0.5 * (R[i] + R[i + 1])
        couples = (
            (-1, 0, Ri * (1.0 / Rm) * inv_dR2),
            (1, 0, Ri * (1.0 / Rp) * inv_dR2),
            (0, -1, inv_dZ2),
            (0, 1, inv_dZ2),
        )
        for di, dj, coef in couples:
            ni, nj = i + di, j + dj
            if k_of[ni, nj] < 0:
                rows.append(k)
                cols.append(int(bnd_of[ni, nj]))
                data.append(coef)
    return csc_matrix((data, (rows, cols)), shape=(ii.size, bnd_i.size))


def build_em(machine_path: str | Path, turns: np.ndarray, nR: int = 49, nZ: int = 97,
             cache_dir: str | Path | None = None) -> EMModel:
    cache_dir = Path(cache_dir) if cache_dir else None
    cache = cache_dir / f"{_CACHE}-{nR}x{nZ}.npz" if cache_dir else None
    machine = load_machine(machine_path, nR=nR, nZ=nZ)
    # The scenario grid, not whatever default the parser stored before ``area``.
    R = np.linspace(3.0, 9.0, nR)
    Z = np.linspace(-6.0, 6.0, nZ)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    inside = _limiter_mask(RR, ZZ, machine.limiter.R, machine.limiter.Z)
    conductors, res = _conductors(machine)
    n = len(conductors)
    if cache and cache.is_file():
        blob = np.load(cache)
        M = blob["M"]
        G = blob["G"]
        G_b = blob["G_b"]
        bnd_i = blob["bnd_i"]
        bnd_j = blob["bnd_j"]
        weights = []
        for Rfil, Zfil, w, _dRi, _dZi in conductors:
            weights.append((Rfil, Zfil, w))
    else:
        M = np.zeros((n, n), dtype=np.float64)
        for i, (Ri, Zi, wi, dRi, dZi) in enumerate(conductors):
            M[i, i] = _self_mutual(Ri, Zi, wi, dRi, dZi)
            for j in range(i + 1, n):
                Rj, Zj, wj, _dRj, _dZj = conductors[j]
                mij = _pair_mutual(Ri, Zi, wi, Rj, Zj, wj, dRi, dZi)
                M[i, j] = M[j, i] = mij
        Rg = RR.ravel()
        Zg = ZZ.ravel()
        G = np.zeros((n, nR, nZ), dtype=np.float64)
        for i, (Ri, Zi, wi, _dRi, _dZi) in enumerate(conductors):
            G[i] = _response(Ri, Zi, wi, Rg, Zg).reshape(nR, nZ)
        bnd = []
        for i in range(nR):
            for j in range(nZ):
                if i == 0 or j == 0 or i == nR - 1 or j == nZ - 1:
                    bnd.append((i, j))
        bnd_i = np.asarray([p[0] for p in bnd], dtype=np.int32)
        bnd_j = np.asarray([p[1] for p in bnd], dtype=np.int32)
        ii_all = np.arange(1, nR - 1)
        jj_all = np.arange(1, nZ - 1)
        II, JJ = np.meshgrid(ii_all, jj_all, indexing="ij")
        Ri = R[II.ravel()]
        Zi = Z[JJ.ravel()]
        G_b = np.zeros((bnd_i.size, Ri.size), dtype=np.float64)
        step = 80
        Rb = R[bnd_i]
        Zb = Z[bnd_j]
        for s in range(0, Ri.size, step):
            e = min(s + step, Ri.size)
            G_b[:, s:e] = greens_psi(Rb[:, None], Zb[:, None], Ri[None, s:e], Zi[None, s:e])
        weights = [(c[0], c[1], c[2]) for c in conductors]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, M=M, G=G, G_b=G_b, bnd_i=bnd_i, bnd_j=bnd_j)
    lu, ii, jj, k_of = _gs_operator(R, Z, dR, dZ)
    B_bnd = _boundary_coupling(R, dR, dZ, ii, jj, k_of, bnd_i, bnd_j)
    return EMModel(
        R=R, Z=Z, dR=dR, dZ=dZ, RR=RR, ZZ=ZZ, inside=inside,
        limiter_R=np.asarray(machine.limiter.R, dtype=np.float64),
        limiter_Z=np.asarray(machine.limiter.Z, dtype=np.float64),
        M=M, R_pass=np.asarray(res[12:], dtype=np.float64), G=G,
        n_active=12, turns=np.asarray(turns, dtype=np.float64),
        weights=weights, lu=lu, ii=ii, jj=jj, k_of=k_of,
        bnd_i=bnd_i, bnd_j=bnd_j, G_b=G_b, B_bnd=B_bnd,
    )


def psi_conductors(em: EMModel, I: np.ndarray) -> np.ndarray:
    return np.tensordot(np.asarray(I, dtype=np.float64), em.G, axes=(0, 0))


def br_bz(em: EMModel, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B_R = -(1/R) ∂ψ/∂Z, B_Z = (1/R) ∂ψ/∂R, ψ = R A_φ."""
    d_dR = np.gradient(psi, em.dR, axis=0)
    d_dZ = np.gradient(psi, em.dZ, axis=1)
    invR = 1.0 / np.maximum(em.RR, 1e-6)
    return -invR * d_dZ, invR * d_dR


def solve_gs(em: EMModel, j: np.ndarray, psi_bnd: np.ndarray) -> np.ndarray:
    """Δ* ψ = -μ0 R j with Dirichlet data on the grid boundary. ``j`` is A/m²."""
    rhs = -MU0 * em.R[em.ii] * j[em.ii, em.jj]
    rhs = rhs - em.B_bnd @ psi_bnd[em.bnd_i, em.bnd_j]
    psi = np.array(psi_bnd, copy=True)
    psi[em.ii, em.jj] = em.lu.solve(np.asarray(rhs, dtype=np.float64))
    return psi


def plasma_boundary_psi(em: EMModel, j: np.ndarray) -> np.ndarray:
    """ψ of the plasma current on the computational boundary."""
    dA = em.dR * em.dZ
    src = (j[em.ii, em.jj] * dA).ravel()
    return em.G_b @ src


def mutual_plasma(em: EMModel, j: np.ndarray, Ip: float) -> np.ndarray:
    """Weber in each single-turn conductor per plasma ampere."""
    if abs(Ip) < 1.0:
        return np.zeros(em.n_cond, dtype=np.float64)
    dA = em.dR * em.dZ
    weight = j * dA
    # sum_c G[c] * j * dA * 2π / Ip
    coupled = np.tensordot(em.G, weight, axes=([1, 2], [0, 1]))
    return TWOPI * coupled / float(Ip)
