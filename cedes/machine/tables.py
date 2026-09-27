"""Precompute coil, vessel and boundary Green's tables and cache them."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cedes.constants import TWOPI
from cedes.equilibrium.grid import Grid, boundary_indices, build_grid, interior_indices
from cedes.machine.greens import greens_psi_safe, self_inductance
from cedes.machine.schema import MachineDescription

_CODE = "cedes-tables-2"


def _register(cls):
    try:
        from jax.tree_util import register_dataclass
        return register_dataclass(cls)
    except Exception:
        return cls


def _to_device(arr: np.ndarray):
    import jax
    import jax.numpy as jnp
    return jax.device_put(jnp.asarray(arr))


@_register
@dataclass(frozen=True)
class MachineTables:
    R: np.ndarray
    Z: np.ndarray
    RR: np.ndarray
    ZZ: np.ndarray
    dR: float
    dZ: float
    G_circ: np.ndarray
    G_pass: np.ndarray
    G_bnd: np.ndarray
    M_ee: np.ndarray
    R_e: np.ndarray
    M_ey: np.ndarray
    inside_limiter: np.ndarray
    limiter_samples: np.ndarray
    limiter_R: np.ndarray
    limiter_Z: np.ndarray
    bnd_iR: np.ndarray
    bnd_iZ: np.ndarray
    int_iR: np.ndarray
    int_iZ: np.ndarray
    x_search_region: np.ndarray

    def to_jax(self) -> "MachineTables":
        import jax
        import jax.numpy as jnp
        int_fields = {"bnd_iR", "bnd_iZ", "int_iR", "int_iZ"}
        fields = {}
        for name in self.__dataclass_fields__:
            val = getattr(self, name)
            if isinstance(val, np.ndarray):
                if name in int_fields:
                    fields[name] = jax.device_put(jnp.asarray(val, dtype=jnp.int32))
                else:
                    fields[name] = _to_device(val)
            else:
                fields[name] = val
        return MachineTables(**fields)


def _dilate(mask: np.ndarray, n: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    for _ in range(int(n)):
        p = np.pad(m, 1)
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1]
             | p[1:-1, :-2] | p[1:-1, 2:])
    return m.astype(np.float64)


def _limiter_mask(RR, ZZ, lim_R, lim_Z) -> np.ndarray:
    from matplotlib.path import Path as MplPath
    if len(lim_R) < 3:
        return np.ones(RR.shape, dtype=bool)
    poly = MplPath(np.column_stack([lim_R, lim_Z]))
    pts = np.column_stack([RR.ravel(), ZZ.ravel()])
    return poly.contains_points(pts).reshape(RR.shape)


def _resample_polygon(R, Z, n: int = 512) -> np.ndarray:
    closed_R = np.r_[R, R[0]]
    closed_Z = np.r_[Z, Z[0]]
    ds = np.hypot(np.diff(closed_R), np.diff(closed_Z))
    s = np.r_[0.0, np.cumsum(ds)]
    if s[-1] <= 0:
        return np.column_stack([R, Z])
    su = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(su, s, closed_R), np.interp(su, s, closed_Z)])


def _sum_filaments(R_grid, Z_grid, R_fil, Z_fil, weight, dR, dZ):
    if len(R_fil) == 0:
        return np.zeros(np.asarray(R_grid).shape, dtype=np.float64)
    G = greens_psi_safe(
        R_grid[None, :], Z_grid[None, :],
        R_fil[:, None], Z_fil[:, None],
        dR=dR, dZ=dZ,
    )
    return weight * G.sum(axis=0)


def _cache_key(machine: MachineDescription, grid: Grid) -> str:
    blob = json.dumps({
        "code": _CODE,
        "name": machine.name,
        "n_coil": machine.n_coil,
        "n_circ": machine.n_circ,
        "n_pass": machine.n_pass,
        "nR": grid.nR, "nZ": grid.nZ,
        "R0": float(grid.R[0]), "R1": float(grid.R[-1]),
        "Z0": float(grid.Z[0]), "Z1": float(grid.Z[-1]),
        "coil0": machine.coils[0].R_fil[:2].tolist() if machine.coils else [],
        "nlim": int(machine.limiter.R.size),
    }, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _conductors(machine: MachineDescription):
    out = []
    resistances = []
    for circ in machine.circuits:
        Rf, Zf, wr = [], [], []
        dR, dZ = 1e-3, 1e-3
        for kid in circ.coil_ids:
            c = machine.coils[kid]
            w = float(c.turns_signed) / max(len(c.R_fil), 1)
            Rf.append(c.R_fil)
            Zf.append(c.Z_fil)
            wr.append(np.full(len(c.R_fil), w))
            dR, dZ = c.dR, c.dZ
        out.append((
            np.concatenate(Rf) if Rf else np.zeros(1),
            np.concatenate(Zf) if Zf else np.zeros(1),
            np.concatenate(wr) if wr else np.ones(1),
            dR, dZ,
        ))
        resistances.append(circ.resistance)
    for ves in machine.passives:
        R_fil = ves.R_fil if ves.R_fil.size else np.array([ves.R])
        Z_fil = ves.Z_fil if ves.Z_fil.size else np.array([ves.Z])
        w = float(ves.turns_signed) / max(len(R_fil), 1)
        out.append((R_fil, Z_fil, np.full(len(R_fil), w), ves.dR, ves.dZ))
        resistances.append(ves.resistance)
    return out, np.asarray(resistances, dtype=np.float64)


def build_tables(
    machine: MachineDescription,
    grid: Grid | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> MachineTables:
    grid = grid or build_grid(machine.grid)
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"tables_{_cache_key(machine, grid)}.npz"
        if use_cache and cache_path.is_file():
            return load_tables(cache_path)

    nR, nZ = grid.nR, grid.nZ
    R_g = grid.RR.ravel()
    Z_g = grid.ZZ.ravel()
    iR_int, iZ_int = interior_indices(nR, nZ)
    iR_b, iZ_b = boundary_indices(nR, nZ)
    R_int = grid.R[iR_int]
    Z_int = grid.Z[iZ_int]
    R_b = grid.R[iR_b]
    Z_b = grid.Z[iZ_b]
    n_int = int(R_int.size)
    n_circ = machine.n_circ
    n_pass = machine.n_pass

    G_circ = np.zeros((n_circ, nR, nZ), dtype=np.float64)
    for coil in machine.coils:
        w = float(coil.turns_signed) / max(len(coil.R_fil), 1)
        g = _sum_filaments(R_g, Z_g, coil.R_fil, coil.Z_fil, w, coil.dR, coil.dZ)
        ic = int(coil.circuit) - 1
        if 0 <= ic < n_circ:
            G_circ[ic] += g.reshape(nR, nZ)

    G_pass = np.zeros((max(n_pass, 1), nR, nZ), dtype=np.float64)
    for ip, ves in enumerate(machine.passives):
        R_fil = ves.R_fil if ves.R_fil.size else np.array([ves.R])
        Z_fil = ves.Z_fil if ves.Z_fil.size else np.array([ves.Z])
        w = float(ves.turns_signed) / max(len(R_fil), 1)
        g = _sum_filaments(R_g, Z_g, R_fil, Z_fil, w, ves.dR, ves.dZ)
        G_pass[ip] = g.reshape(nR, nZ)

    G_bnd = np.zeros((iR_b.size, n_int), dtype=np.float64)
    chunk = 256
    for s0 in range(0, n_int, chunk):
        s1 = min(s0 + chunk, n_int)
        G_bnd[:, s0:s1] = greens_psi_safe(
            R_b[:, None], Z_b[:, None],
            R_int[None, s0:s1], Z_int[None, s0:s1],
        )

    conductors, R_e = _conductors(machine)
    n_e = len(conductors)
    M_ee = np.zeros((n_e, n_e), dtype=np.float64)
    M_ey = np.zeros((n_e, n_int), dtype=np.float64)
    for i, (Ri, Zi, wi, dRi, dZi) in enumerate(conductors):
        Gself = greens_psi_safe(Ri[:, None], Zi[:, None], Ri[None, :], Zi[None, :], dRi, dZi)
        np.fill_diagonal(Gself, 0.0)
        M_ee[i, i] = float(np.sum(wi * wi * self_inductance(Ri, dRi, dZi)))
        M_ee[i, i] += TWOPI * float(np.sum((wi[:, None] * wi[None, :]) * Gself))
        for j in range(i + 1, n_e):
            Rj, Zj, wj, dRj, dZj = conductors[j]
            Gij = greens_psi_safe(Ri[:, None], Zi[:, None], Rj[None, :], Zj[None, :], dRi, dZi)
            mij = TWOPI * float(np.sum((wi[:, None] * wj[None, :]) * Gij))
            M_ee[i, j] = mij
            M_ee[j, i] = mij
        Gp = greens_psi_safe(Ri[:, None], Zi[:, None], R_int[None, :], Z_int[None, :], dRi, dZi)
        M_ey[i] = TWOPI * (wi[:, None] * Gp).sum(axis=0)

    inside = _limiter_mask(grid.RR, grid.ZZ, machine.limiter.R, machine.limiter.Z)
    samples = _resample_polygon(machine.limiter.R, machine.limiter.Z, 512)
    tables = MachineTables(
        R=grid.R, Z=grid.Z, RR=grid.RR, ZZ=grid.ZZ,
        dR=grid.dR, dZ=grid.dZ,
        G_circ=G_circ, G_pass=G_pass, G_bnd=G_bnd,
        M_ee=M_ee, R_e=R_e, M_ey=M_ey,
        inside_limiter=inside.astype(np.float64),
        limiter_samples=samples,
        limiter_R=np.asarray(machine.limiter.R, dtype=np.float64),
        limiter_Z=np.asarray(machine.limiter.Z, dtype=np.float64),
        bnd_iR=iR_b, bnd_iZ=iZ_b,
        int_iR=iR_int, int_iZ=iZ_int,
        x_search_region=_dilate(inside, 3),
    )
    if cache_path is not None:
        save_tables(tables, cache_path)
    return tables


def save_tables(tables: MachineTables, path: str | Path) -> None:
    path = Path(path)
    np.savez_compressed(path, **{
        k: np.asarray(getattr(tables, k)) for k in tables.__dataclass_fields__
    })


def load_tables(path: str | Path) -> MachineTables:
    data = np.load(path, allow_pickle=False)
    kwargs = {}
    for k in MachineTables.__dataclass_fields__:
        val = data[k]
        if k in ("dR", "dZ"):
            kwargs[k] = float(val)
        elif k in ("bnd_iR", "bnd_iZ", "int_iR", "int_iZ"):
            kwargs[k] = np.asarray(val, dtype=np.int32)
        else:
            kwargs[k] = val
    return MachineTables(**kwargs)
