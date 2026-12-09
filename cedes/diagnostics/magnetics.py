"""Synthetic flux loops and magnetic probes.

Coil and passive Green's functions are built once. The plasma contribution is
the grid current dotted into the same Green's function. A probe with
``n_segments`` > 1 is the average of B_parallel along its length.
"""

from __future__ import annotations

import numpy as np

from cedes.machine.greens import greens_br, greens_bz, greens_psi


def _coil_filaments(machine):
    packs = []
    for coil in machine.coils:
        w = float(coil.turns_signed) / max(len(coil.R_fil), 1)
        packs.append((coil.R_fil, coil.Z_fil, np.full(len(coil.R_fil), w), coil.circuit - 1))
    return packs


def loop_greens(machine) -> np.ndarray:
    """ψ at each flux loop per ampere-turn of each circuit. Shape (n_loop, n_circ)."""
    n_c = machine.n_circ
    G = np.zeros((len(machine.loops), n_c), dtype=np.float64)
    for R, Z, w, ic in _coil_filaments(machine):
        if not (0 <= ic < n_c) or len(machine.loops) == 0:
            continue
        r = np.array([p.R for p in machine.loops])
        z = np.array([p.Z for p in machine.loops])
        g = greens_psi(r[:, None], z[:, None], R[None, :], Z[None, :])
        G[:, ic] += (g * w[None, :]).sum(axis=1)
    return G


def probe_points(probe):
    n = max(int(probe.n_segments), 1)
    half = 0.5 * float(probe.length)
    # The probe lies along its measurement direction.
    c, s = np.cos(probe.angle), np.sin(probe.angle)
    frac = np.linspace(-0.5, 0.5, n) if n > 1 else np.array([0.0])
    return probe.R + frac * probe.length * c, probe.Z + frac * probe.length * s


def probe_greens(machine) -> tuple[np.ndarray, np.ndarray]:
    """(G_BR, G_BZ) at probe sample points, shape (n_probe, n_seg, n_circ)."""
    n_c = machine.n_circ
    n_p = len(machine.probes)
    n_seg = max((p.n_segments for p in machine.probes), default=1)
    gR = np.zeros((n_p, n_seg, n_c))
    gZ = np.zeros((n_p, n_seg, n_c))
    if n_p == 0:
        return gR, gZ
    RR = []
    ZZ = []
    for p in machine.probes:
        r, z = probe_points(p)
        RR.append(np.pad(r, (0, n_seg - r.size)))
        ZZ.append(np.pad(z, (0, n_seg - z.size)))
    RR = np.asarray(RR)
    ZZ = np.asarray(ZZ)
    for R, Z, w, ic in _coil_filaments(machine):
        if not (0 <= ic < n_c):
            continue
        br = greens_br(RR[:, :, None], ZZ[:, :, None], R[None, None, :], Z[None, None, :])
        bz = greens_bz(RR[:, :, None], ZZ[:, :, None], R[None, None, :], Z[None, None, :])
        gR[:, :, ic] += (br * w[None, None, :]).sum(axis=2)
        gZ[:, :, ic] += (bz * w[None, None, :]).sum(axis=2)
    return gR, gZ


def signals(machine, G_loop, G_br, G_bz, I_circ, plasma_psi_at_loops=None,
            plasma_br=None, plasma_bz=None) -> dict:
    """ψ_loop and B_parallel. Plasma contributions are optional arrays already evaluated."""
    I = np.asarray(I_circ, dtype=np.float64)
    psi = G_loop @ I[: G_loop.shape[1]] if G_loop.size else np.zeros(0)
    if plasma_psi_at_loops is not None:
        psi = psi + np.asarray(plasma_psi_at_loops)
    n_seg = G_br.shape[1] if G_br.ndim == 3 else 1
    br = np.zeros(len(machine.probes))
    bz = np.zeros(len(machine.probes))
    if G_br.size:
        br = (G_br @ I[: G_br.shape[-1]]).mean(axis=1) if G_br.ndim == 3 else G_br @ I
        bz = (G_bz @ I[: G_bz.shape[-1]]).mean(axis=1) if G_bz.ndim == 3 else G_bz @ I
        # (n_probe, n_seg, n_circ) @ (n_circ,) -> (n_probe, n_seg)
        if G_br.ndim == 3:
            br = (G_br @ I[: G_br.shape[-1]]).mean(axis=1)
            bz = (G_bz @ I[: G_bz.shape[-1]]).mean(axis=1)
    if plasma_br is not None:
        br = br + np.asarray(plasma_br)
        bz = bz + np.asarray(plasma_bz)
    bpar = np.array([
        br[k] * np.cos(p.angle) + bz[k] * np.sin(p.angle) for k, p in enumerate(machine.probes)
    ]) if machine.probes else np.zeros(0)
    return {"psi_loop": psi, "B_parallel": bpar, "n_segments": n_seg}
