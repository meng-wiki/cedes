"""Flux conservation of the coil, vessel and plasma circuit."""

from pathlib import Path

import numpy as np

from cedes.dina.a_dina import _lp, _resistances, pfres_hold
from cedes.dina.circuit import flux_residual, step_with_plasma
from cedes.dina.machine import build_em, br_bz, mutual_plasma, psi_conductors
from cedes.dina.ptoke import _paint_ellipse
from cedes.dina.transport import j_of_ienc, parabolic_ienc, rho_grid
from cedes.io.adapters.dina_scenario import load_scenario

ROOT = Path("/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter")
SCENARIO = ROOT / "15MA_40ka"


def _model():
    sc = load_scenario(SCENARIO)
    em = build_em(ROOT / "tokamak_config.dat", sc.turns, cache_dir="/tmp/cedes-em-cache")
    return em, sc


def _paint(em, R0, Z0, a, kappa, Ip):
    rho = rho_grid()
    enc = parabolic_ienc(Ip, rho)
    raw = j_of_ienc(rho, enc, a, kappa)
    j = _paint_ellipse(em, R0, Z0, a, kappa, raw, rho)
    total = float(np.sum(j) * em.dR * em.dZ)
    j *= abs(Ip) / max(total, 1.0)
    return j


def _shift_down(em, j, dz):
    out = np.empty_like(j)
    for i in range(em.nR):
        # j_new(Z) = j_old(Z + dz): the distribution moves down by dz.
        out[i] = np.interp(em.Z + dz, em.Z, j[i], left=0.0, right=0.0)
    total = float(np.sum(out) * em.dR * em.dZ)
    if total > 0.0:
        out *= float(np.sum(j) * em.dR * em.dZ) / total
    return out


def test_step_conserves_flux():
    em, sc = _model()
    Ip = 1.6e6
    j = _paint(em, 6.2, 0.0, 1.6, 1.2, Ip)
    I = np.zeros(em.n_cond)
    I[:11] = sc.coils_Aturns(3.5)
    Mp = mutual_plasma(em, j, Ip)
    lp = _lp(6.2, 1.6, 0.8)
    psi_c = em.M @ I + Mp * Ip
    psi_p = lp * Ip + float(Mp @ I)
    R = _resistances(em, sc, 3.5)
    V = np.zeros(em.n_cond)
    V[:11] = sc.voltage_per_turn(3.5)[:11]
    dt = 0.01
    I2, Ip2, _c, _p = step_with_plasma(em.M, R, I, V, dt, Mp, lp, 1.0e-6, Ip, 0.0, psi_c, psi_p)
    rc, rp = flux_residual(em.M, R, I2, V, dt, Mp, lp, 1.0e-6, Ip2, 0.0, psi_c, psi_p)
    scale = max(float(np.max(np.abs(psi_c))), 1.0)
    assert float(np.max(np.abs(rc))) <= 1.0e-9 * scale
    assert abs(rp) <= 1.0e-9 * scale


def test_downward_shift_induces_an_upward_force():
    em, sc = _model()
    Ip = 1.6e6
    j = _paint(em, 6.2, 0.05, 1.5, 1.1, Ip)
    j2 = _shift_down(em, j, 0.05)
    I = np.zeros(em.n_cond)
    I[:11] = sc.coils_Aturns(3.5)
    Mp = mutual_plasma(em, j, Ip)
    Mp2 = mutual_plasma(em, j2, Ip)
    lp = _lp(6.2, 1.5, 0.8)
    psi_c = em.M @ I + Mp * Ip
    psi_p = lp * Ip + float(Mp @ I)
    R = _resistances(em, sc, 3.5)
    V = np.zeros(em.n_cond)
    dt = 0.01
    I2, Ip2, _c, _p = step_with_plasma(em.M, R, I, V, dt, Mp2, lp, 1.0e-6, Ip, 0.0, psi_c, psi_p)
    dI = I2 - I
    psi = psi_conductors(em, dI)
    _br, _bz = br_bz(em, psi)
    dpsi_dz = np.gradient(psi, em.dZ, axis=1)
    fz = float(2.0 * np.pi * np.sum(j2 * dpsi_dz) * em.dR * em.dZ)
    assert fz > 0.0, fz
    nv = slice(em.n_active, None)
    # Element L/R is about 30 ms, so the zero-resistance vessel formula is
    # checked on the vessel block at 1 ms. The 10 ms step above still has the coils free.
    dt_fast = 1.0e-3
    psi_c_v = em.M[nv, nv] @ I[nv] + Mp[nv] * Ip
    psi_p_v = lp * Ip + float(Mp[nv] @ I[nv])
    Iv, _ipv, _c, _p = step_with_plasma(
        em.M[nv, nv], R[nv], I[nv], np.zeros(em.n_cond - em.n_active), dt_fast,
        Mp2[nv], lp, 1.0e-8, Ip, 0.0, psi_c_v, psi_p_v,
    )
    pred = -np.linalg.solve(em.M[nv, nv], (Mp2[nv] - Mp[nv]) * Ip)
    got = Iv - I[nv]
    scale = max(float(np.max(np.abs(pred))), 1.0)
    assert float(np.max(np.abs(got - pred))) <= 0.05 * scale
    assert float(dI[nv] @ pred) > 0.0
