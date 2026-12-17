"""Thin adapter: ``cedes/fueling/pellet.py`` (SI) -> 0-D particle source.

``pellet_calc`` is registered in ``m9_driver.free_step`` immediately before the
``3×en_01`` loop (spec §0.4).  It does the 0-D fuelling downgrade from spec
§5.1/§5.2: because no 1.5-D density equation is ported (``m7_dopp`` has no
density source, density advances inside ``en_01``'s 0-D implicit solve), the
pellet enters as a *total* particle source::

    memo['pellet.s_pel'] = S_pel / 1e20   [1e20 s^-1]
    en_01:  f1 += memo['pellet.s_pel']    (m7_zerod.py:401)

``S_pel = f_pel · N_pel`` (spec §5.2).  The full NGS ablation profile is still
computed and stored in ``memo`` for the ``rho_dep`` check and the
``∫Δn dV = S_pel·Δt`` reconciliation (spec §5.3); it is NOT written back to any
profile.

Units: ``S_pel`` is ``atoms/s``; ``memo['pellet.s_pel']`` is in ``1e20 s^-1``
because ``en_01``'s ``f1`` is in that unit (``n_d`` is 1e20 m^-3, see
``m7_zerod.n_dd_read``).  The density-feedback interaction (spec §5.2): with
``k_dm0 = 1`` the gas valve back-compensates, so the net 0-D density still
follows ``pn_prog`` — the pellet's core-fuelling value is noted as a 1.5-D
reservation and not modelled here.
"""
from __future__ import annotations

import numpy as np

from cedes.fueling.pellet import PelletConfig, ablate, injection_path

# spec §5.4 defaults (ITER geometry)
_DEFAULTS = {
    "r_p0_m": 1.99e-3,
    "n_solid": 6.0e28,
    "A_eff": 2.55,
    "v_p": 300.0,
    "C_NGS": 8.75e-10,
    "f_pel": 8.0,
    "R_axis_m": 6.2,
    "a_minor_m": 2.0,
    "R_inj_m": 5.6,
    "Z_inj_m": 0.4,
    "d_D": 0.45,
    "d_T": 0.55,
    "d_H": 0.0,
    # injection window (spec §5.4)
    "t0": 350.0,
    "t1": 400.0,
}


def _memo(st):
    return st.memo


def pellet_calc(S, st=None):
    """``pellet_calc``: 0-D pellet fuelling source + ablation diagnostics."""
    memo = _memo(st)
    n = int(S.n_m.n)

    on = bool(memo.get("pellet.on", False))
    t_now = float(S.ge2.tt) * 1.0e-3            # ms -> s
    t0 = float(memo.get("pellet.t0", _DEFAULTS["t0"]))
    t1 = float(memo.get("pellet.t1", _DEFAULTS["t1"]))
    active = on and (t0 <= t_now <= t1)

    if not active:
        memo["pellet.s_pel"] = 0.0
        memo.setdefault("pellet.rho_dep", 0.0)
        memo.setdefault("pellet.N_ablated", 0.0)
        memo.setdefault("pellet.t_life", 0.0)
        return

    # --- 1-D profiles, DINA -> SI ---
    rho = np.asarray(S.ge3.a[:n], dtype=np.float64)
    ne = np.asarray(S.en1.pne[:n], dtype=np.float64) * 1.0e19     # m^-3
    te = np.asarray(S.en2.te0[:n], dtype=np.float64) * 1.0e3      # eV
    ti = np.asarray(S.en2.tq0[:n], dtype=np.float64) * 1.0e3      # eV

    cfg = PelletConfig(
        r_p0=float(memo.get("pellet.r_p0_m", _DEFAULTS["r_p0_m"])),
        n_solid=float(memo.get("pellet.n_solid", _DEFAULTS["n_solid"])),
        A_eff=float(memo.get("pellet.A_eff", _DEFAULTS["A_eff"])),
        v_p=float(memo.get("pellet.v_p", _DEFAULTS["v_p"])),
        C_NGS=float(memo.get("pellet.C_NGS", _DEFAULTS["C_NGS"])),
        f_pel=float(memo.get("pellet.f_pel", _DEFAULTS["f_pel"])),
        R_axis=float(memo.get("pellet.R_axis_m", _DEFAULTS["R_axis_m"])),
        a_minor=float(memo.get("pellet.a_minor_m", _DEFAULTS["a_minor_m"])),
        R_inj=float(memo.get("pellet.R_inj_m", _DEFAULTS["R_inj_m"])),
        Z_inj=float(memo.get("pellet.Z_inj_m", _DEFAULTS["Z_inj_m"])),
        d_D=float(memo.get("pellet.d_D", _DEFAULTS["d_D"])),
        d_T=float(memo.get("pellet.d_T", _DEFAULTS["d_T"])),
        d_H=float(memo.get("pellet.d_H", _DEFAULTS["d_H"])),
    )

    dep = ablate(cfg, injection_path(cfg), ne, te, ti)

    # --- 0-D total source (spec §5.2) ---
    s_pel = cfg.f_pel * cfg.N_pel                 # atoms/s
    memo["pellet.s_pel"] = s_pel / 1.0e20         # 1e20 s^-1

    # --- diagnostics for the ledger / rho_dep check (spec §5.3) ---
    memo["pellet.rho_dep"] = float(dep.rho_dep)
    memo["pellet.N_ablated"] = float(dep.N_ablated)
    memo["pellet.t_life"] = float(dep.t_life)


def apply_gas(S, gas=None):
    """Write the ``fueling.gas`` waveform into ``c_nd_c3`` (no physics).

    ``gas`` is ``{"t_s": [...], "n_d_1e19": [...]}`` — the programmed D-density
    waveform (spec §4).  ``t_s`` in seconds, ``n_d_1e19`` the D density in
    ``1e19 m^-3`` (write ``n_e[1e20] · d_D · 10``; with ``d_D = 0.5`` the flat-top
    ``n_e = 1.0e20`` maps to ``5.0``).  Missing/empty ``gas`` leaves DINA's
    default table untouched.
    """
    gas = gas or {}
    t_s = gas.get("t_s")
    n_d = gas.get("n_d_1e19")
    if not t_s or not n_d:
        return
    t_s = [float(x) for x in t_s]
    n_d = [float(x) for x in n_d]
    nt = min(len(t_s), len(n_d), int(S.c_nd_c3.t_t_c3.shape[0]))
    if nt < 2:
        return
    S.c_nd_c3.n_t_c3 = nt
    S.c_nd_c3.t_t_c3[:nt] = t_s[:nt]
    S.c_nd_c3.pn_d_t_c3[:nt] = n_d[:nt]


def apply_pellet(st, pellet=None):
    """Write the ``fueling.pellet`` section into ``st.memo`` (``pellet_calc`` reads it)."""
    pellet = pellet or {}
    if not pellet.get("enabled", False):
        st.memo["pellet.on"] = False
        return
    st.memo["pellet.on"] = True
    for key in ("t0", "t1", "f_pel", "r_p0_m", "n_solid", "A_eff", "v_p", "C_NGS",
                "R_axis_m", "a_minor_m", "R_inj_m", "Z_inj_m", "d_D", "d_T", "d_H"):
        if key in pellet:
            st.memo[f"pellet.{key}"] = float(pellet[key])
