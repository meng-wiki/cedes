"""Thin adapter: ``cedes/heating/nbi.py`` (SI) -> DINA COMMON state.

``nbi_calc`` is registered in ``m9_driver.free_step`` immediately before
``enit_kav``.  It:

1. builds 1-D ``rho`` profiles from DINA state and converts units to SI
   (``ne`` 1e19 m^-3 -> m^-3, ``te``/``ti`` already eV, lengths cm -> m);
2. calls the pure ``nbi.deposit`` and rescales the result onto the real
   (non-cylindrical) flux-surface volume so ``int(q_beam dV) = P_abs``;
3. writes ``en16e.qbeam`` (W/cm^3), ``c_ener12.aj_cd`` (normalised to kA,
   same pattern as ``m7_inputs.ip_ech_1``), ``en27.nij = 1`` and the beam
   species/energy into ``en19``;
4. stores ``memo['nbi.wpe']`` / ``memo['nbi.wpq']`` (W) for the 0-D bridge.

Because ``en_01`` runs *before* ``enit_kav`` in ``free_step``, the 0-D energy
equation consumes the previous step's ``nbi.wpe/wpq`` (one-step lag, symmetric
with the ECH ``q_ech_s`` channel).
"""
from __future__ import annotations

import numpy as np

from cedes.heating.nbi import BeamConfig, deposit

_PNOR = 6.25e8


def _memo(st):
    return st.memo


def _wave_power(memo, t_now_s, default):
    """Piecewise-linear power waveform: ``nbi.power_t_s`` / ``nbi.power_p_W`` (else a constant)."""
    t_s = memo.get("nbi.power_t_s")
    p_W = memo.get("nbi.power_p_W")
    if t_s and p_W and len(t_s) >= 2:
        return float(np.interp(t_now_s, t_s, p_W))
    return float(memo.get("nbi.power_W", default))


def apply_nbi(st, nbi_cfg=None):
    """Write the ``heating.nbi`` config section into ``st.memo`` (``nbi_calc`` reads it).

    ``nbi_cfg`` is ``{"enabled": bool, "power_t_s": [...], "power_MW": [...], ...}``.
    ``power_t_s``/``power_MW`` define the five-phase waveform (spec §3); without them a
    constant ``power_W`` is used.  Missing/disabled keeps ``nbi.on = False``.
    """
    nbi_cfg = nbi_cfg or {}
    memo = _memo(st)
    if not nbi_cfg.get("enabled", False):
        memo["nbi.on"] = False
        return
    memo["nbi.on"] = True
    for key in ("energy_eV", "R_tan", "Z_tan", "phi_tan", "sigma_eff",
                "d_D", "d_T", "d_H", "eta_cd", "f_back"):
        if key in nbi_cfg:
            memo[f"nbi.{key}"] = float(nbi_cfg[key])
    if "species" in nbi_cfg:
        memo["nbi.species"] = str(nbi_cfg["species"])
    t_s = nbi_cfg.get("power_t_s")
    p_MW = nbi_cfg.get("power_MW")
    if t_s and p_MW and len(t_s) >= 2:
        memo["nbi.power_t_s"] = [float(x) for x in t_s]
        memo["nbi.power_p_W"] = [float(x) * 1.0e6 for x in p_MW]
    elif "power_W" in nbi_cfg:
        memo["nbi.power_W"] = float(nbi_cfg["power_W"])


def nbi_calc(S, st=None):
    """``nbi_calc``: parametrised NBI deposition + 0-D power hand-off."""
    memo = _memo(st)
    n = int(S.n_m.n)

    # --- config-injected switch (default off, like pow_emo.eff_cd) ---
    on = bool(memo.get("nbi.on", False))
    if not on:
        S.en27.nij = 0
        S.en16e.qbeam[:n] = 0.0
        S.c_ener12.aj_cd[:n] = 0.0
        memo["nbi.wpe"] = 0.0
        memo["nbi.wpq"] = 0.0
        return

    # --- five-phase power waveform (spec §3); 0 W inside a ramp gap clears the beam ---
    t_now_s = float(S.ge2.tt) * 1.0e-3           # ms -> s
    power_now = _wave_power(memo, t_now_s, 33.0e6)
    if power_now <= 0.0:
        # IMPORTANT: do NOT zero en19 (esp. eee). eee=0 makes enit_numeric's
        # Stix split _div(en1, eee) return inf/NaN -> al=NaN -> qpe/qpq=NaN
        # -> NaN temperature -> difmf ZeroDivisionError. Keep en19 untouched;
        # qbeam=0/nij=0 already disables the beam (see the off branch below).
        S.en27.nij = 0
        S.en16e.qbeam[:n] = 0.0
        S.c_ener12.aj_cd[:n] = 0.0
        memo["nbi.wpe"] = 0.0
        memo["nbi.wpq"] = 0.0
        return

    # --- 1-D profiles, DINA -> SI ---
    rho = np.asarray(S.ge3.a[:n], dtype=np.float64)               # [0,1]
    ne = np.asarray(S.en1.pne[:n], dtype=np.float64) * 1.0e19     # m^-3
    te = np.asarray(S.en2.te0[:n], dtype=np.float64)              # eV (te0 already eV)
    ti = np.asarray(S.en2.tq0[:n], dtype=np.float64)              # eV (tq0 already eV)
    zeff = np.asarray(S.ge6.zeff[:n], dtype=np.float64)
    pd0 = np.asarray(S.en1.pd0[:n], dtype=np.float64)
    pt0 = np.asarray(S.en1.pt0[:n], dtype=np.float64)
    ph0 = np.asarray(S.en1.ph0[:n], dtype=np.float64)
    pot = (2.0 * pd0 + 3.0 * pt0 + 1.0 * ph0) / np.maximum(ne / 1.0e19, 1e-30)

    rmag = float(S.cont13e.rmag) * 1.0e-2   # m
    a = float(S.ge7.eu) * 1.0e-2            # m
    R = rmag + a * rho                       # outboard midplane major radius, m
    Z = np.zeros_like(rho)                   # midplane elevation, m

    cfg = BeamConfig(
        power_W=power_now,
        energy_eV=float(memo.get("nbi.energy_eV", 1.0e6)),
        species=str(memo.get("nbi.species", "D")),
        R_tan=float(memo.get("nbi.R_tan", 5.3)),
        Z_tan=float(memo.get("nbi.Z_tan", 0.4)),
        phi_tan=float(memo.get("nbi.phi_tan", 9.0e-3)),
        sigma_eff=float(memo.get("nbi.sigma_eff", 1.2e-20)),
        d_D=float(memo.get("nbi.d_D", 1.0)),
        d_T=float(memo.get("nbi.d_T", 0.0)),
        d_H=float(memo.get("nbi.d_H", 0.0)),
        eta_cd=float(memo.get("nbi.eta_cd", 0.035)),
        f_back=float(memo.get("nbi.f_back", 1.0)),
    )

    dep = deposit(cfg, None, R, Z, rho, ne, te, ti, zeff, pot=pot)
    p_abs = float(cfg.power_W - dep.shine_through_W)   # W absorbed

    # --- rescale onto the real (non-cylindrical) volume so ∫q dV = P_abs ---
    vi = S.mid2.vi
    ha = S.ge3.ha
    pi = float(S.ge1.pi)
    q_beam_c = dep.q_beam * 1.0e-6   # W/m^3 -> W/cm^3
    q_b_e_c = dep.q_b_e * 1.0e-6
    q_b_i_c = dep.q_b_i * 1.0e-6

    def _vol_weights():
        w = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            dqd = pi * vi[i] * ha[i]
            if i == n - 1:
                dqd *= 0.5
            w[i] = dqd * 2.0          # dV element, cm^3
        return w

    dv = _vol_weights()
    integral = float(np.sum(q_beam_c * dv))
    if integral > 1e-30:
        scale = p_abs / integral
    else:
        scale = 0.0
    q_beam_real = q_beam_c * scale
    q_b_e_real = q_b_e_c * scale
    q_b_i_real = q_b_i_c * scale

    # --- DINA COMMON writes ---
    # en16e.qbeam uses the DINA power convention "MW/cm^3 * PNOR", i.e. the
    # physical W/cm^3 scaled by PNOR/1e6 (=625). `_vol_mw` in the diagnostic
    # divides by PNOR and reports MW, matching emo's qde0 (emoe_MW * PNOR).
    S.en16e.qbeam[:n] = q_beam_real * (_PNOR / 1.0e6)   # W/cm^3 -> MW/cm^3 * PNOR
    S.en27.nij = 1
    # beam species/energy into en19 so enit_kav's Stix split matches nbi.py
    S.en19.dd = cfg.d_D
    S.en19.dt = cfg.d_T
    S.en19.dh = cfg.d_H
    S.en19.eee = cfg.energy_eV                      # eV (dmod Stix u = 14.8*te0/eee, te0 in eV)

    # --- NBCD current profile (normalise like ip_ech_1) ---
    i_nb_kA = cfg.eta_cd * p_abs * cfg.f_back / 1.0e3   # A -> kA
    s = slice(1, n)
    spo = np.asarray(S.mid2.spo[:n], dtype=np.float64)
    ha_arr = np.asarray(ha[:n], dtype=np.float64)
    aj_shape = dep.j_b
    tok = float(np.sum(aj_shape[s] * spo[s] * ha_arr[s]))
    if tok > 1e-30:
        S.c_ener12.aj_cd[s] = aj_shape[s] * (i_nb_kA / tok)
    else:
        S.c_ener12.aj_cd[:n] = 0.0

    # --- 0-D power hand-off (W), one-step lag for en_01 ---
    wpe = float(np.sum(q_b_e_real * dv))
    wpq = float(np.sum(q_b_i_real * dv))
    memo["nbi.wpe"] = wpe
    memo["nbi.wpq"] = wpq
