"""ECCD config → DINA COMMON bridge (thin glue layer, no physics).

P2 scope: enable DINA's *native* ECCD path — ``pow_emo`` → ``ip_ech_1`` →
``aj0_ech2`` → difmf3 (``aj0 = aj0_ech + aj_cd``). Per Chief's decision this
opens no new injection point and does not touch NBCD's ``aj_cd``.

This module only maps the ``heating.ech`` config section onto the COMMON
fields and ``st.memo`` that ``pow_emo`` (m7_inputs.py:257) already reads::

    st.memo['pow_emo.eff_cd']   ← ``eff_cd`` (m7_inputs.py:265)
    c_ech14.c_e2[0]             ← per-launcher driven current, AMPERES
                                  (m7_inputs.py:273: tpl_ech1 = eff_cd*c_e2*1e-3 kA)
    c_ech8.{p,z,r,dz,dr}_e2[0]  ← launcher-1 box + power (m7_inputs.py:274-278)

The ζ-model current is computed inside ``ip_ech_1`` (m7_inputs.py:233); nothing
here reimplements physics. Launchers 2..9 are zeroed so ``pow_emo``'s hard-coded
``num_ech = 9`` loop skips them (``p_e1 <= 1e-5`` → early return).

c_e2 unit note (reported to Chief, source_term_spec.md §3.2/§3.3): ``c_e2`` is
a *current* in Amperes, not the η efficiency — spec's "25.5 A/W" is a unit typo
for 25.5 kA/MW. I_EC = 0.51 MA needs ``c_e2 = η·P = 25.5 kA/MW · 20 MW =
5.1e5 A`` (the 2.0e4× difference is what the self-test reports).
"""

from __future__ import annotations

import numpy as np

__all__ = ["apply_ec_cd", "ech_power_calc"]

_CM_PER_M = 100.0

# spec §3.3 defaults (source_term_spec.md:225-233); ITER geometry in m.
_DEFAULTS = {
    "eff_cd": 1.0,
    "c_e2_A": 5.1e5,  # per-launcher current in A (η=25.5 kA/MW × 20 MW = 510 kA)
    "power_W": 20.0e6,
    "freq_GHz": 170.0,
    "rho_dep": 0.2,
    "width_rho": 0.05,
    "r_axis_m": 6.2,
    "z_axis_m": 0.4,
    "a_minor_m": 2.0,
}


def _memo(st):
    return st.memo if st is not None else {}


def apply_ec_cd(S, st, ec_cd=None, ech_params=None):
    """Write the ``heating.ech`` config section into ``S`` and ``st.memo``.

    Parameters
    ----------
    S, st :
        DINA state and Static memo. ``st.memo['pow_emo.eff_cd']`` is set here.
    ec_cd : dict, optional
        ``heating.ech.ec_cd``: ``enabled`` (bool), ``eff_cd`` (float),
        ``c_e2_A`` (float, per-launcher driven current in Amperes).
    ech_params : dict, optional
        ``heating.ech.params``: ``power_W``, ``rho_dep``, ``width_rho``,
        ``r_axis_m``, ``z_axis_m``, ``a_minor_m``. ``rho_dep``/``width_rho``
        are mapped to the midplane launcher box (r/z/dr/dz in cm).

    No-op when ``ec_cd`` is missing or ``enabled`` is falsy, leaving DINA's
    default ``eff_cd = 0`` (legacy off-path) unchanged.
    """
    ec_cd = ec_cd or {}
    if not ec_cd.get("enabled", False):
        return

    st.memo["pow_emo.eff_cd"] = float(ec_cd.get("eff_cd", _DEFAULTS["eff_cd"]))
    c_e2_A = float(ec_cd.get("c_e2_A", _DEFAULTS["c_e2_A"]))
    S.c_ech14.c_e2[0] = c_e2_A

    p = ech_params or {}
    r_axis = float(p.get("r_axis_m", _DEFAULTS["r_axis_m"]))
    z_axis = float(p.get("z_axis_m", _DEFAULTS["z_axis_m"]))
    a_minor = float(p.get("a_minor_m", _DEFAULTS["a_minor_m"]))
    rho_dep = float(p.get("rho_dep", _DEFAULTS["rho_dep"]))
    width = float(p.get("width_rho", _DEFAULTS["width_rho"]))

    t_s = p.get("power_t_s")
    p_MW = p.get("power_MW")
    if t_s and p_MW and len(t_s) >= 2:
        # five-phase EC power waveform (spec §3); ech_power_calc refreshes p_e2 each step
        st.memo["ech.power_t_s"] = [float(x) for x in t_s]
        # p_e2 is in MEGAWATTS (DINA convention: _p_ech1 does sb_ech1 = shape *
        # power_ech1 * 6.25e8, so power_ech1 = p_e1 must be bare MW to match the
        # emo source qde0 whose integral is emoe_MW * PNOR). Writing W (x1e6)
        # made the ECH heating 1e6x too strong -> equilibrium blow-up at 78.5 s.
        st.memo["ech.power_p_MW"] = [float(x) for x in p_MW]
        S.c_ech8.p_e2[0] = float(p_MW[0])
        p_full_MW = float(max(p_MW))
    else:
        # legacy constant-power key is named power_W (W); convert to MW.
        S.c_ech8.p_e2[0] = float(p.get("power_W", _DEFAULTS["power_W"])) / 1.0e6
        p_full_MW = S.c_ech8.p_e2[0]
    # ECCD current must scale with the instantaneous EC power. The DINA
    # native path (pow_emo, m7_inputs.py:273) normalizes the driven current to
    # tpl_ech1 = eff_cd * c_e2 * 1e-3 (kA), a CONSTANT independent of p_e1.
    # c_e2_A is defined at full power, so store the A/MW efficiency and let
    # ech_power_calc rescale c_e2[0] = eta * p_e2[0] each step (I_ECCD = eta·P).
    st.memo["ech.eta_A_per_MW"] = c_e2_A / max(p_full_MW, 1.0)
    S.c_ech8.r_e2[0] = (r_axis + rho_dep * a_minor) * _CM_PER_M
    S.c_ech8.z_e2[0] = z_axis * _CM_PER_M
    S.c_ech8.dr_e2[0] = width * a_minor * _CM_PER_M
    S.c_ech8.dz_e2[0] = width * a_minor * _CM_PER_M

    # Launchers 2..9 off: pow_emo's fixed 9-loop skips them on p_e1 <= 1e-5.
    for kk in range(1, 9):
        S.c_ech8.p_e2[kk] = 0.0
        S.c_ech14.c_e2[kk] = 0.0


def ech_power_calc(S, st=None):
    """Per-step EC power waveform -> ``c_ech8.p_e2[0]`` (``pre_energy`` → ``pow_emo`` reads it).

    Registered in ``m9_driver.free_step`` immediately before ``pre_energy`` so the ECCD
    deposition and current follow the five-phase ``P_EC(t)`` (spec §3).  No-op when
    ``apply_ec_cd`` wrote a constant ``power_W`` (no ``ech.power_*`` in memo).
    """
    memo = _memo(st)
    t_s = memo.get("ech.power_t_s")
    p_MW = memo.get("ech.power_p_MW")
    if not t_s or not p_MW or len(t_s) < 2:
        return
    S.c_ech8.p_e2[0] = float(np.interp(float(S.ge2.tt) * 1.0e-3, t_s, p_MW))
    # Rescale ECCD current with the instantaneous power (see apply_ec_cd):
    # c_e2[0] = eta * p_e2[0], so tpl_ech1 = eff_cd * c_e2 * 1e-3 = eta * P_EC.
    eta = memo.get("ech.eta_A_per_MW")
    if eta:
        S.c_ech14.c_e2[0] = eta * S.c_ech8.p_e2[0]
