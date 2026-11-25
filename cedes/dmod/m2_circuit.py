"""M2: conductor circuit, ``gen.f``.

One call is one linear solve of the vessel + PF circuit with the plasma
flux change as source::

    fu     = a_gen @ t_gen0 - (psp_gen - psp_gen0) + [0..0, vchopper*100*tay]
    t_gen  = a1_gen @ fu
    tcam   = t_gen[:ncam],  pf = t_gen[ncam:],  tokc = sum(tcam)

``a1_gen`` is the inverse of ``a_gen + tay*1e5*diag(rcam, pfres)``
(``inv_gen``). ``shape_pfres`` swaps in the tabulated coil resistance when a
table time is reached and then rebuilds ``a1_gen``.
"""
from __future__ import annotations

import numpy as np

from cedes.dmod import _nb

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    @jax.jit
    def _solve_jax(a1, a, t0, dpsp, u):
        return a1 @ (a @ t0 - dpsp + u)
except Exception:  # pragma: no cover
    jax = None


def _seq_matvec(m, v):
    y = np.zeros(m.shape[0], dtype=np.float64)
    _nb.seq_accumulate(y, np.asarray(m, dtype=np.float64), np.asarray(v, dtype=np.float64))
    return y


def gen(S, use_jax=False):
    ncam = int(S.ves2.ncam)
    npf = int(S.pf1.npf)
    n = int(S.gen1.n_gen)
    S.gen4.psp_gen[:ncam] = S.ves1.psp[:ncam]
    S.gen4.psp_gen[ncam:ncam + npf] = S.pf7.plasma[:npf]
    S.c_ien_gen.i_en = int(S.c_ien_gen.i_en) + 1
    if int(S.c_ien_gen.i_en) == 1:
        S.gen5.t_gen[:ncam] = S.ves1.tcam[:ncam]
        S.gen5.t_gen[ncam:ncam + npf] = S.pf1.pf[:npf]
        return
    if int(S.c_curr_drive.k_cd) == 1:
        raise NotImplementedError("current-drive branch is not used in the 15 MA case")
    tay = float(S.ge2.tay)
    a = S.gen3.a_gen[:n, :n]
    a1 = S.gen2.a1_gen[:n, :n]
    t0 = S.gen5.t_gen0[:n]
    dpsp = S.gen4.psp_gen[:n] - S.gen4.psp_gen0[:n]
    u = np.zeros(n)
    u[ncam:ncam + npf] = S.cont1.vchopper[:npf] * 100.0 * tay
    from cedes.dmod.jax_kernels import enabled, seq_gemv

    if enabled():
        fu = seq_gemv(a, t0) - dpsp + u
        t = seq_gemv(a1, fu)
    elif use_jax and jax is not None:
        t = np.asarray(_solve_jax(a1, a, t0, dpsp, u))
    else:
        # gen.f's j-ascending sums: loopflux's vloop differences two nearly
        # equal fluxes built from tcam, so BLAS reordering shows at 1e-9 there
        fu = _seq_matvec(a, t0) - dpsp + u
        t = _seq_matvec(a1, fu)
    S.gen5.t_gen[:n] = t
    S.ves1.tcam[:ncam] = t[:ncam]
    S.ves9.tokc = float(np.cumsum(t[:ncam])[-1])
    S.pf1.pf[:npf] = t[ncam:ncam + npf]


def time_gen(S):
    n = int(S.gen1.n_gen)
    S.gen4.psp_gen0[:n] = S.gen4.psp_gen[:n]
    S.gen5.t_gen0[:n] = S.gen5.t_gen[:n]


def inv_gen(S, static):
    """``a_gen`` and its inverse with resistances (``inv_gen``)."""
    ncam = int(S.ves2.ncam)
    npf = int(S.pf1.npf)
    n = ncam + npf
    tay = float(S.ge2.tay)
    pmj = static["ves3"]["pmj"][:ncam, :ncam]
    pfc = S.ves5.pfc[:ncam, :npf]
    pfind = S.pf8.pfind[:npf, :npf]
    a = np.zeros((n, n))
    a[:ncam, :ncam] = pmj
    a[:ncam, ncam:] = pfc
    a[ncam:, :ncam] = pfc.T
    a[ncam:, ncam:] = pfind
    S.gen3.a_gen[:n, :n] = a
    m = a.copy()
    m[np.arange(ncam), np.arange(ncam)] += tay * S.ves4.rcam[:ncam] * 1.0e5
    m[ncam + np.arange(npf), ncam + np.arange(npf)] += tay * S.pf8.pfres[:npf] * 1.0e5
    S.gen2.a1_gen[:n, :n] = np.linalg.inv(m)
    S.gen1.n_gen = n


def shape_pfres(S, static, memo):
    """Tabulated coil resistance (``c_pfres``); ``memo`` keeps ``i_sh`` and the table."""
    tt = float(S.ge2.tt)
    tay = float(S.ge2.tay)
    npf = int(S.pf1.npf)
    memo["i_sh"] = memo.get("i_sh", 0) + 1
    tab = static["c_pfres"]
    if memo["i_sh"] == 1:
        n_t = int(tab["n_t_c1"])
        memo["t_t"] = tab["t_t_c1"][:n_t] * 1000.0
        memo["pf_t"] = tab["pf_t_c1"][:, :n_t]
        tt1 = 0.0
        for i in range(1, n_t):
            if memo["t_t"][i] >= tt:
                tt1 = memo["t_t"][i - 1]
                break
        memo["tt1_first"] = tt1
        tt1_use = tt1
    else:
        tt1_use = tt
    k_inv = False
    for i, t_i in enumerate(memo["t_t"]):
        t1 = t_i - 0.49 * tay
        t2 = t_i + 0.51 * tay
        if (tt1_use - t1) * (tt1_use - t2) <= 0.0:
            S.pf8.pfres[:npf] = memo["pf_t"][:npf, i]
            k_inv = True
    if k_inv:
        inv_gen(S, static)
