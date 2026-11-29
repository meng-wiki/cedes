"""Surface map, c2 and the edge current on the device.

``ppx_from_profiles`` is ``ppx_pffx`` plus the outer ramp of ``ppx_pffx_corr2``.
``step_profiles`` is the free-boundary tail after Picard: rebuild ``uk, vk``
from the boundary rays (what ``map_ps`` leaves for the outer surface), run
``transf_b_tor`` so ``c2`` and ``c3`` match the new geometry, then ``tpl_cal``
(``difmf``) and ``pp_calc`` / ``pff_calc``. ``tpl`` becomes
``-coef * c2[n-1] * psi8[n-1]`` only when ``ntay`` is past ``keys5.next``.
Nothing here calls libdina.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)


def _pad(a):
    """1-based copy: index ``i`` holds ``a[i-1]``."""
    n = a.shape[0]
    out = jnp.zeros((n + 2,), dtype=jnp.float64)
    return out.at[1:n + 1].set(a)


def _feet_one(f, x, xp, aval):
    """Quadratic ``feet_p`` at one node. ``x`` and ``f`` are the same length."""
    n1 = x.shape[0] - 1

    def find(i, interval):
        inside = ~((xp - x[i]) * (xp - x[i - 1]) > 0.0)
        take = (interval < 0) & inside
        val = jnp.where(i == 1, jnp.int32(2), i)
        return jnp.where(take, val, interval)

    interval = lax.fori_loop(1, n1 + 1, find, jnp.int32(-1))
    i = jnp.clip(interval, 2, n1)
    a0, a1, a2 = x[i - 2], x[i - 1], x[i]
    a0s, a1s, a2s = a0 * a0, a1 * a1, a2 * a2
    delt = a2s * a1 + a1s * a0 + a0s * a2 - a0s * a1 - a1s * a2 - a2s * a0
    delt_s = jnp.where(jnp.abs(delt) < 1.0e-14, jnp.float64(1.0), delt)
    f0, f1, f2 = f[i - 2], f[i - 1], f[i]
    aak = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt_s
    bbk = (a2s * f1 + a1s * f0 + a0s * f2 - a0s * f1 - a1s * f2 - a2s * f0) / delt_s
    cck = f1 - aak * a1s - bbk * a1
    quad = aak * xp * xp + bbk * xp + cck

    def linear(j, out):
        hit = ~((xp - x[j + 1]) * (xp - x[j]) > 0.0)
        pred = f[j] + (xp - x[j]) * (f[j + 1] - f[j]) / (x[j + 1] - x[j])
        return jnp.where(hit, pred, out)

    lin = lax.fori_loop(0, x.shape[0] - 1, linear, aval)
    missed = interval < 0
    tiny = jnp.abs(delt) < 1.0e-14
    return jnp.where(missed, aval, jnp.where(tiny, lin, quad))


def _corr2(arr):
    """Flatten the outer 20 % and ramp it to zero at the edge."""
    n = arr.shape[0]
    n_pol = (8 * n) // 10
    i_max = (n_pol + n) // 2
    av = jnp.sum(arr[n_pol:n]) / jnp.float64(n - n_pol)
    v1 = arr[n_pol - 1]
    idx = jnp.arange(n_pol, i_max + 1)
    ramp = v1 + (av - v1) * (idx - n_pol) / jnp.float64(i_max - n_pol)
    arr = arr.at[idx - 1].set(ramp)
    vmax = arr[i_max - 1]
    idx2 = jnp.arange(i_max, n + 1)
    ramp2 = vmax * (1.0 - (idx2 - i_max) / jnp.float64(n - i_max))
    return arr.at[idx2 - 1].set(ramp2)


def ppx_from_profiles(shot, static):
    """``ppx_pffx`` then ``ppx_pffx_corr2``. Reads ``dm0, pp, pff``."""
    n = shot["pp"].shape[0]
    dm0 = shot["dm0"]
    span = dm0[n - 1] - dm0[0]
    poa = jnp.zeros((n,), dtype=jnp.float64)
    ratio = (dm0[1:] - dm0[0]) / span
    poa = poa.at[1:].set(jnp.sqrt(jnp.maximum(ratio, 0.0)))
    aiz = jnp.zeros((n + 1,), dtype=jnp.float64)
    aiz = aiz.at[1:n].set(0.5 * (poa[1:] + poa[:-1])).at[n].set(1.0)
    pp = jnp.zeros((n + 1,), dtype=jnp.float64).at[:n].set(shot["pp"])
    pff = jnp.zeros((n + 1,), dtype=jnp.float64).at[:n].set(shot["pff"])
    pp = pp.at[0].set(pp[1])
    pff = pff.at[0].set(pff[1])
    a = static["poa"]

    def one(i, pair):
        ppx, pffx = pair
        xp = a[i - 1]
        ppx = ppx.at[i - 1].set(_feet_one(pp, aiz, xp, ppx[i - 1]))
        pffx = pffx.at[i - 1].set(_feet_one(pff, aiz, xp, pffx[i - 1]))
        return ppx, pffx

    ppx, pffx = lax.fori_loop(2, n, one, (shot["ppx"], shot["pffx"]))
    ppx = ppx.at[0].set(ppx[1]).at[n - 1].set(0.0)
    pffx = pffx.at[0].set(pffx[1]).at[n - 1].set(0.0)
    return {**shot, "ppx": _corr2(ppx), "pffx": _corr2(pffx)}


def _metrics(xpl, ypl, ha):
    """``c2, c3, spo, vi`` from one ``MIDC`` pass. Index 0 stays zero."""
    n, m = xpl.shape
    two_pi = 2.0 * jnp.pi
    nj = m - 2

    def surface(i_s, out):
        c2, c3, spo, vi = out
        ic = i_s - 1

        def cell(j, acc):
            s, vol, sc2, sc3 = acc
            u1 = xpl[i_s, j + 1]
            v1 = ypl[i_s, j + 1]
            u2 = xpl[ic, j + 1]
            v2 = ypl[ic, j + 1]
            u3 = xpl[ic, j]
            v3 = ypl[ic, j]
            u4 = xpl[i_s, j]
            v4 = ypl[i_s, j]
            ua = ((u1 - u2) + u4) - u3
            ut = ((u1 - u4) + u2) - u3
            va = ((v1 - v2) + v4) - v3
            vt = ((v1 - v4) + v2) - v3
            ds = 0.25 * (ua * vt - va * ut)
            uc = 0.25 * (u1 + u2 + u3 + u4)
            g22 = 0.25 * (ut * ut + vt * vt)
            return s + ds, vol + uc * ds, sc2 + g22 / (uc * ds), sc3 + ds / uc

        s, vol, sc2, sc3 = lax.fori_loop(0, nj, cell, (jnp.float64(0.0),) * 4)
        hi = ha[i_s]
        c2 = c2.at[i_s].set((sc2 * hi) / two_pi)
        c3 = c3.at[i_s].set(sc3 / (hi * two_pi))
        spo = spo.at[i_s].set(s / hi)
        vi = vi.at[i_s].set(vol / hi)
        return c2, c3, spo, vi

    z = jnp.zeros((n,), dtype=jnp.float64)
    return lax.fori_loop(1, n, surface, (z, z, z, z))


def _xpl_from_ro(ro, uk, vk, um, vm):
    return um + ro * (uk - um), vm + ro * (vk - vm)


def _feet_rows(ro, poa, a):
    """``feet_p_rows``: move interior surfaces onto the coordinate ``a``."""
    n, mp = ro.shape

    def row(i, ro):
        # i = 2..n-1 writes ro[i-1]
        xp = a[i - 1]
        qz = ro

        def col(c, rowv):
            return rowv.at[c].set(_feet_one(qz[:, c], poa, xp, rowv[c]))

        return ro.at[i - 1].set(lax.fori_loop(0, mp, col, ro[i - 1]))

    return lax.fori_loop(2, n, row, ro)


def _toroidal(c3, f, ha, rs0):
    """Cumulative toroidal flux ``dfmax`` and its normalised radius."""
    n = c3.shape[0]
    pfi = (2.0 * jnp.pi) * rs0 * c3 * f
    df = jnp.zeros((n,), dtype=jnp.float64)
    acc = jnp.float64(0.0)

    def step(i, carry):
        df, acc = carry
        acc = acc + pfi[i] * ha[i]
        return df.at[i].set(acc), acc

    df, _ = lax.fori_loop(1, n, step, (df, acc))
    fmax = df[n - 1]
    poa = jnp.sqrt(jnp.maximum(df / fmax, 0.0)).at[0].set(0.0)
    return df, poa


def transf(shot, static):
    """``transf_b_tor``: up to 10 re-grids, then ``c2`` from the last geometry."""
    um, vm = shot["rmag"], shot["zmag"]
    cs, sn = static["cosin"], static["sinus"]
    pom = shot["pom"]
    uk = um + pom * cs
    vk = vm + pom * sn
    uk = uk.at[0].set(uk[uk.shape[0] - 2]).at[-1].set(uk[1])
    vk = vk.at[0].set(vk[vk.shape[0] - 2]).at[-1].set(vk[1])
    ha = static["ha"]
    a = static["poa"]
    rs0 = static["rs0"]

    def body(carry):
        ro, c2, c3, spo, vi, dfmax, it, err, errp = carry
        xpl, ypl = _xpl_from_ro(ro, uk, vk, um, vm)
        c2, c3, spo, vi = _metrics(xpl, ypl, ha)
        df, poa = _toroidal(c3, shot["f_s"], ha, rs0)
        ro2 = _feet_rows(ro, poa, a)
        rel_a = jnp.max(jnp.abs(poa[1:] - a[1:]) / jnp.maximum(jnp.abs(a[1:]), 1.0e-30))
        rel_f = jnp.max(jnp.abs(df[1:] - dfmax[1:]) / jnp.maximum(jnp.abs(df[1:]), 1.0e-30))
        return ro2, c2, c3, spo, vi, df, it + 1, rel_a, rel_f

    def cond(carry):
        _ro, _c2, _c3, _spo, _vi, _df, it, err, errp = carry
        return (it < 10) & ((it < 1) | (err > 1.0e-5) | (errp > 1.0e-5))

    ro, c2, c3, spo, vi, dfmax, _it, _e, _ep = lax.while_loop(
        cond, body,
        (shot["ro"], shot["c2"], shot["c3"], shot["spo"], shot["vi"], shot["dfmax"],
         jnp.int32(0), jnp.float64(1.0), jnp.float64(1.0)))
    return {**shot, "ro": ro, "c2": c2, "c3": c3, "spo": spo, "vi": vi, "dfmax": dfmax}


def _progp(n, A, B, C, TT1, ALF, T, F, zn, un, eps0):
    """``PROGP`` with ``ll = 3``. Returns ``(T, W)``."""
    U = jnp.zeros((n + 2,), dtype=jnp.float64)
    Z = jnp.zeros((n + 2,), dtype=jnp.float64)

    def fwd(i, carry):
        U, Z, d1 = carry
        r1 = A[i] + B[i] + C[i]
        e1 = C[i] / ALF[i + 1] + TT1[i]
        d1n = jnp.where(i == 2, d1, A[i] / ALF[i] + TT1[i])
        g1 = d1n * U[i] - r1
        bb = 1.0 / (e1 + g1 / ALF[i + 1])
        return U.at[i + 1].set(bb * g1), Z.at[i + 1].set(bb * (F[i] + d1n * Z[i])), d1n

    U, Z, _d1 = lax.fori_loop(2, n, fwd, (U, Z, jnp.float64(0.0)))
    T = T.at[n].set((zn - Z[n]) / (U[n] - un))
    W = jnp.zeros((n + 2,), dtype=jnp.float64).at[n].set(U[n] * T[n] + Z[n])

    def back(k, carry):
        T, W = carry
        i = n - k
        t_im1 = T[i] - W[i] / ALF[i]
        return T.at[i - 1].set(t_im1), W.at[i - 1].set(U[i - 1] * t_im1 + Z[i - 1])

    T, W = lax.fori_loop(0, n - 2, back, (T, W))
    return T, W


def tpl_cal(shot, static):
    """One ``difmf`` step and the edge current ``-coef * c2[n-1] * psi8[n-1]``."""
    n = shot["c2"].shape[0]
    pi = static["pi"]
    rs0 = static["rs0"]
    tay = shot["tay"]
    ntay = shot["ntay"]
    nxt = static["next_step"]
    fn = shot["f_s"][n - 1]
    past = ntay > nxt
    udm0 = jnp.float64(0.0)
    zdm0 = shot["tpl"] * 4.0 * pi / (10.0 * fn)
    udm1 = 4.0 * pi / (10.0 * shot["pll"] * fn)
    udd = -(shot["fdd"] - shot["fdd0"]) / (tay * 100.0)
    zdm1 = udm1 * (-shot["dmn"][n - 1] + shot["pll0"] * shot["tpl0"] + udd * tay * 100.0)
    udm = jnp.where(past, udm1, udm0)
    zdm = jnp.where(past, zdm1, zdm0)

    psi = _pad(shot["psi8"])
    dm0 = _pad(shot["dm0"])
    dmn = _pad(shot["dmn"])
    dfmax = _pad(shot["dfmax"])
    dfmax0 = _pad(shot["dfmax0"])
    fx = _pad(shot["f_s"])
    ajb = _pad(shot["ajb"])
    sigk = _pad(shot["sigk"])
    aj0 = _pad(shot["aj0"])
    te0 = _pad(shot["te0"])
    c2 = _pad(shot["c2"])
    c3 = _pad(shot["c3"])
    spo = _pad(shot["spo"])
    ai = _pad(static["ai"])
    ha2 = _pad(static["ha2"])
    ha = _pad(static["ha"])
    zeff = _pad(shot["zeff"])
    pfi = jnp.zeros((n + 2,), dtype=jnp.float64)
    pfi = pfi.at[2:n + 1].set((2.0 * pi) * rs0 * c3[2:n + 1] * fx[2:n + 1])
    ajb = ajb.at[2].set(0.5 * ajb[3])

    sig0 = static["sig0"]
    sig0_new = 9.0 / (4.0 * pi * sig0) * 1.0e4
    ptor = jnp.where(past, jnp.float64(1.0), jnp.float64(0.0))
    kbu = jnp.where(ntay >= 4.0, jnp.float64(1.0), jnp.float64(0.0))

    tsig = jnp.zeros((n + 2,), dtype=jnp.float64)
    sigk2 = sigk

    def sig_row(i, carry):
        tsig, sigk2 = carry
        txx = 0.5 * (te0[i] + te0[i - 1])
        sk = jnp.where(jnp.abs(sigk2[i]) <= 1.0e-3, 1.0 / zeff[i], sigk2[i])
        ts = jnp.power(txx, 1.5) * sk / (1.0 + ai[i] * 0.0)
        return tsig.at[i].set(ts), sigk2.at[i].set(sk)

    tsig, sigk2 = lax.fori_loop(2, n + 1, sig_row, (tsig, sigk2))

    dh1 = jnp.zeros((n + 2,), dtype=jnp.float64)
    dh2 = jnp.zeros((n + 2,), dtype=jnp.float64)
    dh1 = dh1.at[2].set(2.0 * ha[2] / (2.0 * ha[2] + ha[3]))
    dh2 = dh2.at[2].set(ha[3] / (2.0 * ha[2] + ha[3]))

    def dh_row(i, carry):
        dh1, dh2 = carry
        return (dh1.at[i].set(ha[i] / (ha[i] + ha[i + 1])),
                dh2.at[i].set(ha[i + 1] / (ha[i] + ha[i + 1])))

    dh1, dh2 = lax.fori_loop(3, n, dh_row, (dh1, dh2))

    sig = jnp.zeros((n + 2,), dtype=jnp.float64)
    gk = jnp.zeros((n + 2,), dtype=jnp.float64)
    # fz[2] stays 0. The conductivity loop starts at the third surface.
    fz = jnp.zeros((n + 2,), dtype=jnp.float64)
    fji = jnp.zeros((n + 2,), dtype=jnp.float64)
    teta = jnp.zeros((n + 2,), dtype=jnp.float64)
    dfma = jnp.zeros((n + 2,), dtype=jnp.float64)
    vg = jnp.zeros((n + 2,), dtype=jnp.float64)
    teta = teta.at[2].set(1.0 / ha2[2])

    def coef_row(i, carry):
        sig, gk, fz, fji, teta, dfma, vg = carry
        sig_i = sig0 / tsig[i] / c3[i] * fx[i]
        gk_i = -c2[i] / fx[i]
        fz_i = 1.0 / sig_i
        acc = (kbu * ajb[i]) * 9.0e3
        den = sig0_new * tsig[i] * pfi[i]
        fji_i = acc / den * 2.0 * pi * spo[i] * rs0 * fx[i]
        dfma_i = -ptor * (dfmax[i] - dfmax0[i]) / tay
        return (sig.at[i].set(sig_i), gk.at[i].set(gk_i), fz.at[i].set(fz_i),
                fji.at[i].set(fji_i), teta.at[i].set(1.0 / ha2[i]),
                dfma.at[i].set(dfma_i), vg.at[i].set(fz_i / pfi[i]))

    sig, gk, fz, fji, teta, dfma, vg = lax.fori_loop(
        3, n + 1, coef_row, (sig, gk, fz, fji, teta, dfma, vg))

    A = jnp.zeros((n + 2,), dtype=jnp.float64)
    B = jnp.zeros((n + 2,), dtype=jnp.float64)
    C = jnp.zeros((n + 2,), dtype=jnp.float64)
    # ug is identically zero, so the beta terms vanish. alfa is 1.
    dh = dh1[2] + dh2[2]
    B = B.at[2].set((dh2[2] * fz[2] * 1.0 + dh1[2] * fz[3] * 1.0) / tay)
    C = C.at[2].set(1.0 / ha[3] * vg[3] * dh1[2] * dfma[2])
    B = B.at[2].set(B[2] - 1.0 / ha[3] * vg[3] * dh1[2] * dfma[2])

    def abc_row(i, carry):
        A, B, C = carry
        dh_i = dh1[i] + dh2[i]
        b = (dh2[i] * fz[i] + dh1[i] * fz[i + 1]) / tay
        a = -1.0 / ha[i] * vg[i] * dh2[i] * dfma[i]
        c = 1.0 / ha[i + 1] * vg[i + 1] * dh1[i] * dfma[i]
        b = (b + 1.0 / ha[i] * vg[i] * dh2[i] * dfma[i]
             - 1.0 / ha[i + 1] * vg[i + 1] * dh1[i] * dfma[i])
        return A.at[i].set(a), B.at[i].set(b), C.at[i].set(c)

    A, B, C = lax.fori_loop(3, n, abc_row, (A, B, C))
    agk = jnp.zeros((n + 2,), dtype=jnp.float64).at[3:n + 1].set(gk[3:n + 1] / ha[3:n + 1])
    fdm = jnp.zeros((n + 2,), dtype=jnp.float64)

    def fdm_row(i, fdm):
        val = ((fz[i] * dh2[i] + fz[i + 1] * dh1[i]) / tay * dmn[i]
               + fz[i] * fji[i] * dh2[i] + fz[i + 1] * fji[i + 1] * dh1[i])
        return fdm.at[i].set(val)

    fdm = lax.fori_loop(2, n, fdm_row, fdm)
    dm = jnp.zeros((n + 2,), dtype=jnp.float64).at[n].set(dm0[n])
    dm, wdm0 = _progp(n, A, B, C, teta, agk, dm, fdm, zdm, udm, static["eps0"])
    dm0 = dm0.at[2:n + 1].set(dm[2:n + 1])
    psi = psi.at[3:n + 1].set(wdm0[3:n + 1] / gk[3:n + 1])
    psi = psi.at[2].set(0.5 * dh1[2] * psi[3])
    dm0 = dm0.at[1].set(dm0[2] - psi[2] * ha[2])

    psi8 = psi[1:n + 1]
    dm0_s = dm0[1:n + 1]
    coef = static["coef_efit"]
    tpl_tor = -coef * shot["c2"][n - 1] * psi8[n - 1]
    tpl = jnp.where(past, tpl_tor, shot["tpl"])
    return {**shot, "psi8": psi8, "dm0": dm0_s, "tpl": tpl, "sigk": sigk2[1:n + 1], "ajb": ajb[1:n + 1]}


def _interp_edge(c20, ai):
    """``interp`` coefficients on ``ai``. ``aak[1:]`` aligns with ``ai[1:]``."""
    n = c20.shape[0]
    a0, a1, a2 = ai[0:n - 2], ai[1:n - 1], ai[2:n]
    f0, f1, f2 = c20[0:n - 2], c20[1:n - 1], c20[2:n]
    a0s, a1s, a2s = a0 * a0, a1 * a1, a2 * a2
    delt = a2s * a1 + a1s * a0 + a0s * a2 - a0s * a1 - a1s * a2 - a2s * a0
    aak = jnp.zeros((n,), dtype=jnp.float64)
    bbk = jnp.zeros((n,), dtype=jnp.float64)
    aak = aak.at[1:n - 1].set((f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt)
    bbk = bbk.at[1:n - 1].set((a2s * f1 + a1s * f0 + a0s * f2 - a0s * f1 - a1s * f2 - a2s * f0) / delt)
    aak = aak.at[n - 1].set(aak[n - 2])
    bbk = bbk.at[n - 1].set(bbk[n - 2])
    return aak, bbk


def pp_pff(shot, static):
    """``pp_calc`` then ``pff_calc`` (``TOKK`` and the inward ``f``)."""
    n = shot["pp"].shape[0]
    pi = static["pi"]
    rs0 = static["rs0"]
    ha = static["ha"]
    ai = static["ai"]
    te, tq, pne = shot["te0"], shot["tq0"], shot["pne"]
    p = (te + tq) * pne * 200.0 * 1.0e-6
    psi = shot["psi8"]
    pp = jnp.zeros((n,), dtype=jnp.float64)
    pp = pp.at[1:].set(-(p[1:] - p[:-1]) / (ha[1:] * psi[1:]) * 2.0 * pi * rs0)
    pp = pp.at[0].set(pp[1])
    c2, c3 = shot["c2"], shot["c3"]
    spo, vi = shot["spo"], shot["vi"]
    c20 = jnp.zeros((n,), dtype=jnp.float64).at[1:].set(-c2[1:] * psi[1:])
    aak, bbk = _interp_edge(c20, ai)
    dkof = 10.0 / (4.0 * pi)
    tok1 = jnp.zeros((n,), dtype=jnp.float64)
    tok1 = tok1.at[1:].set(dkof * (2.0 * aak[1:] * ai[1:] + bbk[1:]) / spo[1:])
    pff = jnp.zeros((n,), dtype=jnp.float64)
    pff = pff.at[1:].set(-(2.0 * spo[1:] / (c3[1:] * 2.0 * pi * rs0)
                           * (tok1[1:] / dkof + pp[1:] * vi[1:] / (rs0 * spo[1:]))))
    f = shot["f_s"]
    f = f.at[n - 1].set(static["bt0"])
    fsqrt = static["bt0"] * static["bt0"]

    def back(k, carry):
        f, fsqrt = carry
        i = n - k
        fprime = -pff[i - 1]
        fhelp = fprime * (psi[i - 1] / (2.0 * pi * rs0))
        fsqrt = fsqrt - fhelp * ha[i - 1]
        return f.at[i - 2].set(jnp.sqrt(jnp.maximum(fsqrt, 0.0))), fsqrt

    f, _fs = lax.fori_loop(0, n - 1, back, (f, fsqrt))
    fx = jnp.zeros((n,), dtype=jnp.float64)
    fx = fx.at[1:].set(0.5 * (f[1:] + f[:-1]))
    fx = fx.at[0].set(fx[1])
    return {**shot, "pp": pp, "pff": pff, "f_s": fx}


def _flux_ro(shot, static):
    """Normalised radii of the ``psval`` surfaces, the ``map_ps`` input to ``transf``.

    Surface ``i`` sits where ``psi = pmag + a[i]^2 (pbound - pmag)`` along the
    boundary ray. ``a[-1] = 1``, so the outer surface is the boundary.
    """
    from cedes.dmod.jax_eq import boxd_one

    x, y = static["x"], static["y"]
    dx, dy = static["dx"], static["dy"]
    cs, sn = static["cosin"], static["sinus"]
    a = static["poa"]
    pmag = shot["pmag"]
    pbound = shot["psep"] + static["e_sep"] * (pmag - shot["psep"])
    ps = pmag + a * a * (pbound - pmag)
    psi = shot["psi"]
    rmag, zmag = shot["rmag"], shot["zmag"]
    pom = shot["pom"]

    def frac(target, th_c, th_s, rad):
        def body(carry, _k):
            lo, hi = carry
            mid = 0.5 * (lo + hi)
            p0 = boxd_one(psi, x, y, dx, dy, rmag + mid * th_c, zmag + mid * th_s)[0]
            lo2 = jnp.where(p0 > target, mid, lo)
            hi2 = jnp.where(p0 > target, hi, mid)
            return (lo2, hi2), None

        (_lo, hi), _ = lax.scan(body, (jnp.float64(0.0), rad), jnp.arange(18))
        return hi / jnp.maximum(rad, jnp.float64(1.0e-6))

    ro = jax.vmap(
        lambda th_c, th_s, rad: jax.vmap(lambda target: frac(target, th_c, th_s, rad))(ps)
    )(cs, sn, pom)
    ro = jnp.swapaxes(ro, 0, 1)
    return ro.at[0].set(0.0).at[-1].set(1.0)


def step_profiles(shot, static):
    """Geometry, c2, psi8, Ip, then p' and ff' for the next step."""
    shot = {**shot, "ro": _flux_ro(shot, static)}
    shot = transf(shot, static)
    shot = tpl_cal(shot, static)
    return pp_pff(shot, static)
