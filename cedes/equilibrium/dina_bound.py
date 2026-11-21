"""LCFS pieces of ``ptoke1``, written as the Fortran calls them.

``pom_lim`` is the ray length already returned by ``limiter_rays``.
``separatrix1`` walks outward from the reference ellipse. ``psi_b`` keeps
that value, and on a limiter contact replaces it with the highest ψ on the
neighbouring wall segments. ``feeti`` is the four-point interpolant ``fit``
uses when ``k = 1``.
"""

from __future__ import annotations

import numpy as np


def feeti_many(x, y, xp):
    """``feeti`` for many ``xp``. Fewer than four knots falls back to linear."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    xp = np.asarray(xp, dtype=np.float64)
    if x.size == 0:
        return np.zeros(xp.shape, dtype=np.float64)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if x.size > 1:
        keep = np.r_[True, np.diff(x) > 1.0e-14]
        x = x[keep]
        y = y[keep]
    flat = np.clip(xp.reshape(-1), float(x[0]), float(x[-1]))
    if x.size < 4:
        return np.interp(flat, x, y).reshape(xp.shape)
    idx = np.clip(np.searchsorted(x, flat, side="right") - 1, 0, x.size - 2)
    out = np.empty(flat.size, dtype=np.float64)
    n = int(x.size)
    # Bracket i (1-based) selects x(i-1:i+2), the first knot, or the last four.
    start = np.where(idx == 0, 0, np.where(idx == n - 2, n - 4, idx - 1))
    for s in np.unique(start):
        sel = start == s
        out[sel] = _lagrange(x[s:s + 4], y[s:s + 4], flat[sel])
    return out.reshape(xp.shape)


def _lagrange(xs, ys, xp):
    """``fit`` with ``k = 1``: the value of the four-point Lagrange polynomial."""
    c = np.empty(4, dtype=np.float64)
    for k in range(4):
        den = 1.0
        for j in range(4):
            if j != k:
                den *= float(xs[k] - xs[j])
        c[k] = float(ys[k]) / den if den != 0.0 else 0.0
    d = xp[..., None] - xs[None, :]
    d12 = d[..., 0] * d[..., 1]
    d13 = d[..., 0] * d[..., 2]
    d23 = d[..., 1] * d[..., 2]
    return (c[0] * d23 + c[1] * d13 + c[2] * d12) * d[..., 3] + c[3] * d12 * d[..., 2]


def psep_from_separatrix(
    psi, R, Z, um, vm, theta, pom, valid, wall_r, wall_z, eu, elong, delta0,
):
    """``psi_b`` after ``separatrix1``.

    The walk starts at ``0.9`` of the distance to the reference ellipse
    ``abeg = 0.5*eu``, ``elong*abeg``, and steps by ``0.1*delta0``. Rays are
    visited from the shortest ``pom``, then in angle order. A limiter contact
    is refined on the wall segments next to that point.
    """
    from cedes.equilibrium.dina_picard import _sample_many

    theta = np.asarray(theta, dtype=np.float64)
    pom = np.asarray(pom, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    n = int(theta.size)
    if n == 0 or not np.any(valid):
        return float("nan"), float("nan"), float("nan")
    cm = float(np.nanmax(np.abs(np.asarray(R)))) >= 50.0
    dpo = 0.1 * float(delta0)
    if dpo <= 0.0:
        dpo = 1.0e-4 * max(float(eu), 1.0)
    abeg = 0.5 * float(eu)
    elong = float(elong) if np.isfinite(float(elong)) and float(elong) > 0.0 else 1.0
    cosin = np.cos(theta)
    sinus = np.sin(theta)
    uk = float(um) + abeg * cosin
    vk = float(vm) + elong * abeg * sinus
    po = np.hypot(uk - float(um), vk - float(vm))
    p_min = -1.0e14
    best = None
    # psi_b: i1 = 2, i2 = m-1, i3 = shortest pom. Rays 1 and m are not walked.
    # 0-based indices 1 .. n-2, wrapped by i = i0 + i3 - i1; if i > i2: i = i - i2 + 1.
    i1 = 1
    i2 = n - 2
    i3 = i1
    shortest = np.inf
    for i in range(i1, i2 + 1):
        if valid[i] and np.isfinite(pom[i]) and float(pom[i]) < shortest:
            shortest = float(pom[i])
            i3 = i
    span = i2 - i1 + 1
    for i0 in range(i1, i2 + 1):
        i = i0 + i3 - i1
        if i > i2:
            i -= span
        if not valid[i] or not np.isfinite(pom[i]) or pom[i] <= dpo:
            continue
        poi0 = 0.9 * float(po[i])
        reach = float(pom[i])
        nstep = int(np.ceil(max(reach - poi0, 0.0) / dpo)) + 1
        pois = np.minimum(poi0 + dpo * np.arange(nstep, dtype=np.float64), reach)
        re = float(um) + pois * float(cosin[i])
        ze = float(vm) + pois * float(sinus[i])
        ps = np.asarray(_sample_many(R, Z, psi, re, ze), dtype=np.float64)
        ps_prev = 1.0e19
        re_prev = float(re[0])
        ze_prev = float(ze[0])
        for j in range(pois.size):
            at_wall = float(pois[j]) >= reach - 1.0e-9
            sample = float(ps[j]) if np.isfinite(ps[j]) else ps_prev
            rose = sample > ps_prev
            if at_wall and not rose:
                if sample >= p_min:
                    p_min = sample
                    best = (p_min, float(re[j]), float(ze[j]))
                break
            if sample < p_min:
                break
            if sample < ps_prev:
                ps_prev = sample
                re_prev = float(re[j])
                ze_prev = float(ze[j])
                continue
            if ps_prev < 1.0e18:
                p_min = float(ps_prev)
                best = (p_min, re_prev, ze_prev)
            break
    if best is None:
        return float("nan"), float("nan"), float("nan")
    psep, rsep, zsep = best
    tol = 1.0e-4 if cm else 1.0e-6
    posepa = float(np.hypot(rsep - float(um), zsep - float(vm)))
    contact = False
    for i in range(n):
        if valid[i] and np.isfinite(pom[i]) and abs(posepa - float(pom[i])) < tol:
            contact = True
            break
    if contact:
        # psi_b replaces the bilinear value with boxd's pdd(1), then the wall max.
        from cedes.equilibrium.dina_picard import boxd_pdd
        pdd = boxd_pdd(psi, R, Z, rsep, zsep)
        if np.isfinite(pdd[0]):
            psep = float(pdd[0])
        psep, rsep, zsep = _wall_max(psi, R, Z, wall_r, wall_z, rsep, zsep, psep)
    return float(psep), float(rsep), float(zsep)


def _wall_max(psi, R, Z, wall_r, wall_z, rsep, zsep, psep):
    """The limiter branch of ``psi_b``: highest ψ on the nearby wall segments.

    The value is ``boxd``'s ``pdd(1)``, the same replacement ``psi_b`` writes
    after a limiter contact.
    """
    wr = np.asarray(wall_r, dtype=np.float64).ravel()
    wz = np.asarray(wall_z, dtype=np.float64).ravel()
    if wr.size < 2:
        return psep, rsep, zsep
    i_min = int(np.argmin(np.hypot(wr - rsep, wz - zsep)))
    i1 = max(i_min - 1, 1)
    i2 = min(i_min + 1, wr.size - 1)
    n_div = 500
    best_p, best_r, best_z = float(psep), float(rsep), float(zsep)
    for i in range(i1, i2 + 1):
        dxx = (wr[i] - wr[i - 1]) / n_div
        dyy = (wz[i] - wz[i - 1]) / n_div
        xs = wr[i - 1] + dxx * np.arange(1, n_div + 1)
        zs = wz[i - 1] + dyy * np.arange(1, n_div + 1)
        from cedes.equilibrium.dina_picard import boxd_pdd
        ps = np.array([boxd_pdd(psi, R, Z, float(xs[k]), float(zs[k]))[0] for k in range(xs.size)])
        if ps.size == 0 or not np.any(np.isfinite(ps)):
            continue
        k = int(np.nanargmax(ps))
        if np.isfinite(ps[k]) and float(ps[k]) > best_p:
            best_p = float(ps[k])
            best_r = float(xs[k])
            best_z = float(zs[k])
    return best_p, best_r, best_z
