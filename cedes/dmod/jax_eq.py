"""One free-boundary step on device: Picard, separatrix, rays, transport.

The shot is a pytree. Static Green's matrices and the mesh are closed over.
``lax.while_loop`` is the Picard iteration, so a batch is ``vmap`` of this
function and does not return to Python between iterations.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from cedes.dmod._poisson import _setup
from cedes.dmod.jax_kernels import _seq_gemv, _solve_rhs

jax.config.update("jax_enable_x64", True)

ERRT = jnp.float64(1.0e-14)
PI = jnp.float64(np.pi)
_RAYS = jnp.asarray(np.arange(2.0, 260.0, 0.5), dtype=jnp.float64)


def _power3(x):
    return x * x * x


def _bicoef(psi, i0, j0):
    """Same 4x4 coefficients as ``_nb._bicoef``. ``i0``, ``j0`` are scalars."""
    sp = psi[i0, j0]

    def corner(q):
        a = i0 + q // 2
        b = j0 + q % 2
        v0 = psi[a, b] - sp
        v1 = 0.5 * (psi[a + 1, b] - psi[a - 1, b])
        v2 = 0.5 * (psi[a, b + 1] - psi[a, b - 1])
        v3 = 0.25 * (psi[a + 1, b + 1] - psi[a - 1, b + 1] - psi[a + 1, b - 1] + psi[a - 1, b - 1])
        return jnp.stack([v0, v1, v2, v3])

    v = jnp.stack([corner(q) for q in range(4)])
    f10, f01, f11 = v[0, 1], v[0, 2], v[0, 3]
    f02 = 3.0 * v[1, 0] - 2.0 * f01 - v[1, 2]
    f03 = v[1, 2] + f01 - 2.0 * v[1, 0]
    f12 = 3.0 * v[1, 1] - 3.0 * f10 - v[1, 3] - 2.0 * f11
    f13 = v[1, 3] + 2.0 * f10 - 2.0 * v[1, 1] + f11
    f20 = 3.0 * v[2, 0] - 2.0 * f10 - v[2, 1]
    f30 = v[2, 1] + f10 - 2.0 * v[2, 0]
    f21 = 3.0 * v[2, 2] - 3.0 * f01 - v[2, 3] - 2.0 * f11
    f31 = v[2, 3] + 2.0 * f01 - 2.0 * v[2, 2] + f11
    r1 = v[3, 0] - v[2, 0] - v[2, 2] - (f02 + f12 + f03 + f13)
    r2 = v[3, 1] - v[2, 1] - v[2, 3] - (f12 + f13)
    r3 = v[3, 2] - v[2, 2] - 2.0 * (f02 + f12) - 3.0 * (f03 + f13)
    r4 = v[3, 3] - v[2, 3] - 2.0 * f12 - 3.0 * f13
    F = jnp.zeros((4, 4), dtype=jnp.float64)
    F = F.at[0, 1].set(f01).at[0, 2].set(f02).at[0, 3].set(f03)
    F = F.at[1, 0].set(f10).at[1, 1].set(f11).at[1, 2].set(f12).at[1, 3].set(f13)
    F = F.at[2, 0].set(f20).at[2, 1].set(f21)
    F = F.at[2, 2].set(9.0 * r1 - 3.0 * r2 - 3.0 * r3 + r4)
    F = F.at[2, 3].set(-6.0 * r1 + 2.0 * r2 + 3.0 * r3 - r4)
    F = F.at[3, 0].set(f30).at[3, 1].set(f31)
    F = F.at[3, 2].set(-6.0 * r1 + 3.0 * r2 + 2.0 * r3 - r4)
    F = F.at[3, 3].set(4.0 * r1 - 2.0 * r2 - 2.0 * r3 + r4)
    return sp, F


def boxd_one(psi, r, z, dr, dz, xx, zz):
    """``boxd1`` value and derivatives. Out-of-grid returns zeros."""
    a_i = (1.0 + ERRT) * (1.0 + (xx - r[0]) / dr)
    a_j = (1.0 + ERRT) * (1.0 + (zz - z[0]) / dz)
    nr, nz = psi.shape
    ival = jnp.floor(a_i).astype(jnp.int32)
    jval = jnp.floor(a_j).astype(jnp.int32)
    ok = (ival >= 1) & (ival < nr) & (jval >= 1) & (jval < nz)
    i0 = ival - 1
    j0 = jval - 1
    ok = ok & (i0 >= 1) & (j0 >= 1) & (i0 + 2 < nr) & (j0 + 2 < nz)
    i0s = jnp.clip(i0, 1, nr - 3)
    j0s = jnp.clip(j0, 1, nz - 3)
    sp, F = _bicoef(psi, i0s, j0s)
    xp = (xx - r[i0s]) / dr
    zp = (zz - z[j0s]) / dz
    px = jnp.stack([jnp.float64(1.0), xp, xp * xp, _power3(xp)])
    pz = jnp.stack([jnp.float64(1.0), zp, zp * zp, _power3(zp)])
    p0 = p1 = p2 = p3 = p4 = p5 = jnp.float64(0.0)
    for k in range(4):
        for ell in range(4):
            pkl = px[k] * pz[ell]
            p0 = p0 + pkl * F[k, ell]
            if k < 3:
                p1 = p1 + pkl * (k + 1) * F[k + 1, ell]
            if k < 2:
                p4 = p4 + pkl * (k + 1) * (k + 2) * F[k + 2, ell]
            if ell < 3:
                p2 = p2 + pkl * (ell + 1) * F[k, ell + 1]
            if ell < 2:
                p5 = p5 + pkl * (ell + 1) * (ell + 2) * F[k, ell + 2]
            if k < 3 and ell < 3:
                p3 = p3 + pkl * (k + 1) * (ell + 1) * F[k + 1, ell + 1]
    z = jnp.float64(0.0)
    return (
        jnp.where(ok, p0 + sp, z),
        jnp.where(ok, p1 / dr, z),
        jnp.where(ok, p2 / dz, z),
        jnp.where(ok, p3 / dr / dz, z),
        jnp.where(ok, p4 / dr / dr, z),
        jnp.where(ok, p5 / dz / dz, z),
    )


def bilinear(psi, x, y, dx, dy, rr, zz):
    """Bilinear sample, the same weights ``separatrix1`` uses on the ray."""
    ri = (rr - x[0]) / dx
    zj = (zz - y[0]) / dy
    ii = jnp.floor(ri).astype(jnp.int32)
    jj = jnp.floor(zj).astype(jnp.int32)
    ii = jnp.clip(ii, 0, x.size - 2)
    jj = jnp.clip(jj, 0, y.size - 2)
    tt = (rr - x[0]) / dx - ii
    uu = (zz - y[0]) / dy - jj
    return ((1.0 - tt) * (1.0 - uu) * psi[ii, jj] + tt * (1.0 - uu) * psi[ii + 1, jj]
            + (1.0 - tt) * uu * psi[ii, jj + 1] + tt * uu * psi[ii + 1, jj + 1])


def spoint(psi, r, z, dr, dz, rw, zw):
    """``spoint``: walk to a stationary point of psi. Returns r, z, psi, ok."""
    dxy = jnp.sqrt(dr * dr + dz * dz)

    def body(_, carry):
        rw, zw, xe0, ye0, p0, ok = carry
        inside = (rw > r[1]) & (rw < r[r.size - 2]) & (zw > z[1]) & (zw < z[z.size - 2])
        p0, p1, p2, p3, p4, p5 = boxd_one(psi, r, z, dr, dz, rw, zw)
        det = p4 * p5 - p3 * p3
        xe = (-p1 * p5 + p3 * p2) / jnp.where(jnp.abs(det) < 1e-15, jnp.float64(1.0), det)
        ye = (-p4 * p2 + p1 * p3) / jnp.where(jnp.abs(det) < 1e-15, jnp.float64(1.0), det)
        de = jnp.sqrt(xe * xe + ye * ye)
        scale = jnp.where(de > dxy, dxy / jnp.maximum(de, 1e-30), jnp.float64(1.0))
        xe = xe * scale
        ye = ye * scale
        step = inside & ok & (jnp.abs(det) >= 1e-15)
        rw2 = jnp.where(step, rw + 0.5 * (xe + xe0), rw)
        zw2 = jnp.where(step, zw + 0.5 * (ye + ye0), zw)
        ok2 = ok & inside & (jnp.abs(det) >= 1e-15)
        return rw2, zw2, jnp.where(step, xe, xe0), jnp.where(step, ye, ye0), p0, ok2

    rw, zw, _, _, p0, ok = lax.fori_loop(
        0, 40, body, (rw, zw, jnp.float64(0.0), jnp.float64(0.0), jnp.float64(0.0), jnp.bool_(True))
    )
    return rw, zw, p0, ok


def _solve(static, sib, boundary):
    """Dirichlet Poisson. ``sib`` and ``boundary`` are (nR, nZ). Interior of the returned field is the solution."""
    am = static["am"]
    nR = boundary.shape[0]
    rhs = -sib[1:-1, 1:-1]
    rhs = rhs.at[0, :].add(am[1] * boundary[0, 1:-1])
    rhs = rhs.at[-1, :].add(static["ap"][nR - 2] * boundary[-1, 1:-1])
    rhs = rhs.at[:, 0].add(0.5 * boundary[1:-1, 0])
    rhs = rhs.at[:, -1].add(0.5 * boundary[1:-1, -1])
    interior = _solve_rhs(rhs, static["cp"], static["inv"], static["ami"])
    return boundary.at[1:-1, 1:-1].set(interior)


def _buneto(static, sib):
    sol = _solve(static, sib, -sib)
    return sib.at[1:-1, 1:-1].set(-sol[1:-1, 1:-1])


def build_static(S, st):
    """Mesh, Green's columns and circuit matrices. Independent of the shot."""
    x = jnp.asarray(np.asarray(S.eq1.x, np.float64))
    y = jnp.asarray(np.asarray(S.eq1.y, np.float64))
    ap, am, _api, ami, cp, inv = _setup(np.asarray(S.eq1.x, np.float64), np.asarray(S.eq1.y, np.float64))
    npf = int(S.pf1.npf)
    ncam = int(S.ves2.ncam)
    n = int(S.gen1.n_gen)
    m = int(S.n_m.m)
    return {
        "x": x, "y": y,
        "dx": jnp.float64(S.eq1.dx), "dy": jnp.float64(S.eq1.dy),
        "dz_bun": jnp.float64(S.bunemn.dz),
        "green_b": jnp.asarray(np.asarray(_green_b(S, st), np.float64)),
        "ap": jnp.asarray(ap), "am": jnp.asarray(am),
        "cp": jnp.asarray(cp), "inv": jnp.asarray(inv), "ami": jnp.asarray(ami),
        "flux": jnp.asarray(np.ascontiguousarray(st["eq3"].fluxarr[:, :npf], np.float64)),
        "ves": jnp.asarray(np.ascontiguousarray(st["eq10"].vesarr[:, :ncam], np.float64)),
        "a_gen": jnp.asarray(np.ascontiguousarray(S.gen3.a_gen[:n, :n], np.float64)),
        "a1_gen": jnp.asarray(np.ascontiguousarray(S.gen2.a1_gen[:n, :n], np.float64)),
        "sinus": jnp.asarray(np.asarray(S.eq6.sinus[:m], np.float64)),
        "cosin": jnp.asarray(np.asarray(S.eq6.cosin[:m], np.float64)),
        "tetq": jnp.asarray(np.asarray(S.eq7.tetq[:m], np.float64)),
        "xu": jnp.asarray(np.asarray(S.eq2.xu[: int(S.eq2.ke)], np.float64)),
        "yu": jnp.asarray(np.asarray(S.eq2.yu[: int(S.eq2.ke)], np.float64)),
        "n": int(S.n_m.n), "m": m, "npf": npf, "ncam": ncam, "ngen": n,
        "rs0": jnp.float64(S.ge1e.rs0),
        "e_sep": jnp.float64(S.halo15.e_sep),
        "eps20": jnp.float64(S.c_eq_phasec_r.eps20),
        "tpl_dir": jnp.float64(S.c_interface1.tpl_dir),
        "coef_efit": jnp.float64(S.efit4.coef_efit),
        "poa": jnp.asarray(np.asarray(S.ge3.a[: int(S.n_m.n)], np.float64)),
        "ha": jnp.asarray(np.asarray(S.ge3.ha[: int(S.n_m.n)], np.float64)),
        "ha2": jnp.asarray(np.asarray(S.ge3.ha2[: int(S.n_m.n)], np.float64)),
        "ai": jnp.asarray(np.asarray(S.ge3.ai[: int(S.n_m.n)], np.float64)),
        "pf_turns": jnp.asarray(np.asarray(S.v_turn.pf_turns[:npf], np.float64)),
        "ncam_f": jnp.float64(ncam),
        "sig0": jnp.float64(S.dfm1.sig0),
        "eps0": jnp.float64(S.ge4.eps0),
        "bt0": jnp.float64(S.dfm7.bt0),
        "pi": jnp.float64(S.ge1.pi),
        "next_step": jnp.float64(S.keys5.next),
    }


def pack_shot(S):
    nr, nz = S.eq1.psi.shape
    n = int(S.n_m.n)
    m = int(S.n_m.m)
    npf = int(S.pf1.npf)
    ncam = int(S.ves2.ncam)
    ngen = int(S.gen1.n_gen)
    return {
        "psi": jnp.asarray(np.asarray(S.eq1.psi, np.float64)),
        "pspl": jnp.asarray(np.asarray(S.eq1.pspl, np.float64).reshape(nr, nz)),
        "psi_g": jnp.asarray(np.asarray(S.eq1g.psi_g, np.float64).reshape(nr, nz)),
        "psext": jnp.asarray(np.asarray(S.eq1e.psext, np.float64)),
        "pf": jnp.asarray(np.asarray(S.pf1.pf[:npf], np.float64)),
        "tcam": jnp.asarray(np.asarray(S.ves1.tcam[:ncam], np.float64)),
        "t_gen": jnp.asarray(np.asarray(S.gen5.t_gen[:ngen], np.float64)),
        "t_gen0": jnp.asarray(np.asarray(S.gen5.t_gen0[:ngen], np.float64)),
        "psp": jnp.asarray(np.asarray(S.gen4.psp_gen[:ngen], np.float64)),
        "psp0": jnp.asarray(np.asarray(S.gen4.psp_gen0[:ngen], np.float64)),
        "plasma_pf": jnp.asarray(np.asarray(S.pf7.plasma[:npf], np.float64)),
        "psp_ves": jnp.asarray(np.asarray(S.ves1.psp[:ncam], np.float64)),
        "ppx": jnp.asarray(np.asarray(S.pol6.ppx[:n], np.float64)),
        "pffx": jnp.asarray(np.asarray(S.pol6.pffx[:n], np.float64)),
        "f_jp": jnp.asarray(np.asarray(S.v_jp.f_jp, np.float64).reshape(nr, nz)),
        "rmag": jnp.float64(S.cont13e.rmag),
        "zmag": jnp.float64(S.cont13.zmag),
        "pmag": jnp.float64(S.fluxc6.pmag),
        "psep": jnp.float64(S.fluxc6.psep),
        "rsep": jnp.float64(S.eq15.rsep),
        "zsep": jnp.float64(S.eq15.zsep),
        "tpl": jnp.float64(S.ge1e.tpl),
        "xleft": jnp.float64(S.eq23.xleft),
        "xright": jnp.float64(S.eq23.xright),
        "elong": jnp.float64(S.ge7.elong),
        "eu": jnp.float64(S.ge7.eu),
        "zout": jnp.float64(S.ge7.zout),
        "rout": jnp.float64(S.ge7.rout),
        "z_cur": jnp.float64(S.vic_rz_cur.z_cur),
        "r_cur": jnp.float64(S.vic_rz_cur.r_cur),
        "brad": jnp.float64(S.cont9.brad),
        "bvert": jnp.float64(S.con2.bvert),
        "rref": jnp.float64(S.con2.rref),
        "zref": jnp.float64(S.con1.zref),
        "omega": jnp.float64(S.eq12.omega),
        "alfa0": jnp.float64(S.eq8.alfa0),
        "tt": jnp.float64(S.ge2.tt),
        "tay": jnp.float64(S.ge2.tay),
        "ntay": jnp.float64(S.ge2.ntay),
        "vchop": jnp.asarray(np.asarray(S.cont1.vchopper[:npf], np.float64)),
        "pom": jnp.asarray(np.asarray(S.fluxc2.pom[:m], np.float64)),
        "gaps": jnp.asarray(np.asarray(S.cont20.gaps[:6], np.float64)),
        "ro": jnp.asarray(np.asarray(S.pol1.ro[:n, :m], np.float64)),
        "f_s": jnp.asarray(np.asarray(S.dfm4.f[:n], np.float64)),
        "psi8": jnp.asarray(np.asarray(S.dfm2.psi8[:n], np.float64)),
        "c2": jnp.asarray(np.asarray(S.mid1.c2[:n], np.float64)),
        "c3": jnp.asarray(np.asarray(S.mid1.c3[:n], np.float64)),
        "dm0": jnp.asarray(np.asarray(S.dfm2.dm0[:n], np.float64)),
        "dmn": jnp.asarray(np.asarray(S.dfm2.dmn[:n], np.float64)),
        "dfmax": jnp.asarray(np.asarray(S.dfm3.dfmax[:n], np.float64)),
        "dfmax0": jnp.asarray(np.asarray(S.dfm3.dfmax0[:n], np.float64)),
        "pp": jnp.asarray(np.asarray(S.dfm4.pp[:n], np.float64)),
        "pff": jnp.asarray(np.asarray(S.dfm4.pff[:n], np.float64)),
        "te0": jnp.asarray(np.asarray(S.en2.te0[:n], np.float64)),
        "tq0": jnp.asarray(np.asarray(S.en2.tq0[:n], np.float64)),
        "pne": jnp.asarray(np.asarray(S.en1.pne[:n], np.float64)),
        "zeff": jnp.asarray(np.asarray(S.ge6.zeff[:n], np.float64)),
        "ajb": jnp.asarray(np.asarray(S.dfm8.ajb[:n], np.float64)),
        "aj0": jnp.asarray(np.asarray(S.dfm9.aj0[:n], np.float64)),
        "sigk": jnp.asarray(np.asarray(S.dfm8.sigk[:n], np.float64)),
        "spo": jnp.asarray(np.asarray(S.mid2.spo[:n], np.float64)),
        "vi": jnp.asarray(np.asarray(S.mid2.vi[:n], np.float64)),
        "pll": jnp.float64(S.eq15.pll),
        "fdd": jnp.float64(S.fluxc9.fdd),
        "pll0": jnp.float64(S.eq15e.pll0),
        "fdd0": jnp.float64(S.fluxc9.fdd0),
        "tpl0": jnp.float64(S.eq15e.tpl0),
    }


def _matvec(g, c):
    return _seq_gemv(g, c)


def psi_tot(shot, static):
    nr, nz = shot["psi"].shape
    api = jnp.float64(1.0 / (2.0 * PI))
    coef = jnp.float64(10.0 / (4.0 * PI))
    ps_pf = _matvec(static["flux"], shot["pf"])
    ps0 = ps_pf + _matvec(static["ves"], shot["tcam"])
    psext = ps0 * api
    om = shot["omega"]
    psi0 = (shot["pspl"] + psext.reshape(nr, nz))
    psi = om * psi0 + (1.0 - om) * shot["psi_g"]
    # Pin the axis with the vertical and radial field corrections.
    rref, zref = shot["rref"], shot["zref"]
    x, y = static["x"], static["y"]
    xx2 = (x * x / (2.0 * rref))[:, None]
    yz = (y - zref)[None, :]
    psi = psi + shot["brad"] * yz + shot["bvert"] * xx2
    brad, bvert = shot["brad"], shot["bvert"]
    r, z = shot["rmag"], shot["zmag"]
    for _ in range(4):
        _p0, p1, p2, _p3, _p4, _p5 = boxd_one(psi, x, y, static["dx"], static["dy"], rref, zref)
        brad = brad + (-p2)
        bvert = bvert + (-p1)
        psi = psi + (-p2) * yz + (-p1) * xx2
        r, z, p, _ok = spoint(psi, x, y, static["dx"], static["dy"], rref, zref)
    return {
        **shot,
        "psi": psi, "psext": psext, "rmag": r, "zmag": z, "pmag": p,
        "brad": brad, "bvert": bvert,
    }


def _ppm(ppx, poa):
    psix = (jnp.arange(1, 503, dtype=jnp.float64) - 1.0) / 500.0
    out = jnp.zeros_like(psix)
    for i in range(ppx.size - 1):
        m = ~((psix - poa[i + 1]) * (psix - poa[i]) > 0.0)
        pred = ppx[i] + (psix - poa[i]) * (ppx[i + 1] - ppx[i]) / (poa[i + 1] - poa[i])
        out = jnp.where(m, pred, out)
    return out


def cur_dens(shot, static, pbound):
    """Grid current from the boundary box. Returns al1 and f on the mesh."""
    x, y = static["x"], static["y"]
    dx, dy = static["dx"], static["dy"]
    psi = shot["psi"]
    # Boundary box from the separatrix point and a ring at pbound.
    rsep, zsep = shot["rsep"], shot["zsep"]
    rmag, zmag = shot["rmag"], shot["zmag"]
    # Samples of the pbound contour along the stored angle table.
    tet = static["tetq"]
    cs, sn = jnp.cos(tet), jnp.sin(tet)

    def limiter_radius(th_c, th_s):
        """Distance from the axis to the limiter along one ray."""
        x1 = static["xu"][:-1]
        y1 = static["yu"][:-1]
        vx = static["xu"][1:] - x1
        vy = static["yu"][1:] - y1
        den = th_c * vy - th_s * vx
        safe = jnp.where(jnp.abs(den) < 1.0e-8, jnp.float64(1.0), den)
        t = ((x1 - rmag) * vy - (y1 - zmag) * vx) / safe
        u = (th_s * (x1 - rmag) - th_c * (y1 - zmag)) / safe
        hit = (jnp.abs(den) >= 1.0e-8) & (t > 1.0) & (u >= -1.0e-5) & (u <= 1.0 + 1.0e-5)
        return jnp.minimum(jnp.min(jnp.where(hit, t, jnp.float64(1.0e6))), jnp.float64(400.0))

    def radius(th_c, th_s, rad_lim):
        """Binary search of the pbound level set, not past the limiter."""
        def body(carry, _k):
            lo, hi = carry
            mid = 0.5 * (lo + hi)
            p0 = boxd_one(psi, x, y, dx, dy, rmag + mid * th_c, zmag + mid * th_s)[0]
            # Psi falls with radius. A value still above pbound is inside the surface.
            lo2 = jnp.where(p0 > pbound, mid, lo)
            hi2 = jnp.where(p0 > pbound, hi, mid)
            return (lo2, hi2), None
        (_lo, hi), _ = lax.scan(body, (jnp.float64(1.0), rad_lim), jnp.arange(20))
        return hi

    rad_lim = jax.vmap(limiter_radius)(cs, sn)
    rad = jax.vmap(radius)(cs, sn, rad_lim)
    # Close the angle table the way bound_coor copies the repeated end points.
    rad = rad.at[0].set(rad[rad.shape[0] - 2]).at[-1].set(rad[1])
    xb = rmag + rad * cs
    yb = zmag + rad * sn
    zmax = jnp.max(yb)
    zmin = jnp.min(yb)
    # xleft is the leftmost vertical grid line the nodal pbound contour crosses
    # inside the ray box. That is the curve ``sort`` keeps; bicubic on the
    # midplane ray sits half a centimetre inboard of it.
    col = psi - pbound
    cross = col[:, :-1] * col[:, 1:] < 0.0
    zc = y[:-1] + (y[1:] - y[:-1]) * (-col[:, :-1]) / (col[:, 1:] - col[:, :-1])
    band = cross & (zc >= zmin - dy) & (zc <= zmax + dy)
    xleft_n = jnp.min(jnp.where(jnp.any(band, axis=1), x, jnp.float64(1.0e9)))
    xleft = jnp.where(xleft_n < 1.0e8, xleft_n, jnp.min(xb))
    xright = jnp.max(xb)
    eu = 0.5 * (xright - xleft)
    elong = (0.5 * (zmax - zmin)) / jnp.maximum(eu, 1e-6)
    ppm = _ppm(shot["ppx"], static["poa"])
    pffm = _ppm(shot["pffx"], static["poa"])
    X, Y = jnp.meshgrid(x, y, indexing="ij")
    edge = (jnp.arange(x.size)[:, None] == 0) | (jnp.arange(x.size)[:, None] == x.size - 1)
    edge = edge | (jnp.arange(y.size)[None, :] == 0) | (jnp.arange(y.size)[None, :] == y.size - 1)
    pv = psi
    out_z = (Y - (zmin - 0.5 * dy)) * (Y - (zmax + 0.5 * dy)) > 0.0
    out_r = (X - (xleft - 0.5 * dx)) * (X - (xright + 0.5 * dx)) > 0.0
    skip = (pv > shot["psep"]) & (out_z | out_r)
    inside = (~edge) & (~skip) & ((pv - pbound) * (pv - shot["pmag"]) <= 0.0)
    u = (pv - shot["pmag"]) / jnp.where(jnp.abs(pbound - shot["pmag"]) < 1e-12, jnp.float64(1.0), pbound - shot["pmag"])
    u = jnp.clip(u, 0.0, 1.0)
    yy = 1.0 + jnp.sqrt(u) * 500.0
    ie = jnp.clip(jnp.floor(yy).astype(jnp.int32), 1, 501)
    pprime = (yy - ie) * (ppm[ie] - ppm[ie - 1]) + ppm[ie - 1]
    fprime = (yy - ie) * (pffm[ie] - pffm[ie - 1]) + pffm[ie - 1]
    val = -pprime * X / static["rs0"] + (-0.5 * fprime * static["rs0"] / X)
    f = jnp.where(inside, val, 0.0)
    tok = jnp.sum(jnp.where(inside, val, 0.0))
    r_cur = jnp.sum(jnp.where(inside, val * X, 0.0)) / jnp.where(jnp.abs(tok) < 1e-30, jnp.float64(1.0), tok)
    z_cur = jnp.sum(jnp.where(inside, val * Y, 0.0)) / jnp.where(jnp.abs(tok) < 1e-30, jnp.float64(1.0), tok)
    coef = jnp.float64(10.0 / (4.0 * PI))
    tok_a = tok * coef * dx * dy
    al1 = shot["tpl"] / jnp.where(jnp.abs(tok_a) < 1e-30, jnp.float64(1.0), tok_a)
    return {
        **shot,
        "f_jp": f, "xleft": xleft, "xright": xright, "elong": elong,
        "eu": eu, "zout": 0.5 * (zmax + zmin), "rout": 0.5 * (xleft + xright),
        "z_cur": z_cur, "r_cur": r_cur, "pom": rad, "alfa0": shot["alfa0"] * al1,
        "ppx": shot["ppx"] * al1, "pffx": shot["pffx"] * al1,
    }, al1, f


def _green_b(S, st):
    """``bndmat_c`` matrix. Mesh-only, so it is built once with the other static arrays."""
    from cedes.dmod.m3_ptoke1 import green_b

    return green_b(S, st)


def _edge_from_current(static, al1, f):
    """``g_calc`` + ``bound_pet`` + ``b_temp``: Dirichlet data on the mesh edge.

    ``g_calc`` solves with a zero edge. ``bound_pet`` turns the first interior
    ring into a boundary integral, and ``b_temp`` writes that value onto
    ``pspl`` before ``psi_pl``. Without it the first Picard pass leaves the
    boundary plasma flux about 2% low, and the 1/2 mix keeps the deficit.
    """
    x = static["x"]
    nr, nz = x.shape[0], static["y"].shape[0]
    dr = static["dx"]
    dz = static["dz_bun"]
    work = -f.reshape(nr, nz) * al1 * x[:, None]
    sib = jnp.zeros((nr, nz), dtype=jnp.float64)
    sib = sib.at[1:-1, 1:-1].set(0.5 * work[1:-1, 1:-1] * dz ** 2)
    g = -_buneto(static, sib)
    z = jnp.zeros((1,), dtype=jnp.float64)
    d_bot = g[1:nr - 1, 1] / (dz * x[1:nr - 1])
    d_right = g[nr - 2, 1:nz - 1] / (dr * (0.5 * (x[nr - 1] + x[nr - 2])))
    itop = jnp.arange(nr - 2, 0, -1)
    d_top = g[itop, nz - 2] / (dz * x[itop])
    jleft = jnp.arange(nz - 2, 0, -1)
    d_left = g[1, jleft] / (dr * (0.5 * (x[0] + x[1])))
    d = jnp.concatenate([z, d_bot, z, d_right, z, d_top, z, d_left, z])
    dg = 0.5 * (d[:-1] + d[1:])
    # ``at(dg, green_b)`` is the row-vector product ``dg @ green_b``.
    psib = static["green_b"].T @ dg
    ui = jnp.zeros((nr, nz), dtype=jnp.float64)
    ui = ui.at[:, 0].set(psib[:nr])
    k = nr
    ui = ui.at[nr - 1, 1:].set(psib[k:k + nz - 1])
    k = k + nz - 1
    ui = ui.at[jnp.arange(nr - 2, -1, -1), nz - 1].set(psib[k:k + nr - 1])
    k = k + nr - 1
    ui = ui.at[0, jnp.arange(nz - 2, 0, -1)].set(psib[k:k + nz - 2])
    return ui


def g_calc_psi_pl(shot, static, al1, f):
    x = static["x"]
    nr, nz = shot["psi"].shape
    dz = static["dy"]
    ui = _edge_from_current(static, al1, f)
    p2 = shot["pspl"]
    p2 = p2.at[:, 0].set(ui[:, 0]).at[:, -1].set(ui[:, -1])
    p2 = p2.at[0, :].set(ui[0, :]).at[-1, :].set(ui[-1, :])
    work = -f.reshape(nr, nz) * al1 * x[:, None]
    sib = jnp.zeros((nr, nz), dtype=jnp.float64)
    sib = sib.at[:, 0].set(-p2[:, 0]).at[:, -1].set(-p2[:, -1])
    sib = sib.at[0, :].set(-p2[0, :]).at[-1, :].set(-p2[-1, :])
    sib = sib.at[1:-1, 1:-1].set(0.5 * work[1:-1, 1:-1] * dz ** 2)
    out = _buneto(static, sib)
    u = -out
    err = jnp.abs(u[1:-1, 1:-1] - p2[1:-1, 1:-1]) / (jnp.abs(p2[1:-1, 1:-1]) + 1.0e-3)
    errm = jnp.max(err)
    p2 = p2.at[1:-1, 1:-1].set(u[1:-1, 1:-1])
    psi = shot["psi"].at[1:-1, 1:-1].set(p2[1:-1, 1:-1] + shot["psext"].reshape(nr, nz)[1:-1, 1:-1])
    return {**shot, "pspl": p2, "psi": psi}, errm


def pl_out_currents(shot, static, f, al1):
    dx, dy = static["dx"], static["dy"]
    coef = jnp.float64(10.0 / (4.0 * PI))
    coef1 = al1 * dx * dy * coef
    fv = f.ravel()
    # flux is (nGrid, npf). The plasma-on-coil vector is flux^T @ fv.
    plasma_pf = _seq_gemv(jnp.swapaxes(static["flux"], 0, 1), fv) * coef1
    psp_ves = _seq_gemv(jnp.swapaxes(static["ves"], 0, 1), fv) * coef1
    return {**shot, "plasma_pf": plasma_pf, "psp_ves": psp_ves, "f_jp": f}


def gen(shot, static):
    ncam, npf = static["ncam"], static["npf"]
    n = static["ngen"]
    psp = jnp.concatenate([shot["psp_ves"], shot["plasma_pf"]])
    dpsp = psp - shot["psp0"]
    u = jnp.zeros((n,), dtype=jnp.float64)
    u = u.at[ncam:ncam + npf].set(shot["vchop"] * 100.0 * shot["tay"])
    fu = _seq_gemv(static["a_gen"], shot["t_gen0"]) - dpsp + u
    t = _seq_gemv(static["a1_gen"], fu)
    return {
        **shot,
        "t_gen": t,
        "tcam": t[:ncam],
        "pf": t[ncam:ncam + npf],
        "psp": psp,
    }


def _segment_peak(psi, x, y, dx, dy, x0, y0, x1, y1):
    """Highest bicubic psi on one limiter segment."""
    t = jnp.linspace(0.0, 1.0, 64)
    rr = x0 + t * (x1 - x0)
    zz = y0 + t * (y1 - y0)
    p = jax.vmap(lambda r, z: boxd_one(psi, x, y, dx, dy, r, z)[0])(rr, zz)
    k = jnp.argmax(p)
    return p[k], rr[k], zz[k]


def limiter_psep(shot, static):
    """psep on a limited discharge: the hottest point on the wall segment at the contact.

    ``psi_b`` with ``ksepa = 0`` raises the separatrix to that wall value.
    Searching the whole limiter, or walking off it with ``spoint``, moves Rmax
    out to the far wall.
    """
    xu, yu = static["xu"], static["yu"]
    d2 = (xu - shot["rsep"]) ** 2 + (yu - shot["zsep"]) ** 2
    i0 = xu.shape[0] - 1 - jnp.argmin(jnp.flip(d2))
    ia = jnp.clip(i0 - 1, 0, xu.shape[0] - 2)
    ib = jnp.clip(i0, 0, xu.shape[0] - 2)
    x, y = static["x"], static["y"]
    dx, dy = static["dx"], static["dy"]
    psi = shot["psi"]
    p1, r1, z1 = _segment_peak(psi, x, y, dx, dy, xu[ia], yu[ia], xu[ia + 1], yu[ia + 1])
    p2, r2, z2 = _segment_peak(psi, x, y, dx, dy, xu[ib], yu[ib], xu[ib + 1], yu[ib + 1])
    use2 = p2 > p1
    return jnp.where(use2, p2, p1), jnp.where(use2, r2, r1), jnp.where(use2, z2, z1)


def _boundary_flux(shot, static):
    """``pl_integ``: mean plasma and external flux on the boundary rays."""
    x, y = static["x"], static["y"]
    dx, dy = static["dx"], static["dy"]
    cs, sn = static["cosin"], static["sinus"]
    sl = slice(1, cs.shape[0] - 1)
    xb = shot["rmag"] + shot["pom"][sl] * cs[sl]
    yb = shot["zmag"] + shot["pom"][sl] * sn[sl]
    sample = lambda field, rr, zz: boxd_one(field, x, y, dx, dy, rr, zz)[0]
    fpl = jnp.mean(jax.vmap(lambda r, z: sample(shot["pspl"], r, z))(xb, yb))
    pse = shot["psext"].reshape(shot["psi"].shape)
    fext = jnp.mean(jax.vmap(lambda r, z: sample(pse, r, z))(xb, yb))
    pll = fpl * (2.0 * PI) / shot["tpl"]
    fdd = (2.0 * PI) * fext
    return pll, fdd


def picard_once(shot, static):
    shot = psi_tot(shot, static)
    psep, rsep, zsep = limiter_psep(shot, static)
    shot = {**shot, "psep": psep, "rsep": rsep, "zsep": zsep}
    pbound = psep + static["e_sep"] * (shot["pmag"] - psep)
    pspl_old = shot["pspl"]
    shot, al1, f = cur_dens(shot, static, pbound)
    pll, fdd = _boundary_flux(shot, static)
    shot = {**shot, "pll": pll, "fdd": fdd}
    psi_map = shot["psi"]
    shot = pl_out_currents(shot, static, f, al1)
    shot, errm = g_calc_psi_pl(shot, static, al1, f)
    # Under-relax the plasma flux. The map and the next pass read the
    # pre-update psi, which is what ptoke1 restores from psi_g.
    pspl = 0.5 * (pspl_old + shot["pspl"])
    shot = {**shot, "pspl": pspl, "psi": psi_map, "psi_g": psi_map}
    return shot, errm


def picard(shot, static):
    def cond(carry):
        _shot, errm, it, eps = carry
        # eps doubles after the 6th pass, and again after every later pass.
        # The pass that just finished is still judged with the old tolerance.
        grown = eps * jnp.where(it > 6, jnp.float64(2.0) ** jnp.float64(it - 6), jnp.float64(1.0))
        return (it < 12) & ((it < 4) | (errm > grown))

    def body(carry):
        shot, _errm, it, eps = carry
        shot, errm = picard_once(shot, static)
        shot = gen(shot, static)
        return shot, errm, it + 1, eps

    shot, errm, it, _eps = lax.while_loop(
        cond, body, (shot, jnp.float64(1.0), jnp.int32(0), static["eps20"])
    )
    return shot, errm, it


def transport_ip(shot, static):
    """``map_ps`` geometry, ``transf_b_tor`` (c2) and ``tpl_cal`` (psi8, Ip)."""
    from cedes.dmod.jax_surf import step_profiles
    return step_profiles(shot, static)


def advance(shot):
    """Clock, and the copies ``time_step`` makes for the next diffusion step."""
    return {**shot, "tt": shot["tt"] + shot["tay"], "ntay": shot["ntay"] + 1.0,
            "t_gen0": shot["t_gen"], "psp0": shot["psp"],
            "dmn": shot["dm0"], "dfmax0": shot["dfmax"],
            "pll0": shot["pll"], "fdd0": shot["fdd"], "tpl0": shot["tpl"]}


def equilibrium_step(shot, static, vchop):
    """Picard, the pbound contour, then c2·psi8.

    When the edge current moves by more than 1e-3, the free-boundary loop
    rebuilds p' and ff' and takes another Picard pass, as ``equil`` does.
    """
    from cedes.dmod.jax_surf import ppx_from_profiles

    def once(shot):
        tpl_in = shot["tpl"]
        shot = ppx_from_profiles(shot, static)
        shot, _errm, _nit = picard(shot, static)
        # The Picard pass scales the profiles but does not own tpl.
        shot = {**shot, "tpl": tpl_in}
        shot = transport_ip(shot, static)
        rel = jnp.abs(shot["tpl"] - tpl_in) / jnp.maximum(jnp.abs(shot["tpl"]), jnp.float64(1.0e-6))
        return shot, rel

    def cond(carry):
        _shot, it, rel = carry
        return (it < 6) & ((it < 1) | (rel > 1.0e-3))

    def body(carry):
        shot, it, _rel = carry
        shot, rel = once(shot)
        return shot, it + 1, rel

    shot = {**shot, "vchop": vchop}
    shot, _it, _rel = lax.while_loop(
        cond, body, (shot, jnp.int32(0), jnp.float64(1.0))
    )
    return advance(shot)


def diagnostics(shot, static):
    """Ip, Rmin, Rmax, kappa, Zmag in the same units as the CPU table."""
    return {
        "ip_A": static["tpl_dir"] * shot["tpl"] * 1.0e3,
        "rmin_m": shot["xleft"] * 1.0e-2,
        "rmax_m": shot["xright"] * 1.0e-2,
        "kappa": shot["elong"],
        "zmag_m": shot["zmag"] * 1.0e-2,
        "time_ms": shot["tt"],
    }
