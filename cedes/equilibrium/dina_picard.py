"""Picard equilibrium of the ITER dina path, in the variables of ``ptoke1``.

``src/include/parf2`` fixes the mesh with ``PARAMETER (NZ=129, NR=65)``.
The 15MA sources include that file. The box extents stay the ones on the
ITER tables; the integers that change the solver are 65 and 129.

The elliptic stencil is the one ``psi_pl`` hands to ``buneto``: interior
right-hand side ``sib = 0.5 * work * dz**2`` with ``work = -f * al1 * R``,
and a Dirichlet boundary. ``bunema.f`` multiplies the radial neighbours by
``temp = 1 - dr/(2R)``. This module inverts that five-point system. It does
not call the Lackner factorisation and it does not insert ``μ0``.

``pp`` is the expression in ``pp_calc`` (``ndop1_new2_400.f``), including
``200e-6``. ``pff`` is the expression in ``TOKK`` (``diter_1.f``). Neither
coefficient is replaced by a new SI conversion. The only scale factors
applied at the CEDES boundary are ones the Fortran itself writes:
``write_eqdsk_scen_tok.f`` stores ``psi_g * 1e-5`` and ``r * 1e-2``, and
``tpl`` is ``Ip`` in kA.

``pll`` is not evaluated here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import ellipe, ellipk

from cedes.equilibrium.static import EqResult

# parf2: PARAMETER (NZ=129, NR=65). NN and MM are the same pair.
NR = 65
NZ = 129

# ptoke1 / ptoke0: COEF = 10/(4π). TOKK names the same quantity DKOF.
COEF = 10.0 / (4.0 * np.pi)
# write_eqdsk_scen_tok.f: psirz = psi_g * 1e-5, rdim = (r(nr)-r(1)) * 1e-2.
PSI_TO_SI = 1.0e-5
CM_PER_M = 100.0
# n_matlab_kav.f sets these before the disk and the free boundary.
# rs0 is later replaced by rs0_c; 620 cm is the value in that read.
R0_DISK_CM = 588.0
Z0_DISK_CM = 0.0
EU_CM = 160.0
# Breakdown signals written to evolution until 1.200 s. dop_pet sets
# xleft = rmag - 0.5*eu. The free-boundary search still uses EU_CM.
BREAK_R_CM = 620.0
BREAK_Z_CM = 0.0
BREAK_EU_CM = 112.0
BREAK_A_CM = 56.0
RS0_CM = 620.0
# equil2 initialises eps2 = 1e-5. The Picard caps in n_matlab_kav.f are 100 and 200.
EPS2 = 1.0e-5
MAX_ITER = 100
# t_end = 1.2 s only switches equil from ptoke0 to ptoke1.
T_EQ_S = 1.2
# a_dina.f: tt <= tt_kavin calls equil with omega = 1; tt > tt_kavin calls equil2
# with omega = 0.33. On this case tt_kavin is 3500 ms.
T_2D_S = 3.5
OMEGA_EQUIL = 1.0
OMEGA_EQUIL2 = 0.33
# next_in is set to 2. brad and bvert are multiplied by 0.95 when ntay >= next2+1.
NEXT2 = 2
BRAD_DECAY = 0.95
# br_bz_rus_kav loops while k < 4, so the gradient is added four times.
N_VIRTUAL = 4

_LU: dict = {}
_GREEN: dict = {}


def require_iter_grid(nR: int, nZ: int) -> None:
    """The dina step uses the integers from ``parf2``, not a stand-in mesh."""
    if int(nR) != NR or int(nZ) != NZ:
        raise ValueError(
            f"ITER dina equilibrium is NR={NR}, NZ={NZ} from src/include/parf2, got {int(nR)}×{int(nZ)}"
        )


def omega_of(t_s: float) -> float:
    """``omega = 1`` while ``a_dina.f`` calls ``equil`` (``tt <= 3500`` ms).

    ``equil2`` and ``omega = 0.33`` start only after 3.5 s. ``t_end = 1.2`` s
    is the disk to free-boundary switch inside ``equil``, not this split.
    """
    return OMEGA_EQUIL if float(t_s) <= T_2D_S else OMEGA_EQUIL2


def fp(r, r1, z, z1):
    """``FUNCTION FP`` in ``green_imas.f``.

    Far from the filament this is ``0.8 * π / k * sqrt(R R1) * ((1 - k²/2) K - E)``.
    Within ``dist0 = 1`` (the source's centimetre grid) it uses ``PSF1``.
    """
    r, r1, z, z1 = np.broadcast_arrays(
        np.atleast_1d(np.asarray(r, dtype=np.float64)),
        np.atleast_1d(np.asarray(r1, dtype=np.float64)),
        np.atleast_1d(np.asarray(z, dtype=np.float64)),
        np.atleast_1d(np.asarray(z1, dtype=np.float64)),
    )
    dist = np.hypot(r - r1, z - z1)
    near = dist <= 1.0
    out = np.empty(r.shape, dtype=np.float64)
    if np.any(near):
        # PSF1(X, y) = 4π/10 * X * (log(8X/y) - 1.5), y = dist0 = 1, X = first radius.
        out[near] = (4.0 * np.pi / 10.0) * r[near] * (np.log(8.0 * np.maximum(r[near], 1.0e-30)) - 1.5)
    if np.any(~near):
        rr = r[~near] + r1[~near]
        zz = z[~near] - z1[~near]
        r0 = r[~near] * r1[~near]
        pk2 = 4.0 * r0 / np.maximum(rr * rr + zz * zz, 1.0e-30)
        pk2 = np.clip(pk2, 0.0, 1.0 - 1.0e-15)
        gk = np.sqrt(pk2)
        yk = ellipk(pk2)
        ye = ellipe(pk2)
        out[~near] = 0.8 * np.pi / gk * np.sqrt(np.maximum(r0, 0.0)) * ((1.0 - 0.5 * pk2) * yk - ye)
    if out.size == 1:
        return float(out.reshape(-1)[0])
    return out


def pp_calc(te, ti, ne, ha, psi_1d, rs0):
    """``pp_calc``: ``p = (te0 + tq0) * pne * 200e-6``, then the radial difference.

    ``200e-6`` is the literal factor. ``te`` and ``ti`` are ``te0`` and ``tq0``
    as the rest of this path already passes them into ``DIFMF_3``. ``ne`` is
    ``pne * 1e19``: ``eni_imp_H.f`` writes ``pne * 1e19``, so ``pne = ne / 1e19``.
    ``psi_1d`` is the ``DFM2`` ``psi`` that this difference divides by.
    ``write_eqdsk_scen_tok.f`` sets that array to ``2π (psval(i) - psval(i-1)) / ha(i)``.
    """
    te = np.asarray(te, dtype=np.float64)
    ti = np.asarray(ti, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    psi_1d = np.asarray(psi_1d, dtype=np.float64)
    p = (te + ti) * (ne / 1.0e19) * 200.0e-6
    pp = np.zeros_like(p)
    for i in range(1, p.size):
        den = ha[i] * psi_1d[i]
        if abs(den) < 1.0e-30:
            pp[i] = pp[i - 1]
        else:
            pp[i] = -(p[i] - p[i - 1]) / den * 2.0 * np.pi * float(rs0)
    if p.size > 1:
        pp[0] = pp[1]
    return pp


def interp_quadratic(f, ai):
    """``interp`` in ``diter_1.f``: the quadratic used by ``TOKK``."""
    f = np.asarray(f, dtype=np.float64)
    ai = np.asarray(ai, dtype=np.float64)
    n = int(f.size)
    aak = np.zeros(n)
    bbk = np.zeros(n)
    cck = np.zeros(n)
    for i in range(1, n - 1):
        a0, a1, a2 = ai[i - 1], ai[i], ai[i + 1]
        f0, f1, f2 = f[i - 1], f[i], f[i + 1]
        delt = (
            a2 ** 2 * a1 + a1 ** 2 * a0 + a0 ** 2 * a2
            - a0 ** 2 * a1 - a1 ** 2 * a2 - a2 ** 2 * a0
        )
        if abs(delt) < 1.0e-30:
            continue
        aak[i] = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
        bbk[i] = (
            a2 ** 2 * f1 + a1 ** 2 * f0 + a0 ** 2 * f2
            - a0 ** 2 * f1 - a1 ** 2 * f2 - a2 ** 2 * f0
        ) / delt
        cck[i] = f1 - aak[i] * a1 ** 2 - bbk[i] * a1
    if n >= 2:
        aak[-1] = aak[-2]
        bbk[-1] = bbk[-2]
        cck[-1] = cck[-2]
    return aak, bbk, cck


def pff_tokk(pp, psi_1d, c2, c3, s, vi, ai, rs0, ha=None):
    """``PFF`` assigned in ``TOKK`` (``diter_1.f``).

    ``DKOF = 10/(4π)``. ``c20(1) = 0`` and ``c20(i+1) = -c2(i+1) * psi(i+1)``.
    The line that writes ``tok1(2)`` is the live derivative

    ``tok1(i) = dkof*(2*aak(i)*ai(i)+bbk(i))/s(i)``,

    then ``tok1(1) = tok1(2)``. ``ONE2`` keeps the cell width in ``ha`` and
    the midpoint in ``ai``, with ``ai(2) = 0.5*ha(2)``. The commented
    product ``0.5*s(2)*ha(2)`` is therefore ``s(2)*ai(2)``. Dividing
    ``c20(2)`` by that product is half the derivative this line writes, so
    the axis bin does not use it. From the next surface the increment stays

    ``(c20(i)-c20(i-1))*2 / (ha(i)*s(i)+ha(i-1)*s(i-1))``

    and does not read ``pp``. ``pff(1) = pff(2)`` follows the same edge copy
    ``pp_calc`` uses for ``pp``; ``TOKK`` itself starts the loop at ``i = 2``.
    """
    pp = np.asarray(pp, dtype=np.float64)
    psi_1d = np.asarray(psi_1d, dtype=np.float64)
    c2 = np.asarray(c2, dtype=np.float64)
    c3 = np.asarray(c3, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    vi = np.asarray(vi, dtype=np.float64)
    ai = np.asarray(ai, dtype=np.float64)
    n = int(pp.size)
    dkof = COEF
    c20 = np.zeros(n)
    if n > 1:
        c20[1:] = -c2[1:] * psi_1d[1:]
    aak, bbk, _cck = interp_quadratic(c20, ai)
    tok1 = np.zeros(n)
    for i in range(1, n):
        if abs(s[i]) < 1.0e-30:
            continue
        tok1[i] = dkof * (2.0 * aak[i] * ai[i] + bbk[i]) / s[i]
    if n > 1:
        tok1[0] = tok1[1]
    if ha is not None and n > 1:
        ha = np.asarray(ha, dtype=np.float64)
        # Axis bin stays tok1(2)=dkof*(2*aak(2)*ai(2)+bbk(2))/s(2).
        # ha(2) is the ONE2 cell width, not the midpoint. ai(2)=0.5*ha(2),
        # so 0.5*s(2)*ha(2) = s(2)*ai(2) and c20/(that product) is half the
        # derivative the live line already stored in tok1(2).
        # Outward of that bin: the c20 increment, not the pp slope.
        # tok1(i)=(c20(i)-c20(i-1))*2/(ha(i)*s(i)+ha(i-1)*s(i-1))
        for i in range(2, n):
            den = ha[i] * s[i] + ha[i - 1] * s[i - 1]
            if abs(den) < 1.0e-30:
                continue
            tok1[i] = (c20[i] - c20[i - 1]) * 2.0 / den
    pff = np.zeros(n)
    rs0 = float(rs0)
    for i in range(1, n):
        if abs(s[i]) < 1.0e-30 or abs(c3[i]) < 1.0e-30:
            continue
        pff[i] = -2.0 * s[i] / (c3[i] * 2.0 * np.pi * rs0) * (
            tok1[i] / dkof + pp[i] * vi[i] / (rs0 * s[i])
        )
    if n > 1:
        pff[0] = pff[1]
    return pff


def psi_1d_of(psval, ha):
    """``psi(i) = 2π (psval(i) - psval(i-1)) / ha(i)`` from ``write_eqdsk_scen_tok.f``."""
    psval = np.asarray(psval, dtype=np.float64)
    ha = np.asarray(ha, dtype=np.float64)
    out = np.zeros_like(psval)
    for i in range(1, psval.size):
        if abs(ha[i]) < 1.0e-30:
            out[i] = out[i - 1]
        else:
            out[i] = 2.0 * np.pi * (psval[i] - psval[i - 1]) / ha[i]
    if out.size > 1:
        out[0] = out[1]
    return out


def ha_and_ai(n: int):
    """Uniform ``a`` from 0 to 1. ``ndop`` ends with that coordinate and ``sum(ha) = 1``."""
    ai = np.linspace(0.0, 1.0, int(n))
    ha = np.zeros(int(n))
    if n > 1:
        ha[1:] = np.diff(ai)
    return ha, ai


def one2_mesh(n: int = 50, alf: float = 0.95):
    """Radial knots from ``ONE2`` (``ndop1_new2_400.f``).

    The scenario mesh has ``n = 50``. ``a(i) = (i-1.5)/(n-1.5)`` for
    ``i = 2..n``, then ``ha(i) = ha(i-1)*alf`` from ``i >= n/2`` with
    ``alf = 0.95``. ``ha`` is scaled to sum to 1 and ``a`` is rebuilt from
    it, with ``a(n) = 1``. The first cell is ``ha(2) = 0.013701``.
    ``TOKK`` differentiates on the midpoint ``ai(2) = 0.5*a(2)``.
    """
    n = int(n)
    a = np.zeros(n, dtype=np.float64)
    ha = np.zeros(n, dtype=np.float64)
    if n < 2:
        return a, ha
    denom = float(n) - 1.5
    for fi in range(2, n + 1):
        i = fi - 1
        a[i] = (float(fi) - 1.5) / denom
        ha[i] = a[i] - a[i - 1]
    half = n // 2
    for fi in range(2, n + 1):
        i = fi - 1
        if fi >= half:
            ha[i] = ha[i - 1] * float(alf)
    total = float(np.sum(ha[1:]))
    if total > 0.0:
        scale = 1.0 / total
        for i in range(1, n):
            ha[i] *= scale
            a[i] = a[i - 1] + ha[i]
    a[-1] = 1.0
    ha[1:] = np.diff(a)
    return a, ha


def _tokk_ai(a):
    """Midpoint coordinate ``ONE2`` stores in ``ai`` and ``TOKK`` differentiates on.

    ``c20(i)`` is the value on surface ``i``. Fortran pairs it with
    ``ai(i) = 0.5*(a(i)+a(i-1))``, not with the knot ``a(i)``. The knot
    radius stays the ``feet_p`` abscissa.
    """
    a = np.asarray(a, dtype=np.float64)
    ai = np.zeros_like(a)
    if a.size > 1:
        ai[1:] = 0.5 * (a[1:] + a[:-1])
    return ai


def profiles_from_surfaces(te, ti, ne, psval_dina, ha, c2, c3, s, vi, ai=None, rs0=RS0_CM):
    """``pp_calc`` then ``TOKK``, on one radial mesh."""
    if ai is None:
        ai = np.cumsum(np.asarray(ha, dtype=np.float64))
        if ai.size and float(ai[-1]) > 0.0:
            ai = ai / ai[-1]
        if ai.size:
            ai[0] = 0.0
    psi_1d = psi_1d_of(psval_dina, ha)
    pp = pp_calc(te, ti, ne, ha, psi_1d, rs0)
    # The pressure term keeps VI/(rs0*S). The axis tok1 is the live
    # derivative dkof*(2*aak*ai+bbk)/s. The outward tok1 stays the c20 increment.
    pff = pff_tokk(pp, psi_1d, c2, c3, s, vi, _tokk_ai(ai), rs0, ha)
    return pp, pff, np.asarray(ai, dtype=np.float64)


def lookup_pp_pff(poa, pp, pff, psix):
    """``pp_pff_mat`` plus ``fit_pp_pff``: linear in ``poa``, then the 502-point table.

    The table is ``psix = (i-1)/500`` and ``linear``. ``fit_pp_pff`` reads it with
    ``y = 1 + x * 500``.
    """
    poa = np.asarray(poa, dtype=np.float64)
    pp = np.asarray(pp, dtype=np.float64)
    pff = np.asarray(pff, dtype=np.float64)
    order = np.argsort(poa)
    x = poa[order]
    # Drop repeated knots so the interpolant is the same as walking the brackets.
    keep = np.r_[True, np.diff(x) > 0.0]
    x = x[keep]
    pp_s = pp[order][keep]
    pff_s = pff[order][keep]
    n1 = 500
    grid = np.arange(502, dtype=np.float64) / n1
    ppm = np.interp(grid, x, pp_s)
    pffm = np.interp(grid, x, pff_s)
    xq = np.clip(np.asarray(psix, dtype=np.float64), 0.0, 1.0)
    y = 1.0 + xq * n1
    ie = np.minimum(y.astype(np.int32), 501)
    i0 = ie - 1
    frac = y - ie
    pprime = frac * (ppm[i0 + 1] - ppm[i0]) + ppm[i0]
    fprime = frac * (pffm[i0 + 1] - pffm[i0]) + pffm[i0]
    return pprime, fprime


def current_density(R, psix, inside, poa, pp, pff, rs0):
    """``cur_den_p_c`` with ``i_old = 0``.

    ``f_pp = -pprime * R / rs0``, ``f_pff = -0.5 * fprime * rs0 / R``,
    and ``f = 0`` outside the closed flux.
    """
    R = np.asarray(R, dtype=np.float64)
    inside = np.asarray(inside, dtype=bool)
    f = np.zeros(inside.shape, dtype=np.float64)
    if not np.any(inside):
        return f
    root = np.sqrt(np.clip(psix, 0.0, 1.0))
    # cur_den_p reads fit_pp_pff. With at least four knots the same sample is
    # feeti on poa, which is the interpolant map and the i_old branch use.
    if np.asarray(poa).size >= 4 and np.asarray(pp).size >= 4 and np.asarray(pff).size >= 4:
        from cedes.equilibrium.dina_bound import feeti_many
        pprime = feeti_many(poa, pp, root)
        fprime = feeti_many(poa, pff, root)
    else:
        pprime, fprime = lookup_pp_pff(poa, pp, pff, root)
    rs0 = float(rs0)
    radius = R[:, None] if R.ndim == 1 else R
    f_pp = -pprime * radius / rs0
    f_pff = -0.5 * fprime * rs0 / np.maximum(radius, 1.0e-30)
    f[inside] = (f_pp + f_pff)[inside]
    f[0, :] = 0.0
    f[-1, :] = 0.0
    f[:, 0] = 0.0
    f[:, -1] = 0.0
    return f


def scale_to_tpl(f, R, tpl, dR, dZ):
    """``TOK = sum(f) * COEF * dx * dy``, ``al1 = tpl / TOK``. ``f`` itself is not scaled."""
    tok = float(np.sum(f) * COEF * dR * dZ)
    if abs(tok) < 1.0e-30 or abs(float(tpl)) < 1.0e-30:
        return 1.0, tok
    return float(tpl) / tok, tok


def disk_current(R, Z, tpl, r0=R0_DISK_CM, z0=Z0_DISK_CM, eu=EU_CM):
    """``ptoke0``: ``curd = tpl / (π eu²)`` inside the disk, then ``al1 = tpl / TOK``."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    rr = R[:, None]
    zz = Z[None, :]
    dist = np.hypot(rr - float(r0), zz - float(z0))
    curd = float(tpl) / (np.pi * float(eu) ** 2)
    work = np.where(dist <= float(eu), curd, 0.0)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    tok = float(np.sum(work) * COEF * dR * dZ)
    al1 = 1.0 if abs(tok) < 1.0e-30 else float(tpl) / tok
    return work * al1, al1


def operator_stencil(psi, R, Z):
    """The five-point operator whose value is ``sib`` on the interior.

    Neighbours in R carry ``(1/(2s)) (1 ∓ dr/(2R))``. Neighbours in Z carry ``1/2``.
    The centre carries ``-(1/s + 1)``. A constant is in the kernel.
    """
    psi = np.asarray(psi, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    s = (dR / dZ) ** 2
    inv2s = 0.5 / s
    ap = inv2s * (1.0 - dR / (2.0 * R))
    am = inv2s * (1.0 + dR / (2.0 * R))
    centre = -(1.0 / s + 1.0)
    out = np.zeros_like(psi)
    out[1:-1, 1:-1] = (
        ap[1:-1, None] * psi[2:, 1:-1]
        + am[1:-1, None] * psi[:-2, 1:-1]
        + 0.5 * psi[1:-1, 2:]
        + 0.5 * psi[1:-1, :-2]
        + centre * psi[1:-1, 1:-1]
    )
    return out


def _factor(R, Z):
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    key = (int(R.size), int(Z.size), round(float(R[0]), 8), round(dR, 10), round(dZ, 10))
    cached = _LU.get(key)
    if cached is not None:
        return cached
    s = (dR / dZ) ** 2
    inv_s = 1.0 / s
    nR, nZ = int(R.size), int(Z.size)
    n_j = nZ - 2
    ap = np.zeros(nR)
    am = np.zeros(nR)
    for i in range(1, nR - 1):
        ap[i] = 0.5 * inv_s * (1.0 - dR / (2.0 * R[i]))
        am[i] = 0.5 * inv_s * (1.0 + dR / (2.0 * R[i]))
    diag = inv_s + 1.0
    rows = []
    cols = []
    data = []

    def cid(i, j):
        return (i - 1) * n_j + (j - 1)

    for i in range(1, nR - 1):
        for j in range(1, nZ - 1):
            k = cid(i, j)
            rows.append(k)
            cols.append(k)
            data.append(diag)
            if i + 1 < nR - 1:
                rows.append(k)
                cols.append(cid(i + 1, j))
                data.append(-ap[i])
            if i - 1 > 0:
                rows.append(k)
                cols.append(cid(i - 1, j))
                data.append(-am[i])
            if j + 1 < nZ - 1:
                rows.append(k)
                cols.append(cid(i, j + 1))
                data.append(-0.5)
            if j - 1 > 0:
                rows.append(k)
                cols.append(cid(i, j - 1))
                data.append(-0.5)
    n = (nR - 2) * (nZ - 2)
    mat = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()
    packed = (splu(mat), ap, am, dR, dZ)
    _LU[key] = packed
    return packed


def solve_dirichlet(R, Z, sib, boundary):
    """Interior solution of the ``buneto`` system. ``boundary`` is Dirichlet ``ψ``."""
    lu, ap, am, _dR, _dZ = _factor(R, Z)
    boundary = np.asarray(boundary, dtype=np.float64)
    sib = np.asarray(sib, dtype=np.float64)
    nR, nZ = boundary.shape
    rhs = -sib[1:-1, 1:-1].copy()
    # Same edges as the i, j loop: the first interior line sees the R = Rmin
    # Dirichlet row, the last sees Rmax, and the Z ends carry the 1/2 factor.
    rhs[0, :] += am[1] * boundary[0, 1:-1]
    rhs[-1, :] += ap[nR - 2] * boundary[-1, 1:-1]
    rhs[:, 0] += 0.5 * boundary[1:-1, 0]
    rhs[:, -1] += 0.5 * boundary[1:-1, -1]
    sol = lu.solve(np.ascontiguousarray(rhs).ravel()).reshape(nR - 2, nZ - 2)
    out = np.array(boundary, copy=True)
    out[1:-1, 1:-1] = sol
    return out


def sib_from_work(work, dZ, boundary_psi):
    """Interior ``sib = 0.5 * work * dz**2``. The boundary value is not stored in ``sib``."""
    sib = np.zeros_like(work, dtype=np.float64)
    sib[1:-1, 1:-1] = 0.5 * work[1:-1, 1:-1] * float(dZ) ** 2
    return sib


def _boundary_index(nR, nZ):
    """Node order of ``bndmat_c``, without the repeated closing corner."""
    nodes = [(i, 0) for i in range(nR)]
    nodes += [(nR - 1, j) for j in range(1, nZ)]
    nodes += [(i, nZ - 1) for i in range(nR - 2, -1, -1)]
    nodes += [(0, j) for j in range(nZ - 2, 0, -1)]
    return nodes


def _green_matrix(R, Z):
    """``bndmat_c``: ``green_b(ibc, ib) = bint`` along each boundary segment."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    key = (int(R.size), int(Z.size), round(float(R[0]), 8), round(float(R[-1]), 8),
           round(float(Z[0]), 8), round(float(Z[-1]), 8))
    cached = _GREEN.get(key)
    if cached is not None:
        return cached
    nodes = _boundary_index(int(R.size), int(Z.size))
    nb = len(nodes)
    xy = np.array([(R[i], Z[j]) for i, j in nodes], dtype=np.float64)
    closed = np.vstack([xy, xy[:1]])
    green = np.zeros((nb, nb), dtype=np.float64)
    for ib in range(nb):
        x, y = closed[ib]
        for ibc in range(nb):
            r0, z0 = closed[ibc]
            r1, z1 = closed[ibc + 1]
            green[ibc, ib] = _bint(x, y, r0, z0, r1, z1)
    _GREEN[key] = (green, nodes)
    return green, nodes


def _bint(x, y, r0, z0, r1, z1):
    """``SUBROUTINE bint`` with ``I = 1``, then divided by ``π``."""
    h = float(np.hypot(r0 - r1, z0 - z1))
    if h < 1.0e-30:
        return 0.0
    rm = 0.5 * (r0 + r1)
    zm = 0.5 * (z0 + z1)
    dtm = float(np.hypot(x - rm, y - zm))
    dfm = float(np.hypot(-x - rm, y - zm))
    eps = 1.0e-8 * h

    def tint(t, pscal, pvec):
        return (t - pscal) * (0.5 * np.log(pvec ** 2 + (t - pscal) ** 2 + eps ** 2) - 1.0) + pvec * np.arctan(
            (t - pscal) / (pvec + eps)
        )

    pscal = ((-x - r0) * (r1 - r0) + (y - z0) * (z1 - z0)) / h
    pvec = ((-x - r0) * (z1 - z0) - (y - z0) * (r1 - r0)) / h
    w = tint(h, pscal, pvec) - tint(0.0, pscal, pvec)
    pscal = ((x - r0) * (r1 - r0) + (y - z0) * (z1 - z0)) / h
    pvec = ((x - r0) * (z1 - z0) - (y - z0) * (r1 - r0)) / h
    w = w - (tint(h, pscal, pvec) - tint(0.0, pscal, pvec))
    if dtm < 0.25 * h:
        dfj = float(np.hypot(-x - r0, y - z0))
        dfj1 = float(np.hypot(-x - r1, y - z1))
        dtj = float(np.hypot(x - r0, y - z0))
        dtj1 = float(np.hypot(x - r1, y - z1))
        w = w * dfm - 0.5 * h * (np.log(dfj / max(dtj, 1.0e-30)) * dfj + np.log(dfj1 / max(dtj1, 1.0e-30)) * dfj1)
    else:
        w = (w - h * np.log(dfm / max(dtm, 1.0e-30))) * dfm
    if dtm < 0.25 * h:
        e = 0.5 * (float(np.asarray(fp(x, r0, y, z0)).reshape(-1)[0]) + float(np.asarray(fp(x, r1, y, z1)).reshape(-1)[0]))
    else:
        e = float(np.asarray(fp(x, rm, y, zm)).reshape(-1)[0])
    # GREENI = FP / (4π/5), and bint adds E*H + 0.25*W before dividing by π.
    coef_pet = 4.0 * np.pi / 5.0
    e = e / coef_pet
    return (e * h + 0.25 * w) / np.pi


def boundary_from_current(R, Z, work):
    """``g_calc`` with a zero box boundary, then ``bound_pet`` and ``b_temp``.

    ``dgdn`` on the bottom and top is ``g(interior) / (dz * R)``. On the sides
    it is ``g(interior) / (dr * R_mid)``. Corners stay zero. The segment matrix
    multiplies the averaged ``dgdn``.
    """
    dZ = float(Z[1] - Z[0])
    dR = float(R[1] - R[0])
    boundary = np.zeros_like(work)
    sib = sib_from_work(work, dZ, boundary)
    g = solve_dirichlet(R, Z, sib, boundary)
    nR, nZ = work.shape
    nodes = _boundary_index(nR, nZ)
    dgdn = np.zeros(len(nodes) + 1, dtype=np.float64)
    r12_right = 0.5 * (R[-1] + R[-2])
    r12_left = 0.5 * (R[0] + R[1])
    for ib, (i, j) in enumerate(nodes):
        if j == 0 and 0 < i < nR - 1:
            dgdn[ib] = g[i, 1] / (dZ * R[i])
        elif i == nR - 1 and 0 < j < nZ - 1:
            dgdn[ib] = g[nR - 2, j] / (dR * r12_right)
        elif j == nZ - 1 and 0 < i < nR - 1:
            dgdn[ib] = g[i, nZ - 2] / (dZ * R[i])
        elif i == 0 and 0 < j < nZ - 1:
            dgdn[ib] = g[1, j] / (dR * r12_left)
    averaged = 0.5 * (dgdn[:-1] + dgdn[1:])
    green, nodes = _green_matrix(R, Z)
    psib = averaged @ green
    out = np.zeros_like(work)
    for value, (i, j) in zip(psib, nodes):
        out[i, j] = value
    return out


def disk_boundary(R, Z, tpl, r0=R0_DISK_CM, z0=Z0_DISK_CM):
    """``ptoke0``: on the box edge, ``pspl = tpl * fp(r0, x, z0, y) / (2π)``."""
    nR, nZ = int(R.size), int(Z.size)
    edge = np.zeros((nR, nZ), dtype=np.float64)
    for i, j in _boundary_index(nR, nZ):
        edge[i, j] = float(tpl) * float(np.asarray(fp(r0, R[i], z0, Z[j])).reshape(-1)[0]) / (2.0 * np.pi)
    return edge


def solve_plasma(R, Z, f_scaled, boundary):
    """One ``psi_pl`` inversion. ``f_scaled`` already includes ``al1``."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    dZ = float(Z[1] - Z[0])
    work = -np.asarray(f_scaled, dtype=np.float64) * R[:, None]
    sib = sib_from_work(work, dZ, boundary)
    return solve_dirichlet(R, Z, sib, boundary)


def virtual_field(psi, R, Z, brad, bvert, rref, zref):
    """``psi += brad * (y - zref) + bvert * x * x / (2 * rref)``."""
    yy = np.asarray(Z, dtype=np.float64)[None, :]
    xx = np.asarray(R, dtype=np.float64)[:, None]
    return np.asarray(psi, dtype=np.float64) + float(brad) * (yy - float(zref)) + float(bvert) * xx * xx / (
        2.0 * float(rref)
    )


def _sample(R, Z, field, r, z):
    if not np.isfinite(r) or not np.isfinite(z):
        return float("nan")
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    x = (float(r) - float(R[0])) / dR
    y = (float(z) - float(Z[0])) / dZ
    if not np.isfinite(x) or not np.isfinite(y):
        return float("nan")
    x = min(max(x, 0.0), R.size - 1.001)
    y = min(max(y, 0.0), Z.size - 1.001)
    i = min(int(x), R.size - 2)
    j = min(int(y), Z.size - 2)
    tx = x - i
    ty = y - j
    return (
        (1 - tx) * (1 - ty) * field[i, j]
        + tx * (1 - ty) * field[i + 1, j]
        + (1 - tx) * ty * field[i, j + 1]
        + tx * ty * field[i + 1, j + 1]
    )


def _boxd(psi, R, Z, r, z):
    """``boxd``: value, ``d/dR``, ``d/dZ``, ``d²/dRdZ``, ``d²/dR²``, ``d²/dZ²``.

    The derivatives are centred differences of ``ψ``, sampled bilinearly.
    ``oosep_4.f`` stores them as ``pds(1)`` through ``pds(6)`` with ``pds(4)``
    the mixed derivative and ``pds(5)``, ``pds(6)`` the pure second derivatives.
    """
    psi = np.asarray(psi, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    dpsi_dR = np.gradient(psi, dR, axis=0)
    dpsi_dZ = np.gradient(psi, dZ, axis=1)
    return (
        _sample(R, Z, psi, r, z),
        _sample(R, Z, dpsi_dR, r, z),
        _sample(R, Z, dpsi_dZ, r, z),
        _sample(R, Z, np.gradient(dpsi_dR, dZ, axis=1), r, z),
        _sample(R, Z, np.gradient(dpsi_dR, dR, axis=0), r, z),
        _sample(R, Z, np.gradient(dpsi_dZ, dZ, axis=1), r, z),
    )


def spoint_axis(psi, R, Z, r_seed, z_seed):
    """``spoint`` with ``ksep = -1`` (``oosep_4.f``). Newton from the previous axis.

    The step is limited to one cell diagonal and damped by one half, for at
    most 100 passes. A singular Hessian stops the Fortran run. The last
    interior point is kept so one sample does not end the discharge.
    """
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    dxy = float(np.hypot(R[1] - R[0], Z[1] - Z[0]))
    r = float(r_seed)
    z = float(z_seed)
    xerr0 = 0.0
    yerr0 = 0.0
    psi = np.asarray(psi, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    dpsi_dR = np.gradient(psi, dR, axis=0)
    dpsi_dZ = np.gradient(psi, dZ, axis=1)
    d2_rdz = np.gradient(dpsi_dR, dZ, axis=1)
    d2_r = np.gradient(dpsi_dR, dR, axis=0)
    d2_z = np.gradient(dpsi_dZ, dZ, axis=1)
    value = _sample(R, Z, psi, r, z)
    for _jj in range(100):
        if r <= float(R[1]) or r >= float(R[-2]) or z <= float(Z[1]) or z >= float(Z[-2]):
            break
        value = _sample(R, Z, psi, r, z)
        fr = _sample(R, Z, dpsi_dR, r, z)
        fz = _sample(R, Z, dpsi_dZ, r, z)
        frz = _sample(R, Z, d2_rdz, r, z)
        frr = _sample(R, Z, d2_r, r, z)
        fzz = _sample(R, Z, d2_z, r, z)
        det = frr * fzz - frz * frz
        if abs(det) < 1.0e-15:
            break
        xerr = (-fr * fzz + frz * fz) / det
        yerr = (-frr * fz + fr * frz) / det
        derr = float(np.hypot(xerr, yerr))
        if derr > dxy:
            scale = dxy / derr
            xerr *= scale
            yerr *= scale
        r_new = r + 0.5 * (xerr + xerr0)
        z_new = z + 0.5 * (yerr + yerr0)
        if not np.isfinite(r_new) or not np.isfinite(z_new):
            break
        r, z = r_new, z_new
        xerr0 = xerr
        yerr0 = yerr
        if derr < 1.0e-7 * dxy:
            break
    if not np.isfinite(r) or not np.isfinite(z):
        return float(r_seed), float(z_seed), float("nan")
    return float(r), float(z), float(value)


def mag_ax(psi, R, Z, um, vm):
    """``mag_ax`` (``neq0_sep_lim_32.f``): the maximum of ``ψ`` inside half a cell of ``(um, vm)``."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    best = -1.0e300
    rb = float(um)
    zb = float(vm)
    for i in range(8):
        rr = float(um) - 0.5 * dR + i * dR / 7.0
        for j in range(8):
            zz = float(vm) - 0.5 * dZ + j * dZ / 7.0
            val = _sample(R, Z, np.asarray(psi), rr, zz)
            if val > best:
                best = val
                rb = rr
                zb = zz
    return rb, zb, float(best)


def follow_axis(psi, R, Z, seed_r, seed_z, eu):
    """Axis of one Picard pass.

    ``neq0_sep_lim_32.f`` calls ``spoint`` from ``(um, vm)``. ``mag_ax`` runs
    only when that Newton lands more than ``eu`` away, and it searches half a
    cell around the previous axis, not the global maximum.
    """
    r, z, psi_a = spoint_axis(psi, R, Z, seed_r, seed_z)
    if float(np.hypot(r - float(seed_r), z - float(seed_z))) > float(eu):
        r, z, psi_a = mag_ax(psi, R, Z, seed_r, seed_z)
    return r, z, psi_a


def boxd_pdd(psi, R, Z, rr, zz):
    """``boxd`` (``bispl.f``): bicubic Hermite value and derivatives at ``(rr, zz)``.

    ``pdd[0]`` is ``ψ``, ``pdd[1]`` is ``dψ/dR`` (``pdd(2)``), ``pdd[2]`` is
    ``dψ/dZ`` (``pdd(3)``). ``br_bz_rus_kav`` stores ``bvert_p = -pdd(2)``.
    """
    psi = np.asarray(psi, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    nr = int(R.size)
    nz = int(Z.size)
    dr = float(R[1] - R[0])
    dz = float(Z[1] - Z[0])
    errt = 1.0e-14
    ival = int((1.0 + errt) * (1.0 + (float(rr) - float(R[0])) / dr))
    jval = int((1.0 + errt) * (1.0 + (float(zz) - float(Z[0])) / dz))
    if ival < 2 or ival > nr - 2 or jval < 2 or jval > nz - 2:
        return np.full(6, np.nan)
    i0 = ival - 1
    j0 = jval - 1
    xp = (float(rr) - float(R[i0])) / dr
    zp = (float(zz) - float(Z[j0])) / dz
    vat = np.zeros((4, 4))
    corners = ((0, 0), (0, 1), (1, 0), (1, 1))
    for col, (di, dj) in enumerate(corners):
        i = i0 + di
        j = j0 + dj
        vat[0, col] = psi[i, j] - psi[i0, j0]
        vat[1, col] = 0.5 * (psi[i + 1, j] - psi[i - 1, j])
        vat[2, col] = 0.5 * (psi[i, j + 1] - psi[i, j - 1])
        vat[3, col] = 0.25 * (
            psi[i + 1, j + 1] - psi[i - 1, j + 1] - psi[i + 1, j - 1] + psi[i - 1, j - 1]
        )
    fmat = np.zeros((4, 4))
    fmat[1, 0] = vat[1, 0]
    fmat[0, 1] = vat[2, 0]
    fmat[1, 1] = vat[3, 0]
    fmat[0, 2] = 3.0 * vat[0, 1] - 2.0 * fmat[0, 1] - vat[2, 1]
    fmat[0, 3] = vat[2, 1] + fmat[0, 1] - 2.0 * vat[0, 1]
    fmat[1, 2] = 3.0 * vat[1, 1] - 3.0 * fmat[1, 0] - vat[3, 1] - 2.0 * fmat[1, 1]
    fmat[1, 3] = vat[3, 1] + 2.0 * fmat[1, 0] - 2.0 * vat[1, 1] + fmat[1, 1]
    fmat[2, 0] = 3.0 * vat[0, 2] - 2.0 * fmat[1, 0] - vat[1, 2]
    fmat[3, 0] = vat[1, 2] + fmat[1, 0] - 2.0 * vat[0, 2]
    fmat[2, 1] = 3.0 * vat[2, 2] - 3.0 * fmat[0, 1] - vat[3, 2] - 2.0 * fmat[1, 1]
    fmat[3, 1] = vat[3, 2] + 2.0 * fmat[0, 1] - 2.0 * vat[2, 2] + fmat[1, 1]
    rhs1 = vat[0, 3] - vat[0, 2] - vat[2, 2] - (fmat[0, 2] + fmat[1, 2] + fmat[0, 3] + fmat[1, 3])
    rhs2 = vat[1, 3] - vat[1, 2] - vat[3, 2] - (fmat[1, 2] + fmat[1, 3])
    rhs3 = vat[2, 3] - vat[2, 2] - 2.0 * (fmat[0, 2] + fmat[1, 2]) - 3.0 * (fmat[0, 3] + fmat[1, 3])
    rhs4 = vat[3, 3] - vat[3, 2] - 2.0 * fmat[1, 2] - 3.0 * fmat[1, 3]
    fmat[2, 2] = 9.0 * rhs1 - 3.0 * rhs2 - 3.0 * rhs3 + rhs4
    fmat[3, 2] = -6.0 * rhs1 + 3.0 * rhs2 + 2.0 * rhs3 - rhs4
    fmat[2, 3] = -6.0 * rhs1 + 2.0 * rhs2 + 3.0 * rhs3 - rhs4
    fmat[3, 3] = 4.0 * rhs1 - 2.0 * rhs2 - 2.0 * rhs3 + rhs4
    poly = np.empty((4, 4))
    poly[0, 0] = 1.0
    for k in range(1, 4):
        poly[0, k] = zp ** k
        poly[k, 0] = xp ** k
    for k in range(1, 4):
        for ell in range(1, 4):
            poly[k, ell] = poly[k, 0] * poly[0, ell]
    pdd = np.zeros(6)
    pdd[0] = float(psi[i0, j0] + np.sum(poly * fmat))
    acc = 0.0
    for k in range(3):
        for ell in range(4):
            acc += poly[k, ell] * (k + 1) * fmat[k + 1, ell]
    pdd[1] = acc / dr
    acc = 0.0
    for ell in range(3):
        for k in range(4):
            acc += poly[k, ell] * (ell + 1) * fmat[k, ell + 1]
    pdd[2] = acc / dz
    return pdd


def hold_axis(psi, R, Z, brad, bvert, rref, zref):
    """``br_bz_rus_kav``: four passes, sample ``boxd`` at ``(rref, zref)``.

    ``urr = rref``, ``vrr = zref`` on every pass. ``bvert_p = -pdd(2)``,
    ``brad_p = -pdd(3)``, and each pass adds that increment to the stored
    field and to ``ψ``. The fifth ``boxd`` in the Fortran routine is only
    printed; it is not added to ``brad`` or ``bvert``.
    """
    psi = np.array(psi, copy=True)
    brad = float(brad)
    bvert = float(bvert)
    for _k in range(N_VIRTUAL):
        pdd = boxd_pdd(psi, R, Z, rref, zref)
        brad_p = -float(pdd[2])
        bvert_p = -float(pdd[1])
        brad += brad_p
        bvert += bvert_p
        psi = virtual_field(psi, R, Z, brad_p, bvert_p, rref, zref)
    return psi, brad, bvert


def _errm(new, old):
    interior_new = new[1:-1, 1:-1]
    interior_old = old[1:-1, 1:-1]
    return float(np.max(np.abs(interior_new - interior_old) / (np.abs(interior_old) + 1.0e-3)))


@dataclass
class PicardState:
    psi_pl: np.ndarray
    psi_total: np.ndarray
    brad: float
    bvert: float
    rref_cm: float
    zref_cm: float
    n_iter: int
    errm: float
    al1: float
    kind: str
    pp: np.ndarray | None = None
    pff: np.ndarray | None = None
    poa: np.ndarray | None = None
    # The boundary cur_dens integrated, also the one the step reports.
    mask: np.ndarray | None = None
    psi_n: np.ndarray | None = None
    psi_b: float = float("nan")
    rb_cm: float = float("nan")
    zb_cm: float = float("nan")
    diverted: bool = False


def _region(psi_si, tables, sign):
    """Axis and closed-flux label of the total ``ψ``. The limiter pin is not an input."""
    import jax.numpy as jnp

    from cedes.equilibrium.boundary import lcfs_and_mask
    from cedes.equilibrium.critical import find_critical

    has, r_a, z_a, psi_a, x_pts, valid = find_critical(
        jnp.asarray(psi_si), jnp.asarray(tables.R), jnp.asarray(tables.Z),
        jnp.asarray(tables.inside_limiter), float(sign),
        x_search_region=jnp.asarray(tables.x_search_region),
    )
    if not bool(has):
        return False, None
    psi_b, diverted, mask, psi_n = lcfs_and_mask(
        jnp.asarray(psi_si), jnp.asarray(tables.R), jnp.asarray(tables.Z),
        jnp.asarray(tables.inside_limiter), jnp.asarray(tables.limiter_samples),
        has, r_a, z_a, psi_a, x_pts, valid, float(sign), lim_ok=None,
    )
    return True, {
        "R_A": float(r_a), "Z_A": float(z_a), "psi_A": float(psi_a), "psi_B": float(psi_b),
        "diverted": bool(diverted),
        "mask": np.asarray(mask).astype(bool),
        "psiN": np.asarray(psi_n, dtype=np.float64),
        "x_points": np.asarray(x_pts, dtype=np.float64),
    }


def _region_from_axis(psi_si, tables, sign, r_m, z_m, psi_a):
    """Closed-flux label around a ``spoint`` axis.

    X-points of a distant coil extremum are dropped. The boundary is then the
    limiter, which is the limited column ``spoint`` is following.
    """
    import jax.numpy as jnp

    from cedes.equilibrium.boundary import lcfs_and_mask
    from cedes.equilibrium.critical import find_critical

    has, r_g, z_g, _psi_g, x_pts, valid = find_critical(
        jnp.asarray(psi_si), jnp.asarray(tables.R), jnp.asarray(tables.Z),
        jnp.asarray(tables.inside_limiter), float(sign),
        x_search_region=jnp.asarray(tables.x_search_region),
    )
    far = (not bool(has)) or float(np.hypot(float(r_g) - r_m, float(z_g) - z_m)) > EU_CM / CM_PER_M
    if far:
        x_pts = jnp.zeros((4, 3))
        valid = jnp.zeros((4,), dtype=bool)
    psi_b, diverted, mask, psi_n = lcfs_and_mask(
        jnp.asarray(psi_si), jnp.asarray(tables.R), jnp.asarray(tables.Z),
        jnp.asarray(tables.inside_limiter), jnp.asarray(tables.limiter_samples),
        True, float(r_m), float(z_m), float(psi_a), x_pts, valid, float(sign), lim_ok=None,
    )
    return {
        "R_A": float(r_m), "Z_A": float(z_m), "psi_A": float(psi_a), "psi_B": float(psi_b),
        "diverted": bool(diverted),
        "mask": np.asarray(mask).astype(bool),
        "psiN": np.asarray(psi_n, dtype=np.float64),
        "x_points": np.asarray(x_pts, dtype=np.float64),
        "has_axis": True,
    }


def _column_mask(psi, R, Z, inside, r_a, z_a, sign):
    """Limiter column around ``(r_a, z_a)`` without the global X-point search.

    ``ψ_B`` is the limiter sample whose ray from the axis stays monotonic.
    The mask is the connected set of limiter cells on the axis side of that
    value. This is the inner Picard label; the reported boundary is still
    ``lcfs_and_mask``.
    """
    psi = np.asarray(psi, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    inside = np.asarray(inside) > 0.5
    sign = float(sign)
    psi_a = _sample(R, Z, psi, r_a, z_a)
    i = int(np.argmin(np.abs(R - float(r_a))))
    j = int(np.argmin(np.abs(Z - float(z_a))))
    i = min(max(i, 1), R.size - 2)
    j = min(max(j, 1), Z.size - 2)
    psi_b = psi_a
    eroded = inside.copy()
    eroded[1:-1, 1:-1] = (
        inside[1:-1, 1:-1]
        & inside[:-2, 1:-1] & inside[2:, 1:-1]
        & inside[1:-1, :-2] & inside[1:-1, 2:]
    )
    ring = inside & ~eroded
    if np.any(ring):
        scored = np.where(ring, sign * psi, -1.0e30)
        psi_b = float(sign * np.max(scored))
        if sign * (psi_a - psi_b) < 0.0:
            # The ring is not on the closed side of this axis. Keep a
            # neighbourhood so the column current is not identically zero.
            psi_b = float(psi[i, j])
            ring_local = np.zeros_like(inside)
            ring_local[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3] = True
            ring = ring_local & inside
            if np.any(ring):
                psi_b = float(sign * np.min(sign * psi[ring]))
    eligible = inside & (sign * (psi - psi_b) >= -1.0e-9 * max(abs(psi_a), 1.0))
    mask = np.zeros(psi.shape, dtype=bool)
    if eligible[i, j]:
        stack = [(i, j)]
        mask[i, j] = True
        while stack:
            ii, jj = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni = ii + di
                nj = jj + dj
                if ni < 0 or nj < 0 or ni >= mask.shape[0] or nj >= mask.shape[1]:
                    continue
                if mask[ni, nj] or not eligible[ni, nj]:
                    continue
                mask[ni, nj] = True
                stack.append((ni, nj))
    den = psi_b - psi_a
    if abs(den) < 1.0e-30:
        den = 1.0e-30
    psi_n = np.clip((psi - psi_a) / den, 0.0, 1.0)
    psi_n = np.where(mask, psi_n, 1.0)
    return mask, psi_n, float(psi_b)


def limiter_rays(r0, z0, wall_r, wall_z, n_theta=90):
    """Distance from ``(r0, z0)`` to the limiter polyline along each ray.

    ``pom`` in ``pomin_m``. Lengths are whatever unit ``wall_r`` uses.
    Returns ``(t, r, z, valid)`` with one row per angle.
    """
    wall_r = np.asarray(wall_r, dtype=np.float64).ravel()
    wall_z = np.asarray(wall_z, dtype=np.float64).ravel()
    th = np.linspace(0.0, 2.0 * np.pi, int(n_theta), endpoint=False)
    ct = np.cos(th)
    st = np.sin(th)
    if wall_r.size < 2:
        return np.full(th.size, np.inf), ct, st, np.zeros(th.size, dtype=bool)
    x1 = wall_r[:-1]
    z1 = wall_z[:-1]
    dx = np.diff(wall_r)
    dz = np.diff(wall_z)
    rx = x1[None, :] - float(r0)
    rz = z1[None, :] - float(z0)
    # Ray (r0,z0)+t(ct,st) meets segment (x1,z1)+u(dx,dz).
    det = st[:, None] * dx[None, :] - ct[:, None] * dz[None, :]
    det_t = dx[None, :] * rz - dz[None, :] * rx
    det_u = ct[:, None] * rz - st[:, None] * rx
    ok = np.abs(det) > 1.0e-12
    t = np.where(ok, det_t / np.where(ok, det, 1.0), np.inf)
    u = np.where(ok, det_u / np.where(ok, det, 1.0), np.nan)
    good = ok & (t > 1.0e-6) & (u >= 0.0) & (u <= 1.0)
    t = np.where(good, t, np.inf)
    t_min = np.min(t, axis=1)
    valid = np.isfinite(t_min)
    return t_min, float(r0) + t_min * ct, float(z0) + t_min * st, valid


def _mask_side(psi, inside, r_a, z_a, R, Z, psi_b, sign):
    """Connected cells on the axis side of ``psi_b``, inside the limiter."""
    psi = np.asarray(psi, dtype=np.float64)
    inside = np.asarray(inside) > 0.5
    sign = float(sign)
    i = int(np.argmin(np.abs(np.asarray(R) - float(r_a))))
    j = int(np.argmin(np.abs(np.asarray(Z) - float(z_a))))
    i = min(max(i, 0), psi.shape[0] - 1)
    j = min(max(j, 0), psi.shape[1] - 1)
    psi_a = float(psi[i, j])
    tol = 1.0e-9 * max(abs(psi_a), abs(float(psi_b)), 1.0)
    if sign * (psi_a - float(psi_b)) >= 0.0:
        eligible = inside & (sign * (psi - float(psi_b)) >= -tol)
    else:
        eligible = inside & (sign * (psi - float(psi_b)) <= tol)
    mask = np.zeros(psi.shape, dtype=bool)
    if not eligible[i, j]:
        return mask, psi_a
    stack = [(i, j)]
    mask[i, j] = True
    while stack:
        ii, jj = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni = ii + di
            nj = jj + dj
            if ni < 0 or nj < 0 or ni >= mask.shape[0] or nj >= mask.shape[1]:
                continue
            if mask[ni, nj] or not eligible[ni, nj]:
                continue
            mask[ni, nj] = True
            stack.append((ni, nj))
    return mask, psi_a


def _sample_many(R, Z, field, r, z):
    """Bilinear sample of ``field`` at many ``(r, z)`` points. Same stencil as ``_sample``."""
    r = np.asarray(r, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    x = np.clip((r - float(R[0])) / dR, 0.0, R.size - 1.001)
    y = np.clip((z - float(Z[0])) / dZ, 0.0, Z.size - 1.001)
    i = np.minimum(x.astype(np.int64), R.size - 2)
    j = np.minimum(y.astype(np.int64), Z.size - 2)
    tx = x - i
    ty = y - j
    return (
        (1.0 - tx) * (1.0 - ty) * field[i, j]
        + tx * (1.0 - ty) * field[i + 1, j]
        + (1.0 - tx) * ty * field[i, j + 1]
        + tx * ty * field[i + 1, j + 1]
    )


def _isoflux_polyline(psi, R, Z, r_a, z_a, psi_b, t_lim, valid, n_theta, allow_open=False):
    """Ray lengths of the ``psi_b`` level set, from the closed curve only.

    ``fluxcont`` keeps the level-set points. ``pomin_pet_r`` reads ``pom`` off
    that curve. A ray that meets the value only on the limiter is not part of
    the curve, except the single shortest ray, which is the contact. Missing
    angles are not filled out to the wall. An angular gap larger than one ray
    means the curve did not close (``dist > delta0`` in ``bound_coor``).
    """
    th = np.linspace(0.0, 2.0 * np.pi, int(n_theta), endpoint=False)
    n_samp = 80
    s = np.linspace(0.0, 1.0, n_samp)
    reach = np.where(valid, t_lim, 0.0)
    dist = s[None, :] * reach[:, None]
    xs = float(r_a) + dist * np.cos(th)[:, None]
    zs = float(z_a) + dist * np.sin(th)[:, None]
    vals = _sample_many(R, Z, psi, xs, zs)
    psi_a = float(vals[0, 0]) if np.isfinite(vals[0, 0]) else float(_sample(R, Z, psi, r_a, z_a))
    span = psi_a - float(psi_b)
    side = (vals - float(psi_b)) * span
    n_theta = int(n_theta)
    pom = np.full(n_theta, np.nan)
    for k in range(n_theta):
        if not valid[k]:
            continue
        hit = np.nonzero(side[k] <= 0.0)[0]
        if hit.size == 0:
            continue
        i1 = int(hit[0])
        if i1 == 0:
            pom[k] = 0.0
            continue
        i0 = i1 - 1
        s0 = float(side[k, i0])
        s1 = float(side[k, i1])
        frac = 0.0 if s0 == s1 else s0 / (s0 - s1)
        pom[k] = float(dist[k, i0] + frac * (dist[k, i1] - dist[k, i0]))
    # delta0 = 1.2 * cell diagonal. A hit this close to the wall is the wall.
    cell = 1.2 * float(np.hypot(float(R[1] - R[0]), float(Z[1] - Z[0])))
    on_wall = valid & np.isfinite(pom) & (pom >= np.asarray(t_lim, dtype=np.float64) - cell)
    use = np.isfinite(pom) & ~on_wall
    if np.any(valid):
        k_contact = int(np.argmin(np.where(valid, t_lim, np.inf)))
        if not np.isfinite(pom[k_contact]):
            pom[k_contact] = float(t_lim[k_contact])
        use[k_contact] = True
    _isoflux_polyline.last_ngood = int(np.count_nonzero(use))
    if _isoflux_polyline.last_ngood < 8:
        return None, psi_a
    idx_hit = np.flatnonzero(use)
    gaps = np.diff(np.concatenate([idx_hit, idx_hit[:1] + n_theta]))
    if (not allow_open) and int(gaps.max()) > 2:
        return None, psi_a
    idx = np.arange(n_theta)
    src = np.concatenate([idx_hit - n_theta, idx_hit, idx_hit + n_theta])
    yy = np.concatenate([pom[use], pom[use], pom[use]])
    pom = np.interp(idx, src, yy)
    return pom, psi_a


def _mask_inside_polyline(psi, R, Z, inside, r_a, z_a, psi_b, pom):
    """Cells inside the iso-ψ polyline and between the boundary and the axis value.

    ``cur_dens`` keeps a cell when ``(ψ − pbound)(ψ − pmag) ≤ 0`` and the point
    lies in the boundary line. ``pmag`` is the extremum inside that line, not a
    sample that can sit off the extremum. The limiter flood is not this set.
    """
    n_theta = int(pom.size)
    RR, ZZ = np.meshgrid(np.asarray(R), np.asarray(Z), indexing="ij")
    ang = np.arctan2(ZZ - float(z_a), RR - float(r_a)) % (2.0 * np.pi)
    rad = np.hypot(RR - float(r_a), ZZ - float(z_a))
    # Every angle has a radius. The gap is the two edge radii, not the wall.
    dth = 2.0 * np.pi / n_theta
    pos = ang / dth
    i0 = np.floor(pos).astype(np.int64) % n_theta
    frac = pos - np.floor(pos)
    i1 = (i0 + 1) % n_theta
    p0 = np.asarray(pom, dtype=np.float64)[i0]
    p1 = np.asarray(pom, dtype=np.float64)[i1]
    ok = np.isfinite(p0) & np.isfinite(p1)
    pom_ang = (1.0 - frac) * np.where(ok, p0, 0.0) + frac * np.where(ok, p1, 0.0)
    geom = ok & (rad <= pom_ang)
    if not np.any(geom):
        return geom, np.ones(psi.shape, dtype=np.float64), float("nan")
    core = psi[geom]
    psi_a = float(core[int(np.argmax(np.abs(core - float(psi_b))))])
    between = (psi - float(psi_b)) * (psi - psi_a) <= 0.0
    mask = geom & between
    den = float(psi_b) - psi_a
    if abs(den) < 1.0e-30:
        den = 1.0e-30
    psi_n = np.clip((psi - psi_a) / den, 0.0, 1.0)
    psi_n = np.where(mask, psi_n, 1.0)
    return mask, psi_n, psi_a


def _level_crossings(psi, R, Z, aval):
    """Grid-edge crossings of one value. ``fluxcont`` collects the same points."""
    aval = float(aval)
    psi = np.asarray(psi, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    pieces = []
    a = psi[:-1, :]
    b = psi[1:, :]
    den = b - a
    hit = (aval - a) * (aval - b) < 0.0
    frac = np.zeros(a.shape, dtype=np.float64)
    frac[hit] = (aval - a[hit]) / den[hit]
    rr = R[:-1, None] + frac * (R[1:, None] - R[:-1, None])
    zz = np.broadcast_to(Z[None, :], rr.shape)
    if np.any(hit):
        pieces.append(np.column_stack([rr[hit], np.broadcast_to(zz, rr.shape)[hit]]))
    a = psi[:, :-1]
    b = psi[:, 1:]
    den = b - a
    hit = (aval - a) * (aval - b) < 0.0
    frac = np.zeros(a.shape, dtype=np.float64)
    frac[hit] = (aval - a[hit]) / den[hit]
    zz = Z[None, :-1] + frac * (Z[None, 1:] - Z[None, :-1])
    rr = np.broadcast_to(R[:, None], zz.shape)
    if np.any(hit):
        pieces.append(np.column_stack([np.broadcast_to(rr, zz.shape)[hit], zz[hit]]))
    if not pieces:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(pieces)


def _inside_vessel(pts, r_a, z_a, t_lim, valid):
    """Drop crossings outside the limiter. DINA's mesh stops at the wall."""
    if pts.shape[0] == 0 or not np.any(valid):
        return pts[:0]
    th = np.linspace(0.0, 2.0 * np.pi, int(t_lim.size), endpoint=False)
    th_v = th[valid]
    t_v = np.asarray(t_lim, dtype=np.float64)[valid]
    order = np.argsort(th_v)
    th_v = th_v[order]
    t_v = t_v[order]
    src = np.concatenate([th_v - 2.0 * np.pi, th_v, th_v + 2.0 * np.pi])
    yy = np.concatenate([t_v, t_v, t_v])
    ang = np.arctan2(pts[:, 1] - float(z_a), pts[:, 0] - float(r_a)) % (2.0 * np.pi)
    lim = np.interp(ang, src, yy)
    rad = np.hypot(pts[:, 0] - float(r_a), pts[:, 1] - float(z_a))
    keep = rad <= lim * (1.0 + 1.0e-6) + 1.0e-6
    return pts[keep]


def _axis_chain(pts, r_a, z_a, delta0):
    """``sort``: the chain that starts at the crossing nearest the axis.

    The next point is accepted only while it lies within ``delta0``. The ends
    may stay farther apart; ``bound_coor`` still hands that chain to ``pomin``.
    """
    n = int(pts.shape[0])
    if n < 4:
        return None
    d0 = (pts[:, 0] - float(r_a)) ** 2 + (pts[:, 1] - float(z_a)) ** 2
    start = int(np.argmin(d0))
    used = np.zeros(n, dtype=bool)
    used[start] = True
    order = [start]
    link = float(delta0) ** 2
    while True:
        cur = order[-1]
        d = (pts[:, 0] - pts[cur, 0]) ** 2 + (pts[:, 1] - pts[cur, 1]) ** 2
        d[used] = np.inf
        j = int(np.argmin(d))
        if not np.isfinite(d[j]) or d[j] > link:
            break
        used[j] = True
        order.append(j)
    while True:
        cur = order[0]
        d = (pts[:, 0] - pts[cur, 0]) ** 2 + (pts[:, 1] - pts[cur, 1]) ** 2
        d[used] = np.inf
        j = int(np.argmin(d))
        if not np.isfinite(d[j]) or d[j] > link:
            break
        used[j] = True
        order.insert(0, j)
    if len(order) < 4:
        return None
    return pts[np.asarray(order, dtype=np.int32)]


def _gap_radius(pom, t_hit):
    """Halve a gap radius until the point lies inside the limiter.

    The stored value is never the limiter distance. ``t_hit`` is used only
    to see whether the point is still outside.
    """
    if not np.isfinite(t_hit) or float(t_hit) <= 0.0:
        return float(pom)
    guard = 0
    while float(pom) > float(t_hit) * (1.0 - 1.0e-6) and guard < 40:
        pom = 0.5 * float(pom)
        guard += 1
    return float(pom)


def _pom_of_chain(chain, r_a, z_a, n_theta, close, t_lim=None):
    """One radius on every angle.

    Between two neighbouring chain angles the radius is the ray–segment
    hit, so the point lies on that segment and its R lies between the two
    endpoints. An angle the chain does not cover takes the two gap-edge
    radii. That is not a radius copied from another angle, and it is not
    the limiter distance. The closing segment is used only when the chain
    ends already meet.
    """
    pts = np.asarray(chain, dtype=np.float64)
    if pts.shape[0] < 2:
        return None
    if close and float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1])) > 1.0e-9:
        pts = np.vstack([pts, pts[:1]])
    n = int(n_theta)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pom = np.full(n, np.nan, dtype=np.float64)
    r_a = float(r_a)
    z_a = float(z_a)
    t_lim = None if t_lim is None else np.asarray(t_lim, dtype=np.float64)
    for i in range(pts.shape[0] - 1):
        x0 = float(pts[i, 0] - r_a)
        z0 = float(pts[i, 1] - z_a)
        x1 = float(pts[i + 1, 0] - r_a)
        z1 = float(pts[i + 1, 1] - z_a)
        a0 = float(np.arctan2(z0, x0))
        a1 = float(np.arctan2(z1, x1))
        da = (a1 - a0 + np.pi) % (2.0 * np.pi) - np.pi
        if abs(da) < 1.0e-12:
            continue
        rel = (th - a0 + np.pi) % (2.0 * np.pi) - np.pi
        if da > 0.0:
            sel = (rel >= -1.0e-9) & (rel <= da + 1.0e-9)
        else:
            sel = (rel <= 1.0e-9) & (rel >= da - 1.0e-9)
        if not np.any(sel):
            continue
        ex = x1 - x0
        ez = z1 - z0
        dx = np.cos(th[sel])
        dz = np.sin(th[sel])
        den = dx * ez - dz * ex
        good = np.abs(den) > 1.0e-14
        s = np.full(dx.shape, np.nan, dtype=np.float64)
        t = np.full(dx.shape, np.nan, dtype=np.float64)
        s[good] = (x0 * ez - z0 * ex) / den[good]
        t[good] = (x0 * dz[good] - z0 * dx[good]) / den[good]
        hit = good & (s > 1.0e-8) & (t >= -1.0e-8) & (t <= 1.0 + 1.0e-8)
        if not np.any(hit):
            continue
        idx = np.flatnonzero(sel)[hit]
        s_hit = s[hit]
        cur = pom[idx]
        take = ~np.isfinite(cur) | (s_hit < cur)
        pom[idx[take]] = s_hit[take]
    known = np.flatnonzero(np.isfinite(pom))
    if known.size == 0:
        return None
    if known.size < n:
        ext_i = np.concatenate([known - n, known, known + n])
        ext_p = np.concatenate([pom[known], pom[known], pom[known]])
        gap = np.flatnonzero(~np.isfinite(pom))
        filled = np.empty(gap.size, dtype=np.float64)
        for k, j in enumerate(gap):
            at = int(np.searchsorted(ext_i, j, side="right") - 1)
            i_lo = int(ext_i[at])
            i_hi = int(ext_i[at + 1])
            p_lo = float(ext_p[at])
            p_hi = float(ext_p[at + 1])
            span = i_hi - i_lo
            frac = 0.0 if span == 0 else (int(j) - i_lo) / span
            guess = (1.0 - frac) * p_lo + frac * p_hi
            c = float(np.cos(th[j]))
            r_lo = r_a + p_lo * float(np.cos(th[i_lo % n]))
            r_hi = r_a + p_hi * float(np.cos(th[i_hi % n]))
            r_pt = r_a + guess * c
            lo = min(r_lo, r_hi)
            hi = max(r_lo, r_hi)
            # Outside the two edge R values: sit on the nearer one.
            # A ray that cannot reach that R keeps the smaller edge radius.
            if r_pt < lo - 1.0e-9 or r_pt > hi + 1.0e-9:
                target = lo if abs(r_pt - lo) <= abs(r_pt - hi) else hi
                pulled = (target - r_a) / c if abs(c) > 1.0e-6 else -1.0
                guess = pulled if pulled > 1.0e-8 else min(p_lo, p_hi)
            t_hit = np.inf if t_lim is None or t_lim.size != n else float(t_lim[j])
            filled[k] = _gap_radius(guess, t_hit)
        pom[gap] = filled
    if not np.all(np.isfinite(pom)):
        return None
    return pom


def _limiter_contact_max(psi, R, Z, wall_r, wall_z, r_sep, z_sep):
    """Maximum ψ on the limiter segment next to a contact. ``ksepa = 0``."""
    wr = np.asarray(wall_r, dtype=np.float64).ravel()
    wz = np.asarray(wall_z, dtype=np.float64).ravel()
    if wr.size < 3:
        return float("nan"), float("nan"), float("nan")
    i_min = int(np.argmin((wr - float(r_sep)) ** 2 + (wz - float(z_sep)) ** 2))
    i1 = max(i_min - 1, 1)
    i2 = min(i_min + 1, int(wr.size) - 1)
    best = -1.0e30
    br = bz = float("nan")
    n_div = 500
    for i in range(i1, i2 + 1):
        dxx = (float(wr[i]) - float(wr[i - 1])) / n_div
        dyy = (float(wz[i]) - float(wz[i - 1])) / n_div
        for j in range(1, n_div + 1):
            urr = float(wr[i - 1]) + dxx * j
            vrr = float(wz[i - 1]) + dyy * j
            p_lim = float(_sample(R, Z, psi, urr, vrr))
            if np.isfinite(p_lim) and p_lim > best:
                best = p_lim
                br, bz = urr, vrr
    if best <= -1.0e29:
        return float("nan"), float("nan"), float("nan")
    return float(best), float(br), float(bz)


def _separatrix_psi(psi, R, Z, r_a, z_a, t_lim, valid, wall_r, wall_z, eu, delta0,
                    p_floor=-1.0e14):
    """``separatrix1``: the highest pre-rise minimum that stays above the floor.

    ``p_min`` starts at the caller's lower bound. ``neq0`` passes ``-1e14``.
    The sample before ψ rises is kept only when it is not below ``p_min``, and
    it becomes the new ``p_min``, so the kept value is the highest such minimum.
    A ray that falls below ``p_min`` drops the rest of that ray. A ray that is
    still falling at the limiter writes the wall ψ when that value is not below
    ``p_min``.
    """
    del wall_r, wall_z
    n = int(np.asarray(t_lim).size)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    abeg = 0.5 * float(eu)
    dpo = 0.1 * float(delta0)
    if dpo <= 0.0:
        dpo = 1.0e-4 * float(eu)
    p_min = float(p_floor)
    best = None
    for i in range(n):
        if not valid[i]:
            continue
        pom = float(t_lim[i])
        if not np.isfinite(pom) or pom <= abeg:
            continue
        c = float(np.cos(th[i]))
        s = float(np.sin(th[i]))
        poi = 0.9 * abeg
        re = float(r_a) + poi * c
        ze = float(z_a) + poi * s
        ps = 1.0e19
        poi -= dpo
        for _step in range(10000):
            poi += dpo
            at_wall = poi >= pom
            if at_wall:
                poi = pom
            re0, ze0, ps0 = re, ze, ps
            re = float(r_a) + poi * c
            ze = float(z_a) + poi * s
            ps = float(_sample(R, Z, psi, re, ze))
            if not np.isfinite(ps):
                break
            rose = ps > ps0
            if at_wall and not rose:
                if ps >= p_min:
                    p_min = float(ps)
                    best = (float(re), float(ze), p_min)
                break
            if ps < p_min:
                break
            if ps < ps0:
                continue
            if ps0 < 1.0e18:
                p_min = float(ps0)
                best = (float(re0), float(ze0), p_min)
            break
    if best is None:
        return float("nan"), float("nan"), float("nan")
    return float(best[2]), float(best[0]), float(best[1])


def plasma_boundary(psi, R, Z, inside, wall_r, wall_z, r_a, z_a, sign, eu=None, elong=1.0):
    """Iso-ψ polyline of one ``ptoke1`` boundary, and the current inside it.

    ``pom_lim`` gives the limiter radius. ``separatrix1`` then ``psi_b`` give
    ``psep``. ``pbound`` is ``5e-3`` of the way from that value back toward
    the axis, and ``bound_coor`` traces it.
    """
    psi = np.asarray(psi, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    plasma_boundary.last_line = None
    n_theta = 134
    # spoint from the seed. Farther than eu, mag_ax stays within half a cell.
    axis_eu = 1.60 if float(np.nanmax(np.abs(R))) < 50.0 else 160.0
    r_a, z_a, psi_mag = follow_axis(psi, R, Z, r_a, z_a, axis_eu)
    plasma_boundary.last_axis = (float(r_a), float(z_a), float(psi_mag))
    t, rr, zz, valid = limiter_rays(r_a, z_a, wall_r, wall_z, n_theta)
    if not np.any(valid):
        empty = np.zeros(psi.shape, dtype=bool)
        return empty, np.ones(psi.shape), float("nan"), float(r_a), float(z_a), False
    delta0 = 1.2 * float(np.hypot(float(R[1] - R[0]), float(Z[1] - Z[0])))
    cm = float(np.nanmax(np.abs(R))) >= 50.0
    eu_ref = float(eu) if eu is not None and np.isfinite(float(eu)) else (
        BREAK_EU_CM if cm else BREAK_EU_CM / CM_PER_M
    )
    from cedes.equilibrium.dina_bound import psep_from_separatrix
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    psi_sep, r_b, z_b = psep_from_separatrix(
        psi, R, Z, r_a, z_a, theta, t, valid, wall_r, wall_z, eu_ref, elong, delta0,
    )
    if not np.isfinite(psi_sep):
        k = int(np.argmin(np.where(valid, t, np.inf)))
        r_b = float(rr[k])
        z_b = float(zz[k])
        psi_sep = float(_sample(R, Z, psi, r_b, z_b))
    if not np.isfinite(psi_sep) or not np.isfinite(psi_mag):
        empty = np.zeros(psi.shape, dtype=bool)
        return empty, np.ones(psi.shape), psi_sep, r_b, z_b, False
    # pbound = psep + e_sep*(pmag - psep), e_sep = 5e-3. bound_coor then
    # adds 1e-2*delaval when the traced line does not close, at most 10 times.
    # The tenth open chain keeps the points it already has.
    psi_b = psi_sep
    delaval = float(psi_mag - psi_sep)
    aval = psi_sep + 5.0e-3 * delaval
    chain = None
    closed = False
    for _try in range(10):
        pts = _inside_vessel(_level_crossings(psi, R, Z, aval), r_a, z_a, t, valid)
        # sort starts curve 1 at the crossing nearest (r0, z0). bound_coor
        # sets that point to the magnetic axis before fluxcont, then pomin.
        # Starting at the separatrix contact follows the other ψ loop.
        grown = _axis_chain(pts, float(r_a), float(z_a), delta0)
        if grown is not None:
            chain = grown
            psi_b = float(aval)
            gap = float(np.hypot(chain[0, 0] - chain[-1, 0], chain[0, 1] - chain[-1, 1]))
            closed = gap <= delta0
            if closed:
                break
        if _try < 9:
            aval = aval + 1.0e-2 * delaval
    pom = None if chain is None else _pom_of_chain(
        chain, r_a, z_a, n_theta, closed, t,
    )
    if pom is None:
        if float(np.nanmax(np.abs(R))) < 50.0:
            print(
                f"polyline open axis=({r_a:.3f},{z_a:.3f}) "
                f"pmag={psi_mag:.4g} psep={psi_sep:.4g}",
                flush=True,
            )
        empty = np.zeros(psi.shape, dtype=bool)
        return empty, np.ones(psi.shape), float(psi_b), r_b, z_b, False
    mask, psi_n, _psi_a = _mask_inside_polyline(psi, R, Z, inside, r_a, z_a, psi_b, pom)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ok = np.isfinite(pom)
    if np.count_nonzero(ok) < 2:
        return mask, psi_n, float(psi_b), r_b, z_b, False
    line_r = float(r_a) + pom[ok] * np.cos(th[ok])
    line_z = float(z_a) + pom[ok] * np.sin(th[ok])
    # Every angle has a radius, so the stored loop closes. The gap is not
    # joined to the limiter.
    if bool(np.all(ok)) and line_r.size >= 4:
        line_r = np.concatenate([line_r, line_r[:1]])
        line_z = np.concatenate([line_z, line_z[:1]])
    plasma_boundary.last_line = (line_r, line_z)
    return mask, psi_n, float(psi_b), r_b, z_b, False


def cur_prof(n=50, alfa0=0.04, beta=0.1, alfa1=-1.0):
    """``cur_prof`` with ``kefit = 2`` (``ndop1_new2_400.f``).

    ``for002`` sets ``alfa0 = 0.04``, ``beta = 0.1``, ``alfa1 = -1``, and
    ``dina_standalone_init`` sets ``n = 50`` with ``a(i) = (i-1)/(n-1)``.
    The first free-boundary ``ptoke1`` still reads this ``ppx``, not the
    transport ``pp`` written after the equilibrium. ``ppx(1) = ppx(2)``.
    """
    n = int(n)
    a = np.arange(n, dtype=np.float64) / float(n - 1)
    xpsi = a * a
    expa = float(np.exp(alfa1))
    expon = (np.exp(alfa1 * (1.0 - xpsi)) - 1.0) / (expa - 1.0)
    pp = -float(alfa0) * float(beta) * expon
    pff = -2.0 * float(alfa0) * (1.0 - float(beta)) * expon
    pp[0] = pp[1]
    pff[0] = pff[1]
    return pp, pff, a


def _fit_p(f, ai, i, x):
    """``fit_p``: quadratic in the coordinate through knots ``i-1, i, i+1``."""
    a0, a1, a2 = float(ai[i - 1]), float(ai[i]), float(ai[i + 1])
    f0, f1, f2 = float(f[i - 1]), float(f[i]), float(f[i + 1])
    delt = (
        a2 ** 2 * a1 + a1 ** 2 * a0 + a0 ** 2 * a2
        - a0 ** 2 * a1 - a1 ** 2 * a2 - a2 ** 2 * a0
    )
    if abs(delt) < 1.0e-14:
        span = a2 - a0
        if abs(span) < 1.0e-30:
            return f1
        return f0 + (float(x) - a0) * (f2 - f0) / span
    aak = (f2 * a1 + f1 * a0 + f0 * a2 - f0 * a1 - f1 * a2 - f2 * a0) / delt
    bbk = (
        a2 ** 2 * f1 + a1 ** 2 * f0 + a0 ** 2 * f2
        - a0 ** 2 * f1 - a1 ** 2 * f2 - a2 ** 2 * f0
    ) / delt
    cck = f1 - aak * a1 ** 2 - bbk * a1
    return aak * float(x) * float(x) + bbk * float(x) + cck


def _feet_p(f, x, xp):
    """``feet_p``. The first bracket uses the next knot, so the axis stays finite."""
    n1 = int(len(f)) - 1
    for i in range(n1):
        if (float(xp) - float(x[i + 1])) * (float(xp) - float(x[i])) > 0.0:
            continue
        centre = i if i != 0 else i + 1
        if centre < 1 or centre + 1 >= len(f):
            return float(f[i])
        return _fit_p(f, x, centre, xp)
    return float(f[-1])


def ppx_pffx(pp, pff, a, dm0):
    """``ppx_pffx``: the profile the next ``ptoke1`` reads, from the raw ``pp``.

    ``poa = sqrt((dm0 - dm0(1)) / (dm0(n) - dm0(1)))`` and ``aiz`` is the
    midpoint of that ``poa``. ``feet_p`` then samples ``pp`` at ``a(i)``.
    The Fortran calls ``inter_h0`` and then stores 0, so the extra knot is 0
    at ``aiz = 1``. ``ppx(1) = ppx(2)`` and ``ppx(n) = 0``. The axis is that
    sample, not a stored constant.
    """
    pp = np.array(pp, dtype=np.float64, copy=True)
    pff = np.array(pff, dtype=np.float64, copy=True)
    a = np.asarray(a, dtype=np.float64)
    dm0 = np.asarray(dm0, dtype=np.float64)
    n = int(pp.size)
    if n < 4 or int(pff.size) != n or int(a.size) != n or int(dm0.size) != n:
        return pp, pff
    span = float(dm0[-1] - dm0[0])
    if abs(span) < 1.0e-30:
        pp[0] = pp[1]
        pff[0] = pff[1]
        pp[-1] = 0.0
        pff[-1] = 0.0
        return pp, pff
    poa = np.zeros(n, dtype=np.float64)
    poa[1:] = np.sqrt(np.clip((dm0[1:] - float(dm0[0])) / span, 0.0, None))
    aiz = np.zeros(n + 1, dtype=np.float64)
    aiz[1:n] = 0.5 * (poa[1:] + poa[:-1])
    aiz[n] = 1.0
    pp[0] = pp[1]
    pff[0] = pff[1]
    pp_ext = np.zeros(n + 1, dtype=np.float64)
    pff_ext = np.zeros(n + 1, dtype=np.float64)
    pp_ext[:n] = pp
    pff_ext[:n] = pff
    ppx = np.zeros(n, dtype=np.float64)
    pffx = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        ppx[i] = _feet_p(pp_ext, aiz, a[i])
        pffx[i] = _feet_p(pff_ext, aiz, a[i])
    ppx[0] = ppx[1]
    pffx[0] = pffx[1]
    return ppx, pffx


def ppx_pffx_corr2(pp, pff):
    """Edge taper ``ppx_pffx_corr2`` applies after ``ppx_pffx``.

    ``ppx(n) = 0`` and ``pffx(n) = 0`` are written before the average. From
    index ``0.8 n`` the values ramp to that average, then linearly to 0 at the
    boundary. Mid-radius knots stay on the ``feet_p`` sample.
    """
    pp = np.array(pp, dtype=np.float64, copy=True)
    pff = np.array(pff, dtype=np.float64, copy=True)
    n = int(pp.size)
    if n < 4 or int(pff.size) != n:
        return pp, pff
    # ppx_pffx, after the interpolation onto a(i).
    pp[-1] = 0.0
    pff[-1] = 0.0
    # n_pol and ip_max are default integers, so the real products truncate.
    n_pol = int(0.8 * n)
    ip_max = int(0.5 * (n_pol + n))
    if n_pol < 1 or ip_max <= n_pol or ip_max >= n:
        return pp, pff

    def _taper(arr):
        outer = arr[n_pol:n]
        av = float(np.sum(outer) / outer.size)
        span = float(ip_max - n_pol)
        base = float(arr[n_pol - 1])
        for i in range(n_pol, ip_max + 1):
            arr[i - 1] = base + (av - base) * float(i - n_pol) / span
        held = float(arr[ip_max - 1])
        span2 = float(n - ip_max)
        for i in range(ip_max, n + 1):
            arr[i - 1] = held * (1.0 - float(i - ip_max) / span2)
        return arr

    return _taper(pp), _taper(pff)


def picard(
    R_cm, Z_cm, psi_pl, psi_ext, psi_g,
    *,
    tpl, omega, poa, pp, pff, rs0,
    tables_m, sign, R_m, Z_m,
    brad, bvert, rref, zref, virtual,
    max_iter=MAX_ITER,
    eu_cm=None, elong=None,
):
    """Repeated ``ptoke1`` calls: each one finds the boundary, then one solve.

    The right-hand side reads ``pp`` and ``pff`` from the previous step. When
    the column is about to be published and ``al1`` is still away from 1, that
    factor is written into this cycle's pair and the column is solved once
    more. The exit ``al1`` is the one from that second solve. The next cycle's
    ``pp_calc`` pair is not multiplied again.
    """
    R = np.asarray(R_cm, dtype=np.float64)
    Z = np.asarray(Z_cm, dtype=np.float64)
    pspl = np.array(psi_pl, dtype=np.float64, copy=True)
    psext = np.asarray(psi_ext, dtype=np.float64)
    psi_g = np.array(psi_g, dtype=np.float64, copy=True)
    pp_w = np.array(pp, dtype=np.float64, copy=True)
    pff_w = np.array(pff, dtype=np.float64, copy=True)
    poa = np.asarray(poa, dtype=np.float64)
    brad = float(brad)
    bvert = float(bvert)
    rref = float(rref)
    zref = float(zref)
    errm = 1.0
    al1 = 1.0
    tok_last = float("nan")
    n_iter = 0
    region = None
    # equil sets rref = rmag at the start of the step. At the ptoke0 exit that
    # axis is the disk centre, not a critical point of the coil field.
    if not np.isfinite(rref) or rref <= 0.0:
        rref = R0_DISK_CM
        zref = Z0_DISK_CM
    # rref, zref stay the control point set when free boundary starts
    # (the disk centre). br_bz_rus_kav samples there on every ptoke1.
    # The magnetic axis is a separate point and does not replace them.
    ctrl_r = float(rref)
    ctrl_z = float(zref)
    seed_r = float(ctrl_r)
    seed_z = float(ctrl_z)
    last_bound = None
    column = None
    eu_in = BREAK_EU_CM if eu_cm is None or not np.isfinite(float(eu_cm)) else float(eu_cm)
    elong_in = 1.0 if elong is None or not np.isfinite(float(elong)) or float(elong) <= 0.0 else float(elong)
    eu_now = float(eu_in)
    elong_now = float(elong_in)
    wall_r = np.asarray(tables_m.limiter_R) * CM_PER_M
    wall_z = np.asarray(tables_m.limiter_Z) * CM_PER_M
    # One extra pass after al1 is written into this cycle's pp, pff.
    limit = int(max_iter)
    extra = False
    n_iter = 0
    while n_iter < limit + 1:
        n_iter += 1
        pspl_temp = np.array(pspl, copy=True)
        psi = float(omega) * (pspl + psext) + (1.0 - float(omega)) * psi_g
        if virtual:
            # psi_tot adds the stored field at (rref, zref), then br_bz_rus_kav
            # samples the gradient there four times. The next spoint starts at
            # that control point, not at the magnetic axis.
            psi = virtual_field(psi, R, Z, brad, bvert, ctrl_r, ctrl_z)
            psi, brad, bvert = hold_axis(psi, R, Z, brad, bvert, ctrl_r, ctrl_z)
            axis_r, axis_z, _axis_psi = follow_axis(psi, R, Z, ctrl_r, ctrl_z, EU_CM)
        else:
            axis_r, axis_z, _axis_psi = follow_axis(psi, R, Z, seed_r, seed_z, EU_CM)
        if not np.isfinite(axis_r) or not np.isfinite(axis_z):
            break
        seed_r, seed_z = float(axis_r), float(axis_z)
        psi_g = psi
        col_mask, col_psi_n, col_b, rb, zb, _div = plasma_boundary(
            psi, R, Z, tables_m.inside_limiter, wall_r, wall_z,
            seed_r, seed_z, sign, eu=eu_in, elong=elong_in,
        )
        ax = getattr(plasma_boundary, "last_axis", None)
        if ax is not None and np.isfinite(ax[0]) and np.isfinite(ax[1]):
            seed_r, seed_z = float(ax[0]), float(ax[1])
        line = getattr(plasma_boundary, "last_line", None)
        column = (col_mask, col_psi_n, col_b, rb, zb, line)
        # index_calc writes eu after the equilibrium. This search keeps eu_in.
        region = {"mask": col_mask, "psiN": col_psi_n}
        last_bound = (col_mask, col_psi_n, col_b, rb, zb)
        ok = bool(np.any(col_mask))
        if not ok:
            f = np.zeros_like(pspl)
            al1 = 1.0
        else:
            f = current_density(R, region["psiN"], region["mask"], poa, pp_w, pff_w, rs0)
            al1, tok_last = scale_to_tpl(f, R, tpl, float(R[1] - R[0]), float(Z[1] - Z[0]))
        work_f = f * al1
        boundary = boundary_from_current(R, Z, -work_f * R[:, None])
        solved = solve_plasma(R, Z, work_f, boundary)
        errm = _errm(solved, pspl_temp)
        # psi_pl writes pspl(kk)=u(kk). The 0.5 mix was held until pp matched.
        pspl = solved
        # The pass after pp, pff were multiplied is the exit solve. Its al1 is
        # near 1 because those profiles already integrate to tpl.
        if extra:
            break
        done = errm <= EPS2 or n_iter >= limit
        if done and ok and abs(al1 - 1.0) > 1.0e-3:
            pp_w *= al1
            pff_w *= al1
            extra = True
            continue
        if done:
            break
    bound_mask = bound_n = None
    bound_psi = bound_r = bound_z = float("nan")
    if last_bound is not None:
        bound_mask, bound_n, bound_psi, bound_r, bound_z = last_bound
    line = None if column is None else column[5]
    if line is not None and np.asarray(line[0]).size >= 4:
        width = float(np.nanmax(line[0]) - np.nanmin(line[0]))
        height = float(np.nanmax(line[1]) - np.nanmin(line[1]))
        if width > 1.0e-6:
            eu_now = 0.5 * width
            elong_now = height / width
    state = PicardState(
        psi_pl=pspl, psi_total=psi_g, brad=brad, bvert=bvert,
        rref_cm=ctrl_r, zref_cm=ctrl_z, n_iter=n_iter, errm=errm, al1=al1,
        kind="equil" if float(omega) == OMEGA_EQUIL else "equil2",
        pp=pp_w, pff=pff_w, poa=poa,
        mask=bound_mask, psi_n=bound_n, psi_b=float(bound_psi),
        rb_cm=float(bound_r), zb_cm=float(bound_z), diverted=False,
    )
    state.axis_r_cm = float(seed_r)
    state.axis_z_cm = float(seed_z)
    state.tok = float(tok_last)
    state.tpl = float(tpl)
    state.report_line_cm = line
    state.eu_cm = float(eu_now)
    state.elong = float(elong_now)
    return state


def disk(R_cm, Z_cm, psi_ext, tpl, r0=R0_DISK_CM, z0=Z0_DISK_CM, eu=EU_CM):
    """``ptoke0``. One direct solve. ``omega = 1`` does not mix a previous column."""
    R = np.asarray(R_cm, dtype=np.float64)
    Z = np.asarray(Z_cm, dtype=np.float64)
    f, al1 = disk_current(R, Z, tpl, r0, z0, eu)
    boundary = disk_boundary(R, Z, tpl, r0, z0)
    pspl = solve_plasma(R, Z, f, boundary)
    psi = pspl + np.asarray(psi_ext, dtype=np.float64)
    return PicardState(
        psi_pl=pspl, psi_total=psi, brad=0.0, bvert=0.0,
        rref_cm=float(r0), zref_cm=float(z0), n_iter=1, errm=0.0, al1=al1,
        kind="disk",
    )


def j_phi_si(f_scaled_cm, dR_cm, dZ_cm):
    """Cell current is ``f * COEF * dx * dy`` in kA. ``write_eqdsk`` writes current as ``tpl * 1e3``
    and length as centimetres times ``1e-2``, so the density in A/m² is ``f * COEF * 1e7``.
    """
    return np.asarray(f_scaled_cm, dtype=np.float64) * COEF * 1.0e7


def _separatrix_if_between(total_si, tables, sign, region):
    """Replace the limiter contact when an X-point lies between it and the axis.

    ``psi_b`` keeps the contact when the column touches the wall, and the
    separatrix when ``spoint`` finds an X-point on the closed side of that
    contact. ``rsep`` is metres; ``zsep`` is metres, the centimetre value
    ``put_dina_signals`` emits divided by 100.
    """
    import jax.numpy as jnp

    from cedes.equilibrium.critical import find_critical

    has, _rg, _zg, _pg, x_pts, valid = find_critical(
        jnp.asarray(total_si), jnp.asarray(tables.R), jnp.asarray(tables.Z),
        jnp.asarray(tables.inside_limiter), float(sign),
        x_search_region=jnp.asarray(tables.x_search_region),
    )
    x_pts = np.asarray(x_pts, dtype=np.float64)
    valid = np.asarray(valid)
    region = dict(region)
    region["x_points"] = x_pts
    if not bool(has):
        return region
    psi_a = float(region["psi_A"])
    psi_c = float(region["psi_B"])
    sign = float(sign)
    best = None
    span = sign * (psi_a - psi_c)
    for k in range(x_pts.shape[0]):
        if not bool(valid[k]):
            continue
        px = float(x_pts[k, 2])
        # On the closed side of the contact, and not past the axis.
        if span <= 0.0 or sign * (psi_a - px) <= 0.0 or sign * (px - psi_c) <= 0.0:
            continue
        depth = sign * (psi_a - px)
        if best is None or depth > best[0]:
            best = (depth, float(x_pts[k, 0]), float(x_pts[k, 1]), px)
    if best is None:
        return region
    _depth, rx, zx, px = best
    R = np.asarray(tables.R, dtype=np.float64)
    Z = np.asarray(tables.Z, dtype=np.float64)
    mask, _psi_a = _mask_side(
        total_si, tables.inside_limiter, float(region["R_A"]), float(region["Z_A"]),
        R, Z, px, sign,
    )
    if not np.any(mask):
        return region
    psi_a_cell = _sample(R, Z, total_si, float(region["R_A"]), float(region["Z_A"]))
    den = float(px) - float(psi_a_cell)
    if abs(den) < 1.0e-30:
        den = 1.0e-30
    psi_n = np.clip((np.asarray(total_si) - psi_a_cell) / den, 0.0, 1.0)
    psi_n = np.where(mask, psi_n, 1.0)
    region["psi_B"] = float(px)
    region["diverted"] = True
    region["mask"] = mask
    region["psiN"] = psi_n
    region["rsep_m"] = rx
    region["zsep_m"] = zx
    return region


def equilibrium_si(
    tables, psi_pl_si, psi_ext_si, *,
    ip_A, sign, t_s, ntay,
    pp=None, pff=None, poa=None,
    te=None, ti=None, ne=None, s_kin=None,
    brad=0.0, bvert=0.0, rref_cm=None, zref_cm=None,
    rs0_cm=RS0_CM, max_iter=MAX_ITER,
    eu_cm=None, elong=None,
):
    """Run the disk or the free-boundary Picard and return an ``EqResult`` in SI.

    ``psi`` is the total flux, including the virtual field. ``psi_pl`` is the
    Picard array ``pspl``: the next step and ``pl_integ`` both read that array,
    not ``psi - psi_ext``.
    """
    R_m = np.asarray(tables.R, dtype=np.float64)
    Z_m = np.asarray(tables.Z, dtype=np.float64)
    R = R_m * CM_PER_M
    Z = Z_m * CM_PER_M
    psi_pl = np.asarray(psi_pl_si, dtype=np.float64) / PSI_TO_SI
    psi_ext = np.asarray(psi_ext_si, dtype=np.float64) / PSI_TO_SI
    tpl = float(ip_A) / 1.0e3
    # evolution still writes the disk at 1.200 s. ptoke1 starts on the next step.
    free = float(t_s) > T_EQ_S
    if not free:
        state = disk(R, Z, psi_ext, tpl, r0=BREAK_R_CM, z0=BREAK_Z_CM, eu=BREAK_A_CM)
        f_scaled, _al1 = disk_current(R, Z, tpl, BREAK_R_CM, BREAK_Z_CM, BREAK_A_CM)
    else:
        if pp is None or pff is None or poa is None:
            # The first ptoke1 still has the fresh-start ppx = pffx = 1e-10.
            # pp_calc runs after that equilibrium, not before it.
            _ha, ai = ha_and_ai(32)
            pp = np.full(ai.shape, 1.0e-10)
            pff = np.full(ai.shape, 1.0e-10)
            poa = ai
        rref = R0_DISK_CM if rref_cm is None or not np.isfinite(float(rref_cm)) else float(rref_cm)
        zref = Z0_DISK_CM if zref_cm is None or not np.isfinite(float(zref_cm)) else float(zref_cm)
        # brad, bvert decay once per time step in the caller, not once per ptoke1.
        brad_u = float(brad)
        bvert_u = float(bvert)
        psi_g = psi_pl + psi_ext
        state = picard(
            R, Z, psi_pl, psi_ext, psi_g,
            tpl=tpl, omega=omega_of(t_s), poa=poa, pp=pp, pff=pff, rs0=rs0_cm,
            tables_m=tables, sign=sign, R_m=R_m, Z_m=Z_m,
            brad=brad_u, bvert=bvert_u, rref=rref, zref=zref, virtual=True,
            # ptoke1 is called again while it1 ≠ 0, at most 20 times, and the
            # time step continues with the last column.
            max_iter=min(int(max_iter), 20),
            eu_cm=None if eu_cm is None else float(eu_cm),
            elong=None if elong is None else float(elong),
        )
        f_scaled = np.zeros_like(psi_pl)
    total_si = state.psi_total * PSI_TO_SI
    ext_si = np.asarray(psi_ext_si, dtype=np.float64)
    # The next ptoke1 and pl_integ both read pspl. psi_total - psi_ext still
    # contains the virtual field, which is not the plasma flux.
    pl_si = np.asarray(state.psi_pl, dtype=np.float64) * PSI_TO_SI
    if state.kind == "disk":
        # ptoke0's axis is the disk centre. A critical point of the coil field
        # is not that axis, and it trips the vertical check before 1.2 s.
        region = _fallback_axis(total_si, R_m, Z_m, sign, state.kind)
    else:
        axis_r = float(getattr(state, "axis_r_cm", state.rref_cm))
        axis_z = float(getattr(state, "axis_z_cm", state.zref_cm))
        axis_psi = _sample(R, Z, state.psi_total, axis_r, axis_z)
        if state.mask is not None and np.any(state.mask) and np.isfinite(state.psi_b):
            psi_b_si = float(state.psi_b) * PSI_TO_SI
            region = {
                "R_A": axis_r / CM_PER_M,
                "Z_A": axis_z / CM_PER_M,
                "psi_A": float(axis_psi) * PSI_TO_SI,
                "psi_B": psi_b_si,
                "diverted": False,
                "mask": np.asarray(state.mask).astype(bool),
                "psiN": np.asarray(state.psi_n, dtype=np.float64),
                "x_points": np.zeros((4, 3)),
                "has_axis": True,
                "rsep_m": float(state.rb_cm) / CM_PER_M,
                "zsep_m": float(state.zb_cm) / CM_PER_M,
            }
            region = _separatrix_if_between(total_si, tables, sign, region)
        else:
            if not np.isfinite(axis_r) or not np.isfinite(axis_z):
                axis_r, axis_z = float(state.rref_cm), float(state.zref_cm)
                axis_psi = 0.0
            region = _region_from_axis(
                total_si, tables, sign,
                axis_r / CM_PER_M, axis_z / CM_PER_M, float(axis_psi) * PSI_TO_SI,
            )
    j = j_phi_si(f_scaled, float(R[1] - R[0]), float(Z[1] - Z[0]))
    if state.kind != "disk" and region.get("mask") is not None and pp is not None:
        # The exit solve already multiplied this cycle's pp, pff and resolved.
        # al1 here is that column's tpl/TOK. j stays on psi_tot.
        f = current_density(R, region["psiN"], region["mask"], state.poa, state.pp, state.pff, rs0_cm)
        al1, tok_raw = scale_to_tpl(f, R, tpl, float(R[1] - R[0]), float(Z[1] - Z[0]))
        j = j_phi_si(f * al1, float(R[1] - R[0]), float(Z[1] - Z[0]))
        state.al1 = float(al1)
        state.tok = float(tok_raw)
        state.tpl = float(tpl)
    dA = float(R_m[1] - R_m[0]) * float(Z_m[1] - Z_m[0])
    ip = float(np.sum(j) * dA)
    if abs(ip) < 1.0e-6:
        ip = float(ip_A)
    result = EqResult(
        psi=total_si,
        psi_pl=pl_si,
        psi_ext=ext_si,
        j_phi=j,
        Iy=np.zeros(0, dtype=np.float64),
        R_A=float(region["R_A"]),
        Z_A=float(region["Z_A"]),
        psi_A=float(region["psi_A"]),
        psi_B=float(region["psi_B"]),
        diverted=bool(region["diverted"]),
        mask=np.asarray(region["mask"]),
        psiN=np.asarray(region["psiN"], dtype=np.float64),
        lam=1.0,
        Ip=ip,
        Ip_1d=ip,
        has_axis=bool(region.get("has_axis", True)),
        resid=float(state.errm),
        n_newton=int(state.n_iter),
        converged=bool(state.errm <= EPS2 or state.kind == "disk"),
        n_gmres=0,
        n_eval=int(state.n_iter),
        I_e=None,
        x_points=np.asarray(region.get("x_points", np.zeros((4, 3)))),
        v_vs=None,
    )
    result.rsep_m = float(region.get("rsep_m", float("nan")))
    result.zsep_m = float(region.get("zsep_m", float("nan")))
    line_cm = getattr(state, "report_line_cm", None)
    if line_cm is not None:
        result.report_line = (
            np.asarray(line_cm[0], dtype=np.float64) / CM_PER_M,
            np.asarray(line_cm[1], dtype=np.float64) / CM_PER_M,
        )
    else:
        result.report_line = None
    # z_cur of this same column: f00 summed where the mask is the closed flux.
    # A vanishing tok uses the polyline centroid, which stays inside the column.
    w = np.where(np.asarray(result.mask), np.asarray(j, dtype=np.float64), 0.0)
    tok = float(np.sum(w))
    if abs(tok) >= 1.0e-12:
        _rr, zz = np.meshgrid(R_m, Z_m, indexing="ij")
        result.z_column = float(np.sum(zz * w) / tok)
    elif result.report_line is not None and np.asarray(result.report_line[0]).size >= 3:
        from cedes.equilibrium.shape import polygon_centroid
        _rc, result.z_column = polygon_centroid(np.column_stack(result.report_line))
    else:
        result.z_column = float("nan")
    # pl_integ averages the plasma array pspl, not psi_g - psext. The virtual
    # field is added only to the total flux, and that difference stays near the
    # coil flux instead of L·I.
    result.pspl_si = np.asarray(state.psi_pl, dtype=np.float64) * PSI_TO_SI
    info = {
        "kind": state.kind,
        "omega": omega_of(t_s),
        "brad": state.brad,
        "bvert": state.bvert,
        "rref_cm": state.rref_cm,
        "zref_cm": state.zref_cm,
        "errm": state.errm,
        "n_iter": state.n_iter,
        "al1": state.al1,
        "tok": float(getattr(state, "tok", float("nan"))),
        "tpl": float(getattr(state, "tpl", float("nan"))),
        "eu_cm": float(getattr(state, "eu_cm", BREAK_EU_CM)),
        "elong": float(getattr(state, "elong", 1.0)),
    }
    if state.pp is not None and state.pff is not None and state.poa is not None:
        info["pp"] = np.asarray(state.pp, dtype=np.float64)
        info["pff"] = np.asarray(state.pff, dtype=np.float64)
        info["poa"] = np.asarray(state.poa, dtype=np.float64)
    return result, info


def _fallback_axis(total_si, R, Z, sign, kind):
    if kind == "disk":
        # The coil flux hides the disk. The axis is the ptoke0 centre, not the
        # maximum of the total field.
        i = int(np.argmin(np.abs(np.asarray(R) - BREAK_R_CM / 100.0)))
        j = int(np.argmin(np.abs(np.asarray(Z) - BREAK_Z_CM / 100.0)))
        idx = (i, j)
    else:
        score = float(sign) * np.asarray(total_si)
        idx = np.unravel_index(int(np.argmax(score)), score.shape)
    psi_a = float(total_si[idx])
    mask = np.zeros_like(total_si, dtype=bool)
    if kind == "disk":
        rr = R[:, None] * CM_PER_M
        zz = Z[None, :] * CM_PER_M
        mask = np.hypot(rr - BREAK_R_CM, zz - BREAK_Z_CM) <= BREAK_A_CM
        # ptoke0's boundary is the circle, not the corner of the grid.
        i_b = int(np.argmin(np.abs(np.asarray(R) - (BREAK_R_CM + BREAK_A_CM) / 100.0)))
        j_b = int(np.argmin(np.abs(np.asarray(Z) - BREAK_Z_CM / 100.0)))
        psi_b = float(total_si[i_b, j_b])
    else:
        mask[idx] = True
        psi_b = float(total_si[0, 0])
    span = psi_a - psi_b
    psi_n = np.zeros_like(total_si)
    if abs(span) > 1.0e-12:
        psi_n = np.clip((psi_a - total_si) / span, 0.0, 1.0)
    r_a = BREAK_R_CM / 100.0 if kind == "disk" else float(R[idx[0]])
    z_a = BREAK_Z_CM / 100.0 if kind == "disk" else float(Z[idx[1]])
    return {
        "R_A": r_a, "Z_A": z_a,
        "psi_A": psi_a, "psi_B": psi_b,
        "diverted": False, "mask": mask, "psiN": psi_n,
        "x_points": np.zeros((4, 3)), "has_axis": True,
        "rsep_m": (BREAK_R_CM + BREAK_A_CM) / CM_PER_M if kind == "disk" else float("nan"),
        "zsep_m": BREAK_Z_CM / CM_PER_M if kind == "disk" else float("nan"),
    }


def _profiles_on_grid(psi_si, R, Z, tables, sign, te, ti, ne, s_kin, rs0_cm):
    """Build ``pp`` and ``pff`` when the previous step did not store them."""
    ok, region = _region(psi_si, tables, sign)
    if not ok or te is None or ne is None:
        ha, ai = ha_and_ai(4)
        z = np.zeros(4)
        return z, z.copy(), ai
    from cedes.cde.difmf3 import midc_shells, normalized_ha, psval_of
    from cedes.equilibrium.surfaces import flux_surfaces

    r_s, z_s, s_surf, _pn = flux_surfaces(
        psi_si, R, Z, region["R_A"], region["Z_A"], region["psi_A"], region["psi_B"], region["diverted"],
    )
    r_s = np.asarray(r_s, dtype=np.float64) * CM_PER_M
    z_s = np.asarray(z_s, dtype=np.float64) * CM_PER_M
    s_surf = np.asarray(s_surf, dtype=np.float64)
    ha = normalized_ha(r_s, z_s)
    # TOKK's c2, c3, s and vi are the metric sums. The surface is in centimetres, as x, y are.
    c2, c3, spo, vi = midc_shells(r_s, z_s, ha)
    te_s = _on(s_kin, te, s_surf)
    ti_s = _on(s_kin, ti if ti is not None else te, s_surf)
    ne_s = _on(s_kin, ne, s_surf)
    psval = psval_of(region["psi_A"], region["psi_B"], s_surf, region["diverted"]) / PSI_TO_SI
    pp, pff, ai = profiles_from_surfaces(te_s, ti_s, ne_s, psval, ha, c2, c3, spo, vi, None, rs0_cm)
    return pp, pff, ai


def separatrix_shells(boundary_m, r_a_m, z_a_m, n_rad=50):
    """``xpl = um + a*(uk − um)`` from ``add.f`` / ``ndop1`` (``ro = a``).

    ``uk, vk`` are the axis-connected separatrix. Scaling that loop keeps a
    second ψ curve off the mesh that ``MIDC`` integrates. ``a`` and ``ha``
    are ``ONE2``'s knots (``n = 50``, first cell ``0.013701``), not a uniform
    ``1/64`` split. ``TOKK`` rebuilds ``c20`` and ``aak`` on that mesh.
    """
    uk = np.asarray(boundary_m[0], dtype=np.float64) * CM_PER_M
    vk = np.asarray(boundary_m[1], dtype=np.float64) * CM_PER_M
    if uk.size >= 2 and np.hypot(uk[0] - uk[-1], vk[0] - vk[-1]) < 1.0:
        uk = uk[:-1]
        vk = vk[:-1]
    a, ha = one2_mesh(int(n_rad))
    r_a = float(r_a_m) * CM_PER_M
    z_a = float(z_a_m) * CM_PER_M
    r_s = r_a + a[:, None] * (uk[None, :] - r_a)
    z_s = z_a + a[:, None] * (vk[None, :] - z_a)
    return r_s, z_s, ha, a


def equilibrium_shells(psi_si, R, Z, R_A, Z_A, psi_A, psi_B, diverted, boundary_m=None):
    """Normalized radius, ``VI`` and ``HA`` that ``into_imp_kav`` averages over."""
    from cedes.cde.difmf3 import midc_shells, normalized_ha
    from cedes.equilibrium.surfaces import flux_surfaces

    use_line = boundary_m is not None and np.asarray(boundary_m[0]).size >= 8
    if use_line:
        r_s, z_s, ha, s_surf = separatrix_shells(boundary_m, R_A, Z_A)
    else:
        r_s, z_s, s_surf, _pn = flux_surfaces(
            psi_si, R, Z, float(R_A), float(Z_A), float(psi_A), float(psi_B), bool(diverted),
        )
        r_s = np.asarray(r_s, dtype=np.float64) * CM_PER_M
        z_s = np.asarray(z_s, dtype=np.float64) * CM_PER_M
        s_surf = np.asarray(s_surf, dtype=np.float64)
        ha = normalized_ha(r_s, z_s)
    _c2, _c3, _spo, vi = midc_shells(r_s, z_s, ha)
    return np.asarray(s_surf, dtype=np.float64), np.asarray(vi, dtype=np.float64), np.asarray(ha, dtype=np.float64)


def into_imp_kav_axes(t_e, t_e0, t_i, t_i0, a, vi, ha, pw=2.0):
    """Axis of the ``te0`` / ``tq0`` that ``pp_calc`` reads.

    ``into_imp_kav_c`` sets ``te_a = 0.5*(t_e+t_e0)`` in eV (the Fortran
    temperatures are keV and are multiplied by 1e3 on that line), then
    ``te_a *= 0.75*al1+0.25`` with ``al1 = t_e/tec`` until the ``VI*HA``
    average of ``1+(1-a**pw)*(te_a-1)`` equals ``t_e``. The edge stays 1 eV.
    The density profile is not part of this update.
    """
    a = np.asarray(a, dtype=np.float64)
    w = np.asarray(vi, dtype=np.float64) * np.asarray(ha, dtype=np.float64)
    te_b = ti_b = 1.0
    te_a = max(0.5 * (float(t_e) + float(t_e0)), te_b)
    ti_a = max(0.5 * (float(t_i) + float(t_i0)), ti_b)

    def average(axis, edge):
        prof = edge + (1.0 - np.clip(a, 0.0, 1.0) ** float(pw)) * (axis - edge)
        acc = 0.0
        norm = 0.0
        for i in range(1, prof.size):
            acc += 0.5 * (float(prof[i]) + float(prof[i - 1])) * float(w[i])
            norm += float(w[i])
        if norm <= 0.0:
            return float(axis)
        return acc / norm

    tec = average(te_a, te_b)
    tqc = average(ti_a, ti_b)
    for _ in range(50):
        tec1 = tec
        al1 = float(t_e) / tec if tec > 0.0 else 1.0
        al2 = float(t_i) / tqc if tqc > 0.0 else 1.0
        te_a = max(te_a * (0.75 * al1 + 0.25), te_b)
        ti_a = max(ti_a * (0.75 * al2 + 0.25), ti_b)
        tec = average(te_a, te_b)
        tqc = average(ti_a, ti_b)
        if tec > 0.0 and abs(tec1 - tec) / tec <= 1.0e-4:
            break
    return float(te_a), float(ti_a)


def profiles_from_equilibrium(psi_si, R, Z, R_A, Z_A, psi_A, psi_B, diverted, s_kin, te, ti, ne, rs0_cm=RS0_CM, boundary_m=None):
    """``pp_calc`` and ``TOKK`` after the energy step, for the next equilibrium."""
    from cedes.cde.difmf3 import dm0_from_psval, midc_shells, normalized_ha, psval_of
    from cedes.equilibrium.surfaces import flux_surfaces

    use_line = boundary_m is not None and np.asarray(boundary_m[0]).size >= 8
    if use_line:
        r_s, z_s, ha, s_surf = separatrix_shells(boundary_m, R_A, Z_A)
    else:
        r_s, z_s, s_surf, _pn = flux_surfaces(
            psi_si, R, Z, float(R_A), float(Z_A), float(psi_A), float(psi_B), bool(diverted),
        )
        r_s = np.asarray(r_s, dtype=np.float64) * CM_PER_M
        z_s = np.asarray(z_s, dtype=np.float64) * CM_PER_M
        s_surf = np.asarray(s_surf, dtype=np.float64)
        ha = normalized_ha(r_s, z_s)
    c2, c3, spo, vi = midc_shells(r_s, z_s, ha)
    te_s = _on(s_kin, te, s_surf)
    ti_s = _on(s_kin, ti, s_surf)
    ne_s = _on(s_kin, ne, s_surf)
    psval = psval_of(float(psi_A), float(psi_B), s_surf, bool(diverted)) / PSI_TO_SI
    ai = np.linspace(0.0, 1.0, s_surf.size)
    # Prefer the normalized minor radius carried by ha when it is monotone.
    ai = np.cumsum(ha)
    if ai[-1] > 0:
        ai = ai / ai[-1]
    ai[0] = 0.0
    pp, pff, ai = profiles_from_surfaces(
        te_s, ti_s, ne_s, psval, ha, c2, c3, spo, vi, ai, rs0_cm,
    )
    # ppx_pffx, then the caller applies ppx_pffx_corr2. The solve reads this
    # ppx, sampled from the raw pp at a(i) on the aiz grid.
    pp, pff = ppx_pffx(pp, pff, ai, dm0_from_psval(psval))
    return pp, pff, ai


def _on(s_src, y, s_dst):
    if s_src is None:
        y = np.asarray(y, dtype=np.float64)
        if y.size == 1:
            return np.full(np.asarray(s_dst).size, float(y))
        s_src = np.linspace(0.0, 1.0, y.size)
    s_src = np.asarray(s_src, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.size != s_src.size:
        s_src = np.linspace(0.0, 1.0, y.size)
    order = np.argsort(s_src)
    return np.interp(np.asarray(s_dst, dtype=np.float64), s_src[order], y[order])
