"""M7 inputs: what ``equil_c`` runs between ``CALL BTA`` and the first ``en_01``.

n_matlab_kav.f:2006-2112 (free-boundary path): ``zyb`` (sawtooth mixing,
guarded by ``q(2) <= q_zyb .and. ntay >= 5``), ``pow_emo`` (ECH deposition),
``p_emo1``/``p_emo2`` (``key_ech == 1``), ``VN = VI/VMAX``, ``tt1 = tt1 + tay``
and the time-table readers ``imp_neut_calc``, ``imp_neut_calc2``,
``ech_calc``, ``n_dd_read``, ``gamma_z_read``, ``gamma_z2_read``,
``anom_e_read``. Also the output helpers ``time_out``, ``time_out_kav`` and
``pet_tab_wr`` (ndop1_new2_400.f).

Hidden Fortran ``save`` state lives in ``st.memo`` under ``"<routine>.<var>"``.
Three ``equil_c`` arguments are not in COMMON: ``i_pres`` and ``q_test`` are
never-assigned locals of the ``equil`` wrapper (static, so 0 for the whole
run) and ``eff_cd`` is a never-assigned local of the ``pow_emo`` wrapper (0).
They are read from ``st.memo`` (``"equil.i_pres"``, ``"equil.q_test"``,
``"pow_emo.eff_cd"``) with default 0.

``n_imp`` (/c_div25/) and ``n_imp_tot`` (/c_div34/) are not in the decoded
layouts; they are written into ``S.raw`` when the raw block is present.
"""
from __future__ import annotations

import math
import os

import numpy as np

from cedes.dmod import geom
from cedes.transport.dina_zyb import raise_q_landing

# p_e1.dat / p_e2.dat (key_ech == 1 only; the ITER case has neither)
RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NPO = 310
PNOR = 6.25e8
VMAX = 1.e5

# byte offsets inside raw blocks not in dina_commons.json (new_imp.inc, nimp=100)
_N_IMP_OFF = 2 * 8 * 100 * 100 * 2      # /c_div25/den_imp,den0_imp,n_imp(nimp)
_N_IMP_TOT_OFF = 8 * 100                # /c_div34/z_imp(nimp),n_imp_tot


def _memo(st):
    return st.memo if st is not None else {}


def _set_raw_i4(S, sym, off, value):
    blk = S.blocks.get(sym[:-1])
    if blk is not None:
        if sym == "c_div34_" and off == _N_IMP_TOT_OFF:
            blk.n_imp_tot = int(value)
        elif sym == "c_div25_" and off >= _N_IMP_OFF:
            blk.n_imp[(off - _N_IMP_OFF) // 4] = int(value)
        else:
            raise KeyError((sym, off))
        return
    raw = S.raw.get(sym)
    if raw is not None:
        raw[off:off + 4] = np.frombuffer(np.int32(value).tobytes(), np.uint8)


def _table_interp(tt, t_t, y_t, val):
    """The ``(tt-t_t(i-1))*(tt-t_t(i)).le.0.`` loop: last bracketing interval wins, else ``val``."""
    for i in range(1, len(t_t)):
        if (tt - t_t[i - 1]) * (tt - t_t[i]) <= 0.0:
            t_coef = (tt - t_t[i - 1]) / (t_t[i] - t_t[i - 1])
            val = y_t[i - 1] + t_coef * (y_t[i] - y_t[i - 1])
    return val


def _linear(psi, x, xp, aval):
    """``linear`` (ndop1_new2_400.f:3996)."""
    for i in range(len(x) - 1):
        if (xp - x[i + 1]) * (xp - x[i]) > 0.0:
            continue
        aval = psi[i] + (xp - x[i]) * (psi[i + 1] - psi[i]) / (x[i + 1] - x[i])
    return aval


def _read_dat_table(path, ncol):
    """Header line, ``n_t``, header line, then ``n_t`` rows of ``ncol`` reals (list-directed)."""
    with open(path) as f:
        lines = f.read().split("\n")
    n_t = int(float(lines[1].split()[0]))
    vals = " ".join(lines[3:]).replace(",", " ").replace("d", "e").replace("D", "e").split()
    a = np.array([float(v) for v in vals[:n_t * ncol]]).reshape(n_t, ncol)
    return [a[:, k].copy() for k in range(ncol)]


# ------------------------------------------------------------------ zyb
def zyb(S, st):
    """``zyb`` (zyb0_0.f:1): Kadomtsev sawtooth mixing. Returns ``ires``.

    Writes dfm2.dm0/psi8, dfm4.q, en2.te0/tq0, eq18.kzybpr. The local arrays
    ``ps1, po, h0`` and ``imax`` are static in DINA (stale values are read when
    no interval matches), so they are kept in ``st.memo``. Never reached on the
    15 MA run (see :func:`pre_energy`).
    """
    m = _memo(st)
    n = int(S.n_m.n)
    psi, dm0 = S.dfm2.psi8, S.dfm2.dm0
    q, a, ai, ha = S.dfm4.q, S.ge3.a, S.ge3.ai, S.ge3.ha
    te0, tq0 = S.en2.te0, S.en2.tq0
    pd0, pt0, ph0, vi = S.en1.pd0, S.en1.pt0, S.en1.ph0, S.mid2.vi
    ps = m.setdefault("zyb.ps", np.zeros(NPO + 2))
    ps1 = m.setdefault("zyb.ps1", np.zeros(NPO + 2))
    po = m.setdefault("zyb.po", np.zeros(NPO + 2))
    h0 = m.setdefault("zyb.h0", np.zeros(NPO + 2))

    fmax = float(S.dfm3.dfmax[n - 1])
    dm0[0] = dm0[1] - psi[1] * ha[1]
    ps[1:n + 1] = dm0[:n] + a[:n] * a[:n] * fmax      # ps[i] == ps(i)
    psm = ps[1]
    imin = 1
    for i in range(1, n + 1):
        if ps[i] <= psm:
            psm, imin = ps[i], i
    if imin < 3:
        return -1
    imax = m.get("zyb.imax", 0)
    for i in range(imin + 1, n + 1):
        if ps[i] >= ps[2]:
            imax = i
            break
    m["zyb.imax"] = imax
    S.eq18.kzybpr = int(S.eq18.kzybpr) + 1

    A = np.concatenate(([0.0], a[:NPO], [0.0]))        # 1-based views
    AI = np.concatenate(([0.0], ai[:NPO], [0.0]))
    HA = np.concatenate(([0.0], ha[:NPO], [0.0]))
    D = np.concatenate(([0.0], dm0[:NPO], [0.0]))
    P = np.concatenate(([0.0], psi[:NPO], [0.0]))
    Q = np.concatenate(([0.0], q[:NPO], [0.0]))
    po1 = np.zeros(NPO + 2)
    for j in range(1, imin + 1):
        po1[j] = A[imin - j + 1]
        ps1[j] = ps[imin - j + 1]
    po[1] = 0.0
    for j in range(2, imin + 1):
        for i in range(imin, imax + 1):
            if ps[i] <= ps1[j] and ps1[j] <= ps[i + 1]:
                deps = (ps1[j] - ps[i]) / (ps[i + 1] - ps[i])
                po2 = A[i] + deps * (A[i + 1] - A[i])
                po[j] = math.sqrt(po2 ** 2 - po1[j] ** 2)
    for j in range(2, imin + 1):
        h0[j] = po[j] - po[j - 1]

    D[1] = ps1[2]
    for j in range(2, imin + 1):
        for i in range(2, imax + 1):
            if po[j - 1] <= A[i] and A[i] <= po[j]:
                deps = (A[i] - po[j - 1]) / h0[j]
                D[i] = ps1[j - 1] + deps * (ps1[j] - ps1[j - 1]) - A[i] * A[i] * fmax
    ii = imax + 1
    for i in range(2, ii + 1):
        P[i] = (D[i] - D[i - 1]) / HA[i]
        Q[i] = -2. * AI[i] * fmax / P[i]
    dh1 = 2. * HA[2] / (2. * HA[2] + HA[3])
    P[2] = 0.5 * dh1 * P[3]
    Q[2] = Q[3]
    Q[1] = Q[2]
    D[1] = D[2] - P[2] * HA[2]
    dm0[:NPO] = D[1:NPO + 1]
    psi[:NPO] = P[1:NPO + 1]
    q[:NPO] = Q[1:NPO + 1]
    # W144 fix1（抬落点）：Kadomtsev 全重联把 q0 送到 ≈1.0（阈值 0.97 余量仅 3%），
    # 网格/螺旋度噪声即再触发。把 q<1.05 的核心区抬到 1.05，并从最外点向内重建
    # psi/dm0（q=-pfi/psi，difmf_1 同式），保持 dm0[k_out] 固定（区外磁通不变）。
    # 抬到 1.05 后电阻扩散需几十 ms 才把 q0 拉回 0.97，锯齿周期回到物理量级。
    raise_q_landing(q[:n], S.dfm2.pfi[:n], psi[:n], dm0[:n], ha[:n])

    pav = eni = ene = 0.0
    for i in range(2, ii + 1):
        k = i - 1
        dens = (0.5 * (pd0[k] + pd0[k - 1]) + 0.5 * (pt0[k] + pt0[k - 1])
                + 0.5 * (ph0[k] + ph0[k - 1])) * vi[k] * ha[k]
        pav = pav + dens
        eni = eni + dens * 0.5 * (tq0[k] + tq0[k - 1])
        ene = ene + dens * 0.5 * (te0[k] + te0[k - 1])
    tec = ene / pav
    tqc = eni / pav
    te0[:ii] = 0.99 * tec
    tq0[:ii] = 0.99 * tqc
    return 1


# ------------------------------------------------------------------ ECH
def _p_ech1(S):
    """``p_ech1`` (add.f:1080): Gaussian ECH power density ``sb_ech1``."""
    n = int(S.n_m.n)
    s = slice(1, n)
    pi = S.ge1.pi
    vi, ha, ai = S.mid2.vi[s], S.ge3.ha[s], S.ge3.ai[s]
    ro, dl = S.c_ech10.ro_ech, S.c_ech10.del_ech
    sb = np.exp(-((ai - ro) / dl) ** 2)
    yp_v = 0.0
    for x in sb * 2. * pi * vi * ha:
        yp_v = yp_v + x
    sb = sb / yp_v * S.c_ech1.power_ech1
    S.c_ech2.sb_ech1[s] = sb * 6.25E8


def pow_emo1(S, st=None):
    """``pow_emo1`` (add.f:936, body ``pow_emo1_c`` :950): ECH launch -> ``ro_ech, del_ech``.

    Skipped when ``p_e1 <= 1e-5``. The ``linear`` result ``psix`` is a static
    local (kept when no interval holds the point) and lives in ``st.memo``.
    """
    if S.c_ech7.p_e1 <= 1.e-5:
        return
    m = _memo(st)
    n = int(S.n_m.n)
    psval, dm0 = S.eq11.psval[:n], S.dfm2.dm0[:n]
    po1 = (psval - psval[0]) / (psval[n - 1] - psval[0])
    po2 = (dm0 - dm0[0]) / (dm0[n - 1] - dm0[0])
    e = S.eq1
    x, y, dx, dy = e.x, e.y, float(e.dx), float(e.dy)
    r1, z1 = S.c_ech7.r_e1, S.c_ech7.z_e1
    dr1, dz1 = S.c_ech7.dr_e1, S.c_ech7.dz_e1
    pts = ((r1, z1), (r1 - 0.5 * dr1, z1 - 0.5 * dz1), (r1 - 0.5 * dr1, z1 + 0.5 * dz1),
           (r1 + 0.5 * dr1, z1 + 0.5 * dz1), (r1 + 0.5 * dr1, z1 - 0.5 * dz1))
    psix = m.get("pow_emo1.psix", 0.0)
    po_max = po_min = None
    for urr, vrr in pts:
        pdd1 = geom.boxd1(e.psi, x, y, dx, dy, float(urr), float(vrr))[0]
        po_pdd = (pdd1 - psval[0]) / (psval[n - 1] - psval[0])
        psix = _linear(po2, po1, po_pdd, psix)
        po_max = psix if po_max is None else max(po_max, psix)
        po_min = psix if po_min is None else min(po_min, psix)
    m["pow_emo1.psix"] = psix
    S.c_ech10.ro_ech = 0.5 * (po_min + po_max)
    del_ech = S.c_ech10.ro_ech - po_min
    if abs(del_ech) <= S.c_ech15.del_ech0:
        del_ech = S.c_ech15.del_ech0
    S.c_ech10.del_ech = del_ech
    S.c_ech1.power_ech1 = S.c_ech7.p_e1
    _p_ech1(S)


def ip_ech_1(S, st=None):
    """``ip_ech_1`` (add.f:1559, body ``ip_ech_1_c`` :1570): ECH-driven current ``aj0_ech1``.

    Returns early when ``p_e1 <= 1e-5`` or ``|tpl_ech1| <= 1e-5``.
    """
    if S.c_ech7.p_e1 <= 1.e-5 or abs(S.c_ech1.tpl_ech1) <= 1.e-5:
        return
    n = int(S.n_m.n)
    s = slice(1, n)
    pi = S.ge1.pi
    sb, vi, spo, ha = S.c_ech2.sb_ech1[s], S.mid2.vi[s], S.mid2.spo[s], S.ge3.ha[s]
    yp_v = yp_s = 0.0
    for v1, v2 in zip(sb * 2. * pi * vi * ha, sb * spo * ha):
        yp_v, yp_s = yp_v + v1, yp_s + v2
    yeff = 1.e15 * 1.e-19
    aj = 0.1 * (sb * 1.e6) * yeff * S.en2.te0[s] / S.en1.pne[s]
    aj = aj * yp_v / yp_s * 1.e-2
    aj = aj / 6.25E8
    tok = 0.0
    for v in aj * spo * ha:
        tok = tok + v
    S.c_ech2.aj0_ech1[s] = aj * (S.c_ech1.tpl_ech1 / tok)


def pow_emo(S, st=None):
    """``pow_emo`` (add.f:1134, body ``pow_emo_c`` :1151): sum of ``num_ech=9`` ECH launchers.

    Writes c_ech1, c_ech2 (zeroed on exit), c_ech3, c_ech4, c_ech7 (left at
    launcher 9), c_ech11; c_ech10 through ``pow_emo1``. ``eff_cd`` is an
    unassigned local of the wrapper (``st.memo['pow_emo.eff_cd']``, default 0),
    so ``tpl_ech1 = 0`` and ``ip_ech_1`` always returns early in DINA.
    """
    eff_cd = _memo(st).get("pow_emo.eff_cd", 0.0)
    n = int(S.n_m.n)
    s = slice(1, n)
    e2, e4, e7, e8 = S.c_ech2, S.c_ech4, S.c_ech7, S.c_ech8
    e4.aj0_ech2[s] = 0.0
    e4.sb_ech2[s] = 0.0
    S.c_ech11.num_ech = 9
    for kk in range(9):
        S.c_ech1.tpl_ech1 = eff_cd * S.c_ech14.c_e2[kk] * 1.e-3
        e7.p_e1 = e8.p_e2[kk]
        e7.z_e1 = e8.z_e2[kk]
        e7.r_e1 = e8.r_e2[kk]
        e7.dz_e1 = e8.dz_e2[kk]
        e7.dr_e1 = e8.dr_e2[kk]
        e2.aj0_ech1[s] = 0.0
        e2.sb_ech1[s] = 0.0
        pow_emo1(S, st)
        ip_ech_1(S, st)
        e4.aj0_ech2[s] += e2.aj0_ech1[s]
        e4.sb_ech2[s] += e2.sb_ech1[s]
    e2.aj0_ech1[s] = 0.0
    e2.sb_ech1[s] = 0.0
    S.c_ech1.tpl_ech1 = 0.0
    S.c_ech1.power_ech1 = 0.0
    pi = S.ge1.pi
    vi, spo, ha = S.mid2.vi[s], S.mid2.spo[s], S.ge3.ha[s]
    tok = p = 0.0
    for v1, v2 in zip(e4.aj0_ech2[s] * spo * ha, e4.sb_ech2[s] * 2. * pi * vi * ha / PNOR):
        tok, p = tok + v1, p + v2
    S.c_ech3.power_ech2 = p
    S.c_ech3.tpl_ech2 = tok


def _p_emo(S, st, k, fname):
    m = _memo(st)
    key = f"p_emo{k + 1}.table"
    if key not in m:
        t_t, p, z, r, dz, dr = _read_dat_table(os.path.join(RUN_DIR, fname), 6)
        m[key] = (t_t * 1000., p, z, r, dz, dr)
    t_t, *cols = m[key]
    e8 = S.c_ech8
    tt = float(S.ge2.tt)
    for arr, col in zip((e8.p_e2, e8.z_e2, e8.r_e2, e8.dz_e2, e8.dr_e2), cols):
        arr[k] = _table_interp(tt, t_t, col, float(arr[k]))


def p_emo1(S, st=None):
    """``p_emo1`` (add.f:1659, body ``p_emo1_c`` :1671): launcher 1 from ``p_e1.dat`` (t[s], p, z, r, dz, dr)."""
    _p_emo(S, st, 0, "p_e1.dat")


def p_emo2(S, st=None):
    """``p_emo2`` (add.f:1732, body ``p_emo2_c`` :1743): launcher 2 from ``p_e3.dat``."""
    _p_emo(S, st, 1, "p_e3.dat")


# ------------------------------------------------------------------ time tables
def imp_neut_calc(S, st=None):
    """``imp_neut_calc`` (break_new.f:5613, body :5636): ``n_imp_tot = 2``, ``dens_imp_neut(1) = 1e-16``.

    The table read after the early ``return`` is dead code.
    """
    _set_raw_i4(S, "c_div34_", _N_IMP_TOT_OFF, 2)
    S.c_imp_out1.dens_imp_neut[0] = 1.e-16


def imp_neut_calc2(S, st=None):
    """``imp_neut_calc2`` (break_new.f:5733, body :5756): ``n_imp_tot = 2``, ``dens_imp_neut(2) = 1e-6``."""
    _set_raw_i4(S, "c_div34_", _N_IMP_TOT_OFF, 2)
    S.c_imp_out1.dens_imp_neut[1] = 1.e-6


def _table(S, st, key, blk, tname, yname, nname, t_scale):
    """First-call copy of a /c_*_cN/ table into the routine's static ``t_t, y_t`` (DINA ``i_sh == 1``)."""
    m = _memo(st)
    if key not in m:
        b = getattr(S, blk)
        n_t = int(b[nname])
        m[key] = (b[tname][:n_t] * t_scale if t_scale != 1.0 else b[tname][:n_t].copy(),
                  b[yname][:n_t].copy())
        return m[key], True
    return m[key], False


def ech_calc(S, st=None):
    """``ech_calc`` (break_new.f:5268, body :5290): ``q_ech`` (c_break5) from /c_ech_c2/ (t in s).

    ``udd_sol`` is static (kept when ``tt`` is outside the table): ``st.memo['ech_calc.udd_sol']``, initial 0.
    """
    m = _memo(st)
    (t_t, y_t), _ = _table(S, st, "ech_calc.table", "c_ech_c2", "t_t_c2", "udd_sol_t_c2", "n_t_c2", 1000.)
    udd = _table_interp(float(S.ge2.tt), t_t, y_t, m.get("ech_calc.udd_sol", 0.0))
    m["ech_calc.udd_sol"] = udd
    S.c_break5.q_ech_s = udd


def n_dd_read(S, st=None):
    """``n_dd_read`` (break_new.f:6992, body :7002): ``pd0_p`` and ``n_d = 0.1 pd0_p`` from /c_nd_c3/ (t in s).

    Outside the table the current ``n_d`` is used (and scaled by 0.1 again), as in DINA.
    That fallback double-scales the already-scaled ``n_d`` (1e20 -> 1e19), a unit bug, so
    it is guarded here: the 15MA table runs to 5000 s and never trips, this only protects
    against a future shorter table that ends before the discharge.
    """
    (t_t, y_t), _ = _table(S, st, "n_dd_read.table", "c_nd_c3", "t_t_c3", "pn_d_t_c3", "n_t_c3", 1000.)
    tt = float(S.ge2.tt)
    if len(t_t) < 2 or tt < float(t_t[0]) or tt > float(t_t[-1]):
        raise RuntimeError(
            f"n_dd_read: tt={tt:.3f} ms outside c_nd_c3 table "
            f"[{float(t_t[0]):.3f}, {float(t_t[-1]):.3f}] ms; "
            f"DINA fallback would double-scale n_d (1e20 -> 1e19), refusing"
        )
    n_d = _table_interp(tt, t_t, y_t, float(S.c_break1.n_d_s))
    S.c_imas2.pd0_p = n_d
    S.c_break1.n_d_s = n_d * 0.1


def gamma_z_read(S, st=None):
    """``gamma_z_read`` (break_new.f:3313, body :3330): ``gamma_z``/``coef_imp1`` from /c_gamma_z_c4/ (t in ms).

    ``nz_imp`` (/vic_imp/) is set from ``nz_imp_c4`` on the first call only; then ``n_imp(1) = nz_imp``.
    """
    (t_t, y_t), first = _table(S, st, "gamma_z_read.table", "c_gamma_z_c4", "t_t_c4", "pn_d_t_c4", "n_t_c4", 1.0)
    if first:
        S.vic_imp.nz_imp = int(S.c_gamma_z_c4.nz_imp_c4)
    g = _table_interp(float(S.ge2.tt), t_t, y_t, float(S.c_imp_out3.gamma_z))
    S.c_imp_out3.gamma_z = g
    S.vic_imp1.coef_imp1 = g
    _set_raw_i4(S, "c_div25_", _N_IMP_OFF, int(S.vic_imp.nz_imp))


def gamma_z2_read(S, st=None):
    """``gamma_z2_read`` (eni_imp_H.f:1561, body :1580): ``coef_imp2``/``gamma_z2`` from /c_gamma_z2_c5/ (t in ms).

    ``nz_imp2`` (/vic_imp2/) is set from ``nz_imp2_c5`` on the first call only; then ``n_imp(2) = nz_imp2``.
    """
    (t_t, y_t), first = _table(S, st, "gamma_z2_read.table", "c_gamma_z2_c5", "t_t_c5", "pn_d_t_c5", "n_t_c5", 1.0)
    if first:
        S.vic_imp2.nz_imp2 = int(S.c_gamma_z2_c5.nz_imp2_c5)
    g = _table_interp(float(S.ge2.tt), t_t, y_t, float(S.vic_imp2.coef_imp2))
    S.vic_imp2.coef_imp2 = g
    S.c_imp_out3.gamma_z2 = g
    _set_raw_i4(S, "c_div25_", _N_IMP_OFF + 4, int(S.vic_imp2.nz_imp2))


def anom_e_read(S, st=None):
    """``anom_e_read`` (eni_imp_H.f:1410, body :1419): ``anom_e = 1``; the ``anom_e.dat`` read after ``return`` is dead code."""
    S.en33.anom_e = 1.0


# ------------------------------------------------------------------ output helpers
def time_out(S, st=None):
    """``time_out`` (ndop1_new2_400.f:1564): appends /igr/ ``ygr, tgr`` to ``for042``; the only COMMON change is ``igr = 0``.

    The file write is not reproduced.
    """
    S.igr.igr = 0


def time_out_kav(S, st=None):
    """``time_out_kav`` (ndop1_new2_400.f:1624): returns on entry in DINA; no-op (the ``for042_br`` write is dead code)."""


def pet_tab_wr(S, st=None):
    """``pet_tab_wr`` (ndop1_new2_400.f:4636): returns on entry in DINA; no-op (the ``tabppf.txt`` write is dead code)."""


# ------------------------------------------------------------------ driver piece
def pre_energy(S, st):
    """``equil_c`` from after ``CALL BTA`` to before the first ``en_01`` (n_matlab_kav.f:2006-2112).

    Returns True when DINA goes on to the ``en_01`` loop (``i_pres == 0`` and
    ``k_ener == 1``), False otherwise (``next`` 9998/9997 jump to label 59,
    or the energy branch is off). ``tpl_help = tpl`` (restored into ``tpl``
    after the energy loop) is stored in ``st.memo['equil_c.tpl_help']`` and
    ``zyb``'s ``ires`` in ``st.memo['equil_c.ires']``.
    """
    m = st.memo
    if int(S.keys5.next) in (9998, 9997):
        return False
    q_zyb = m.get("equil.q_test", 0.0)
    if S.dfm4.q[1] <= q_zyb and int(S.ge2.ntay) >= 5:
        m["equil_c.ires"] = zyb(S, st)
    i_pres = m.get("equil.i_pres", 0)
    if i_pres == 0:
        S.c_ech0.i_ech = 1
        pow_emo(S, st)
        if int(S.c_ech9.key_ech) == 1:
            p_emo1(S, st)
            p_emo2(S, st)
    n = int(S.n_m.n)
    S.en6.vn[:n] = S.mid2.vi[:n] / VMAX
    m["equil_c.tpl_help"] = float(S.ge1e.tpl)
    if i_pres != 0 or int(S.keys4.k_ener) != 1:
        return False
    S.c_imp3.tt1 = S.c_imp3.tt1 + S.ge2.tay
    imp_neut_calc(S, st)
    imp_neut_calc2(S, st)
    ech_calc(S, st)
    n_dd_read(S, st)
    gamma_z_read(S, st)
    gamma_z2_read(S, st)
    anom_e_read(S, st)
    return True
