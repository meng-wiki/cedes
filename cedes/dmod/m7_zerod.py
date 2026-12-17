"""M7: 0-D energy / particle / impurity group, ``break_new.f``.

``equil_c`` (``n_matlab_kav.f`` 589-630 in the ptoke0 phase, 2115-2147 on the
free-boundary path) runs::

    3 x [en_01, en_01_min, into_impu, den_imp_bal, den_imp_0d, to_0d, en_loss]
    into_imp_kav, dopp_00, (write_data_in_time_kav: returns at once),
    enit_kav (free-boundary path only), dopp_kav,
    time_step_00, imp_time_step, neut_time_step

Units are DINA's: ``n_e`` etc. in 1e20 m^-3, ``T_e`` in keV, ``den``/``tempe``
in 1e19 m^-3 / eV, ``tt``/``tay`` in ms (``en_01_c`` converts ``tay`` to s).

The impurity blocks ``c_div7 c_div25 c_div30 c_div34 c_div35`` are declared in
``scenario/new_imp.inc`` which the layout scan does not reach; their layouts
(``nimp = 100``, ``npo1 = 2``) are registered here so that ``DState`` decodes
them like any other block.

Hidden ``save`` state (not in COMMON) lives in ``memo`` (``Static().memo``):

- ``memo['en_01']``: ``i_en`` (0 = DINA start), ``L_p`` (the previous call's
  plasma inductance, becomes ``pll0``).
- ``memo['r_filter'|'a_filter'|'n0_filter'|'n_i_filter']``: the ``add.f``
  1857-2052 filter locals ``time time1 e1 v1 f9a f9af i_en`` (all 0 at start).
- ``memo['ec']`` (``en_01`` constants of its first call) is rebuilt from
  COMMON when absent.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np

from cedes.dmod.commons import layouts

IMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "imp")
NIMP = 100
NPO = 310


def _register_layouts():
    lay = layouts()
    f8, i4 = 8, 4

    def add(sym, rows):
        out, off = [], 0
        for nm, kind, shape in rows:
            out.append([nm, kind, shape, off])
            off += (f8 if kind == "f8" else i4) * (int(np.prod(shape)) if shape else 1)
        lay.setdefault(sym, {"vars": out, "size": off, "src": "src/scenario/new_imp.inc"})

    add("c_div7_", [("den", "f8", [NPO]), ("den0", "f8", [NPO]), ("sden", "f8", [NIMP, NPO])])
    add("c_div25_", [("den_imp", "f8", [NIMP, NIMP, 2]), ("den0_imp", "f8", [NIMP, NIMP, 2]),
                     ("n_imp", "i4", [NIMP])])
    add("c_div30_", [("den_imp_n", "f8", [NIMP, 2]), ("den0_imp_n", "f8", [NIMP, 2]),
                     ("den_neut", "f8", [NPO]), ("den0_neut", "f8", [NPO])])
    add("c_div34_", [("z_imp", "f8", [NIMP]), ("n_imp_tot", "i4", [])])
    add("c_div35_", [("den_imp_tot", "f8", [NIMP])])


_register_layouts()


# ---------------------------------------------------------------- atomic data
@lru_cache(maxsize=None)
def _spread(nz, imp_dir=IMP_DIR):
    """``SPREAD`` (``atsv_kav.f`` 117): ``sp<nz>.dat`` -> EI(IY), TEM(i20), SPSV(i20,6,IY)."""
    with open(os.path.join(imp_dir, f"sp{nz}.dat")) as fh:
        lines = fh.read().splitlines()
    head = lines[0]
    iy, i20 = int(head[1:7]), int(head[7:13])
    pos = 1

    def rec(count):
        nonlocal pos
        vals = []
        while len(vals) < count:
            s = lines[pos][8:]
            pos += 1
            for c in range(5):
                if len(vals) == count:
                    break
                f = s[12 * c:12 * c + 12].strip().replace("D", "E").replace("d", "e")
                vals.append(float(f) if f else 0.0)
        return np.array(vals)

    ei = rec(iy)
    tem = rec(i20)
    sp = np.zeros((i20, 6, iy))
    for i in range(iy):
        for k in range(6):
            sp[:, k, i] = rec(i20)
    return ei, tem, sp


def _bracket(x, xx):
    """``S_INDEIJ`` on a strictly increasing grid: 1-based (I, J)."""
    n = len(xx)
    if x < xx[0]:
        return 1, 1
    if x >= xx[n - 1]:
        return n, n
    i = int(np.searchsorted(xx, x, side="right"))
    return i, i + 1


def _s_inter3(x, xx, y, dy):
    """``S_INTER3`` (``atsv_kav.f`` 145) for every charge state at once."""
    i, j = _bracket(x, xx)
    yi, yj, dyi, dyj = y[i - 1], y[j - 1], dy[i - 1], dy[j - 1]
    if i == j:
        return yi.copy()
    dx = x - xx[i - 1]
    if dx == 0.0:
        return yi.copy()
    dxo = xx[j - 1] - xx[i - 1]
    if dxo == 0.0:
        return 0.5 * (yj + yi)
    if dxo == dx:
        return yj.copy()
    odx = 1.0 / dxo
    u = odx * dx - 0.5
    a = 0.5 * (yj + yi)
    b = yj - yi
    c = 0.5 * (dyj - dyi) * dxo
    d = dxo * (dyj + dyi) - b - b
    a = a - c * 0.25
    b = b - 0.25 * d
    if u == 0.0:
        return a
    return a + u * (b + u * (c + u * d))


def _zsvcx(q, ti, am1, am2):
    """``ZSVCX`` (``atsv_kav.f`` 504), q > 0 branch; 0 for q = 0."""
    q = np.asarray(q, dtype=np.float64)
    out = np.zeros_like(q)
    m = q != 0.0
    y = np.log10((ti / am1 + ti / am2) * np.abs(q[m]) ** (-0.464))
    out[m] = 10.0 ** (5.51802 + y * (0.43210 + y * (-0.04889 + y * (-0.09448 + y * (
        -0.05491 + y * (-0.0013 + y * (0.00627 + y * 0.0012))))))) * q[m] ** 1.302
    return out


def _atsv_rates(nz, te_inp, tn_inp):
    """``ATSV_rates`` (``break_new.f`` 4501) for one temperature, ``alf = 0``.

    Returns 0-based arrays over charge states k = 0..nz: Eion, Sion, Srec,
    Qlos, Qrad, Scx (DINA units: 1e-14 m^3/s, 1e-14 m^3 eV/s, 1e-19 m^3/s).
    """
    ei, tem, sp = _spread(nz)
    iy = nz + 1
    te10 = math.log10(te_inp * 1.0e-3)
    tn = tn_inp * 1.0e-3
    tev10 = te10 + 3.0
    si = _s_inter3(tev10, tem, sp[:, 0, :iy], sp[:, 1, :iy])
    sr = _s_inter3(tev10, tem, sp[:, 2, :iy], sp[:, 3, :iy])
    sq = _s_inter3(tev10, tem, sp[:, 4, :iy], sp[:, 5, :iy])
    eion = ei[:iy].copy()
    erec = np.concatenate([[0.0], eion[:-1]])
    c = 10.0 ** sq + erec * 10.0 ** sr - eion * 10.0 ** si
    with np.errstate(invalid="ignore", divide="ignore"):
        qrad = 10.0 ** np.log10(c)
    alf = 0.0
    scx = 1.0e-5 * _zsvcx(np.arange(iy, dtype=np.float64), tn, float(2 * nz), 2.0)
    srec = 10.0 ** sr
    srec[1:] = srec[1:] + alf * scx[1:]
    return eion, 10.0 ** si, srec, 10.0 ** sq, qrad, scx


def en_loss_zog(te_inp, tn_inp, nz_inp, den_e, den_n, denz):
    """``en_loss_zog`` (``break_new.f`` 3663): (qloss_e, qloss_ion, qloss_rad, qloss_rec, qloss_ch)."""
    coef = 1.0e-13 * 1.0e6
    coef1 = 1.0e8
    coef_o = 16.0 / (coef * coef1)
    eion, sion, srec, qlos, qrad, scx = _atsv_rates(nz_inp, te_inp, tn_inp)
    qe = qr = qi = qrec = qch = 0.0
    for i in range(nz_inp + 1):
        qe = qe + qlos[i] * denz[i] * den_e
        qr = qr + qrad[i] * denz[i] * den_e
    for i in range(nz_inp):
        qi = qi + sion[i] * eion[i] * denz[i] * den_e
    for i in range(1, nz_inp + 1):
        qch = qch + scx[i] * eion[i - 1] * den_n * denz[i]
        qrec = qrec + srec[i] * eion[i - 1] * denz[i] * den_e
    return qe * coef_o, qi * coef_o, qr * coef_o, qrec * coef_o, qch * coef_o


def rates_zog(te_inp, tn_inp, nz_inp):
    """``rates_zog`` (``break_new.f`` 3796): rin, rre, rcx over k = 0..nz (1e13 cm^3/us)."""
    coef_o = 1.0 / (1.0e-13 * 1.0e6 * 1.0e8)
    _eion, sion, srec, _ql, _qr, scx = _atsv_rates(nz_inp, te_inp, tn_inp)
    return sion * coef_o, srec * coef_o, scx * coef_o


def mat_prep(a11, a12, a21, a22, f1, f2):
    """``mat_prep``/``mat`` (``neq0_sep_lim_32.f`` 5397-5434): Cramer's rule."""
    det = a11 * a22 - a12 * a21
    if abs(det) < 1.0e-8:
        raise FloatingPointError(f"mat: det = {det}")
    return (f1 * a22 - f2 * a12) / det, (f2 * a11 - f1 * a21) / det


def _filter(m, wen2, tt, tay):
    """``r_filter_c``/``a_filter_c``/``n0_filter_c``/``n_i_filter_c`` (``add.f`` 1867-2052)."""
    for k in ("time", "time1", "e1", "v1", "f9a", "f9af"):
        m.setdefault(k, 0.0)
    m.setdefault("i_en", 0)
    if m["time"] < tt - 0.5 * tay:
        m["e1"] = m["f9a"]
        m["v1"] = m["f9af"]
        m["time1"] = m["time"]
    m["time"] = tt
    m["f9a"] = wen2
    m["i_en"] += 1
    if m["i_en"] == 1:
        m["e1"] = m["f9a"]
        m["f9af"] = m["e1"]
        m["v1"] = m["f9af"]
        m["time1"] = m["time"]
    taup = 5.0 * tay
    qqp = 0.5 * (m["time"] - m["time1"]) / taup
    m["f9af"] = (qqp * (m["f9a"] + m["e1"]) - (qqp - 1.0) * m["v1"]) / (qqp + 1.0)
    return m["f9af"]


def _filt(S, memo, name, x):
    return _filter(memo.setdefault(name, {}), x, float(S.ge2.tt), float(S.ge2.tay))


def n_dd_read(S):
    """``n_dd_read_c`` (``break_new.f`` 7002): programmed ``n_d`` from ``c_nd_c3``; writes n_d, pd0_p."""
    tt = float(S.ge2.tt)
    nt = int(S.c_nd_c3.n_t_c3)
    t_t = S.c_nd_c3.t_t_c3[:nt] * 1000.0
    pn = S.c_nd_c3.pn_d_t_c3[:nt]
    n_d = float(S.c_break1.n_d_s)
    for i in range(1, nt):
        if (tt - t_t[i - 1]) * (tt - t_t[i]) <= 0.0:
            t_coef = (tt - t_t[i - 1]) / (t_t[i] - t_t[i - 1])
            n_d = pn[i - 1] + t_coef * (pn[i] - pn[i - 1])
    S.c_imas2.pd0_p = n_d
    n_d = n_d * 0.1
    S.c_break1.n_d_s = n_d
    return n_d


# ---------------------------------------------------------------- en_01
def _en01_consts(S):
    """Constants ``en_01_c`` sets on its first call (``break_new.f`` 93-153)."""
    g = S.c_break_geom_c14
    c6 = S.c_init_c6
    return {
        "R_ves": g.r_ves_c14 if g.r_ves_c14 > 0.0 else 6.2,
        "a_ves": g.a_ves_c14 if g.a_ves_c14 > 0.0 else 2.09,
        "e_ves": g.e_ves_c14 if g.e_ves_c14 > 0.0 else 1.9,
        "psi_n": g.psi_n_c14 if g.psi_n_c14 > 0.0 else 0.99,
        "Bt": 4.9, "elong": 1.0, "alfa_loss": 1.0, "i_temp": 1, "t_a": 0.0,
        "W_d": 0.03, "Ry": 0.0136, "p": float(c6.p_c6), "gam": float(c6.gam_c6),
        "g_gain": float(c6.g_gain_c6), "i_min": 0,
    }


def en_01(S, memo):
    """``en_01_c`` (``break_new.f`` 3-993): one implicit step of n_d, n0 and T_e, T_i.

    Writes c_break1-5 (n_d n0 T_e T_i, a_min R_maj n_i n_i0, I_p P_ioniz P_cx
    P_rad, v_v0 v_p, v_n p_lambda r_pl0 tay_ee), c_br4.p_oh, c_imp_out2,
    c_neut1.p_n0, dfm12.betj, loop3.vloop, vic_1.uact, c_break7.g_v,
    c_nd_c3-driven c_imas2.pd0_p.  The ``i_min = 1`` (``dens_01_min``,
    ``tay_e_ip``) and ``i_min = -10`` branches are not ported: ``i_min`` is 0.
    """
    me = memo.setdefault("en_01", {"i_en": 0, "L_p": 0.0})
    b1, b2, b3, b4, b5 = S.c_break1, S.c_break2, S.c_break3, S.c_break4, S.c_break5
    pi = float(S.ge1.pi)
    tay = float(S.ge2.tay) * 1.0e-3
    alfa = 1.5 * 1.6e-2
    alfa_rus = 0.1
    me["i_en"] += 1
    first = me["i_en"] == 1
    if first:
        me["ec"] = _en01_consts(S)
        b5.tay_ee_s = 0.0
        S.c_imp4.alf_n = 0.84
        b3.i_p_s = 1.0e-3
        S.c_imp4.tay_lo = 2.0e5
        b1.t_e_s = S.c_init_c6.t_e_c6
        b1.t_i_s = S.c_init_c6.t_i_c6
    ec = me.setdefault("ec", _en01_consts(S))
    S.c_nrad.n_rad = 1

    R = _filt(S, memo, "r_filter", float(S.cont13e.rmag) * 1.0e-2)
    a = _filt(S, memo, "a_filter", float(S.ge7.eu) * 1.0e-2)
    b2.r_maj_s = R
    b2.a_min_s = a
    elong = ec["elong"]
    V_p = 2.0 * pi * R * pi * a ** 2 * elong
    b4.v_p_s = V_p
    V_v = 2.0 * pi * ec["R_ves"] * pi * ec["a_ves"] ** 2 * ec["e_ves"]

    if first:
        V_n = V_p
        b5.v_n_s = V_n
        b4.v_v0_s = V_v + V_n - V_p
        me["L_p"] = 4.0 * pi * R * (math.log(8.0 * R / a) - 1.5) / 10.0
        b4.z_eff_s = 1.0
        n0 = 4.8 * ec["p"]
        b1.n0_s = n0
        S.c_neut1.p_n0 = n0
        b1.n_e_s = ec["gam"] * n0
        b1.n_d_s = b1.n_e_s
        b2.n_i_s = b1.n_d_s
        time_step_00(S)
        return

    pll0 = me["L_p"]
    L_p = 4.0 * pi * R * (math.log(8.0 * R / a) - 1.5) / 10.0
    me["L_p"] = L_p
    zeff = float(b4.z_eff_s)
    T_e, T_i = float(b1.t_e_s), float(b1.t_i_s)
    n_e, n0, n_d = float(b1.n_e_s), float(b1.n0_s), float(b1.n_d_s)
    n_i = float(b2.n_i_s)
    if T_e > 0.05:
        qlog = 16.1 + math.log(T_e / math.sqrt(n_e) / zeff)
    else:
        qlog = 17.6 + math.log(T_e ** 1.5 / math.sqrt(n_e) / zeff)
    a_d = 2.0
    delta = 0.245 / a_d * qlog
    Ry = ec["Ry"]
    S_iz = 2.0 * math.sqrt(T_e / Ry) * math.exp(-Ry / T_e) / (6.0 + T_e / Ry)
    S_cx = 1.0 * T_i ** 0.327
    T0 = 2.59e-5
    v0 = 4.38e5 * math.sqrt(T0 / a_d)
    p_lambda = v0 / (n_e * S_iz * 1.0e7)
    b5.p_lambda_s = p_lambda
    x = 2.0 * p_lambda / a
    if x <= 1.0:
        b5.v_n_s = V_p * x
    V_n = float(b5.v_n_s)
    V_v0 = V_v + V_n - V_p
    b4.v_v0_s = V_v0
    b3.p_cx_s = 2.4e5 * n0 * n_d * V_n / V_p * (T_i - T0) * S_cx

    sig = 1.65e-3 * zeff * qlog / T_e ** 1.5
    sig = sig * 1.25
    R_pl = sig * 2 * R / a ** 2
    b5.r_pl0_s = R_pl
    I_p = float(S.ge1e.tpl) * 1.0e-3
    b3.i_p_s = I_p
    u_res = I_p * R_pl
    U = (I_p * L_p - pll0 * float(b3.i_p0_s)) / tay + u_res
    S.loop3.vloop = U
    S.vic_1.uact = u_res
    P_oh = (I_p - 0.0) ** 2 * R_pl / V_p
    S.c_br4.p_oh = P_oh
    q_ech = float(b5.q_ech_s)
    P_ech = q_ech / V_p

    Bt = ec["Bt"]
    tay_ee1 = 3.0e-3 * a ** 2 * Bt / T_e
    eps = a / R
    Qabs = abs(P_oh * V_p + q_ech)
    tay_ee2 = (0.023 * I_p ** 0.96 * Bt ** 0.073 * (n_e * 10.0) ** 0.4 * a_d ** 0.2
               * R ** 1.83 * eps ** (-0.06) * elong ** 0.64 / Qabs ** 0.73)
    tay_ee = float(b5.tay_ee_s)
    q_b = float(S.dfm4.q[int(S.n_m.n) - 1])
    q_10, d_q = 3.0, 1.0
    if q_b > q_10 + d_q:
        tay_ee = tay_ee1
    if q_b < q_10 - d_q:
        tay_ee = tay_ee2
    if q_b < 1.0:
        tay_ee = tay_ee1
    if q_10 - d_q <= q_b <= q_10 + d_q:
        fbq = (q_10 + d_q - q_b) / 2.0 / d_q
        tay_ee = (1.0 - fbq) / tay_ee1 + fbq / tay_ee2
        tay_ee = 1.0 / tay_ee

    p_pl = 1.6e-2 * (n_e * T_e + n_i * T_i)
    Bp = I_p / (5.0 * a)
    Bstr = 0.002
    p_Bp = 0.4 * (Bp ** 2 + Bstr ** 2)
    S.dfm12.betj = p_pl / p_Bp
    tay_ee = tay_ee * float(S.en33.anom_e)
    b5.tay_ee_s = tay_ee
    tay_ei = tay_ee
    tay_p = tay_ee

    pn_prog = n_dd_read(S)
    g_gain, psi_n, t_a = ec["g_gain"], ec["psi_n"], ec["t_a"]
    k_dm0 = int(S.con_keys1.k_dm0)
    g_v = g_gain * V_v if k_dm0 == 1 else 0.0
    S.c_break7.g_v_s = g_v
    n_d0, n00 = float(b1.n_d0_s), float(b1.n00_s)
    a11 = V_p / tay + V_p / tay_p
    a12 = -n_e * S_iz * 1.0e7 * V_n
    a21 = -psi_n * V_p / tay_p + g_v * (1.0 + t_a / tay)
    a22 = V_v0 / tay + n_e * S_iz * 1.0e7 * V_n
    f1 = float(S.c_break6.v_p0_s) * n_d0 / tay + memo.get("pellet.s_pel", 0.0)
    f2 = float(b5.v_v00_s) / tay * n00 + g_v * (pn_prog + t_a / tay * n_d0)
    n_d, n0 = mat_prep(a11, a12, a21, a22, f1, f2)
    S.c_neut1.p_n0 = n0
    if n0 < 1.0e-9:
        n0 = 1.0e-9
        n_d = (f1 - a12 * n0) / a11
    if k_dm0 == 1:
        g_v = g_gain * V_v * ((n_d - pn_prog) + t_a * (n_d - n_d0) / tay)
        n0 = _filt(S, memo, "n0_filter", n0)
        S.c_neut1.p_n0 = n0
        n_d = _filt(S, memo, "n_i_filter", n_d)
    else:
        g_v = 0.0
    S.c_break7.g_v_s = g_v
    b1.n_d_s, b1.n0_s = n_d, n0
    n_i = n_d
    b2.n_i_s = n_i
    b2.n_i0_s = n_d0

    P_rad = 5.3e-3 * n_e * n_d * T_e ** 0.5 + 0.0
    p_ch_1 = 2.4e5 * n0 * n_d * V_n / V_p * S_cx
    P_ioniz = 1.6e5 * V_n / V_p * n0 * n_e * S_iz * ec["W_d"]
    b3.p_rad_s = P_rad
    b3.p_ioniz_s = P_ioniz

    denz = [n0 * 10.0, n_d * 10.0]
    qe, qi, _qr, _qrec, _qch = en_loss_zog(T_e * 1.0e3, T_i * 1.0e3, 1, n_e * 10.0, n0 * 10.0, denz)
    S.c_imp_out2.qlos_e = qe * alfa_rus
    S.c_imp_out2.qloss_ion = qi * alfa_rus

    sel = S.c_imp1.sel
    qlos_imp = 0.0
    for i in range(2):
        qlos_imp = qlos_imp + sel[i] * 1.0e-1
    S.c_imp_out2.qlos_imp = qlos_imp
    f1_1 = -P_ioniz - P_rad - qlos_imp * ec["alfa_loss"]

    a11 = alfa * n_e / tay + delta * n_e * n_i / T_e ** 1.5 + alfa * n_e / tay_ee
    a11 = a11 - f1_1 / T_e
    a12 = -delta * n_e * n_d / T_e ** 1.5
    a21 = a12
    a22 = alfa * n_i / tay + delta * n_e * n_i / T_e ** 1.5 + alfa * n_i / tay_ei + p_ch_1
    p_nbi_e = memo.get("nbi.wpe", 0.0) / V_p
    p_nbi_i = memo.get("nbi.wpq", 0.0) / V_p
    f1 = P_oh + P_ech + p_nbi_e + alfa * float(b1.n_e0_s) * float(b1.t_e0_s) / tay
    f2 = p_ch_1 * T0 + p_nbi_i + alfa * n_d0 * float(b1.t_i0_s) / tay
    if ec["i_temp"] == 1 and me["i_en"] > 0:
        b1.t_e_s, b1.t_i_s = mat_prep(a11, a12, a21, a22, f1, f2)


def en_01_min(S):
    """``en_01_min_c`` (``break_new.f`` 6085): returns on its first statement."""


# ---------------------------------------------------------------- impurities
def into_impu(S):
    """``into_impu_c`` (``break_new.f`` 2251): den_neut, den, tempe, tempi from the 0-D values."""
    n = int(S.c_nrad.n_rad)
    b1 = S.c_break1
    S.c_div30.den_neut[:n] = b1.n0_s * 10.0
    S.c_div7.den[:n] = b1.n_d_s * 10.0
    S.c_imp5.tempe[:n] = b1.t_e_s * 1.0e3
    S.c_imp5.tempi[:n] = b1.t_i_s * 1.0e3


def den_imp_bal(S):
    """``den_imp_bal_c`` (``break_new.f`` 3525): only sums into a local; writes nothing."""


def _tridiag(lo, di, up, f):
    """Tridiagonal LU without pivoting (``mat_prim``/``solve_prim`` on a tridiagonal matrix)."""
    n = len(di)
    c = np.empty(n)
    d = np.empty(n)
    c[0] = di[0]
    d[0] = f[0]
    for i in range(1, n):
        m = lo[i] / c[i - 1]
        c[i] = di[i] - m * up[i - 1]
        d[i] = f[i] - m * d[i - 1]
    x = np.empty(n)
    x[n - 1] = d[n - 1] / c[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - up[i] * x[i + 1]) / c[i]
    return x


def kin_imp(S, j_x):
    """``kin_imp_c`` (``break_new.f`` 3943): implicit charge-state balance of each impurity.

    Writes den_imp(:, :, j_x), den_imp_n(:, j_x), dens_imp_neut, ratio_imp(2).
    ``f_imp2(i > 1)`` is a ``save`` array that only ever has element 1 set, so it is 0.
    """
    jx = j_x - 1
    d25, d30, imp = S.c_div25, S.c_div30, S.c_imp_out1.dens_imp_neut
    n_tot = int(S.c_div34.n_imp_tot)
    z_imp = S.c_div34.z_imp
    tay_help = float(S.ge2.tay) * 1.0e3
    tay_lo = float(S.c_imp4.tay_lo)
    te = float(S.c_imp5.tempe[jx])
    tn = float(S.c_imp5.tempi[jx])
    den_n = float(d30.den_neut[jx]) * float(S.c_imp4.alf_n)
    den_i = float(S.c_div7.den[jx])
    for jj in range(n_tot):
        d30.den_imp_n[jj, jx] = imp[jj]
    den_im = [float(d30.den_imp_n[jj, jx]) * 1.0 for jj in range(n_tot)]
    den_e = den_i
    for jj in range(n_tot):
        n = int(d25.n_imp[jj])
        d_imp = d25.den_imp[jj, :n, jx].copy()
        d_imp0 = d25.den0_imp[jj, :n, jx].copy()
        for i in range(n):
            den_e = den_e + z_imp[i] * d_imp[i]
        rin, rre, rcx = rates_zog(te, tn, n)
        di = np.full(n, 1.0 / tay_help) + 1.0 / tay_lo
        f_imp = d_imp0 / tay_help
        lo = np.zeros(n)
        up = np.zeros(n)
        f_imp2 = np.zeros(n)
        for i in range(n):
            if i > 0:
                lo[i] = lo[i] - rin[i] * den_e
            else:
                f_imp[0] = f_imp[0] + rin[0] * den_im[jj] * den_e
                f_imp2[0] = rin[0] * den_e
            if i != n - 1:
                di[i] = di[i] + (rin[i + 1] + rre[i + 1]) * den_e + rcx[i + 1] * den_n
                up[i] = up[i] - rre[i + 2] * den_e - rcx[i + 2] * den_n
            else:
                di[i] = di[i] + rre[i + 1] * den_e + rcx[i + 1] * den_n
        f_imp1 = f_imp - f_imp2 * den_im[jj]
        d_imp1 = _tridiag(lo, di, up, f_imp1)
        d_imp2 = _tridiag(lo, di, up, f_imp2)
        sum1 = float(np.cumsum(d_imp1)[-1])
        sum2 = float(np.cumsum(d_imp2)[-1])
        gamma_zz = float(S.c_imp_out3.gamma_z if jj == 0 else S.c_imp_out3.gamma_z2)
        sum3 = gamma_zz * den_e
        new = (sum3 - sum1) / (1.0 + sum2)
        if new < 1.0e-14:
            new = 0.0
        imp[jj] = new
        den_im[jj] = new
        d_imp = d_imp1 + d_imp2 * new
        s = float(np.cumsum(d_imp)[-1])
        ratio = (s + new) / den_e
        if jj == 0:
            S.c_imp_out3.ratio_imp = ratio
        if jj == 1:
            S.c_imp_out3.ratio_imp2 = ratio
        d25.den_imp[jj, :n, jx] = d_imp


def den_imp_0d(S):
    """``den_imp_0d_c`` (``break_new.f`` 3600): ``kin_imp`` at every radial point."""
    for i in range(1, int(S.c_nrad.n_rad) + 1):
        kin_imp(S, i)


def to_0d(S):
    """``to_0d_c`` (``break_new.f`` 3418): n_e, n_i, z_eff from den and the impurity states."""
    n_tot = int(S.c_div34.n_imp_tot)
    z_imp = S.c_div34.z_imp
    d25 = S.c_div25
    for i in range(int(S.c_nrad.n_rad)):
        den_e = float(S.c_div7.den[i])
        den_i = den_e
        z_eff = den_i * 1.0
        for j in range(n_tot):
            for k in range(int(d25.n_imp[j])):
                d = d25.den_imp[j, k, i]
                den_e = den_e + z_imp[k] * d
                z_eff = z_eff + z_imp[k] ** 2 * d
                den_i = den_i + d
        S.c_break4.z_eff_s = z_eff / den_e
        S.c_break1.n_e_s = den_e * 0.1
        S.c_break2.n_i_s = den_i * 0.1


def en_loss(S):
    """``en_loss_c`` (``break_new.f`` 2966): sel(j), q_rad(j) per impurity j (indexed by species)."""
    n_tot = int(S.c_div34.n_imp_tot)
    z_imp = S.c_div34.z_imp
    d25, d30 = S.c_div25, S.c_div30
    for i in range(int(S.c_nrad.n_rad)):
        for j in range(n_tot):
            n = int(d25.n_imp[j])
            te = float(S.c_imp5.tempe[i])
            tn = float(S.c_imp5.tempi[i])
            den_e = float(S.c_div7.den[i])
            for k in range(n):
                den_e = den_e + z_imp[k] * d25.den_imp[j, k, i]
            denz = np.concatenate([[d30.den_imp_n[j, i]], d25.den_imp[j, :n, i]])
            qe, _qi, qr, _qrec, _qch = en_loss_zog(te, tn, n, den_e, float(d30.den_neut[i]), denz)
            S.c_imp2.q_rad[j] = qr
            S.c_imp1.sel[j] = qe * 1.0


# ---------------------------------------------------------------- profiles
def into_imp_kav(S):
    """``into_imp_kav_c`` (``break_new.f`` 2387): parabolic Te, Ti profiles with the 0-D averages.

    Writes den_neut, den (c_div30, c_div7), en1.pne pd0, en2.te0 tq0, ge6.zeff,
    dfm4.p and en1e.te_a ti_a pw_e (``te_b``/``ti_b`` = 1 eV are locals here, not
    the en1e slots). The ``int > 50`` branch prints and pauses in DINA; here it raises.
    """
    n = int(S.n_m.n)
    b1 = S.c_break1
    pi = float(S.ge1.pi)
    e = S.en1e
    t_e, t_e0, t_i, t_i0 = float(b1.t_e_s), float(b1.t_e0_s), float(b1.t_i_s), float(b1.t_i0_s)
    te_b = ti_b = 1.0
    te_a = 0.5 * (t_e + t_e0) * 1.0e3
    ti_a = 0.5 * (t_i + t_i0) * 1.0e3
    if te_a < te_b:
        te_a = te_b
    if ti_a < ti_b:
        ti_a = ti_b
    pw_e = 2.0
    den = float(b1.n_d_s) * 10.0
    S.c_div30.den_neut[:n] = float(b1.n0_s) * 10.0
    S.c_div7.den[:n] = den
    S.en1.pne[:n] = den
    S.en1.pd0[:n] = den
    S.ge6.zeff[:n] = S.c_break4.z_eff_s
    psix = S.ge3.a[:n]
    shape = 1.0 - psix ** pw_e
    vv = 2.0 * pi * float(np.cumsum(S.mid2.vi[1:n] * S.ge3.ha[1:n])[-1])

    def averages(te_a, ti_a):
        te0 = te_b + shape * (te_a - te_b)
        tq0 = ti_b + shape * (ti_a - ti_b)
        tqc = float(np.cumsum(pi * (tq0[1:] + tq0[:-1]) * S.mid2.vi[1:n] * S.ge3.ha[1:n])[-1]) / vv
        tec = float(np.cumsum(pi * (te0[1:] + te0[:-1]) * S.mid2.vi[1:n] * S.ge3.ha[1:n])[-1]) / vv
        return te0, tq0, tec, tqc

    te0, tq0, tec, tqc = averages(te_a, ti_a)
    it = 0
    while True:
        tec1 = tec
        al1 = t_e * 1.0e3 / tec
        al2 = t_i * 1.0e3 / tqc
        te_a = te_a * (0.75 * al1 + 0.25)
        ti_a = ti_a * (0.75 * al2 + 0.25)
        if te_a < te_b:
            te_a = te_b
        if ti_a < ti_b:
            ti_a = ti_b
        te0, tq0, tec, tqc = averages(te_a, ti_a)
        err = abs((tec1 - tec) / tec)
        it += 1
        if it > 50:
            raise RuntimeError("into_imp_kav: no convergence in 50 iterations")
        if not (err > 1.0e-4 and it <= 50):
            break
    S.en2.te0[:n] = te0
    S.en2.tq0[:n] = tq0
    S.dfm4.p[:n] = (te0 + tq0) * (S.en1.pd0[:n] + S.en1.pt0[:n]) * 200.0 * 1.0e-6
    e.te_a, e.ti_a, e.pw_e = te_a, ti_a, pw_e


def dopp_00(S):
    """``dopp_00_c`` + ``dop_br_0.inc`` (``break_new.f`` 2679): history column 1 of igr1.ygr.

    Also sets c_imp_out2.qlos_imp = sel(1)*0.1*v_p. ``he1``/``he2`` are never-set
    locals in DINA (rows 13, 14 read as 0).
    """
    b1, b3, b4, b5 = S.c_break1, S.c_break3, S.c_break4, S.c_break5
    g = S.igr1
    g.igr = 1
    col = 0
    y = g.ygr
    n = int(S.n_m.n)
    n_tot = int(S.c_div34.n_imp_tot)
    d25 = S.c_div25
    dens = np.concatenate([d25.den_imp[jj, :int(d25.n_imp[jj]), 0] for jj in range(n_tot)])
    dens = np.concatenate([dens, np.zeros(max(0, 20 - dens.size))])
    imp = S.c_imp_out1.dens_imp_neut
    sel = S.c_imp1.sel
    v_p = float(b4.v_p_s)
    g.tgr[col] = S.ge2.tt

    def put(row, v):
        y[row - 1, col] = v

    put(1, S.ge1e.tpl)
    put(2, b1.t_e_s * 1.0e3)
    put(3, b1.t_i_s * 1.0e3)
    put(4, b1.n_e_s)
    put(5, S.c_br4.p_oh * v_p)
    put(6, b3.p_ioniz_s * v_p)
    put(7, b3.p_cx_s * v_p)
    put(8, b3.p_rad_s * v_p)
    for r in range(9, 13):
        put(r, dens[r - 9] * 0.1)
    put(13, 0.0 * 0.1)
    put(14, 0.0 * 0.1)
    put(15, b4.z_eff_s)
    put(16, S.c_break7.g_v_s)
    put(17, b1.n0_s)
    put(18, b1.n_d_s)
    put(19, S.c_imp_out2.qlos_e * v_p)
    ddd = y[18, col] + y[8, col] + y[9, col] + y[10, col] + y[11, col] + y[12, col] + y[13, col]
    put(20, (sel[0] * 0.1) * v_p)
    S.c_imp_out2.qlos_imp = (sel[0] * 0.1) * v_p
    put(21, b5.q_ech_s)
    put(22, b5.v_n_s / v_p)
    put(23, ddd)
    put(24, b5.tay_ee_s)
    if n_tot == 2:
        for r in range(25, 33):
            put(r, dens[r - 25 + 6] * 0.1)
        put(33, imp[1] * 0.1)
        put(34, (sel[1] * 0.1) * v_p)
        put(35, S.c_imp_out3.ratio_imp)
        put(36, S.c_imp_out3.ratio_imp2)
    put(37, S.cont13e.rmag)
    put(38, S.ge7.eu)
    put(39, S.eq15e.udd)
    put(40, v_p)
    put(41, S.loop3.vloop)
    put(42, S.vic_1.uact)
    put(43, S.dfm12.betj)
    put(44, S.cont13.zmag)
    put(45, S.ge7.elong)
    put(46, S.dfm4.q[n - 1])
    put(47, S.dfm4.q[1])
    put(48, S.c_te_av.te_av)
    put(49, S.c_s_plas.s_plas)
    put(50, S.ge7.rout)
    put(51, S.ge7.zout)
    put(52, S.c_s_plas.alfa2_avr)
    put(53, S.c_s_plas1.alf_b)
    put(54, S.c_s_plas1.bet_b)
    put(55, S.c_s_plas1.x1_b)
    put(56, S.c_s_plas1.dm_b)
    S.ng_igr1.ng = 56


# ---------------------------------------------------------------- hand-over
def time_step_00(S):
    """``time_step_00_c`` (``break_new.f`` 2797): previous-step 0-D values."""
    b1, b2, b3, b4, b5 = S.c_break1, S.c_break2, S.c_break3, S.c_break4, S.c_break5
    b3.i_p0_s = b3.i_p_s
    b1.t_i0_s = b1.t_i_s
    b1.t_e0_s = b1.t_e_s
    b1.n00_s = S.c_neut1.p_n0
    b1.n_d0_s = b1.n_d_s
    b1.n_e0_s = b1.n_e_s
    b2.n_i0_s = b2.n_i_s
    b5.v_v00_s = b4.v_v0_s
    S.c_break6.v_p0_s = b4.v_p_s
    S.c_break7.g_v0_s = S.c_break7.g_v_s


def imp_time_step(S):
    """``imp_time_step_c_`` (``break_new.f`` 2855): den0_imp, den0_imp_n."""
    d25, d30 = S.c_div25, S.c_div30
    nr = int(S.c_nrad.n_rad)
    for j in range(int(S.c_div34.n_imp_tot)):
        k = int(d25.n_imp[j])
        d25.den0_imp[j, :k, :nr] = d25.den_imp[j, :k, :nr]
        d30.den0_imp_n[j, :nr] = d30.den_imp_n[j, :nr]


def neut_time_step(S):
    """``neut_time_step_c_`` (``break_new.f`` 2921): den0_neut."""
    nr = int(S.c_nrad.n_rad)
    S.c_div30.den0_neut[:nr] = S.c_div30.den_neut[:nr]


def zerod_group(S, st, enit_kav=None, dopp_kav=None):
    """The 0-D block of ``equil_c`` (``n_matlab_kav.f`` 589-630 / 2115-2147).

    ``enit_kav(S, st)`` and ``dopp_kav(S, st)`` are other modules' ports. Pass
    ``enit_kav=None`` on the ptoke0 path (``i_imp = 2`` branch), which does not
    call it. ``dens_corr``/``ajb_corr``/``ENERGY_corr`` (``k_*_ext = 1``) are not ported.
    """
    tr = S.c_tran2
    if int(tr.k_dens_ext) == 1 or int(tr.k_ajb_ext) == 1 or int(tr.k_ener_ext) == 1:
        raise NotImplementedError("dens_corr/ajb_corr/ENERGY_corr branch")
    memo = st.memo
    for _ in range(3):
        en_01(S, memo)
        en_01_min(S)
        into_impu(S)
        den_imp_bal(S)
        den_imp_0d(S)
        to_0d(S)
        en_loss(S)
    into_imp_kav(S)
    dopp_00(S)
    if enit_kav is not None:
        enit_kav(S, st)
    if dopp_kav is not None:
        dopp_kav(S, st)
    time_step_00(S)
    imp_time_step(S)
    neut_time_step(S)
