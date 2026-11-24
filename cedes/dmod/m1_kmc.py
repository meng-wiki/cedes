"""DINA's KMC controller in Python: ``kav_contr`` around ``t15_2`` and its S-functions.

Same contract as the standalone workflow's ``KMCController`` on the v8 ``libdina.so``
of the reference run (``t15_2.c`` with the ``kmc_*`` additions, limiter kappa gain 5):
``get_voltages(state)`` takes the dict built from ``put_dina_signals`` and returns
the 12 coil voltages (V/turn). Inside, ``kav_contr`` (kav_contr.f) packs
``In1[15]``/``In2[123]``, runs ``t15_2_step`` (:mod:`cedes.dmod.kmc_t15_2`,
translated from the C) and returns ``to_DINA[38]``.

The S-functions read ``control_init_1.dat``, ``scr_data.dat`` and ``volt.dat``
from ``cedes/dmod/data/kmc`` with the C stdio semantics of the originals
(``fgets``/``fscanf``; ``scr_data`` values go through ``float``).
"""
from __future__ import annotations

import json
import math
import os
import re
from fractions import Fraction

import numpy as np

from cedes.dmod import kmc_cstep
from cedes.dmod import kmc_t15_2 as t15
from cedes.dmod import scenario_time

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kmc")
_FLOAT_RE = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)", re.I)
_INT_RE = re.compile(r"[+-]?\d+")


class CFile:
    """The parts of C stdio the S-functions use, on one file's text."""

    def __init__(self, text):
        self.s = text
        self.p = 0

    def eof(self):
        return self.p >= len(self.s)

    def fgets(self, n):
        if self.p >= len(self.s):
            return None
        end = self.s.find("\n", self.p)
        end = len(self.s) if end < 0 else end + 1
        end = min(end, self.p + n - 1)
        line = self.s[self.p:end]
        self.p = end
        return line

    def skip_ws(self):
        while self.p < len(self.s) and self.s[self.p] in " \t\n\r\v\f":
            self.p += 1

    def _scan(self, rx, conv):
        self.skip_ws()
        if self.p >= len(self.s):
            return None
        m = rx.match(self.s, self.p)
        if not m:
            return None
        self.p = m.end()
        return conv(m.group(0))

    def scan_double(self):
        return self._scan(_FLOAT_RE, float)

    def scan_float(self):
        return self._scan(_FLOAT_RE, to_float32)

    def scan_int(self):
        return self._scan(_INT_RE, int)


def to_float32(tok):
    """``strtof``: the float nearest the decimal (ties to even), as a double."""
    d = float(tok)
    if not math.isfinite(d):
        return float(np.float32(d))
    exact = Fraction(tok)
    f = np.float32(d)
    best = None
    for c in (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))):
        err = abs(Fraction(float(c)) - exact)
        if best is None or err < best[0] or (err == best[0] and int(np.float32(c).view(np.uint32)) % 2 == 0):
            best = (err, c)
    return float(best[1])


def sscanf_doubles(line, n):
    c = CFile(line)
    out = []
    for _ in range(n):
        v = c.scan_double()
        if v is None:
            break
        out.append(v)
    return out


class Struct:
    pass


class KavContr:
    """``kav_contr`` (kav_contr.f) with ``t15_2_initialize``/``t15_2_output`` and the 17 S-functions."""

    def __init__(self, data_dir=DATA):
        self.dir = data_dir
        z = np.load(os.path.join(data_dir, "t15_2_params.npz"))
        self.layout = json.loads(str(z["layout"]))
        self.P = Struct()
        for name, typ, n in self.layout["P"]:
            v = z[f"P.{name}"]
            if n == 0:
                setattr(self.P, name, float(v))
            else:
                setattr(self.P, name, np.array(v, dtype=np.float64, copy=True))
        with open(os.path.join(data_dir, "control_init_1.dat")) as fh:
            self.control_text = fh.read()
        self.i_en = 0
        self.f = None
        self.stop = [0]
        self.K = Struct()
        for name, v in t15.KMC_GLOBALS.items():
            setattr(self.K, name, list(v) if isinstance(v, list) else v)
        self._st = {"pf_lookup3.i_en": 0, "scen.kmax": 0, "read_volt.kl": 0, "control_data2.kl": 0,
                    "read_gaps.kl": [0] * 7, "read_gaps_term.k": [0] * 7, "tt_kavin2.kl": 0}

    def _alloc(self, which):
        s = Struct()
        for name, typ, n in self.layout[which]:
            zero = 0.0 if typ == "real_T" else 0
            if n == 0:
                setattr(s, name, zero)
            elif typ == "real_T":
                setattr(s, name, np.zeros(n, dtype=np.float64))
            else:
                setattr(s, name, [zero] * n)
        return s

    def initialize(self):
        self.B = self._alloc("B")
        self.DW = self._alloc("DW")
        self.U = self._alloc("U")
        self.Y = self._alloc("Y")
        K = self.K
        K.kmc_ipint, K.kmc_ipint_tprev, K.kmc_ipint_tlog, K.kmc_ipint_frozen = 0.0, -1.0, -1.0, 0
        K.kmc_ipint_log = None
        t15.init_states(self.B, self.DW, self.P)
        self._pf = {"t": [0.0] * 9997, "tpl": [0.0] * 9997, "pf": [[0.0] * 15 for _ in range(9997)],
                    "t_val": [0.0] * 9997, "tpl_val": [0.0] * 9997, "pf_val": [0.0] * 9997}
        self._volt = [[0.0] * 20 for _ in range(500)]
        self._cache = {}
        self._volt_calls = 0
        self._gaps = [[[0.0, 0.0] for _ in range(50)] for _ in range(7)]
        self._gaps_term = [[[0.0, 0.0] for _ in range(50)] for _ in range(7)]

    # ------------------------------------------------------------ t15_2_output
    def output(self, a_in):
        U = self.U
        U.In1[0:15] = [float(x) for x in a_in[0:15]]
        U.In2[0:123] = [float(x) for x in a_in[15:138]]
        self.f = CFile(self.control_text)
        kmc_cstep.step(self)
        self.f = None
        return list(self.Y.to_DINA[0:38])

    def __call__(self, c_input1, c_input2):
        """``kav_contr(c_input1, c_input2, c_output1, c_output2)``: returns ``c_output2[:38]``."""
        self.i_en += 1
        if self.i_en == 1:
            self.initialize()
        a_in = [0.0] * 200
        a_in[0:15] = [float(x) for x in c_input1[0:15]]
        a_in[15:138] = [float(x) for x in c_input2[0:123]]
        return self.output(a_in)

    # ------------------------------------------------------------ S-functions
    def _sfun(self, k):
        sf = t15.SFUNCTIONS[k]
        y0 = getattr(self.B, sf["output"])
        par = getattr(self.P, sf["param"]) if sf["param"] else None
        getattr(self, "_" + sf["function"])(y0, par)

    def _scen_read(self, i_en, npf):
        st, pf = self._st, self._pf
        t, tpl, pfa = pf["t"], pf["tpl"], pf["pf"]
        if i_en <= 1:
            with open(os.path.join(self.dir, "scr_data.dat")) as fh:
                f2 = CFile(fh.read())
            for _ in range(3):
                f2.fgets(1024)
            kmax = st["scen.kmax"]
            for i in range(1, 9997 + 1):
                if f2.eof():
                    break
                ss = f2.scan_float()
                if ss is None:
                    break
                kmax = i
                t[i] = ss
                tpl[i] = f2.scan_float()
                for j in range(1, npf + 1):
                    pfa[i][j] = f2.scan_float()
            kmax += 1
            i = kmax
            t[i] = 10000.0
            tpl[i] = tpl[i - 1]
            for j in range(1, npf + 1):
                pfa[i][j] = pfa[i - 1][j]
            t[0] = -1.0e-5
            tpl[0] = tpl[1]
            for j in range(1, npf + 1):
                pfa[0][j] = pfa[1][j]
            st["scen.kmax"] = kmax
        kmax = st["scen.kmax"]
        for i in range(0, kmax + 1):
            pf["t_val"][i] = t[i]
            pf["tpl_val"][i] = tpl[i]
            for j in range(1, npf + 1):
                pf["pf_val"][j + i * npf] = pfa[i][j]
        return kmax

    def _pf_lookup3(self, y0, n_pf):
        st = self._st
        npf = 11
        st["pf_lookup3.i_en"] += 1
        # From the second call on the output only re-copies the tables read at the first.
        out = self._cache.get("pf_lookup3")
        if out is not None:
            y0[0:len(out)] = out
            return
        n_max = self._scen_read(st["pf_lookup3.i_en"], npf)
        t_val, tpl_val, pf_val = self._pf["t_val"], self._pf["tpl_val"], self._pf["pf_val"]
        for i in range(n_max + 1, 1000):
            t_val[i] = t_val[i - 1] + 1.0
        k = 0
        for i in range(500):
            y0[k] = t_val[i]
            k += 1
            y0[k] = tpl_val[i]
            k += 1
            for j in range(1, npf + 1):
                y0[k] = pf_val[j + i * npf]
                k += 1
        if st["pf_lookup3.i_en"] >= 2:
            self._cache["pf_lookup3"] = list(y0[0:k])

    def _read_volt(self, y0, n_mc):
        st, y = self._st, self._volt
        out = self._cache.get("read_volt")
        if out is not None:
            y0[0:len(out)] = out
            return
        if st["read_volt.kl"] == 0:
            for j in range(500):
                y[j][0] = -1001.0
            N = int(n_mc)
            with open(os.path.join(self.dir, "volt.dat")) as fh:
                f = CFile(fh.read())
            f.fgets(255)
            i = 0
            while True:
                vals = []
                for _ in range(12):
                    v = f.scan_double()
                    if v is None:
                        break
                    vals.append(v)
                for kk, v in enumerate(vals):
                    y[i][kk] = v
                if len(vals) != N:
                    break
                i += 1
            for kk in range(N):
                for j in range(i, 500):
                    y[j][kk] = 0.0
            for j in range(i, 500):
                y[j][0] = y[j - 1][0] + 1.0
            st["read_volt.kl"] = 1
        for kk in range(20):
            for j in range(500):
                y0[kk + j * 20] = y[j][kk]
        if st["read_volt.kl"] == 1 and self._volt_calls >= 1:
            self._cache["read_volt"] = list(y0[0:10000])
        self._volt_calls += 1

    def _read_control_data2(self, y0, _par):
        st, f = self._st, self.f
        if st["control_data2.kl"] == 0:
            y = [0.0] * 17
            f.fgets(255)
            for i in range(0, 9):
                y[i] = f.scan_double()
            f.skip_ws()
            f.fgets(255)
            for i in range(9, 16):
                y[i] = f.scan_double()
            f.skip_ws()
            f.fgets(255)
            y[16] = f.scan_double()
            f.skip_ws()
            for i in range(16):
                y0[i] = y[i]
            y0[16] = y[16] * 1e-3
            st["control_data2.kl"] = 1

    def _table(self, y, N):
        for j in range(N, 50):
            y[j][0] = y[j - 1][0] + 1.0
            y[j][1] = y[j - 1][1]

    def _read_gaps(self, y0, n_gaps):
        f, kl = self.f, self._st["read_gaps.kl"]
        g = int(n_gaps)
        if not 0 <= g <= 6 or kl[g]:
            return
        y = self._gaps[g]
        f.fgets(255)
        if g == 0:
            N = f.scan_int()
            f.skip_ws()
            f.fgets(255)
            for i in range(N):
                y[i][0] = f.scan_double()
                y[i][1] = f.scan_double()
        else:
            if g == 1:
                f.fgets(255)
            N = f.scan_int()
            f.skip_ws()
            f.fgets(255)
            for i in range(N):
                v = sscanf_doubles(f.fgets(255) or "", 2)
                for kk, x in enumerate(v):
                    y[i][kk] = x
        self._table(y, N)
        for kk in range(2):
            for j in range(50):
                y0[kk + j * 2] = y[j][kk]
        kl[g] = 1

    def _read_gaps_term(self, y0, n_gaps):
        f, kl = self.f, self._st["read_gaps_term.k"]
        g = int(n_gaps)
        if not 1 <= g <= 6 or kl[g]:
            return
        y = self._gaps_term[g]
        f.fgets(255)
        N = f.scan_int()
        f.skip_ws()
        f.fgets(255)
        for i in range(N):
            v = sscanf_doubles(f.fgets(255) or "", 2)
            for kk, x in enumerate(v):
                y[i][kk] = x
        if g == 6:
            f.scan_int()
            f.skip_ws()
        self._table(y, N)
        for kk in range(2):
            for j in range(50):
                y0[kk + j * 2] = y[j][kk]
        kl[g] = 1

    def _read_tt_kavin2(self, y0, _par):
        st, f = self._st, self.f
        if st["tt_kavin2.kl"]:
            return
        y = [0.0] * 43
        f.fgets(255)
        y[0] = f.scan_double()
        f.skip_ws()
        y[0] = y[0] * 1e-3
        f.skip_ws()
        f.fgets(255)
        for i in range(1, 4):
            y[i] = f.scan_double()
        f.skip_ws()
        f.fgets(255)
        b = f.fgets(255) or ""
        v = sscanf_doubles(b, 2)
        y[4:4 + len(v)] = v
        y0[0] = y[0]
        y0[1] = y[2]
        y0[2] = y[3]
        y0[3] = y[1]
        y0[4] = y[4]
        y0[5] = y[5]
        f.fgets(255)
        for i in range(0, 14):
            y[i] = f.scan_double()
        f.skip_ws()
        f.fgets(255)
        for i in range(14, 26):
            y[i] = f.scan_double()
        f.skip_ws()
        for i in range(6, 32):
            y0[i] = y[i - 6]
        f.fgets(255)
        for i in range(26, 38):
            y[i] = f.scan_double()
        f.fgets(255)
        for i in range(32, 44):
            y0[i] = y[i - 6]
        st["tt_kavin2.kl"] = 1


class KMCController:
    """The standalone workflow's ``KMCController`` (controller.py) on :class:`KavContr`.

    Same input packing, circuit mapping, X-point flag, NaN guard and +-``v_max``
    clip; ``kav_contr`` is the Python port instead of ``libdina.base.so``.
    """

    NCIRC = list(range(1, 13))
    DIRCIRC = [1] * 12
    VMULT = [1.0] * 12
    NPFA = 12
    NPF_KMC = 15
    TPL_DIR = +1.0
    V_MAX_DEFAULT = 100.0
    # reference run (d15ma_flattop660_vsg025_zhold_vs1_ipint): "限幅器 κ 增益=5.0"
    LIM_KAPPA_GAIN = 5.0
    GAP_SIGN = (1.0, 1.0)
    XPT_WALL_TOL_M = 0.005
    XPT_CONFIRM_CALLS = 5

    def __init__(self, wall_r_m, wall_z_m, num_pf_coils=12, v_max=None, data_dir=DATA):
        self.num_pf_coils = num_pf_coils
        self.v_max = self.V_MAX_DEFAULT if v_max is None else v_max
        self.kav = KavContr(data_dir)
        self.kav.K.kmc_lim_kappa_gain = float(self.LIM_KAPPA_GAIN)
        xw, yw = np.asarray(wall_r_m, float), np.asarray(wall_z_m, float)
        self._wall = (np.r_[xw, xw[0]], np.r_[yw, yw[0]])
        self._xpt_count = 0
        self.xpt_in_vessel = False
        self.xpt_switch_time_ms = None
        self._call_count = 0

    def _dist_to_wall(self, r, z):
        xw, yw = self._wall
        a = np.c_[xw[:-1], yw[:-1]]
        ab = np.c_[xw[1:], yw[1:]] - a
        p = np.array([r, z])
        t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        return float(np.sqrt(((a + t[:, None] * ab - p) ** 2).sum(1)).min())

    def _update_xpoint_flag(self, rsep_m, zsep_cm, z_cur_m, time_ms):
        if self.xpt_in_vessel:
            return
        zsep_m = zsep_cm / 100.0
        lower_x = zsep_m < z_cur_m and self._dist_to_wall(rsep_m, zsep_m) > self.XPT_WALL_TOL_M
        self._xpt_count = self._xpt_count + 1 if lower_x else 0
        if self._xpt_count >= self.XPT_CONFIRM_CALLS:
            self.xpt_in_vessel = True
            self.xpt_switch_time_ms = time_ms

    def inputs(self, cs):
        input_1 = np.zeros(15)
        input_1[0] = cs.get("z_cur_m", 0.0)
        input_1[1] = cs.get("zmag_m", 0.0)
        input_1[2] = cs.get("elong", 1.0)
        input_1[3] = self.TPL_DIR * cs.get("ip_A", 0.0)
        input_1[4] = float(cs.get("klim", 0))
        input_1[5] = cs.get("xleft_m", 0.0)
        input_1[6] = cs.get("xright_m", 0.0)
        input_1[7] = cs.get("rsep_m", 0.0)
        input_1[8] = cs.get("time_ms", 0.0)
        input_1[9] = cs.get("zsep", 0.0)
        input_1[10] = float(self.NPF_KMC)
        input_1[11] = 6.0
        input_1[12] = 1.0
        input_1[13] = float(cs.get("ncam", 102))
        self._update_xpoint_flag(input_1[7], input_1[9], input_1[0], input_1[8])
        input_1[14] = 1.0 if self.xpt_in_vessel else 0.0
        gaps = cs.get("gaps_m", np.zeros(6))
        pf = cs.get("pf_currents_A", np.zeros(self.NPFA))
        n_gaps = min(len(gaps), 6)
        pf_circuit = np.zeros(self.NPF_KMC)
        for i in range(min(self.NPFA, len(pf))):
            pf_circuit[self.NCIRC[i] - 1] += self.TPL_DIR * self.DIRCIRC[i] * pf[i]
        input_2 = np.zeros(200)
        kk = 0
        for i in range(n_gaps):
            input_2[kk] = gaps[i] * (self.GAP_SIGN[i] if i < 2 else 1.0)
            kk += 1
        for i in range(self.NPF_KMC):
            input_2[kk] = pf_circuit[i]
            kk += 1
        return input_1, input_2

    def _apply_extension(self, time_ms):
        """After 47.192 s on a scheduled burnout, raise vertical and gap authority.

        At and before 47.192 s the gains and the 100 V clip stay at the
        reference values. ``extension_gains`` documents the schedule.
        """
        if not scenario_time.burn_scheduled():
            return
        vs, z, gap, vmax = scenario_time.extension_gains(float(time_ms) * 1.0e-3)
        self.kav.K.kmc_div_vs_gain = vs
        self.kav.K.kmc_vs3_z_gain = z
        self.kav.K.kmc_gap_shape_gain = gap
        self.v_max = vmax

    def get_voltages(self, current_state, target_state=None):
        self._apply_extension(current_state.get("time_ms", 0.0))
        input_1, input_2 = self.inputs(current_state)
        c1 = np.zeros(200)
        c2 = np.zeros(200)
        c1[:15] = input_1
        c2[:200] = input_2[:200]
        out = self.kav(c1, c2)
        output_2 = np.asarray(out[:38], dtype=np.float64)
        vchopper = np.zeros(self.num_pf_coils)
        for i in range(min(self.NPFA, self.num_pf_coils)):
            vchopper[i] = self.TPL_DIR * self.VMULT[i] * output_2[self.NCIRC[i] - 1]
        self._call_count += 1
        if np.any(np.isnan(vchopper)) or np.any(np.isinf(vchopper)):
            vchopper[:] = 0.0
        if self.v_max > 0:
            vchopper = np.clip(vchopper, -self.v_max, self.v_max)
        gaps = current_state.get("gaps_m")
        g1 = float(gaps[0]) if gaps is not None and len(gaps) else 0.0
        vchopper = scenario_time.shape_voltage_trim(
            float(current_state.get("time_ms", 0.0)) * 1.0e-3,
            float(current_state.get("elong", scenario_time.ELONG_REF_FLAT)),
            g1, vchopper)
        self._last_output2 = output_2
        return vchopper
