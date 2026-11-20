"""Read a DINA ITER scenario directory (15MA_40ka and the same layout).

Numbers stay in the file's own units until :meth:`DinaScenario.si`. Coil
currents in ``scr_data.dat`` are MA·turns, plasma current is MA, ``volt.dat``
time is milliseconds and the voltage is volts per turn. Gap files and the
density and heating tables use seconds. Impurity files use milliseconds.
Nothing here is copied into the CEDES tree; the caller passes the DINA path.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_FLOAT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?")


def _floats(text: str) -> list[float]:
    return [float(m.group(0).replace("D", "E").replace("d", "e")) for m in _FLOAT.finditer(text)]


def read_numeric_rows(path: Path) -> list[list[float]]:
    """Every line whose tokens are all real numbers. Headers and '!' comments drop out."""
    rows = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("!")[0]
        if not line.strip():
            continue
        toks = line.split()
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            continue
    return rows


def _interp(t, y, tq: float) -> float:
    return float(np.interp(tq, np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)))


def _xml_floats(root, tag: str) -> dict[str, float]:
    out = {}
    for el in root.iter(tag):
        for child in list(el):
            text = (child.text or "").strip()
            nums = _floats(text)
            if len(nums) == 1 and list(child):
                continue
            if len(nums) == 1:
                out[child.tag] = nums[0]
    # also direct children of root
    for child in list(root):
        text = (child.text or "").strip()
        nums = _floats(text)
        if len(nums) == 1 and not list(child):
            out.setdefault(child.tag, nums[0])
    return out


@dataclass
class Waveform:
    t: np.ndarray
    y: np.ndarray

    def at(self, t: float) -> float:
        if self.t.size == 0:
            return float("nan")
        return _interp(self.t, self.y, t)


@dataclass
class DinaScenario:
    root: Path
    codeparam: dict
    kmc: dict
    wf: dict
    t_scr: np.ndarray
    ip_ma: np.ndarray
    i_coils_ma_turns: np.ndarray
    t_volt_ms: np.ndarray
    v_per_turn: np.ndarray
    turns: np.ndarray
    t_pfres: np.ndarray
    pfres: np.ndarray
    v_max: np.ndarray
    i_max_kA: np.ndarray
    c_cur_max: float
    tu_s: float
    bt0_T: float
    key_t11: int
    bohm_gbohm: int
    transp_ext: tuple[int, int, int]
    tt_kavin_s: float
    tt_rampup_s: float
    ip_div_A: float
    ref_ramp_s: float
    tcont2_s: float
    dtcont2_s: float
    max_vs_lim: float
    c_a_tpl1: float
    t_tran2d_s: float
    ics1_eob_A: float
    time_stop_s: float
    z_imp4: int = 10
    waveforms: dict[str, Waveform] = field(default_factory=dict)
    gamma: dict[str, Waveform] = field(default_factory=dict)
    gap_points_m: np.ndarray | None = None
    codeparam_gaps_m: np.ndarray | None = None
    names: tuple[str, ...] = (
        "CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6",
    )

    def at(self, name: str, t_s: float) -> float:
        w = self.waveforms[name]
        return w.at(t_s)

    def coils_Aturns(self, t_s: float) -> np.ndarray:
        """Eleven poloidal circuits, ampere-turns."""
        return np.array([_interp(self.t_scr, self.i_coils_ma_turns[:, k], t_s) for k in range(11)]) * 1.0e6

    def ip_A(self, t_s: float) -> float:
        """Reference plasma current from ``scr_data.dat``, amperes, positive."""
        return _interp(self.t_scr, self.ip_ma, t_s) * 1.0e6

    def voltage_per_turn(self, t_s: float) -> np.ndarray:
        t_ms = float(t_s) * 1.0e3
        return np.array([_interp(self.t_volt_ms, self.v_per_turn[:, k], t_ms) for k in range(self.v_per_turn.shape[1])])

    def pfres_ohm(self, t_s: float) -> np.ndarray:
        """Interpolated ``pfres.dat`` row, ohms. Column 12 is VS3.

        The file is already the single-turn resistance of the ampere-turn
        circuit. ``shape_pfres`` does not divide it by the turn count.
        """
        n = self.pfres.shape[1]
        return np.array([_interp(self.t_pfres, self.pfres[:, k], t_s) for k in range(n)])

    def pfres_hold_ohm(self, t_s: float) -> np.ndarray:
        """``pfres.dat`` row held from the last node at or before ``t_s``.

        ``shape_pfres`` replaces the whole row when the step lands on a node
        and then leaves it unchanged. Neighbouring nodes such as 3.000 s and
        3.002 s are a step. The numbers are single-turn ohms.
        """
        t = np.asarray(self.t_pfres, dtype=np.float64)
        idx = int(np.searchsorted(t, float(t_s), side="right") - 1)
        idx = min(max(idx, 0), max(t.size - 1, 0))
        return np.asarray(self.pfres[idx], dtype=np.float64).copy()

    def gamma_at(self, name: str, t_ms: float) -> float:
        return self.gamma[name].at(t_ms)


def _wave_from_rows(rows: list[list[float]], t_scale: float = 1.0) -> dict[str, Waveform] | tuple:
    """First column is time. Later columns are one waveform each. ``t_scale`` converts the file time to seconds."""
    if not rows:
        return {}
    data = [r for r in rows if len(r) >= 2]
    if not data:
        return {}
    # Some files have a count row of one number AND a data row. Already filtered.
    # g files: first numeric row may be just the count (1 number) which we dropped.
    a = np.asarray(data, dtype=np.float64)
    t = a[:, 0] * t_scale
    return t, a[:, 1:]


def _as_waves(path: Path, t_scale: float, names: tuple[str, ...] | None = None) -> dict[str, Waveform]:
    rows = read_numeric_rows(path)
    parsed = _wave_from_rows(rows, t_scale)
    if not parsed:
        return {}
    t, y = parsed
    out = {}
    for k in range(y.shape[1]):
        name = names[k] if names and k < len(names) else f"c{k}"
        out[name] = Waveform(t=t, y=y[:, k])
    if y.shape[1] == 1 and names is None:
        out["y"] = out.pop("c0")
    return out


def _gaps_xml(path: Path) -> np.ndarray | None:
    root = ET.parse(path).getroot()
    r = z = None
    for el in root.iter("gaps_r"):
        r = _floats(el.text or "")
    for el in root.iter("gaps_z"):
        z = _floats(el.text or "")
    if not r or not z:
        return None
    return np.column_stack([r, z])


def _read_for002_kav(path: Path) -> tuple[float, float, int, float]:
    """First numeric row of ``for002_kav``: tay (ms), R0 (cm), key_t11, Bt (kG)."""
    rows = read_numeric_rows(path)
    if not rows or len(rows[0]) < 4:
        raise ValueError(f"for002_kav needs four numbers on the first numeric row: {path}")
    tay_ms, rs0_cm, key_t11, bt0_kG = rows[0][:4]
    return float(tay_ms), float(rs0_cm), int(key_t11), float(bt0_kG)


_GAMMA_Z_FIXED = {
    "gamma_z": 4,
    "gamma_z1": 4,
    "gamma_z2": 74,
    "gamma_z3": 18,
}


def _gamma_z_charge(path: Path) -> int:
    """Second line of ``gamma_z*.dat``: point count, then nuclear charge.

    Same record as ``params_dat.f`` ``read (49,*) n_t, nz_imp``.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path}: second line needs a point count and a charge")
    nums = _floats(lines[1])
    if len(nums) < 2:
        raise ValueError(f"{path}: second line needs a point count and a charge")
    return int(round(nums[1]))


def _param(code: dict, kmc: dict, name: str):
    """``codeparam_dina.xml`` first, then ``codeparam_kmc.xml``. No default."""
    if name in code:
        return code[name]
    if name in kmc:
        return kmc[name]
    raise KeyError(name)


def _ics1_eob_kA(path: Path) -> float:
    """Kilampere value on the row after the ``Ics1_eob`` header in ``tt_kavin2.dat``."""
    want = False
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        body = raw.split("!")[0]
        if "Ics1_eob" in body:
            want = True
            continue
        if not want or not body.strip():
            continue
        try:
            return float(body.split()[0])
        except ValueError:
            continue
    raise ValueError(f"Ics1_eob row missing in {path}")


def _scenario_controls(root: Path, code: dict, kmc: dict) -> dict:
    """Scalars that used to be the 15MA literals, read from this scenario."""
    dat = root / "dat"
    _tay, _rs0, key_t11, bt0_kG = _read_for002_kav(dat / "for002_kav")
    key_xml = int(_param(code, kmc, "key_t11"))
    if key_xml != key_t11:
        raise ValueError(f"key_t11 xml {key_xml} != for002_kav {key_t11}")
    bohm_xml = int(_param(code, kmc, "bohm_gbohm"))
    bohm_file = int(read_numeric_rows(dat / "bohm_gbohm.dat")[0][0])
    if bohm_file != bohm_xml:
        raise ValueError(f"bohm_gbohm dat {bohm_file} != xml {bohm_xml}")
    ext_xml = (
        int(_param(code, kmc, "ener_ext")),
        int(_param(code, kmc, "dens_ext")),
        int(_param(code, kmc, "ajb_ext")),
    )
    ext_row = read_numeric_rows(dat / "transp_ext.dat")[0]
    ext_file = (int(ext_row[0]), int(ext_row[1]), int(ext_row[2]))
    if ext_file != ext_xml:
        raise ValueError(f"transp_ext dat {ext_file} != xml {ext_xml}")
    ics1_eob_A = abs(float(_param(code, kmc, "Ics1_eob")))
    ics1_kA = _ics1_eob_kA(dat / "tt_kavin2.dat")
    if abs(abs(ics1_kA) * 1.0e3 - ics1_eob_A) > 1.0e-6:
        raise ValueError(f"Ics1_eob xml {ics1_eob_A} A != tt_kavin2 {ics1_kA} kA")
    return {
        "bt0_T": abs(float(bt0_kG)) / 10.0,
        "key_t11": key_t11,
        "bohm_gbohm": bohm_xml,
        "transp_ext": ext_xml,
        "tt_kavin_s": float(_param(code, kmc, "tt_kavin")),
        "tt_rampup_s": float(_param(code, kmc, "tt_rampup")),
        "ip_div_A": abs(float(_param(code, kmc, "Ip_div"))),
        "ref_ramp_s": float(_param(code, kmc, "ref_ramp")),
        "tcont2_s": float(_param(code, kmc, "tcont2")),
        "dtcont2_s": float(_param(code, kmc, "dtcont2")),
        "max_vs_lim": float(_param(code, kmc, "max_VS_lim")),
        "c_a_tpl1": float(_param(code, kmc, "c_a_tpl1")),
        "t_tran2d_s": float(_param(code, kmc, "t_tran2D")),
        "ics1_eob_A": ics1_eob_A,
        "time_stop_s": float(_param(code, kmc, "time_stop")),
    }


def _param_map(path: Path) -> dict:
    root = ET.parse(path).getroot()
    out = {}
    for child in root.iter():
        if list(child):
            continue
        nums = _floats(child.text or "")
        if len(nums) == 1:
            out[child.tag] = nums[0]
        elif len(nums) > 1:
            out[child.tag] = nums
    return out


def load_scenario(root: str | Path) -> DinaScenario:
    root = Path(root)
    dat = root / "dat"
    code = _param_map(root / "codeparam_dina.xml")
    kmc = _param_map(root / "codeparam_kmc.xml") if (root / "codeparam_kmc.xml").is_file() else {}
    wf = _param_map(root / "wfconfig.xml") if (root / "wfconfig.xml").is_file() else {}

    scr = np.asarray([r for r in read_numeric_rows(dat / "scr_data.dat") if len(r) >= 13], dtype=np.float64)
    volt_rows = [r[:12] for r in read_numeric_rows(dat / "volt.dat") if len(r) >= 12]
    volt = np.asarray(volt_rows, dtype=np.float64)
    turns_rows = [r for r in read_numeric_rows(dat / "turn.dat") if len(r) >= 12]
    turns = np.asarray(turns_rows[0][:12], dtype=np.float64)
    pf_rows = [r for r in read_numeric_rows(dat / "pfres.dat") if len(r) >= 13]
    pf = np.asarray(pf_rows, dtype=np.float64)

    ctrl = read_numeric_rows(dat / "control_data.dat")
    # Two data rows: voltages (13 limits + Tu) and currents (c_cur_max + 11 limits).
    vrow = next(r for r in ctrl if len(r) >= 14)
    irow = next(r for r in ctrl if len(r) >= 12 and r is not vrow and abs(r[0] - vrow[0]) > 1.0)

    waves: dict[str, Waveform] = {}
    for name, scale in (
        ("n_d", 1.0), ("dens", 1.0), ("emo_e", 1.0), ("ech", 1.0),
        ("g1", 1.0), ("g2", 1.0), ("g3", 1.0), ("g4", 1.0), ("g5", 1.0), ("g6", 1.0),
        ("elong", 1.0),
    ):
        fname = {"emo_e": "emo.dat", "elong": "elong_ref.dat"}.get(name, f"{name}.dat")
        path = dat / fname
        if not path.is_file():
            continue
        got = _as_waves(path, scale)
        if name == "emo_e" and got:
            # columns: electron MW, ion MW
            keys = list(got)
            waves["p_e_mw"] = got[keys[0]]
            if len(keys) > 1:
                waves["p_i_mw"] = got[keys[1]]
        elif got:
            waves[name] = next(iter(got.values())) if name != "emo_e" else next(iter(got.values()))

    gamma = {}
    z_imp4 = 10
    for name in ("gamma_z", "gamma_z1", "gamma_z2", "gamma_z3", "gamma_z4"):
        path = dat / f"{name}.dat"
        if path.is_file():
            charge = _gamma_z_charge(path)
            if name == "gamma_z4":
                z_imp4 = charge
            else:
                expect = _GAMMA_Z_FIXED[name]
                if charge != expect:
                    raise ValueError(f"{path}: charge {charge} is not the fixed value {expect}")
            got = _as_waves(path, t_scale=1.0)  # file time stays in ms; caller passes ms
            if got:
                # _as_waves multiplied nothing; time column is already ms
                gamma[name] = next(iter(got.values()))

    gap_pts = None
    gp = dat / "gaps_data_ramp"
    if gp.is_file():
        rows = read_numeric_rows(gp)
        # two long rows: R then Z, in centimetres
        long = [r for r in rows if len(r) >= 4]
        if len(long) >= 2:
            gap_pts = np.column_stack([long[0], long[1]]) * 1.0e-2

    term = {}
    for name in ("g1_term", "g2_term", "g3_term", "g4_term", "g5_term", "g6_term"):
        path = dat / f"{name}.dat"
        if path.is_file():
            got = _as_waves(path, 1.0)
            if got:
                term[name] = next(iter(got.values()))
    waves.update(term)

    init_path = dat / "init.dat"
    init = {}
    if init_path.is_file():
        for line in init_path.read_text().splitlines():
            nums = _floats(line)
            if nums:
                init.setdefault("values", []).append(nums[0])
    code["init_values"] = init.get("values", [])
    if "n_d" not in waves or not any(abs(float(t) - 1.1) <= 1.0e-9 for t in waves["n_d"].t):
        raise ValueError(f"n_d.dat has no 1.1 s node: {dat / 'n_d.dat'}")
    controls = _scenario_controls(root, code, kmc)

    return DinaScenario(
        root=root,
        codeparam=code,
        kmc=kmc,
        wf=wf,
        t_scr=scr[:, 0],
        ip_ma=scr[:, 1],
        i_coils_ma_turns=scr[:, 2:13],
        t_volt_ms=volt[:, 0],
        v_per_turn=volt[:, 1:12],
        turns=turns,
        t_pfres=pf[:, 0],
        pfres=pf[:, 1:13],
        v_max=np.asarray(vrow[:13], dtype=np.float64),
        i_max_kA=np.asarray(irow[1:12], dtype=np.float64),
        c_cur_max=float(irow[0]),
        tu_s=float(vrow[13]) if len(vrow) > 13 else float(kmc.get("Tu", 0.04)),
        bt0_T=controls["bt0_T"],
        key_t11=controls["key_t11"],
        bohm_gbohm=controls["bohm_gbohm"],
        transp_ext=controls["transp_ext"],
        tt_kavin_s=controls["tt_kavin_s"],
        tt_rampup_s=controls["tt_rampup_s"],
        ip_div_A=controls["ip_div_A"],
        ref_ramp_s=controls["ref_ramp_s"],
        tcont2_s=controls["tcont2_s"],
        dtcont2_s=controls["dtcont2_s"],
        max_vs_lim=controls["max_vs_lim"],
        c_a_tpl1=controls["c_a_tpl1"],
        t_tran2d_s=controls["t_tran2d_s"],
        ics1_eob_A=controls["ics1_eob_A"],
        time_stop_s=controls["time_stop_s"],
        z_imp4=z_imp4,
        waveforms=waves,
        gamma=gamma,
        gap_points_m=gap_pts,
        codeparam_gaps_m=_gaps_xml(root / "codeparam_dina.xml"),
    )
