"""15 s closed loop on cedes-iter, same stop as tools/dmod_run.py.

Ip relative error above 0.5 against the DINA reference ends the run.
q_ech is the breakdown ECRH power ech_calc writes, in MW.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
import traceback

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
# ITER 15MA 平顶续跑（75→80 s）必须用「CS1 在 300 s 燃尽」的设定；
# 默认填 300，避免漏设环境变量时走 47.192 s 的参考燃尽、产出错误剖面。
os.environ.setdefault("CEDES_CS1_BURN_START_S", "300")

import numpy as np

from cedes.config import Config
from cedes.dmod import m9_driver as m9
from cedes.dmod import m10_equil2 as m10
from cedes.dmod import m7_ec_cd as m7ec
from cedes.dmod import m7_nbi as m7n
from cedes.dmod import m7_pellet as m7p
from cedes.dmod import scenario_time
import dmod_run as D

DEFAULT_YAML = os.path.join(TREE, "configs", "iter_15MA_40ka_kmc.yaml")


def deposition_yaml():
    """The yaml this process reads. ``CEDES_DEPOSITION_YAML`` overrides the default."""
    override = os.environ.get("CEDES_DEPOSITION_YAML", "").strip()
    return override if override else DEFAULT_YAML
COILS_12 = (
    "CS3U", "CS2U", "CS1", "CS2L", "CS3L", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6", "VS3",
)
RHO_TE = np.linspace(0.0, 1.0, 100)


def on_rho(S, arr):
    """Transport-grid array (nodes ``ge3.a``, 0 axis → 1 edge) → RHO_TE (100 radii).

    Monotonize ``ge3.a``, extend to [0, 1], then ``np.interp``. Generic form of
    ``te_on_rho``, shared by the W137 per-second profile archive.
    """
    n = int(S.n_m.n)
    a = np.asarray(S.ge3.a[:n], dtype=np.float64)
    v = np.asarray(arr[:n], dtype=np.float64)
    keep = [0]
    for i in range(1, n):
        if a[i] > a[keep[-1]]:
            keep.append(i)
    if len(keep) < 2:
        return np.full(RHO_TE.shape, float(v[0]))
    aa = a[keep]
    vv = v[keep]
    if aa[0] > 0.0:
        aa = np.concatenate(([0.0], aa))
        vv = np.concatenate(([vv[0]], vv))
    if aa[-1] < 1.0:
        aa = np.concatenate((aa, [1.0]))
        vv = np.concatenate((vv, [vv[-1]]))
    return np.interp(RHO_TE, aa, vv)


def te_on_rho(S):
    """Te (eV) at 100 normalized radii, including rho = 0 and rho = 1."""
    return on_rho(S, S.en2.te0)


# W137：75→85s 逐秒全剖面存档（Ti/Te/ne + 各源项 P(ρ) + 电流驱动 j_cd(ρ)）。
# 源项/电流驱动逐通道只有 DINA 侧 S 数组可读（stage.py 的 SourceSet 是合并后
# P_e/P_i、CurrentHandoff.j_ni 也是 j_ec+j_nb 合并），故存档在此读 S，不在 stage.py。
_POW_SI = 1600.0   # "MW/cm³×PNOR" → W/m³（stage._POW_SI 同源，spec §0.1）


def new_profile_acc():
    """Empty per-second profile accumulator (serialised to profiles_75_85.json)."""
    return {
        "rho": [float(x) for x in RHO_TE],
        "time_s": [],
        "ti_eV": [],
        "te_eV": [],
        "ne_1e19": [],
        "source_Wm3": {
            "ohm": [], "ech": [], "nbi": [], "alpha": [],
            "exch": [], "brems": [], "cyclo": [],
        },
        "jcd_raw": {"bootstrap": [], "eccd": [], "nbcd": []},
        "jcd_kA": {"bootstrap": [], "eccd": [], "nbcd": []},
    }


def record_profiles(S, t_s, acc):
    """Append one per-second snapshot of Ti/Te/ne + source P(ρ) + j_cd(ρ).

    t_s is time in seconds. Source densities are stored in W/m³ (raw ×1600);
    current drive is stored both raw (DINA ``aj`` convention, on ρ) and as its
    kA integral ``Σ aj·spo·ha`` (spec §0.1, i=1..n-1).
    """
    n = int(S.n_m.n)
    te = np.asarray(S.en2.te0[:n], dtype=np.float64)
    ti = np.asarray(S.en2.tq0[:n], dtype=np.float64)
    pne = np.asarray(S.en1.pne[:n], dtype=np.float64)
    del_raw = np.asarray(S.en26["del"][:n], dtype=np.float64)
    s = slice(1, n)
    spo = np.asarray(S.mid2.spo[:n], dtype=np.float64)
    ha = np.asarray(S.ge3.ha[:n], dtype=np.float64)

    acc["time_s"].append(float(t_s))
    acc["ti_eV"].append(on_rho(S, ti).tolist())
    acc["te_eV"].append(on_rho(S, te).tolist())
    acc["ne_1e19"].append(on_rho(S, pne).tolist())

    src = {
        "ohm": np.asarray(S.en16.qdh[:n], np.float64),
        "ech": np.asarray(S.c_ech4.sb_ech2[:n], np.float64),
        "nbi": np.asarray(S.en16.qpe[:n], np.float64)
               + np.asarray(S.en16.qpq[:n], np.float64),
        "alpha": np.asarray(S.en17.qae[:n], np.float64)
                 + np.asarray(S.en17.qaq[:n], np.float64),
        "exch": del_raw * (te - ti),
        "brems": np.asarray(S.en16.qtor[:n], np.float64),
        "cyclo": np.asarray(S.en21.qce[:n], np.float64),
    }
    for key, arr in src.items():
        acc["source_Wm3"][key].append((on_rho(S, arr) * _POW_SI).tolist())

    jcd = {
        "bootstrap": S.dfm8.ajb,
        "eccd": S.c_ech4.aj0_ech2,
        "nbcd": S.c_ener12.aj_cd,
    }
    for key, arr in jcd.items():
        acc["jcd_raw"][key].append(on_rho(S, arr).tolist())
        raw = np.asarray(arr[:n], dtype=np.float64)
        acc["jcd_kA"][key].append(float(np.sum(raw[s] * spo[s] * ha[s])))


def write_profiles_json(acc, out_dir):
    """Flush the per-second profile accumulator to ``profiles_75_85.json``."""
    path = os.path.join(out_dir, "profiles_75_85.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(acc, fh)
    os.replace(tmp, path)
    return path


def load_deposition(path):
    """The three electron-deposition keys. Missing power keeps the emo.dat table."""
    cfg = Config.load(path)
    center = cfg.get("electron_deposition_center", default=0.0)
    radius = cfg.get("electron_deposition_radius", default=0.33333)
    power = cfg.get("electron_deposition_power_MW", default=None)
    applied = m10.set_electron_deposition(
        0.0 if center is None else center,
        0.33333 if radius is None else radius,
        power,
    )
    return {
        "yaml": os.path.abspath(path),
        "electron_deposition_center": applied[0],
        "electron_deposition_radius": applied[1],
        "electron_deposition_power_MW": applied[2],
        "band": [applied[3][0], applied[3][1]],
    }


def load_ec_cd(path):
    """The ``heating.ech`` ECCD section. A missing/disabled section keeps ``eff_cd = 0``."""
    cfg = Config.load(path)
    ec_cd = cfg.get("heating", "ech", "ec_cd", default={}) or {}
    params = cfg.get("heating", "ech", "params", default={}) or {}
    return {
        "yaml": os.path.abspath(path),
        "ec_cd_enabled": bool(ec_cd.get("enabled", False)),
        "ec_cd": ec_cd,
        "ech_params": params,
    }


def load_fueling(path):
    """The ``fueling`` section. Missing/disabled pellet keeps ``pellet.on = False``."""
    cfg = Config.load(path)
    gas = cfg.get("fueling", "gas", default={}) or {}
    pellet = cfg.get("fueling", "pellet", default={}) or {}
    return {
        "yaml": os.path.abspath(path),
        "gas": gas,
        "pellet": pellet,
        "pellet_enabled": bool(pellet.get("enabled", False)),
    }


def load_nbi(path):
    """The ``heating.nbi`` section. Missing/disabled keeps ``nbi.on = False``."""
    cfg = Config.load(path)
    nbi = cfg.get("heating", "nbi", default={}) or {}
    return {
        "yaml": os.path.abspath(path),
        "nbi": nbi,
        "nbi_enabled": bool(nbi.get("enabled", False)),
    }


def save_checkpoint(path, S, hist, ctrl_hist, st, timer, last):
    blob = {
        "S": S, "hist": hist, "ctrl_hist": ctrl_hist, "ves3": st["ves3"],
        "memo": dict(st.memo), "last": last,
        "timer_t": dict(timer.t), "timer_n": dict(timer.n),
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(blob, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def resume_checkpoint(path):
    """Load a checkpoint and rebuild the controller by replaying its inputs."""
    with open(path, "rb") as fh:
        ck = pickle.load(fh)
    st = D.init_static()
    st["ves3"] = ck["ves3"]
    st.memo.update(ck["memo"])
    timer = m9.Timer()
    timer.t, timer.n = dict(ck.get("timer_t", {})), dict(ck.get("timer_n", {}))
    R = m9.registry(st, timer)
    ctrl = D.make_controller(ck["S"])
    for h in ck["ctrl_hist"]:
        ctrl.get_voltages(h, {})
    return ck, st, timer, R, ctrl


def write_voltages(path, rows):
    n = len(rows[0][2])
    names = list(COILS_12) if n == len(COILS_12) else [f"v{i + 1}" for i in range(n)]
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("time_s,time_end_s," + ",".join(names) + "\n")
        for t0, t1, v in rows:
            vals = ",".join(f"{float(x):.8g}" for x in v)
            fh.write(f"{t0 / 1000.0:.3f},{t1 / 1000.0:.3f},{vals}\n")
    os.replace(tmp, path)


def ech_table(S):
    n = int(S.c_ech_c2.n_t_c2)
    t = np.asarray(S.c_ech_c2.t_t_c2[:n], dtype=np.float64)
    p = np.asarray(S.c_ech_c2.udd_sol_t_c2[:n], dtype=np.float64)
    return [{"t_s": float(a), "power_mw": float(b)} for a, b in zip(t, p)]


PNOR = 6.25e8


def _vol_mw(q, vi, ha, pi):
    """Volume integral of a DINA power density, in MW. Same weights as ``DOPP``."""
    s = 0.0
    n = vi.shape[0]
    for i in range(1, n):
        s += float(q[i]) * 2.0 * pi * float(vi[i]) * float(ha[i])
    return s / PNOR


def source_powers(S, one_d):
    """Heating power each active energy-equation source delivers to the plasma, MW.

    Losses are negative. Exchange is the power transferred from electrons to
    ions (positive when Te > Ti); its net to the plasma is zero.
    The 1-D ``ENERGY`` path does not deposit ``ech.dat``. That power is the
    0-D ``q_ech`` term, and only while ``tt <= tt_kavin``.
    """
    z = 0.0
    out = {
        "P_ohm_MW": z, "P_ecrh_MW": z, "P_emo_MW": z, "P_line_MW": z,
        "P_brem_MW": z, "P_cyclo_MW": z, "P_qpr_MW": z, "P_ioniz_MW": z,
        "P_exch_MW": z, "P_cx_MW": z, "P_alpha_MW": z,
        "P_nbi_MW": z, "P_ech_MW": z, "P_emo_dat_MW": z,
        "P_ech_p_e2_MW": z, "P_ech_power_ech2_MW": z,
    }
    if not one_d:
        v_p = float(S.c_break4.v_p_s)
        out["P_ohm_MW"] = float(S.c_br4.p_oh) * v_p
        out["P_ecrh_MW"] = float(S.c_break5.q_ech_s)
        out["P_ioniz_MW"] = -float(S.c_break3.p_ioniz_s) * v_p
        out["P_brem_MW"] = -float(S.c_break3.p_rad_s) * v_p
        out["P_cx_MW"] = -float(S.c_break3.p_cx_s) * v_p
        sel = S.c_imp1.sel
        qdens = 0.0
        for i in range(2):
            qdens += float(sel[i]) * 0.1
        out["P_line_MW"] = -qdens * v_p
        te = float(S.c_break1.t_e_s)
        ti = float(S.c_break1.t_i_s)
        ne = float(S.c_break1.n_e_s)
        ni = float(S.c_break2.n_i_s)
        zeff = float(S.c_break4.z_eff_s)
        if te > 0.05 and ne > 0.0 and zeff > 0.0:
            qlog = 16.1 + math.log(te / math.sqrt(ne) / zeff)
        elif te > 0.0 and ne > 0.0 and zeff > 0.0:
            qlog = 17.6 + math.log(te ** 1.5 / math.sqrt(ne) / zeff)
        else:
            qlog = 0.0
        if te > 0.0 and qlog > 0.0:
            delta = 0.245 / 2.0 * qlog
            out["P_exch_MW"] = delta * ne * ni / (te ** 1.5) * (te - ti) * v_p
        return out
    n = int(S.n_m.n)
    pi = float(S.ge1.pi)
    vi = S.mid2.vi[:n]
    ha = S.ge3.ha[:n]
    ndop = float(S.en14.ndop)
    ndh = float(S.keys8.ndh)
    nij = int(S.en27.nij)
    out["P_ohm_MW"] = ndh * _vol_mw(S.en16.qdh, vi, ha, pi)
    out["P_emo_MW"] = ndop * (
        _vol_mw(S.en14.qde0, vi, ha, pi) + _vol_mw(S.en14.qdq0, vi, ha, pi))
    # NBI beam power (en16.qpe + qpq, W/cm^3 -> MW; gated by nij like en9.qe0/qq0).
    out["P_nbi_MW"] = nij * (
        _vol_mw(S.en16.qpe, vi, ha, pi) + _vol_mw(S.en16.qpq, vi, ha, pi))
    # ECH heating alone (sb_ech2 is the term enit_kav adds into qde0 when i_ech==1).
    out["P_ech_MW"] = _vol_mw(S.c_ech4.sb_ech2, vi, ha, pi)
    # emo.dat + aux (c_ener10/11/12) = P_emo minus the ECH piece.
    out["P_emo_dat_MW"] = out["P_emo_MW"] - out["P_ech_MW"]
    # Raw launcher-1 power and pow_emo's own volume-integral of sb_ech2 (MW;
    # p_e2/power_ech2 are bare-MW per DINA's _p_ech1 sb_ech1 = shape*p*PNOR).
    out["P_ech_p_e2_MW"] = float(S.c_ech8.p_e2[0])
    out["P_ech_power_ech2_MW"] = float(S.c_ech3.power_ech2)
    out["P_brem_MW"] = -_vol_mw(S.en16.qtor, vi, ha, pi)
    out["P_cyclo_MW"] = -_vol_mw(S.en21.qce, vi, ha, pi)
    out["P_qpr_MW"] = -_vol_mw(S.ge6.qpr, vi, ha, pi)
    out["P_line_MW"] = -float(S.vic_013.w_imp) / PNOR
    out["P_alpha_MW"] = _vol_mw(S.en17.qae, vi, ha, pi) + _vol_mw(S.en17.qaq, vi, ha, pi)
    te = S.en2.te0[:n]
    ti = S.en2.tq0[:n]
    dl = S.en26["del"][:n]
    exch = 0.0
    for i in range(1, n):
        exch += float(dl[i]) * (float(te[i]) - float(ti[i])) * 2.0 * pi * float(vi[i]) * float(ha[i])
    out["P_exch_MW"] = exch / PNOR
    return out


def main():
    """``out_dir t_end_ms ip_stop ckpt_ms [resume_pkl]``.

    Without ``resume_pkl`` the run starts at t = 2 ms. With it, the pickled
    state is reloaded, the controller inputs in that file are replayed, and
    the loop continues until ``t_end_ms``. The three deposition keys are read
    again from the yaml; they are not stored in the pickle. A resumed run
    does not write a coil-voltage table and does not take another checkpoint.
    """
    t_end = float(sys.argv[2]) if len(sys.argv) > 2 else 15000.0
    ip_stop = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    ckpt_ms = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    resume_pkl = sys.argv[5] if len(sys.argv) > 5 else ""
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "runs/15s")
    os.makedirs(out_dir, exist_ok=True)
    dep = load_deposition(deposition_yaml())
    ec_cfg = load_ec_cd(deposition_yaml())
    fuel_cfg = load_fueling(deposition_yaml())
    nbi_cfg = load_nbi(deposition_yaml())
    ref = D.dina_reference()
    ref_end = float(ref["time_ms"][-1])
    hist, ctrl_hist, voltages = [], [], []
    stop = ""
    did_ckpt = ckpt_ms <= 0.0
    probed = False
    if resume_pkl:
        ck, st, timer, R, ctrl = resume_checkpoint(os.path.abspath(resume_pkl))
        S = ck["S"]
        last = ck["last"]
        # The controller was replayed inside resume_checkpoint. Keep new
        # records only, and do not dump the 0–75 s history into this sample.
        did_ckpt = True
        probed = True
        ckpt_ms = 0.0
    else:
        S = D.start_state()
        st = D.init_static()
        timer = m9.Timer()
        R = m9.registry(st, timer)
        ctrl = D.make_controller(S)
        last = None
    # P4（gate 1 整改）：启动期挂 S._transport_cfg = 原始 yaml dict，供 m10_equil2.py
    # 的 TransportStage(getattr(S, "_transport_cfg", None)) 读取（resume/新建两分支汇合点）。
    import yaml
    from pathlib import Path
    S._transport_cfg = yaml.safe_load(Path(deposition_yaml()).read_text("utf-8"))
    m7ec.apply_ec_cd(S, st, ec_cfg["ec_cd"], ec_cfg["ech_params"])
    m7p.apply_gas(S, fuel_cfg["gas"])
    m7p.apply_pellet(st, fuel_cfg["pellet"])
    m7n.apply_nbi(st, nbi_cfg["nbi"])
    table = ech_table(S)
    xpt_seen = ctrl.xpt_switch_time_ms
    at_ckpt = None
    wall_seg1 = None
    wall_pickle = None
    wall_replay = None
    wall_seg2 = None
    ckpt_path = ""
    volt_path = ""
    t_wall0 = time.perf_counter()
    t_seg2 = None
    print(
        f"CS1_BURN_START_S={scenario_time.CS1_BURN_START_S} "
        f"scheduled={int(scenario_time.burn_scheduled())}",
        flush=True,
    )
    print(f"deposition={dep}", flush=True)
    print(f"ec_cd={ec_cfg['ec_cd_enabled']} eff_cd={st.memo.get('pow_emo.eff_cd', 0.0)}", flush=True)
    print(f"nbi={nbi_cfg['nbi_enabled']} nbi_on={st.memo.get('nbi.on', False)}", flush=True)
    print(f"pellet={fuel_cfg['pellet_enabled']} s_pel_on={st.memo.get('pellet.on', False)}", flush=True)
    print(f"ech_table={table}", flush=True)
    print(f"t_end_ms={t_end} ip_stop={ip_stop} ckpt_ms={ckpt_ms} ref_end_ms={ref_end}", flush=True)
    if resume_pkl:
        tt0 = float(S.ge2.tt)
        tay = float(S.ge2.tay)
        n_step = int(round((t_end - tt0) / tay)) if tay else 0
        prof0 = te_on_rho(S)
        print(
            f"RESUME pickle={os.path.abspath(resume_pkl)} tt_ms={tt0} tay_ms={tay} "
            f"steps_to_t_end={n_step} Ip_A={float(last['tpl'])} "
            f"Te_rho0_eV={float(prof0[0])} Te_rho1_eV={float(prof0[-1])}",
            flush=True,
        )
    # W137：75→85s 逐秒全剖面存档。resume 起点 t=75s 先录一份，之后每整秒录一份。
    prof_acc = new_profile_acc()
    next_arch_ms = 76000.0
    if resume_pkl:
        record_profiles(S, 75.0, prof_acc)
    te_path = os.path.join(out_dir, "te_rho.csv")
    te_fh = open(te_path, "w", buffering=1)
    te_fh.write("time_s," + ",".join(f"{x:.16g}" for x in RHO_TE) + "\n")
    try:
        while True:
            if int(S.c_ien_dina2.i_en) < 2:
                v = None
            else:
                cs = D.controller_state(last, S)
                v = ctrl.get_voltages(cs, {})
                ctrl_hist.append(cs)
                if xpt_seen is None and ctrl.xpt_switch_time_ms is not None:
                    xpt_seen = ctrl.xpt_switch_time_ms
                    print(f"[KMC] divertor controller from t={xpt_seen:.1f} ms", flush=True)
            t0 = time.perf_counter()
            tt_used = float(S.ge2.tt)
            last = m9.dina2(S, st, R, pf_voltages=v)
            dt = time.perf_counter() - t0
            t = float(last["tt"])
            q_ech = float(S.c_break5.q_ech_s)
            one_d = tt_used > float(S.c_tt_kavin.tt_kavin_c)
            powers = source_powers(S, one_d)
            row = {
                "time_ms": t,
                "ip_A": float(last["tpl"]),
                "xleft_m": float(last["xleft"]),
                "xright_m": float(last["xright"]),
                "elong": float(last["elong"]),
                "zmag_m": float(S.cont13.zmag) * 1.0e-2,
                "te0_eV": float(S.en2.te0[0]),
                "ti0_eV": float(S.en2.tq0[0]),
                "q_ech_MW": q_ech,
                "one_d": int(one_d),
                "step_s": dt,
                "ne0_1e19": float(S.en1.pne[0]),
                "nd0_1e19": float(S.en1.pd0[0]),
                "nt0_1e19": float(S.en1.pt0[0]),
                "emoe_MW": float(S.en14.emoe) / PNOR * 1.0e6,
                "emoq_MW": float(S.en14.emoq) / PNOR * 1.0e6,
            }
            row.update(powers)
            # W147：q95/q0 时序。q95 用平衡 95% 极向磁通轮廓（S.halo5.q_95，q_calc 每步刷新）；
            # q_rho95 用 1D q 剖面在 ρ≈0.95 处的值（on_rho(S, dfm4.q)[95]，对应任务字面定义 index≈95）；
            # q0 用轴心 q（S.dfm4.q[1]，与 q_ax 同源），供芯部锯齿对比。
            row["q0"] = float(S.dfm4.q[1])
            row["q95"] = float(S.halo5.q_95)
            qprof = on_rho(S, S.dfm4.q)
            row["q_rho95"] = float(qprof[95])
            prof = te_on_rho(S)
            row["te_rho0_eV"] = float(prof[0])
            row["te_rho1_eV"] = float(prof[-1])
            hist.append(row)
            te_fh.write(f"{t / 1000.0:.3f}," + ",".join(f"{v:.8g}" for v in prof) + "\n")
            if t >= next_arch_ms - 1e-6:
                record_profiles(S, t / 1000.0, prof_acc)
                next_arch_ms += 1000.0
            if ckpt_ms > 0.0 and v is not None and tt_used >= ckpt_ms - 1e-6 and t <= t_end + 1e-6:
                voltages.append((tt_used, t, np.asarray(v, dtype=np.float64).copy()))
            ip_ref = float(np.interp(t, ref["time_ms"], ref["ip_A"])) if t <= ref_end + 1e-9 else float("nan")
            rel = abs(row["ip_A"] - ip_ref) / abs(ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
            row["ip_ref_A"] = ip_ref
            row["ip_rel"] = rel
            if len(hist) % 100 == 0:
                print(
                    f"t={t:8.1f} ms Ip={row['ip_A']:.6e} ref={ip_ref:.6e} rel={rel:.3e} "
                    f"Rmin={row['xleft_m']:.4f} Rmax={row['xright_m']:.4f} "
                    f"k={row['elong']:.4f} Z={row['zmag_m']:.5f} "
                    f"Te={row['te0_eV']:.4g} Ti={row['ti0_eV']:.4g} "
                    f"ne={row['ne0_1e19']:.4g} nd={row['nd0_1e19']:.4g} nt={row['nt0_1e19']:.4g} "
                    f"emoe={row['emoe_MW']:.4g} emoq={row['emoq_MW']:.4g} "
                    f"Pohm={row['P_ohm_MW']:.4g} Pecrh={row['P_ecrh_MW']:.4g} "
                    f"Pemo={row['P_emo_MW']:.4g} Pnbi={row['P_nbi_MW']:.4g} "
                    f"Pech={row['P_ech_MW']:.4g} Pemodat={row['P_emo_dat_MW']:.4g} "
                    f"p_e2={row['P_ech_p_e2_MW']:.4g}MW pE2int={row['P_ech_power_ech2_MW']:.4g}MW "
                    f"Pline={row['P_line_MW']:.4g} "
                    f"Pbrem={row['P_brem_MW']:.4g} Pcyc={row['P_cyclo_MW']:.4g} "
                    f"Pqpr={row['P_qpr_MW']:.4g} Pion={row['P_ioniz_MW']:.4g} "
                    f"Pex={row['P_exch_MW']:.4g} Pcx={row['P_cx_MW']:.4g} "
                    f"Palf={row['P_alpha_MW']:.4g} 1d={one_d} step={dt*1e3:.0f} ms",
                    flush=True,
                )
            if len(hist) % 2000 == 0:
                if voltages:
                    volt_path = os.path.join(out_dir, "pf_voltage_75to80s.csv")
                    write_voltages(volt_path, voltages)
                _save(out_dir, hist, stop, table, ctrl, t_wall0, dep, at_ckpt, voltages)
            if not probed and t > 3500.0:
                probe = os.path.join(out_dir, "pickle_probe.pkl")
                save_checkpoint(probe, S, hist, ctrl_hist, st, timer, last)
                loaded, _, _, _, _ = resume_checkpoint(probe)
                if abs(float(loaded["S"].ge2.tt) - float(S.ge2.tt)) > 1e-6:
                    raise RuntimeError("checkpoint round-trip changed tt")
                os.remove(probe)
                probed = True
                print(f"checkpoint probe ok at t={t:.1f} ms", flush=True)
            if t <= ref_end + 1e-9 and rel > ip_stop:
                stop = f"early stop: Ip rel {rel:.6f} > {ip_stop} at t={t} ms"
                break
            if not did_ckpt and t >= ckpt_ms - 1e-6:
                t_hit = time.perf_counter()
                wall_seg1 = t_hit - t_wall0
                at_ckpt = dict(row)
                ckpt_path = os.path.join(out_dir, f"state_t{ckpt_ms:.0f}.pkl")
                save_checkpoint(ckpt_path, S, hist, ctrl_hist, st, timer, last)
                wall_pickle = time.perf_counter() - t_hit
                t_r0 = time.perf_counter()
                ck, st, timer, R, ctrl = resume_checkpoint(ckpt_path)
                S = ck["S"]
                last = ck["last"]
                xpt_seen = ctrl.xpt_switch_time_ms
                wall_replay = time.perf_counter() - t_r0
                did_ckpt = True
                t_seg2 = time.perf_counter()
                print(
                    f"CHECKPOINT t={t:.1f} ms path={ckpt_path} "
                    f"seg1_s={wall_seg1:.3f} pickle_s={wall_pickle:.3f} replay_s={wall_replay:.3f}",
                    flush=True,
                )
            if t >= t_end - 1e-9:
                break
    except Exception as e:  # noqa: BLE001
        stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        te_fh.flush()
        te_fh.close()
        if prof_acc.get("time_s"):
            write_profiles_json(prof_acc, out_dir)
    if t_seg2 is not None:
        wall_seg2 = time.perf_counter() - t_seg2
    if voltages:
        volt_path = os.path.join(out_dir, "pf_voltage_75to80s.csv")
        write_voltages(volt_path, voltages)
    _save(out_dir, hist, stop, table, ctrl, t_wall0, dep, at_ckpt, voltages,
          extra={
              "wall_seg1_s": wall_seg1,
              "wall_pickle_s": wall_pickle,
              "wall_replay_s": wall_replay,
              "wall_seg2_s": wall_seg2,
              "checkpoint": ckpt_path,
              "voltages": volt_path,
              "n_voltage_rows": len(voltages),
              "te_profile": te_path,
              "profiles": os.path.join(out_dir, "profiles_75_85.json"),
              "at_80": hist[-1] if hist else None,
          })
    print(
        f"STOP: {stop or 'reached t_end'} wall_s={time.perf_counter() - t_wall0:.3f} "
        f"seg1_s={wall_seg1} seg2_s={wall_seg2} rows={len(voltages)} volt={volt_path} te={te_path}",
        flush=True,
    )


def _save(out_dir, hist, stop, table, ctrl, t_wall0, dep=None, at_ckpt=None, voltages=None, extra=None):
    path = os.path.join(out_dir, "history.json")
    tmp = path + ".tmp"
    payload = {
        "hist": hist,
        "stop": stop,
        "ech_table": table,
        "deposition": dep,
        "at_checkpoint": at_ckpt,
        "xpt_switch_time_ms": None if ctrl is None else ctrl.xpt_switch_time_ms,
        "wall_s": time.perf_counter() - t_wall0,
        "n_voltage_rows": 0 if not voltages else len(voltages),
        "ip_stop": 0.5,
    }
    if extra:
        payload.update(extra)
    with open(tmp, "w") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
