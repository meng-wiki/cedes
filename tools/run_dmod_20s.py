"""20 s closed-loop run with per-step diagnostics and 20 ms checkpoints.

``CEDES_CS1_BURN_START_S`` is set to the source default, 47.192 s, so this
process stays on the reference path. Each checkpoint is one zip and is enough
to resume: COMMON blocks that differ from ``start_t2ms.npz`` are stored
zlib-compressed, one block at a time; unchanged blocks are reloaded from that
file. The controller keeps only its mutable state. ``green_b`` is left out and
recomputed.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
import zipfile
import zlib

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["CEDES_CS1_BURN_START_S"] = "47.192"

import numpy as np  # noqa: E402

from cedes.dmod import m9_driver as m9  # noqa: E402
from cedes.dmod import scenario_time as sc  # noqa: E402
from cedes.dmod.state import encode  # noqa: E402
import dmod_run as D  # noqa: E402

COLS = (
    "time_ms", "ip_A", "rmin_m", "rmax_m", "rmag_m", "zmag_m", "kappa",
    "q0", "q95", "li", "wen2", "beta_p", "te0_eV", "ti0_eV",
)


def _sample(last, S):
    if int(S.loop1.kloop) != 24 or int(S.probe1.kprobe) != 48:
        raise RuntimeError(f"kloop={int(S.loop1.kloop)} kprobe={int(S.probe1.kprobe)}")
    return {
        "time_ms": float(last["tt"]),
        "ip_A": float(last["tpl"]),
        "rmin_m": float(last["xleft"]),
        "rmax_m": float(last["xright"]),
        "rmag_m": float(S.cont13e.rmag) * 1.0e-2,
        "zmag_m": float(S.cont13.zmag) * 1.0e-2,
        "kappa": float(last["elong"]),
        "q0": float(S.dfm4.q[1]),
        "q95": float(S.halo5.q_95),
        "li": float(S.dfm15.uli),
        "wen2": float(S.en28.wen2),
        "beta_p": float(S.dfm12.betj),
        "te0_eV": float(S.en2.te0[0]),
        "ti0_eV": float(S.en2.tq0[0]),
        "psloop": np.array(S.loop1.psloop[:24], dtype=np.float64, copy=True),
        "bprobe": np.array(S.probe1.bprobe[:48], dtype=np.float64, copy=True),
    }


def _save_npz(path, rows):
    payload = {k: np.asarray([r[k] for r in rows], np.float64) for k in COLS}
    ps = np.stack([r["psloop"] for r in rows])
    bp = np.stack([r["bprobe"] for r in rows])
    if ps.shape[1] != 24 or bp.shape[1] != 48:
        raise RuntimeError(f"magnetic channels {ps.shape} {bp.shape}, expected (*, 24) and (*, 48)")
    payload["psloop"] = ps
    payload["bprobe"] = bp
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def _mutable_ctrl(ctrl):
    k = ctrl.kav
    return {
        "B": k.B, "DW": k.DW, "K": k.K, "i_en": k.i_en, "stop": list(k.stop),
        "_st": k._st, "_cache": k._cache, "_volt_calls": k._volt_calls,
        "xpt_in_vessel": ctrl.xpt_in_vessel, "xpt_switch_time_ms": ctrl.xpt_switch_time_ms,
        "_xpt_count": ctrl._xpt_count, "_call_count": ctrl._call_count, "v_max": ctrl.v_max,
    }


def _restore_ctrl(ctrl, saved):
    k = ctrl.kav
    k.B, k.DW, k.K = saved["B"], saved["DW"], saved["K"]
    k.U, k.Y = k._alloc("U"), k._alloc("Y")
    # File tables are already in the restored S-function cache. These only
    # have to exist so the cache hit can run.
    k._volt = [[0.0] * 20 for _ in range(500)]
    k._pf = {"t": [0.0] * 9997, "tpl": [0.0] * 9997, "pf": [[0.0] * 15 for _ in range(9997)],
             "t_val": [0.0] * 9997, "tpl_val": [0.0] * 9997, "pf_val": [0.0] * 9997}
    k._gaps = [[[0.0, 0.0] for _ in range(50)] for _ in range(7)]
    k._gaps_term = [[[0.0, 0.0] for _ in range(50)] for _ in range(7)]
    k.i_en, k.stop = saved["i_en"], list(saved["stop"])
    k._st, k._cache, k._volt_calls = saved["_st"], saved["_cache"], saved["_volt_calls"]
    ctrl.xpt_in_vessel = saved["xpt_in_vessel"]
    ctrl.xpt_switch_time_ms = saved["xpt_switch_time_ms"]
    ctrl._xpt_count = saved["_xpt_count"]
    ctrl._call_count = saved["_call_count"]
    ctrl.v_max = saved["v_max"]


def _changed_blocks(S, base_raw):
    out = {}
    for name, blk in S.blocks.items():
        enc = bytes(encode(name, blk))
        raw = base_raw.get(name + "_")
        if raw is None or bytes(raw) != enc:
            out[name] = zlib.compress(enc, 6)
    return out


def _write_ckpt(path, S, base_raw, st, ctrl, last, t):
    blocks = _changed_blocks(S, base_raw)
    memo = {k: v for k, v in st.memo.items() if k != "green_b"}
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("meta.json", json.dumps({"t_ms": t, "blocks": sorted(blocks)}).encode())
        for name, blob in blocks.items():
            z.writestr(f"b/{name}", blob)
        z.writestr("ctrl.pkl", zlib.compress(pickle.dumps(_mutable_ctrl(ctrl), protocol=pickle.HIGHEST_PROTOCOL), 6))
        z.writestr("memo.pkl", zlib.compress(pickle.dumps(memo, protocol=pickle.HIGHEST_PROTOCOL), 6))
        z.writestr("ves3_b.pkl", zlib.compress(pickle.dumps(np.asarray(st["ves3"]["b"]), protocol=pickle.HIGHEST_PROTOCOL), 6))
        z.writestr("last.pkl", pickle.dumps(last, protocol=pickle.HIGHEST_PROTOCOL))
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return len(blocks)


def _load_ckpt(path):
    with zipfile.ZipFile(path, "r") as z:
        meta = json.loads(z.read("meta.json"))
        blocks = {name: z.read(f"b/{name}") for name in meta["blocks"]}
        ctrl = pickle.loads(zlib.decompress(z.read("ctrl.pkl")))
        memo = pickle.loads(zlib.decompress(z.read("memo.pkl")))
        ves3_b = pickle.loads(zlib.decompress(z.read("ves3_b.pkl")))
        last = pickle.loads(z.read("last.pkl"))
    S = D.start_state()
    base_raw = dict(S.raw)
    for name, blob in blocks.items():
        raw = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).copy()
        S.set_raw(name + "_", raw)
    st = D.init_static()
    st["ves3"].b = ves3_b
    st.memo.update(memo)
    ctrl_obj = D.make_controller(S)
    _restore_ctrl(ctrl_obj, ctrl)
    return S, st, ctrl_obj, last, float(meta["t_ms"]), base_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-end", type=float, default=20000.0)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--ckpt-every", type=float, default=20.0, help="ms of plasma time")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ip-stop", type=float, default=0.5)
    args = ap.parse_args()
    assert sc.CS1_BURN_START_S == 47.192
    assert not sc.burn_scheduled()
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)
    ref = D.dina_reference()
    ref_end = float(ref["time_ms"][-1])

    if args.resume:
        S, st, ctrl, last, t_ck, base_raw = _load_ckpt(args.resume)
        print(f"resume t={t_ck:.1f} from {args.resume}", flush=True)
    else:
        S = D.start_state()
        base_raw = S.raw
        st = D.init_static()
        ctrl = D.make_controller(S)
        last = None
    R = m9.registry(st, None)
    rows = []
    stop = ""
    t_wall0 = time.perf_counter()
    try:
        while True:
            if int(S.c_ien_dina2.i_en) < 2:
                v = None
            else:
                v = ctrl.get_voltages(D.controller_state(last, S), {})
            last = m9.dina2(S, st, R, pf_voltages=v)
            row = _sample(last, S)
            rows.append(row)
            t = row["time_ms"]
            if args.ckpt_dir and abs(t / args.ckpt_every - round(t / args.ckpt_every)) < 1.0e-6:
                path = os.path.join(args.ckpt_dir, f"ckpt_t{t:08.1f}.zip")
                nblk = _write_ckpt(path, S, base_raw, st, ctrl, last, t)
                if abs(t / 1000.0 - round(t / 1000.0)) < 1.0e-6 or t <= args.ckpt_every + 1.0e-6:
                    print(f"[ckpt] {path} {os.path.getsize(path)} bytes blocks={nblk} t={t:.1f}", flush=True)
            if len(rows) % 1000 == 0:
                print(
                    f"t={t:8.1f} Ip={row['ip_A']:.6e} R={row['rmin_m']:.4f}/{row['rmax_m']:.4f} "
                    f"k={row['kappa']:.4f} Z={row['zmag_m']:.3e}",
                    flush=True,
                )
            if t <= ref_end + 1.0e-9:
                ip_ref = float(np.interp(t, ref["time_ms"], ref["ip_A"]))
                rel = abs(row["ip_A"] - ip_ref) / abs(ip_ref) if abs(ip_ref) > 1.0e4 else 0.0
                if rel > args.ip_stop:
                    stop = f"Ip rel {rel:.3f} > {args.ip_stop} at t={t} ms"
                    break
                if 2000.0 < t < 40000.0 and rel > 1.0e-3:
                    stop = f"early match broken: Ip rel {rel:.3e} > 1e-3 at t={t} ms"
                    break
            if t >= args.t_end - 1.0e-9:
                stop = f"reached t_end {args.t_end}"
                break
    except Exception as e:  # noqa: BLE001
        stop = f"exception at tt={float(S.ge2.tt)}: {type(e).__name__}: {e}"
        traceback.print_exc()
    _save_npz(out_path, rows)
    wall = time.perf_counter() - t_wall0
    print("STOP:", stop, "N", len(rows), "WALL_S", round(wall, 3), "OUT", out_path, flush=True)


def plot(npz_path, png_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(npz_path)
    t = z["time_ms"] * 1.0e-3
    fig, ax = plt.subplots(3, 3, figsize=(12.0, 9.5), sharex=True)
    ax = ax.ravel()
    ax[0].plot(t, z["ip_A"] * 1.0e-6, color="C0")
    ax[0].set_ylabel("Ip (MA)")
    ax[1].plot(t, z["rmin_m"], color="C0", label="Rmin")
    ax[1].plot(t, z["rmax_m"], color="C1", label="Rmax")
    ax[1].plot(t, z["rmag_m"], color="C2", label="Rmag")
    ax[1].set_ylabel("R (m)")
    ax[1].legend(fontsize=8)
    ax[2].plot(t, z["zmag_m"], color="C0")
    ax[2].set_ylabel("Zmag (m)")
    ax[3].plot(t, z["kappa"], color="C0")
    ax[3].set_ylabel("kappa")
    ax[4].plot(t, z["q0"], color="C0", label="q0")
    ax[4].plot(t, z["q95"], color="C1", label="q95")
    ax[4].set_ylabel("q")
    ax[4].legend(fontsize=8)
    ax[5].plot(t, z["li"], color="C0")
    ax[5].set_ylabel("li")
    ax[6].plot(t, z["wen2"], color="C0")
    ax[6].set_ylabel("thermal energy (kJ)")
    ax[6].text(0.04, 0.95, "kJ after 3.5 s", transform=ax[6].transAxes, va="top", fontsize=8)
    ax[7].plot(t, z["beta_p"], color="C0")
    ax[7].set_ylabel("beta_p")
    ax[8].plot(t, z["te0_eV"], color="C0", label="Te0")
    ax[8].plot(t, z["ti0_eV"], color="C1", label="Ti0")
    ax[8].set_ylabel("temperature (eV)")
    ax[8].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("t (s)")
        a.grid(True, alpha=0.3)
    fig.suptitle("CEDES 0–20 s")
    fig.tight_layout()
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    fig.savefig(png_path, dpi=120)
    print("PLOT", png_path, os.path.getsize(png_path), flush=True)


def compare(full_path, resume_path):
    a = np.load(full_path)
    b = np.load(resume_path)
    keys = ("ip_A", "rmin_m", "rmax_m", "kappa", "zmag_m")
    tb = b["time_ms"]
    if len(tb) == 0:
        print("resume_n 0")
        return 1
    ia = {float(t): i for i, t in enumerate(a["time_ms"])}
    missing = [float(t) for t in tb if float(t) not in ia]
    print("resume_n", len(tb), "missing", len(missing))
    if missing:
        print("first missing", missing[:3])
        return 1
    ok = True
    for k in keys:
        diff = 0.0
        worst_t = float(tb[0])
        for j, t in enumerate(tb):
            d = abs(float(a[k][ia[float(t)]] - b[k][j]))
            if d > diff:
                diff = d
                worst_t = float(t)
        same = diff == 0.0
        ok = ok and same
        print(f"{k} max_abs {diff:.3e} at {worst_t} match={same}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        plot(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    else:
        main()
