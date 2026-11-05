"""Run the standalone DINA Python path to the 15MA_40ka flattop start and save it.

The official ``DINA-IMAS-iter`` tree has no ``python/core``. Its independent
``ert_main`` stops when KMC sets ``Time_stop`` (75 s). This driver follows the
Fortran/Python path in ``workflow.py``: ``DinaCore.step`` plus ``KMCController``.
``kav_contr`` does not read the stop request, so the loop stops on ``time_ms``.

The shared library is the already built standalone ``libdina.so``. Scenario
numbers that exist in ``DINA-IMAS-iter`` are taken from that tree. ``dina_data.dat``
and ``control_init_1.dat`` exist only in the standalone layout; their embedded
tables match the official ``dat/`` files.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# Standalone runner (not the read-only official tree).
DEFAULT_PYTHON_CORE = Path(
    "/home/nkuai/data/workarea/dina-flattop-handoff/dina-build/python/core"
)
DEFAULT_OFFICIAL = Path("/home/nkuai/data/workarea/DINA-IMAS-iter")
DEFAULT_STANDALONE_SCENARIO = Path(
    "/home/nkuai/data/workarea/DINA-IMAS-exl-50u-main/machines/iter/15MA_40ka"
)
DEFAULT_GREEN = Path(
    "/home/nkuai/data/workarea/DINA-IMAS-exl-50u-main/python/data/iter/green"
)
DWORK_BYTES = 0x20CF8  # nm -S t15_2_DWork on the standalone libdina.so


def _sha1(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head(root: Path) -> str | None:
    git = root / ".git"
    head = git / "HEAD"
    if not head.is_file():
        return None
    text = head.read_text().strip()
    if text.startswith("ref:"):
        ref = git / text.split(" ", 1)[1].strip()
        if ref.is_file():
            return ref.read_text().strip()
    return text


def prepare_workdir(work: Path, official: Path, standalone_scenario: Path, green: Path) -> None:
    """Files the Fortran init reads, from the official scenario where they exist."""
    work.mkdir(parents=True, exist_ok=True)
    scen = official / "machines" / "iter" / "15MA_40ka"
    dat = scen / "dat"
    # Standalone names. volt/scr are byte-identical to dat/; prefer the official file.
    for name in ("volt.dat", "scr_data.dat", "dina_data.dat", "control_init_1.dat"):
        src = dat / name if (dat / name).is_file() else standalone_scenario / name
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = work / name
        if dst.is_file() or dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)
    if green.is_dir():
        for f in green.iterdir():
            if f.suffix == ".flat" or f.name == "flux_flat.fl":
                dst = work / f.name
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                os.symlink(f.resolve(), dst)
    imp_src = official / "machines" / "imp"
    imp_dst = work / "imp"
    if imp_src.is_dir() and not imp_dst.exists():
        os.symlink(imp_src.resolve(), imp_dst)


def _scalar_row(step: int, state: dict) -> dict:
    row = {"step": step}
    for key, val in state.items():
        if key.startswith("_"):
            continue
        if isinstance(val, np.ndarray):
            continue
        if isinstance(val, (np.floating, float)):
            row[key] = float(val)
        elif isinstance(val, (np.integer, int)):
            row[key] = int(val)
        elif isinstance(val, str):
            row[key] = val
    return row


def _append_csv(path: Path, row: dict, header_written: list[bool]) -> None:
    if not header_written[0]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(",".join(row.keys()) + "\n")
        header_written[0] = True
    with path.open("a") as f:
        f.write(",".join(str(row[k]) for k in row) + "\n")


def _dump_dwork(lib, dest: Path) -> dict:
    info = {"symbol": "t15_2_DWork", "nm_bytes": DWORK_BYTES, "parsed": False}
    try:
        buf = (ctypes.c_char * DWORK_BYTES).in_dll(lib, "t15_2_DWork")
        dest.write_bytes(bytes(buf))
        info["saved_bytes"] = DWORK_BYTES
        info["note"] = (
            "Raw bytes only. Field offsets are parsed only when a C offsetof "
            "of D_Work_t15_2 matches this length; that check is recorded separately."
        )
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _save_checkpoint(dina, state, step: int, vchopper, dest: Path, tag: str, output2=None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    # Native restart file and g-eqdsk land in the Fortran working directory.
    dina.write_equil()
    equil = cwd / "equil.txt"
    if equil.is_file():
        shutil.copy2(equil, dest / "equil.txt")
    try:
        dina.write_eqdsk(1)
    except Exception as exc:
        (dest / "eqdsk_error.txt").write_text(str(exc))
    eqdsk = cwd / "file1.eqdsk"
    if eqdsk.is_file():
        shutil.copy2(eqdsk, dest / "file1.eqdsk")
    eq = dina.get_equilibrium_2d()
    np.savez_compressed(
        dest / "equilibrium_2d.npz",
        psi2d=np.asarray(eq["psi2d"]),
        r_grid=np.asarray(eq["r_grid"]),
        z_grid=np.asarray(eq["z_grid"]),
        pmag=eq["pmag"],
        pbound=eq["pbound"],
        r_mag=eq["r_mag"],
        z_mag=eq["z_mag"],
        r_bnd=np.asarray(eq["r_bnd"]),
        z_bnd=np.asarray(eq["z_bnd"]),
        r_wall=np.asarray(eq["r_wall"]),
        z_wall=np.asarray(eq["z_wall"]),
    )
    prof = dina.get_profiles_1d()
    np.savez_compressed(dest / "profiles_1d.npz", **{k: np.asarray(v) for k, v in prof.items()})
    try:
        sep = dina.get_separatrix()
        np.savez_compressed(
            dest / "separatrix.npz",
            r_sep=np.asarray(sep["r_sep"]),
            z_sep=np.asarray(sep["z_sep"]),
        )
    except Exception as exc:
        (dest / "separatrix_error.txt").write_text(str(exc))
    try:
        gaps = dina.get_gaps()
        (dest / "gaps.json").write_text(json.dumps({
            "n_gaps": int(gaps["n_gaps"]),
            "gaps": np.asarray(gaps["gaps"]).tolist(),
            "x_gaps": np.asarray(gaps["x_gaps"]).tolist(),
            "y_gaps": np.asarray(gaps["y_gaps"]).tolist(),
            "unit_note": "get_gaps returns centimetres; state['gaps_m'] is metres",
        }, indent=2))
    except Exception as exc:
        (dest / "gaps_error.txt").write_text(str(exc))
    detail = {}
    try:
        detail = dina.get_pf_detail()
    except Exception as exc:
        (dest / "pf_detail_error.txt").write_text(str(exc))
    pf = np.asarray(state.get("pf_currents_A", []), dtype=np.float64)
    passive = np.asarray(state.get("passive_currents_A", []), dtype=np.float64)
    np.savez_compressed(
        dest / "conductors.npz",
        pf_currents_A=pf,
        passive_currents_A=passive,
        pf0_initial=np.asarray(detail.get("pf0_initial", []), dtype=np.float64),
        pf_from_detail=np.asarray(detail.get("pf_currents", []), dtype=np.float64),
    )
    scalars = _scalar_row(step, state)
    scalars["tag"] = tag
    (dest / "scalars.json").write_text(json.dumps(scalars, indent=2))
    (dest / "kmc_row.txt").write_text(
        ("{:.6e}" + "  {:.15e}" * len(vchopper) + "\n").format(scalars.get("time_ms", 0.0), *vchopper)
    )
    np.save(dest / "vchopper.npy", np.asarray(vchopper, dtype=np.float64))
    if output2 is not None:
        np.save(dest / "kmc_output2.npy", np.asarray(output2, dtype=np.float64))
    try:
        dina.dump_transport_state(tag, step)
        src = Path(f"/tmp/transport_{tag}_step{step}.txt")
        if src.is_file():
            shutil.copy2(src, dest / "transport.txt")
    except Exception as exc:
        (dest / "transport_error.txt").write_text(str(exc))
    _dump_dwork(dina.lib, dest / "t15_2_DWork.bin")


def run_until(args) -> int:
    core = Path(args.python_core)
    sys.path.insert(0, str(core))
    from dina_core import DinaCore
    from controller import KMCController

    official = Path(args.official)
    work = Path(args.work)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prepare_workdir(work, official, Path(args.standalone_scenario), Path(args.green))

    lib_path = core / "libdina.so"
    meta = {
        "official_git": _git_head(official),
        "standalone_git": _git_head(Path(args.standalone_scenario).parents[2]),
        "libdina_sha1": _sha1(lib_path),
        "kmc_a_sha1": _sha1(official / "src" / "controllers" / "kmc" / "kmc.a"),
        "python_core": str(core),
        "work": str(work),
        "until_ms": args.until_ms,
        "v_max": args.v_max,
        "note": (
            "KMCController.v_max is the extra Python clip. 0 disables it so the "
            "Fortran KMC limits (Vcspf) are the only ones. Time_stop is not read."
        ),
        "scenario_md5": {},
    }
    scen = official / "machines" / "iter" / "15MA_40ka"
    for path in sorted((scen / "dat").glob("*")):
        if path.is_file():
            meta["scenario_md5"][path.name] = _md5(path)
    for name in ("dina_data.dat", "control_init_1.dat", "volt.dat", "scr_data.dat"):
        meta["scenario_md5"]["workdir_" + name] = _md5(work / name)
    (out / "meta_run.json").write_text(json.dumps(meta, indent=2))

    os.chdir(work)
    dina = DinaCore(str(lib_path), suppress_output=not args.debug)
    t0 = time.perf_counter()
    dina.init()
    print(f"init {time.perf_counter() - t0:.1f}s", flush=True)
    state = dina.step()
    print(f"warmup1 t={state.get('time_ms')} Ip={state.get('ip_A')}", flush=True)
    state = dina.step()
    print(f"warmup2 t={state.get('time_ms')} Ip={state.get('ip_A')}", flush=True)

    kmc = KMCController(num_pf_coils=max(dina.npf, 12), lib=dina.lib, v_max=args.v_max)
    kmc.init()
    hist = out / "history.csv"
    volts = out / "kmc_voltages.dat"
    if hist.exists():
        hist.unlink()
    if volts.exists():
        volts.unlink()
    header = [False]
    marks = [m for m in args.mark_ms if m < args.until_ms - 1.0]
    marks_done = set()
    prev_ip = abs(float(state.get("ip_A", 0.0)))
    step = 0
    t_loop = time.perf_counter()
    failed = None
    try:
        while True:
            t_ms = float(state.get("time_ms", 0.0))
            if t_ms >= args.until_ms:
                break
            v = np.asarray(kmc.get_voltages(state, {}), dtype=np.float64)
            with volts.open("a") as f:
                f.write(("{:.6e}" + "  {:.15e}" * len(v) + "\n").format(t_ms, *v))
            state = dina.step(pf_voltages=v)
            step += 1
            ip = float(state.get("ip_A", 0.0))
            rm = float(state.get("rmag_m", 0.0))
            if not np.isfinite(ip) or not np.isfinite(rm):
                failed = f"NaN/Inf at step {step} t={state.get('time_ms')} Ip={ip} R={rm}"
                break
            ip_abs = abs(ip)
            if prev_ip > 1.0e5 and ip_abs < 0.7 * prev_ip:
                failed = (
                    f"current quench at step {step} t={state.get('time_ms')} "
                    f"Ip {prev_ip:.3e} -> {ip_abs:.3e}"
                )
                break
            prev_ip = ip_abs
            row = _scalar_row(step, state)
            _append_csv(hist, row, header)
            t_now = float(state.get("time_ms", 0.0))
            for mark in marks:
                if mark not in marks_done and t_now >= mark:
                    marks_done.add(mark)
                    tag = f"t{int(mark)}"
                    print(f"checkpoint {tag} t={t_now:.3f} ms", flush=True)
                    _save_checkpoint(dina, state, step, v, out / tag, tag)
            if step <= 5 or step % args.print_every == 0:
                elapsed = time.perf_counter() - t_loop
                print(
                    f"step {step} t={t_now:.1f} ms Ip={ip_abs/1e6:.3f} MA "
                    f"R={state.get('rmag_m'):.3f} Z={state.get('zmag_m'):.3f} "
                    f"k={state.get('elong'):.3f} {elapsed/step*1e3:.1f} ms/step",
                    flush=True,
                )
    except Exception as exc:
        failed = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        print(failed, flush=True)

    t_end = float(state.get("time_ms", 0.0)) if state else float("nan")
    status = {
        "steps_after_warmup": step,
        "time_ms": t_end,
        "ip_A": None if state is None else float(state.get("ip_A", float("nan"))),
        "wall_s": time.perf_counter() - t0,
        "failed": failed,
        "marks": sorted(marks_done),
    }
    if failed is None and state is not None and t_end + 1e-6 >= args.until_ms:
        tag = "handoff"
        # Voltage the controller commands from the arrived state. The loop
        # stopped before this evaluation, so it is not the previous step's row.
        v_last = np.asarray(kmc.get_voltages(state, {}), dtype=np.float64)
        print(f"handoff t={t_end:.3f} ms Ip={status['ip_A']}", flush=True)
        handoff = out / "handoff_t74978" if args.until_ms >= 74978 else out / f"handoff_t{int(round(t_end))}"
        _save_checkpoint(
            dina, state, step, v_last, handoff, tag,
            output2=getattr(kmc, "_last_output2", None),
        )
        if args.until_ms >= 74978:
            # The plan's directory name, even if the committed step is 74.980 s.
            status["handoff_dir"] = str(out / "handoff_t74978")
        else:
            status["handoff_dir"] = str(out / f"handoff_t{int(t_end)}")
    (out / "status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2), flush=True)
    return 1 if failed or t_end + 1.0 < args.until_ms else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="DINA 15MA_40ka run to a handover time")
    p.add_argument("--until-ms", type=float, default=74978.0)
    p.add_argument("--mark-ms", type=float, nargs="*", default=[70000.0, 72000.0, 74000.0])
    p.add_argument("--work", type=Path, default=Path("/home/nkuai/data/workarea/dina-flattop-handoff/runs/15MA_40ka"))
    p.add_argument("--out", type=Path, default=Path("/home/nkuai/data/workarea/dina-flattop-handoff/runs/15MA_40ka/output"))
    p.add_argument("--python-core", type=Path, default=DEFAULT_PYTHON_CORE)
    p.add_argument("--official", type=Path, default=DEFAULT_OFFICIAL)
    p.add_argument("--standalone-scenario", type=Path, default=DEFAULT_STANDALONE_SCENARIO)
    p.add_argument("--green", type=Path, default=DEFAULT_GREEN)
    p.add_argument("--v-max", type=float, default=0.0, help="extra Python voltage clip; 0 disables it")
    p.add_argument("--print-every", type=int, default=250)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    return run_until(args)


if __name__ == "__main__":
    raise SystemExit(main())
