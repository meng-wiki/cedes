"""Read a DINA flattop handover directory into CEDES signs and SI units.

``load_equil_txt`` applies ``units.json``. This module then multiplies the
plasma current and the conductor currents by −1, which is the DINA-to-CEDES
sign (DINA stores a negative Ip; KMC compares −I with ``scr_data``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cedes.io.adapters.dina_equil import UnitScale, load_equil_txt


@dataclass
class Handoff:
    t_ms: float
    Ip: float
    s_nodes: np.ndarray
    pprime: np.ndarray
    ffprime: np.ndarray
    I_circ: np.ndarray
    I_pass: np.ndarray
    R_mag: float
    Z_mag: float
    psi: np.ndarray
    psi_pl: np.ndarray
    a_m: float
    nR: int
    nZ: int
    scalars: dict
    profiles: dict
    vchopper: np.ndarray
    r_grid_m: np.ndarray | None
    z_grid_m: np.ndarray | None
    passive_map: np.ndarray
    passive_map_how: str
    t_div_s: float | None
    directory: Path


def _full_block(text: str, label: str) -> np.ndarray | None:
    begin = f"{label}_FULL_BEGIN"
    end = f"{label}_FULL_END"
    if begin not in text:
        return None
    body = text.split(begin, 1)[1].split(end, 1)[0]
    vals = []
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            vals.append(float(line.split()[0]))
        except ValueError:
            continue
    return np.asarray(vals, dtype=np.float64) if vals else None


def _load_profiles(directory: Path) -> dict:
    path = directory / "profiles_1d.npz"
    out: dict = {}
    if path.is_file():
        z = np.load(path)
        out = {k: np.asarray(z[k]) for k in z.files}
    transport = directory / "transport.txt"
    if transport.is_file():
        text = transport.read_text(errors="replace")
        for label, key in (
            ("en1_PD0", "pd0"), ("en1_PT0", "pt0"), ("en1_PNE", "pne_t"),
            ("en2_TE0", "te0_t"), ("en2_TQ0", "ti0_t"), ("ge3_A", "a_t"),
        ):
            # dump_prof labels are fixed-width; the begin marker keeps the spaces.
            arr = None
            for cand in (label, label.strip()):
                arr = _full_block(text, cand)
                if arr is not None:
                    break
            if arr is None:
                # The writer uses the label as given, including trailing spaces.
                needle = label
                if needle in text or needle.rstrip() in text:
                    pass
            if arr is not None:
                out[key] = arr
        # Labels in the file are like 'en1_PD0  ' (8 chars padded in some builds).
        if "pd0" not in out:
            for line in text.splitlines():
                if line.endswith("_FULL_BEGIN") and "PD0" in line:
                    arr = _full_block(text, line[: -len("_FULL_BEGIN")])
                    if arr is not None:
                        out["pd0"] = arr
                if line.endswith("_FULL_BEGIN") and "PT0" in line and "PTN" not in line:
                    arr = _full_block(text, line[: -len("_FULL_BEGIN")])
                    if arr is not None:
                        out["pt0"] = arr
    return out


def _grid_m(directory: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    path = directory / "equilibrium_2d.npz"
    if not path.is_file():
        return None, None
    z = np.load(path)
    r = np.asarray(z["r_grid"], dtype=np.float64)
    zz = np.asarray(z["z_grid"], dtype=np.float64)
    # DINA's mesh is in centimetres when the major radius is tens of centimetres.
    if np.nanmax(np.abs(r)) > 20.0:
        r = r * 1.0e-2
        zz = zz * 1.0e-2
    return r, zz


def map_passives(src_rz, dst_rz, tol_m: float = 0.02) -> tuple[np.ndarray, str]:
    """Index of each DINA passive in the CEDES list.

    Identical order (same centres) stays one-to-one. Otherwise each DINA
    segment takes the nearest CEDES centre.
    """
    src = np.asarray(src_rz, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_rz, dtype=np.float64).reshape(-1, 2)
    if src.shape[0] == dst.shape[0] and src.shape[0] > 0:
        err = np.linalg.norm(src - dst, axis=1)
        if float(np.max(err)) <= float(tol_m):
            return np.arange(src.shape[0]), "identity"
    idx = np.empty(src.shape[0], dtype=int)
    for i, p in enumerate(src):
        idx[i] = int(np.argmin(np.linalg.norm(dst - p, axis=1))) if dst.shape[0] else 0
    return idx, "nearest"


def divertor_latch_s(history_csv: Path, ip_div_A: float = 3.3e6) -> float | None:
    """First history time at which |Ip| reaches the divertor threshold."""
    if not history_csv.is_file():
        return None
    lines = history_csv.read_text().splitlines()
    if len(lines) < 2:
        return None
    hdr = lines[0].split(",")
    if "time_ms" not in hdr or "ip_A" not in hdr:
        return None
    it, ii = hdr.index("time_ms"), hdr.index("ip_A")
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) <= max(it, ii):
            continue
        try:
            t_ms = float(parts[it])
            ip = float(parts[ii])
        except ValueError:
            continue
        if abs(ip) >= abs(ip_div_A):
            return t_ms * 1.0e-3
    return None


def load_handoff(directory: str | Path, units: UnitScale, cedes_passive_rz=None) -> Handoff:
    directory = Path(directory)
    equil = load_equil_txt(directory / "equil.txt", units)
    # A negative file current is the classic DINA sign (KMC uses −I). A positive
    # file Ip is already the scr_data sign, which CEDES uses. Scales stay positive.
    polarity = -1.0 if float(equil.Ip) < 0.0 else 1.0
    I_circ = polarity * np.asarray(equil.I_circ, dtype=np.float64)
    I_pass = polarity * np.asarray(equil.I_pass, dtype=np.float64)
    scalars = {}
    sp = directory / "scalars.json"
    if sp.is_file():
        scalars = json.loads(sp.read_text())
    vpath = directory / "vchopper.npy"
    vchopper = np.load(vpath) if vpath.is_file() else np.zeros(0)
    r_grid, z_grid = _grid_m(directory)
    if cedes_passive_rz is None or I_pass.size == 0:
        passive_map = np.arange(I_pass.size)
        how = "identity" if I_pass.size else "empty"
    else:
        # Without a separate DINA centre list the file order is the machine order.
        dst = np.asarray(cedes_passive_rz, dtype=np.float64).reshape(-1, 2)
        if dst.shape[0] == I_pass.size:
            passive_map = np.arange(I_pass.size)
            how = "identity-count"
        else:
            passive_map, how = map_passives(dst[: I_pass.size] if dst.shape[0] else np.zeros((0, 2)), dst)
            how = f"count-{I_pass.size}-vs-{dst.shape[0]}"
    t_div = divertor_latch_s(directory.parent / "history.csv")
    return Handoff(
        t_ms=float(equil.t_ms),
        Ip=abs(float(equil.Ip)),
        s_nodes=np.asarray(equil.s_nodes),
        pprime=np.asarray(equil.pprime),
        ffprime=np.asarray(equil.ffprime),
        I_circ=I_circ,
        I_pass=I_pass,
        R_mag=float(equil.R_mag),
        Z_mag=float(equil.Z_mag),
        psi=np.asarray(equil.psi),
        psi_pl=np.asarray(equil.psi_pl),
        a_m=float(equil.a_m),
        nR=int(equil.nR),
        nZ=int(equil.nZ),
        scalars=scalars,
        profiles=_load_profiles(directory),
        vchopper=np.asarray(vchopper, dtype=np.float64),
        r_grid_m=r_grid,
        z_grid_m=z_grid,
        passive_map=passive_map,
        passive_map_how=how,
        t_div_s=t_div,
        directory=directory,
    )


def to_eV(values) -> np.ndarray:
    """DINA temperatures are keV when the profile is below 100."""
    v = np.asarray(values, dtype=np.float64)
    if v.size and np.nanmax(np.abs(v)) < 100.0:
        return v * 1.0e3
    return v


def to_m3(values) -> np.ndarray:
    """DINA densities are in 10^19 m^-3 when the profile is a small number."""
    v = np.asarray(values, dtype=np.float64)
    if v.size and np.nanmax(np.abs(v)) < 1.0e6:
        return v * 1.0e19
    return v


def sqrt_psi_n(psi) -> np.ndarray | None:
    p = np.asarray(psi, dtype=np.float64).ravel()
    if p.size < 2:
        return None
    den = float(p[-1] - p[0])
    if abs(den) < 1.0e-12:
        return None
    return np.sqrt(np.clip((p - p[0]) / den, 0.0, 1.0))
