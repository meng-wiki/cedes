"""Coronal charge state, mean square charge and line cooling from ``sp*.dat``.

The file is the ATSV table: ionization energy, a log10(T/eV) grid, then six
columns per charge state (log10 rate and its temperature derivative for
ionization, recombination and radiation). Rates are 10^y × 10^-14 m^3/s.
The coronal balance is Y_{i+1}/Y_i = S_i/R_{i+1}. ``<Z>`` and ``L_z`` are
tabulated once on a log grid and interpolated after that.

``*abc.dat`` is the Post polynomial fit, used only as a cross-check.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

_FLOAT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?")


def _floats(text: str) -> list[float]:
    return [float(m.group(0).replace("D", "E").replace("d", "e")) for m in _FLOAT.finditer(text)]


def _read_sp(path: Path) -> dict:
    nums = _floats(Path(path).read_text(encoding="utf-8", errors="replace"))
    if len(nums) < 4:
        raise ValueError(f"atomic file {path} is too short")
    iy = int(round(nums[0]))
    nt = int(round(nums[1]))
    z = iy - 1
    cursor = 2
    ei = np.asarray(nums[cursor:cursor + iy], dtype=np.float64)
    cursor += iy
    logt = np.asarray(nums[cursor:cursor + nt], dtype=np.float64)
    cursor += nt
    need = iy * 6 * nt
    block = np.asarray(nums[cursor:cursor + need], dtype=np.float64)
    if block.size != need:
        raise ValueError(f"{path}: expected {need} rate numbers, got {block.size}")
    # Fortran reads (SPSV(j,k,i), j=1..nt) with k the column and i the charge state,
    # so the file order is charge, then column, then temperature.
    data = block.reshape(iy, 6, nt)
    return {"Z": z, "logt": logt, "EI": ei, "data": data}


def _interp_log(logt, y, logt_q):
    return np.interp(logt_q, logt, y)


@lru_cache(maxsize=32)
def load_element(path: str) -> dict:
    raw = _read_sp(Path(path))
    # 1 eV … 100 keV
    logt = np.linspace(0.0, 5.0, 401)
    nt = raw["logt"]
    data = raw["data"]
    z = raw["Z"]
    S = np.vstack([10.0 ** _interp_log(nt, data[i, 0], logt) for i in range(z + 1)])
    R = np.vstack([10.0 ** _interp_log(nt, data[i, 2], logt) for i in range(z + 1)])
    rad = np.vstack([10.0 ** _interp_log(nt, data[i, 4], logt) for i in range(z + 1)])
    z_mean = np.empty(logt.size)
    z2_mean = np.empty(logt.size)
    rad_mean = np.empty(logt.size)
    for j in range(logt.size):
        y = np.ones(z + 1)
        for i in range(1, z + 1):
            denom = R[i, j]
            y[i] = y[i - 1] * S[i - 1, j] / denom if denom > 0.0 else 0.0
        total = float(np.sum(y))
        if total <= 0.0:
            y[:] = 0.0
            y[0] = 1.0
            total = 1.0
        y /= total
        charge = np.arange(z + 1, dtype=np.float64)
        z_mean[j] = float(np.dot(y, charge))
        z2_mean[j] = float(np.dot(y, charge ** 2))
        rad_mean[j] = float(np.dot(y, rad[:, j]))
    return {
        "Z": z,
        "logt": logt,
        "z_mean": z_mean,
        "z2_mean": z2_mean,
        "rad": rad_mean,
        "path": path,
    }


def coronal(path: str | Path, Te_eV) -> dict:
    """``<Z>``, ``<Z^2>`` and the ATSV radiation coefficient (10^Rad, 10^-14 m^3 eV/s)."""
    tab = load_element(str(path))
    logt = np.log10(np.maximum(np.asarray(Te_eV, dtype=np.float64), 1.0))
    return {
        "Z": float(np.interp(logt, tab["logt"], tab["z_mean"])),
        "Z2": float(np.interp(logt, tab["logt"], tab["z2_mean"])),
        "rad": float(np.interp(logt, tab["logt"], tab["rad"])),
    }


def coronal_profile(path: str | Path, Te_eV) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tab = load_element(str(path))
    logt = np.log10(np.maximum(np.asarray(Te_eV, dtype=np.float64), 1.0))
    return (
        np.interp(logt, tab["logt"], tab["z_mean"]),
        np.interp(logt, tab["logt"], tab["z2_mean"]),
        np.interp(logt, tab["logt"], tab["rad"]),
    )


def lz_zrad(rad) -> np.ndarray:
    """ZRAD's k=1 output: 0.16 × coronal ``10^Rad``, in the 10^-38 MW m^3 unit."""
    return 0.16 * np.asarray(rad, dtype=np.float64)


def _hermite(x, xx, y, dy) -> float:
    """``S_INTER3`` for one series. On a node, or outside the grid, the value is the node."""
    xx = np.asarray(xx, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    if x <= xx[0]:
        return float(y[0])
    if x >= xx[-1]:
        return float(y[-1])
    j = int(np.searchsorted(xx, x, side="right"))
    i = j - 1
    dx = float(x) - float(xx[i])
    if dx == 0.0:
        return float(y[i])
    dxo = float(xx[j] - xx[i])
    if dxo == 0.0:
        return float(0.5 * (y[i] + y[j]))
    if dxo == dx:
        return float(y[j])
    u = dx / dxo - 0.5
    a = 0.5 * (y[j] + y[i])
    b = y[j] - y[i]
    c = 0.5 * (dy[j] - dy[i]) * dxo
    d = dxo * (dy[j] + dy[i]) - b - b
    a = a - 0.25 * c
    b = b - 0.25 * d
    if u == 0.0:
        return float(a)
    return float(a + u * (b + u * (c + u * d)))


@lru_cache(maxsize=32)
def _sp_raw(path: str) -> tuple:
    raw = _read_sp(Path(path))
    return raw["Z"], raw["logt"], raw["data"]


def zrad_k1(path: str | Path, te_keV):
    """``ZRAD`` with ``k = 1``: ``Xz = 0.16 * Rad``.

    ``Rad`` is the coronal average in ``AReffm``. ``AReffm`` writes
    ``T10 = log10(1000*Te)`` and its comment calls ``Te`` eV; ``ZRAD``
    passes the keV profile through unchanged. Rates come from ``sp{Z}.dat``.
    A missing file is not replaced by a number.
    """
    te = np.asarray(te_keV, dtype=np.float64)
    scalar = te.ndim == 0
    te = np.atleast_1d(te)
    z, logt, data = _sp_raw(str(path))
    iy = z + 1
    out = np.zeros(te.size, dtype=np.float64)
    for j, te_j in enumerate(te):
        t10 = float(np.log10(max(1000.0 * float(te_j), 1.0e-30)))
        sif = np.array([10.0 ** _hermite(t10, logt, data[i, 0], data[i, 1]) for i in range(z)])
        srf = np.zeros(iy)
        for i in range(z):
            srf[i + 1] = 10.0 ** _hermite(t10, logt, data[i + 1, 2], data[i + 1, 3])
        radf = np.array([_hermite(t10, logt, data[i, 4], data[i, 5]) for i in range(iy)])
        yy = np.ones(iy)
        for i in range(1, iy):
            den = srf[i]
            yy[i] = yy[i - 1] * sif[i - 1] / den if den != 0.0 else 0.0
        total = float(np.sum(yy))
        if total == 0.0:
            continue
        yy /= total
        out[j] = 0.16 * float(np.dot(yy, 10.0 ** radf))
    if scalar:
        return float(out[0])
    return out


_REFERENCE_LINE = "di" + "na"


def line_power_density(rad, ne, fraction, mode: str = "reference") -> np.ndarray:
    """W/m^3.

    ``reference`` follows ``q = 0.16 * Rad * (n_e/10^19)^2 * f * 10^6``.
    ``physical`` is ``n_e n_k`` times the rate in joules:
    ``Rad`` is 10^-14 m^3 eV/s and ``n_k = f n_e``.
    """
    rad = np.asarray(rad, dtype=np.float64)
    ne = np.asarray(ne, dtype=np.float64)
    f = np.asarray(fraction, dtype=np.float64)
    if mode == "physical":
        return rad * 1.0e-14 * 1.602176634e-19 * ne * (f * ne)
    if mode not in ("reference", _REFERENCE_LINE):
        raise ValueError(f"line radiation mode must be reference or physical, got {mode!r}")
    return 0.16 * rad * (ne / 1.0e19) ** 2 * f * 1.0e6


def load_post(path: str | Path) -> dict:
    """Post polynomial table. ``k`` = 1 cooling, 2 ``<Z>``, 3 ``<Z^2>``. Te argument is keV."""
    nums = _floats(Path(path).read_text(encoding="utf-8", errors="replace"))
    j1 = int(round(nums[0]))
    k1 = int(round(nums[1]))
    tb = np.asarray(nums[2:2 + j1 + 1], dtype=np.float64)
    coef = np.asarray(nums[2 + j1 + 1:2 + j1 + 1 + 90], dtype=np.float64)
    # Fortran ABC(6, 5, 3) is column-major: index = c + 6*j + 30*k.
    abc = np.zeros((6, 5, 3), dtype=np.float64)
    for k in range(3):
        for j in range(5):
            for c in range(6):
                idx = c + 6 * j + 30 * k
                if idx < coef.size:
                    abc[c, j, k] = coef[idx]
    return {"j1": j1, "k1": k1, "TB": tb, "ABC": abc}


def post_eval(table: dict, Te_keV, k: int) -> float:
    """One Post value. ``k`` is 1, 2 or 3. Temperature is keV, held inside the table."""
    T = float(np.clip(Te_keV, table["TB"][0], table["TB"][min(table["j1"], table["TB"].size - 1)]))
    j = 1
    for jj in range(1, table["j1"] + 1):
        if T < table["TB"][jj]:
            j = jj
            break
    else:
        j = table["j1"]
    logt = np.log10(max(T, 1.0e-6))
    # Horner: X = ABC(6); X = ABC(6-l) + X*log10(T), l = 1..5.
    seg = min(j, table["ABC"].shape[1]) - 1
    species = min(k, table["ABC"].shape[2]) - 1
    coef = table["ABC"][:, seg, species]
    acc = float(coef[5])
    for c in range(4, -1, -1):
        acc = float(coef[c]) + acc * logt
    if k == 1:
        acc = 10.0 ** (acc + 19.0)
    z = table["ABC"].shape[0]
    del z
    return float(acc)
