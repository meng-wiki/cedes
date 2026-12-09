"""G-EQDSK writer and a reader that returns ψ.

The format is the 2004-character Fortran record used by EFIT. The reader is
only required to reproduce ψ, which is what the round-trip test checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _fmt(values) -> str:
    flat = np.asarray(values, dtype=np.float64).ravel()
    lines = []
    for i in range(0, flat.size, 5):
        lines.append("".join(f"{v:16.9E}" for v in flat[i:i + 5]))
    return "\n".join(lines)


def write_eqdsk(path, R, Z, psi, p, F, FFprime, pprime, q, n_bound, n_wall,
                R_bound, Z_bound, R_wall, Z_wall, R_axis, Z_axis, psi_axis, psi_b,
                Ip, B0, R0) -> None:
    path = Path(path)
    nR = int(np.asarray(R).size)
    nZ = int(np.asarray(Z).size)
    header = f"{'CEDES':8}{'ITER':8}{0:4d}{nR:4d}{nZ:4d}"
    header = header[:48].ljust(48)
    scalars = [
        float(R[0]), float(R[-1]), float(Z[0]), float(R0),
        float(Z_axis) if False else float(R_axis),
    ]
    # Standard order: rdim, zdim, rcentr, rleft, zmid
    rdim = float(R[-1] - R[0])
    zdim = float(Z[-1] - Z[0])
    block1 = [rdim, zdim, float(R0), float(R[0]), 0.5 * (float(Z[0]) + float(Z[-1]))]
    block2 = [float(R_axis), float(Z_axis), float(psi_axis), float(psi_b), float(B0)]
    block3 = [float(Ip), float(psi_axis), 0.0, float(R_axis), 0.0]
    block4 = [float(Z_axis), 0.0, float(psi_b), 0.0, 0.0]
    psi_a = np.asarray(psi, dtype=np.float64)
    # G-EQDSK stores ψ(R varying fastest? actually Z is the inner Fortran index,
    # written with R varying slowest in some codes). EFIT writes j (Z) as the
    # inner index of a Fortran (nw, nh) array, so the file order is Z fastest
    # if we transpose. We write C-order (nR, nZ) flattened with Z fastest:
    # psi[iR, iZ] stored with iZ fastest matches Fortran (nw, nh) if the first
    # index is R. Fortran column-major of psi(nR, nZ) is Z fastest when the
    # second index is Z. np.asarray(psi).ravel(order="F") if psi is (nR, nZ)
    # with Z the second axis... order F of shape (nR, nZ) varies nR first.
    # EFIT's psi(nw, nh) varies nw (R) first. So ravel order C of psi.T if we
    # stored (nZ, nR), or ravel order F of (nR, nZ). Use order F.
    body = [
        _fmt(block1), _fmt(block2), _fmt(block3), _fmt(block4),
        _fmt(F), _fmt(p), _fmt(FFprime), _fmt(pprime),
        _fmt(np.asarray(psi).ravel(order="F")),
        _fmt(q),
    ]
    nbb = int(n_bound)
    nww = int(n_wall)
    tail = [f"{nbb:5d}{nww:5d}"]
    bound = np.column_stack([np.asarray(R_bound), np.asarray(Z_bound)]).ravel()
    wall = np.column_stack([np.asarray(R_wall), np.asarray(Z_wall)]).ravel()
    text = header + "\n" + "\n".join(body) + "\n" + tail[0] + "\n" + _fmt(bound) + "\n" + _fmt(wall) + "\n"
    path.write_text(text)


def _numbers(text: str) -> np.ndarray:
    raw = text.replace("D", "E").replace("d", "e")
    # Records are 16 characters wide and may not have a separator.
    vals = []
    for line in raw.splitlines():
        line = line.rstrip("\n")
        if not line.strip():
            continue
        if len(line) >= 16 and line[:16].strip()[:1] in "+-0123456789.":
            for i in range(0, len(line) - 15, 16):
                chunk = line[i:i + 16].strip()
                if chunk:
                    vals.append(float(chunk))
        else:
            vals.extend(float(x) for x in line.split())
    return np.asarray(vals, dtype=np.float64)


def read_psi(path, nR: int, nZ: int) -> np.ndarray:
    """ψ in the same (nR, nZ) layout ``write_eqdsk`` used."""
    lines = Path(path).read_text().splitlines()
    # Skip the 48-character header line. Five scalars × 4 lines = 20 numbers,
    # then F, p, FF', p' of length nR each, then ψ of length nR*nZ.
    nums = _numbers("\n".join(lines[1:]))
    start = 20 + 4 * nR
    psi = nums[start:start + nR * nZ]
    if psi.size != nR * nZ:
        raise ValueError(f"eqdsk ψ length {psi.size}, expected {nR * nZ}")
    return psi.reshape((nR, nZ), order="F")
