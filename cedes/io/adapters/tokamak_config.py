"""Read the EXL-50U coil/vessel text description."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cedes.machine.schema import (
    Circuit,
    Coil,
    FluxLoop,
    GridSpec,
    Limiter,
    MachineDescription,
    MagneticProbe,
    PassiveElement,
    filamentize_rectangle,
)


def _next(lines: list[str], i: int) -> tuple[int, str]:
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        raise ValueError(f"unexpected end of machine file at line {i}")
    return i + 1, lines[i].strip()


def parse_gridrange(path: Path, nR: int = 65, nZ: int = 129) -> GridSpec:
    vals = [float(x) for x in Path(path).read_text().split() if x.strip()]
    if len(vals) >= 6:
        zmin, zmax, rmin, rmax = vals[2], vals[3], vals[4], vals[5]
    elif len(vals) >= 4:
        zmin, zmax, rmin, rmax = vals[0], vals[1], vals[2], vals[3]
    else:
        raise ValueError(f"unrecognised grid file: {path}")
    return GridSpec(Rmin=rmin, Rmax=rmax, Zmin=zmin, Zmax=zmax, nR=int(nR), nZ=int(nZ))


def load_machine(tokamak_config: str | Path, gridrange: str | Path | None = None,
                 nR: int = 65, nZ: int = 129) -> MachineDescription:
    path = Path(tokamak_config)
    lines = path.read_text().splitlines()
    i = 0
    coils: list[Coil] = []
    circuits_res: list[float] = []
    passives: list[PassiveElement] = []
    limiter: list[tuple[float, float]] = []
    loops: list[FluxLoop] = []
    probes: list[MagneticProbe] = []
    probe_segments = 1
    grid = GridSpec(nR=int(nR), nZ=int(nZ))

    while i < len(lines):
        raw = lines[i].strip()
        key = raw.split()[0].lower() if raw else ""
        i += 1
        if not raw:
            continue
        if key.startswith("coils"):
            i, line = _next(lines, i)
            n_coil = int(line.split()[0])
            for _ in range(n_coil):
                i, name = _next(lines, i)
                i, meta = _next(lines, i)
                nR_fil, nZ_fil, nt, pf_num = [int(float(x)) for x in meta.split()[:4]]
                i, geom = _next(lines, i)
                Rc, Zc, W, H, alpha, beta = [float(x) for x in geom.split()[:6]]
                R_fil, Z_fil = filamentize_rectangle(Rc, Zc, W, H, nR_fil, nZ_fil, alpha, beta)
                coils.append(Coil(
                    name=name, R_fil=R_fil, Z_fil=Z_fil,
                    dR=W / max(nR_fil, 1), dZ=H / max(nZ_fil, 1),
                    turns_signed=float(nt), circuit=int(pf_num),
                    nR_fil=nR_fil, nZ_fil=nZ_fil,
                    Rc=Rc, Zc=Zc, W=W, H=H, alpha=alpha, beta=beta,
                ))
        elif key.startswith("res_pf"):
            i, line = _next(lines, i)
            n_c = int(line.split()[0])
            for _ in range(n_c):
                i, line = _next(lines, i)
                circuits_res.append(float(line.split()[0]))
        elif key.startswith("vessel"):
            i, line = _next(lines, i)
            n_ves = int(line.split()[0])
            for _ in range(n_ves):
                i, name = _next(lines, i)
                i, meta = _next(lines, i)
                ndl, ndh, nt, _idx = [int(float(x)) for x in meta.split()[:4]]
                i, geom = _next(lines, i)
                Rc, Zc, W, H, alpha, beta = [float(x) for x in geom.split()[:6]]
                R_fil, Z_fil = filamentize_rectangle(Rc, Zc, W, H, ndl, ndh, alpha, beta)
                passives.append(PassiveElement(
                    name=name, R=Rc, Z=Zc,
                    dR=W / max(ndl, 1), dZ=H / max(ndh, 1),
                    resistance=0.0, R_fil=R_fil, Z_fil=Z_fil,
                    turns_signed=float(nt), nR_fil=ndl, nZ_fil=ndh,
                    W=W, H=H, alpha=alpha, beta=beta,
                ))
        elif key.startswith("res_ves"):
            i, line = _next(lines, i)
            n_ves = int(line.split()[0])
            for k in range(n_ves):
                i, line = _next(lines, i)
                if k < len(passives):
                    passives[k].resistance = float(line.split()[0])
        elif key.startswith("limiter"):
            i, line = _next(lines, i)
            n_lim = int(line.split()[0])
            for _ in range(n_lim):
                i, line = _next(lines, i)
                r, z = [float(x) for x in line.split()[:2]]
                limiter.append((r, z))
        elif "area" in key:
            i, line = _next(lines, i)
            r1, r2 = [float(x) for x in line.split()[:2]]
            i, line = _next(lines, i)
            z1, z2 = [float(x) for x in line.split()[:2]]
            grid = GridSpec(Rmin=r1, Rmax=r2, Zmin=z1, Zmax=z2, nR=int(nR), nZ=int(nZ))
        elif key.startswith("loops"):
            i, line = _next(lines, i)
            n_loop = int(line.split()[0])
            for _ in range(n_loop):
                i, line = _next(lines, i)
                r, z = [float(x) for x in line.split()[:2]]
                loops.append(FluxLoop(R=r, Z=z))
        elif key.startswith("probes"):
            i, line = _next(lines, i)
            parts = line.split()
            n_probe = int(parts[0])
            probe_segments = int(parts[1]) if len(parts) > 1 else 1
            for _ in range(n_probe):
                i, line = _next(lines, i)
                r, z, ang, length = [float(x) for x in line.split()[:4]]
                probes.append(MagneticProbe(
                    R=r, Z=z, angle=ang, length=length, n_segments=probe_segments,
                ))

    if gridrange is not None:
        grid = parse_gridrange(Path(gridrange), nR=nR, nZ=nZ)

    n_circ = max(len(circuits_res), max((c.circuit for c in coils), default=0))
    while len(circuits_res) < n_circ:
        circuits_res.append(0.0)
    circuits = []
    for ic in range(n_circ):
        ids = [k for k, c in enumerate(coils) if c.circuit == ic + 1]
        name = "+".join(coils[k].name for k in ids) if ids else f"C{ic + 1}"
        circuits.append(Circuit(name=name, coil_ids=ids, resistance=circuits_res[ic]))
    return MachineDescription(
        name=path.parent.name,
        coils=coils,
        circuits=circuits,
        passives=passives,
        limiter=Limiter(
            R=np.asarray([p[0] for p in limiter], dtype=np.float64),
            Z=np.asarray([p[1] for p in limiter], dtype=np.float64),
        ),
        grid=grid,
        loops=loops,
        probes=probes,
        probe_segments=int(probe_segments),
    )
