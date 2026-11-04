"""Discrete state-space blocks, and a PI stand-in when a matrix file is missing.

A ``.flat`` file starts with the state count N and then an
(N + n_out) by (N + n_in) matrix, row-major. The top N rows advance the state
and the bottom n_out rows are the output. When the file is absent or the shape
does not match, the caller is told to use :class:`CoilCurrentPI` instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class StateSpace:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    x: np.ndarray
    source: str

    @property
    def n_state(self) -> int:
        return int(self.A.shape[0])

    def reset(self) -> None:
        self.x[:] = 0.0

    def step(self, u) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        y = self.C @ self.x + self.D @ u
        self.x = self.A @ self.x + self.B @ u
        return y


def load_flat(path: Path, n_in: int, n_out: int) -> StateSpace | None:
    """Return a block, or None when the file is missing or the shape does not factor."""
    path = Path(path)
    if not path.is_file():
        return None
    nums = []
    for line in path.read_text().splitlines():
        for tok in line.split():
            try:
                nums.append(float(tok))
            except ValueError:
                return None
    if not nums:
        return None
    n = int(round(nums[0]))
    body = np.asarray(nums[1:], dtype=np.float64)
    rows, cols = n + int(n_out), n + int(n_in)
    if n < 0 or body.size != rows * cols:
        return None
    mat = body.reshape(rows, cols)
    A = mat[:n, :n] if n else np.zeros((0, 0))
    B = mat[:n, n:] if n else np.zeros((0, n_in))
    C = mat[n:, :n] if n else np.zeros((n_out, 0))
    D = mat[n:, n:]
    return StateSpace(A=A, B=B, C=C, D=D, x=np.zeros(n), source=str(path))


def load_abcd(directory: Path, stem: str) -> StateSpace | None:
    """Four files a_*.flat, b_*.flat, c_*.flat, d_*.flat."""
    directory = Path(directory)
    paths = [directory / f"{p}_{stem}.flat" for p in ("a", "b", "c", "d")]
    if not all(p.is_file() for p in paths):
        return None

    def one(path):
        nums = [float(t) for line in path.read_text().splitlines() for t in line.split()]
        return np.asarray(nums, dtype=np.float64)

    a, b, c, d = map(one, paths)
    # Infer dimensions: A is square, B is n × n_in, C is n_out × n, D is n_out × n_in.
    n = int(round(np.sqrt(a.size)))
    if n * n != a.size or b.size % max(n, 1) != 0:
        return None
    n_in = b.size // n if n else int(np.sqrt(d.size))
    n_out = c.size // n if n else (d.size // max(n_in, 1))
    if d.size != n_out * n_in:
        return None
    return StateSpace(
        A=a.reshape(n, n), B=b.reshape(n, n_in), C=c.reshape(n_out, n), D=d.reshape(n_out, n_in),
        x=np.zeros(n), source=str(directory / stem),
    )


@dataclass
class CoilCurrentPI:
    """Voltage command from the coil-current error. Used when a KMC matrix is unavailable."""

    n: int
    kp: float = 1.0e-3
    ki: float = 1.0e-2
    integ: np.ndarray = field(default=None)
    source: str = "cedes-pi"

    def __post_init__(self):
        if self.integ is None:
            self.integ = np.zeros(self.n)

    def reset(self) -> None:
        self.integ[:] = 0.0

    def step(self, i_ref, i_meas, dt: float) -> np.ndarray:
        err = np.asarray(i_ref, dtype=np.float64) - np.asarray(i_meas, dtype=np.float64)
        self.integ += err * float(dt)
        return self.kp * err + self.ki * self.integ


@dataclass
class GapPI:
    """Least-squares map from gap errors onto the eleven poloidal voltage commands.

    ``decouple`` is (n_gap, n_coil). The output is the coil-current increment
    converted to a voltage by ``kp``. This is the stand-in when a matrix file is missing.
    """

    decouple: np.ndarray
    kp: float = 50.0
    source: str = "cedes-gap-pi"

    def reset(self) -> None:
        return None

    def step(self, gap_err) -> np.ndarray:
        e = np.asarray(gap_err, dtype=np.float64).ravel()
        M = np.asarray(self.decouple, dtype=np.float64)
        # least squares: M @ v ≈ e, v length n_coil
        v, *_ = np.linalg.lstsq(M, e, rcond=None)
        return self.kp * v


def open_controller(directory: Path, filename: str, n_in: int, n_out: int, stem: str | None = None):
    """Prefer the named flat file, then an ABCD stem, else None."""
    directory = Path(directory)
    block = load_flat(directory / filename, n_in, n_out)
    if block is not None:
        return block, "flat"
    if stem:
        block = load_abcd(directory, stem)
        if block is not None and block.D.shape == (n_out, n_in):
            return block, "abcd"
        if block is not None:
            return None, f"abcd-shape-{block.D.shape}"
    return None, "missing"
