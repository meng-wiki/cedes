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


def load_shaped(path: Path, n_state: int, n_in: int, n_out: int) -> StateSpace | None:
    """A headerless ``(n_state + n_out) × (n_state + n_in)`` matrix, row-major.

    ``contr_lim_vs3_10ms.flat`` and ``contr_div_vs3_10ms*.flat`` are stored this
    way: the whole file is the matrix, and the state count is the one in the
    file name (50), not a leading integer. The vertical files keep the leading
    count and still go through :func:`load_flat`.
    """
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
    n_state, n_in, n_out = int(n_state), int(n_in), int(n_out)
    rows, cols = n_state + n_out, n_state + n_in
    body = np.asarray(nums, dtype=np.float64)
    if n_state < 1 or body.size != rows * cols:
        return None
    mat = body.reshape(rows, cols)
    n = n_state
    return StateSpace(
        A=mat[:n, :n], B=mat[:n, n:], C=mat[n:, :n], D=mat[n:, n:],
        x=np.zeros(n), source=str(path),
    )


@dataclass
class SampleHold:
    """Step a discrete block on its own period and hold the output in between.

    The 10 ms shape matrices must not be advanced on every 8 ms plasma step.
    The first call emits one update; later calls advance once per elapsed period.
    """

    block: StateSpace
    period_s: float = 0.01
    acc: float = 0.0
    y: np.ndarray | None = None
    n_updates: int = 0

    def reset(self) -> None:
        self.block.reset()
        self.acc = 0.0
        self.y = None
        self.n_updates = 0

    def step(self, u, dt_s: float) -> np.ndarray:
        dt_s = max(float(dt_s), 0.0)
        if self.y is None:
            self.y = np.asarray(self.block.step(u), dtype=np.float64).copy()
            self.n_updates = 1
            self.acc = 0.0
        self.acc += dt_s
        while self.acc >= self.period_s - 1e-12:
            self.acc -= self.period_s
            self.y = np.asarray(self.block.step(u), dtype=np.float64).copy()
            self.n_updates += 1
        return self.y


def substep(block: StateSpace, u, dt_s: float, period_s: float) -> np.ndarray:
    """Advance ``block`` in slices of ``period_s`` across one plasma step.

    The vertical discrete model in ``t15_2`` runs at the 2 ms sample time.
    The same measurement is held across the slices.
    """
    period = max(float(period_s), 1e-4)
    n = max(1, int(round(max(float(dt_s), 0.0) / period)))
    y = np.zeros(block.D.shape[0])
    for _ in range(n):
        y = np.asarray(block.step(u), dtype=np.float64)
    return y


def bumpless_state(block: StateSpace, u0, y_target) -> tuple[np.ndarray, float]:
    """Least-squares state whose one step matches a measured output.

    Solves ``[(I − A); C] x = [B u0; y* − D u0]``. The relative residual is
    ``|C x + D u0 − y*| / max(|y*|, 1)``. The caller drops the state when that
    residual is large; this function still returns the minimum-norm solution.
    """
    u0 = np.asarray(u0, dtype=np.float64).ravel()
    y = np.asarray(y_target, dtype=np.float64).ravel()
    A = np.asarray(block.A, dtype=np.float64)
    B = np.asarray(block.B, dtype=np.float64)
    C = np.asarray(block.C, dtype=np.float64)
    D = np.asarray(block.D, dtype=np.float64)
    n = int(A.shape[0])
    eye = np.eye(n, dtype=np.float64)
    rhs_x = B @ u0 if n else np.zeros(0)
    rhs_y = y - D @ u0
    if n == 0:
        pred = D @ u0
        rel = float(np.linalg.norm(pred - y) / max(float(np.linalg.norm(y)), 1.0))
        return np.zeros(0), rel
    mat = np.vstack([eye - A, C])
    rhs = np.concatenate([rhs_x, rhs_y])
    x, *_ = np.linalg.lstsq(mat, rhs, rcond=None)
    x = np.asarray(x, dtype=np.float64).ravel()
    pred = C @ x + D @ u0
    rel = float(np.linalg.norm(pred - y) / max(float(np.linalg.norm(y)), 1.0))
    return x, rel


def shape_input(diverted: bool, kappa_err: float, gap_err_m, k_g4: float,
                ip_err_MA: float, coil_err_MA) -> np.ndarray:
    """The 20-vector assembled in ``t15_2`` ``<S17>/1``.

    Errors are measured minus reference, as in the generated sums. On the
    limiter the elongation error, g3, g4 and g5 are used and g6 is forced to
    zero (``Constant2 = 0``). On the divertor the six gap errors occupy the
    first six entries. Entry 7 is the plasma-current error in MA. Entries
    8–18 are the eleven coil-current errors. Entries 1, 6 and 19 stay zero.
    """
    g = np.asarray(gap_err_m, dtype=np.float64).ravel()
    coils = np.asarray(coil_err_MA, dtype=np.float64).ravel()
    u = np.zeros(20, dtype=np.float64)
    if diverted:
        n = min(6, g.size)
        u[:n] = g[:n]
    else:
        u[0] = float(kappa_err)
        if g.size > 2:
            u[2] = g[2]
        if g.size > 3:
            u[3] = g[3] * float(k_g4)
        if g.size > 4:
            u[4] = g[4]
    u[7] = float(ip_err_MA)
    n_c = min(11, coils.size)
    u[8:8 + n_c] = coils[:n_c]
    return u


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
