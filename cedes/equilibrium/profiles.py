"""Monotone piecewise-cubic profiles of p' and FF' versus s = √ψ_N."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_S = 65


def _register(cls):
    try:
        from jax.tree_util import register_dataclass
        return register_dataclass(cls)
    except Exception:
        return cls


@_register
@dataclass(frozen=True)
class ProfileSpec:
    """Both derivatives live on ``s_nodes`` (length ``N_S``, from 0 to 1)."""

    s_nodes: np.ndarray
    pprime: np.ndarray
    ffprime: np.ndarray
    Ip_target: float
    F_edge: float


def make_profile(s_nodes, pprime, ffprime, Ip_target: float, F_edge: float) -> ProfileSpec:
    s = np.linspace(0.0, 1.0, N_S)
    pp = resample(s_nodes, pprime, s)
    ff = resample(s_nodes, ffprime, s)
    return ProfileSpec(
        s_nodes=s, pprime=pp, ffprime=ff,
        Ip_target=float(Ip_target), F_edge=float(F_edge),
    )


def resample(s_src, y_src, s_dst) -> np.ndarray:
    """PCHIP resample. Endpoint slopes follow Fritsch–Carlson."""
    x = np.asarray(s_src, dtype=np.float64).ravel()
    y = np.asarray(y_src, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    order = np.argsort(x)
    x, y = x[order], y[order]
    keep = np.concatenate([[True], np.diff(x) > 1e-12])
    x, y = x[keep], y[keep]
    if x.size < 2:
        return np.full(np.asarray(s_dst).shape, float(y[0]) if y.size else 0.0)
    m = _slopes_np(x, y)
    return _eval_np(np.asarray(s_dst, dtype=np.float64), x, y, m)


def _slopes_np(x, y):
    h = np.diff(x)
    d = np.diff(y) / np.maximum(h, 1e-30)
    n = y.size
    m = np.zeros(n)
    if n == 2:
        m[:] = d[0]
        return m
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    m[1:-1] = np.where(
        d[1:] * d[:-1] <= 0.0,
        0.0,
        (w1 + w2) / (w1 / np.maximum(np.abs(d[:-1]), 1e-30) * np.sign(d[:-1] + 1e-30)
                     + w2 / np.maximum(np.abs(d[1:]), 1e-30) * np.sign(d[1:] + 1e-30)),
    )
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if m0 * d[0] <= 0.0:
        m0 = 0.0
    elif d[0] * d[1] <= 0.0 and abs(m0) > 3.0 * abs(d[0]):
        m0 = 3.0 * d[0]
    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    if mn * d[-1] <= 0.0:
        mn = 0.0
    elif d[-1] * d[-2] <= 0.0 and abs(mn) > 3.0 * abs(d[-1]):
        mn = 3.0 * d[-1]
    m[0] = m0
    m[-1] = mn
    return m


def _eval_np(s, x, y, m):
    s = np.clip(s, x[0], x[-1])
    i = np.clip(np.searchsorted(x, s, side="right") - 1, 0, x.size - 2)
    h = np.diff(x)
    t = (s - x[i]) / np.maximum(h[i], 1e-30)
    t2, t3 = t * t, t * t * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


def slopes_fc(x, y):
    """Fritsch–Carlson slopes. Same arithmetic as ``_slopes_np``, including the endpoint test.

    ``_slopes_jax`` divides by the slope itself and is not a substitute.
    """
    import jax.numpy as jnp
    x = jnp.asarray(x, dtype=jnp.float64).ravel()
    y = jnp.asarray(y, dtype=jnp.float64).ravel()
    h = jnp.diff(x)
    d = jnp.diff(y) / jnp.maximum(h, 1e-30)
    if int(y.shape[0]) == 2:
        return jnp.broadcast_to(d[0], y.shape)
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    m_int = jnp.where(
        d[1:] * d[:-1] <= 0.0,
        0.0,
        (w1 + w2) / (w1 / jnp.maximum(jnp.abs(d[:-1]), 1e-30) * jnp.sign(d[:-1] + 1e-30)
                     + w2 / jnp.maximum(jnp.abs(d[1:]), 1e-30) * jnp.sign(d[1:] + 1e-30)),
    )
    m = jnp.zeros_like(y).at[1:-1].set(m_int)
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    m0 = jnp.where(m0 * d[0] <= 0.0, 0.0, m0)
    m0 = jnp.where((d[0] * d[1] <= 0.0) & (jnp.abs(m0) > 3.0 * jnp.abs(d[0])), 3.0 * d[0], m0)
    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    mn = jnp.where(mn * d[-1] <= 0.0, 0.0, mn)
    mn = jnp.where((d[-1] * d[-2] <= 0.0) & (jnp.abs(mn) > 3.0 * jnp.abs(d[-1])), 3.0 * d[-1], mn)
    return m.at[0].set(m0).at[-1].set(mn)


def eval_fc(s, x, y, m):
    """Cubic Hermite on the knots. ``x`` is strictly increasing."""
    import jax.numpy as jnp
    s = jnp.asarray(s, dtype=jnp.float64)
    x = jnp.asarray(x, dtype=jnp.float64)
    y = jnp.asarray(y, dtype=jnp.float64)
    m = jnp.asarray(m, dtype=jnp.float64)
    s = jnp.clip(s, x[0], x[-1])
    i = jnp.clip(jnp.searchsorted(x, s, side="right") - 1, 0, x.size - 2)
    h = jnp.diff(x)
    t = (s - x[i]) / jnp.maximum(h[i], 1e-30)
    t2, t3 = t * t, t * t * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


def assert_dedup_noop(x) -> None:
    """The step's PCHIP calls never drop a knot: ``diff > 1e-12`` everywhere."""
    d = np.diff(np.asarray(x, dtype=np.float64).ravel())
    if d.size and np.any(d <= 1e-12):
        raise AssertionError("PCHIP dedup would drop a knot; the step meshes are strictly increasing")


def resample_jax(s_src, y_src, s_dst):
    """``resample`` without the numpy sort/dedup. Callers satisfy ``assert_dedup_noop``."""
    import jax.numpy as jnp
    x = jnp.asarray(s_src, dtype=jnp.float64).ravel()
    y = jnp.asarray(y_src, dtype=jnp.float64).ravel()
    n = min(int(x.shape[0]), int(y.shape[0]))
    x, y = x[:n], y[:n]
    return eval_fc(jnp.asarray(s_dst, dtype=jnp.float64), x, y, slopes_fc(x, y))


def _slopes_jax(x, y):
    import jax.numpy as jnp
    h = jnp.diff(x)
    d = jnp.diff(y) / jnp.where(jnp.abs(h) < 1e-30, 1.0, h)
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    den = (w1 / jnp.where(jnp.abs(d[:-1]) < 1e-30, 1e-30, d[:-1])
           + w2 / jnp.where(jnp.abs(d[1:]) < 1e-30, 1e-30, d[1:]))
    interior = jnp.where(d[1:] * d[:-1] <= 0.0, 0.0, (w1 + w2) / jnp.where(jnp.abs(den) < 1e-30, 1.0, den))
    m = jnp.zeros_like(y).at[1:-1].set(interior)
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / jnp.maximum(h[0] + h[1], 1e-30)
    m0 = jnp.where(m0 * d[0] <= 0.0, 0.0, m0)
    m0 = jnp.where((d[0] * d[1] <= 0.0) & (jnp.abs(m0) > 3.0 * jnp.abs(d[0])), 3.0 * d[0], m0)
    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / jnp.maximum(h[-1] + h[-2], 1e-30)
    mn = jnp.where(mn * d[-1] <= 0.0, 0.0, mn)
    mn = jnp.where((d[-1] * d[-2] <= 0.0) & (jnp.abs(mn) > 3.0 * jnp.abs(d[-1])), 3.0 * d[-1], mn)
    return m.at[0].set(m0).at[-1].set(mn)


def evaluate(spec: ProfileSpec, s):
    """p'(s) and FF'(s). ``s`` is √ψ_N."""
    import jax.numpy as jnp
    s = jnp.clip(jnp.asarray(s), 0.0, 1.0)
    x = jnp.asarray(spec.s_nodes)
    m_p = _slopes_jax(x, jnp.asarray(spec.pprime))
    m_f = _slopes_jax(x, jnp.asarray(spec.ffprime))

    def one(y, m):
        i = jnp.clip(jnp.searchsorted(x, s, side="right") - 1, 0, x.size - 2)
        h = jnp.diff(x)
        t = (s - x[i]) / jnp.where(jnp.abs(h[i]) < 1e-30, 1.0, h[i])
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * y[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
                + (-2 * t3 + 3 * t2) * y[i + 1] + (t3 - t2) * h[i] * m[i + 1])

    return one(jnp.asarray(spec.pprime), m_p), one(jnp.asarray(spec.ffprime), m_f)
