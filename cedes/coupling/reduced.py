"""Low-dimensional outer update: good Broyden on FF' (and the VS voltage).

The residual is r = g(y) − y. One step is y⁺ = y − H r. H is an inverse
Jacobian, kept from the previous committed step when the reset rules allow it.
"""

from __future__ import annotations

import jax.numpy as jnp


def broyden_secant(H, y, r, y_prev, r_prev, has_prev):
    """Good Broyden update from the step that landed on ``y``. Skipped on the first sample."""
    s = y - y_prev
    t = r - r_prev
    Ht = H @ t
    denom = jnp.dot(s, Ht)
    guard = has_prev & (jnp.abs(denom) > 1.0e-12 * jnp.linalg.norm(s) * jnp.linalg.norm(Ht))
    row = H.T @ s
    H_sec = H + jnp.outer(s - Ht, row) / jnp.where(jnp.abs(denom) < 1.0e-30, 1.0e-30, denom)
    return jnp.where(guard, H_sec, H)


def broyden_propose(H, y, r, r_prev, has_prev, beta):
    """Step y − H r, with the residual-growth reset and the step-length cap.

    Returns ``y_new, H_used``. A residual that more than doubles replaces H with −β I,
    which is one damped Picard step, before the cap is applied.
    """
    nr = jnp.linalg.norm(r)
    blow = has_prev & (nr > 2.0 * jnp.linalg.norm(r_prev))
    n = H.shape[0]
    H_pic = -beta * jnp.eye(n, dtype=H.dtype)
    H_use = jnp.where(blow, H_pic, H)
    step = H_use @ r
    nstep = jnp.linalg.norm(step)
    cap = 10.0 * nr
    scale = jnp.where(nstep > cap, cap / jnp.maximum(nstep, 1.0e-30), 1.0)
    return y - step * scale, H_use


def broyden_step(H, y, gy, y_prev, r_prev, has_prev, beta):
    """Secant update, then one guarded step. ``r`` and ``y`` are the history for the next call."""
    r = gy - y
    H1 = broyden_secant(H, y, r, y_prev, r_prev, has_prev)
    y_new, H2 = broyden_propose(H1, y, r, r_prev, has_prev, beta)
    return y_new, H2, r, y


def h_reset_now(static_changed, dt_ratio) -> bool:
    """This step starts from −β I. ``dt_ratio`` is dt / dt_prev."""
    if static_changed:
        return True
    return not (0.5 <= float(dt_ratio) <= 2.0)


def h_reset_next(saw_hit, picard_converged) -> bool:
    """The following step starts from −β I."""
    return bool(saw_hit) or bool(picard_converged)


def initial_H(n, beta, H_prev, H_ok, reset_now):
    """−β I, or the carried inverse when it is still valid."""
    fresh = -float(beta) * jnp.eye(n, dtype=jnp.float64)
    if reset_now or not H_ok:
        return fresh, False
    if H_prev is None or tuple(getattr(H_prev, "shape", ())) != (n, n):
        return fresh, False
    return jnp.asarray(H_prev, dtype=jnp.float64), True
