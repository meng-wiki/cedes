"""Newton on a scalar response whose Picard gain would be large."""

from __future__ import annotations

import jax.numpy as jnp

from cedes.equilibrium.newton import newton_krylov


def _solve(g: float):
    # ψ = ψ0 + M Ip. Picard gain of the unscaled map is g = c1 M.
    # The root is Ip = 4e5 for every g. The start is 5% low, close enough
    # that the flux trust region allows a full Newton step.
    M = -1.0e-7
    c1 = g / M
    scale = 4.0e5
    psi0, ip_star = 0.05, scale
    psi_star = psi0 - (-scale * M)  # chosen so the root stays at `scale`
    x0 = 0.95

    def eval_fn(x):
        ip = x[0] * scale
        psi = psi0 + M * ip
        ip_cde = ip_star + c1 * (psi - psi_star)
        return jnp.array([(ip - ip_cde) / scale]), {"ip": ip}

    x, _F, _ex, nrm, _k, _ng, done, _rh, _ne = newton_krylov(
        eval_fn, jnp.array([x0]), 1, 8, 1e-10, restart=20,
    )
    return float(x[0] * scale), float(nrm), bool(done)


def test_newton_for_stiff_gains():
    for g in (-9.0, -1.5, 0.5, 3.0):
        ip, nrm, done = _solve(g)
        assert done
        assert nrm < 1e-8
        assert abs(ip - 4.0e5) / 4.0e5 < 1e-8
