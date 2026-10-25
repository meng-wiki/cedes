"""Inexact Newton–Krylov with an Eisenstat–Walker forcing term.

The line search minimises ½‖F‖² by backtracking. The first rejected step
uses a quadratic model; later rejections use a cubic model. Both are the
standard interpolants that match the value and the directional derivative
at the current point.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

N_HIST = 32


def gmres(matvec, b, tol, restart: int, orth: str = "mgs"):
    """One restarted cycle of GMRES with Givens rotations.

    ``orth="mgs"`` is modified Gram–Schmidt (the host engine). ``orth="cgs2"``
    is classical Gram–Schmidt with one reorthogonalisation: four BLAS-2
    products per iteration instead of a chain of length-j dots. The host
    engine does not pass ``orth``, so it stays on the modified form.
    """
    if orth == "cgs2":
        return _gmres_cgs2(matvec, b, tol, restart)
    return _gmres_mgs(matvec, b, tol, restart)


def _gmres_mgs(matvec, b, tol, restart: int):
    """Modified Gram–Schmidt. Body unchanged from the previous ``gmres``."""
    n = b.size
    dtype = b.dtype
    restart = int(restart)
    normb = jnp.linalg.norm(b)
    # Relative residual. Do not floor ||b|| at 1: the scaled Newton residual
    # is already O(10⁻²) well before convergence, and an absolute floor stops
    # the iteration early.
    abs_tol = jnp.maximum(tol * normb, 1e-14)
    beta0 = normb

    def backsolve(H, g, last):
        y = jnp.zeros((restart,), dtype=dtype)

        def body(t, y):
            i = last - t
            acc = g[i] - jnp.dot(H[i], y)
            return y.at[i].set(acc / jnp.where(jnp.abs(H[i, i]) < 1e-30, 1.0, H[i, i]))

        return lax.fori_loop(0, last + 1, body, y)

    V = jnp.zeros((restart + 1, n), dtype=dtype)
    H = jnp.zeros((restart + 1, restart), dtype=dtype)
    cs = jnp.zeros((restart,), dtype=dtype)
    sn = jnp.zeros((restart,), dtype=dtype)
    g = jnp.zeros((restart + 1,), dtype=dtype).at[0].set(beta0)
    V = V.at[0].set(b / jnp.where(beta0 < 1e-30, 1.0, beta0))
    already = beta0 <= abs_tol

    def cond(s):
        j, _V, _H, _cs, _sn, _g, _mv, done, _last = s
        return (j < restart) & (~done) & (~already)

    def body(s):
        j, V, H, cs, sn, g, mv, _done, _last = s
        w = matvec(V[j])
        mv = mv + jnp.int32(1)

        def proj(i, wh):
            w, H = wh
            hij = jnp.vdot(V[i], w)
            return w - hij * V[i], H.at[i, j].set(hij)

        w, H = lax.fori_loop(0, j + 1, proj, (w, H))
        hlast = jnp.linalg.norm(w)
        H = H.at[j + 1, j].set(hlast)
        V = V.at[j + 1].set(w / jnp.where(hlast < 1e-30, 1.0, hlast))

        def rotate_prev(i, H_):
            hi, hip = H_[i, j], H_[i + 1, j]
            H_ = H_.at[i, j].set(cs[i] * hi + sn[i] * hip)
            H_ = H_.at[i + 1, j].set(-sn[i] * hi + cs[i] * hip)
            return H_

        H = lax.fori_loop(0, j, rotate_prev, H)
        den = jnp.maximum(jnp.hypot(H[j, j], H[j + 1, j]), 1e-30)
        cj, sj = H[j, j] / den, H[j + 1, j] / den
        cs = cs.at[j].set(cj)
        sn = sn.at[j].set(sj)
        H = H.at[j, j].set(den).at[j + 1, j].set(0.0)
        g1, g2 = g[j], g[j + 1]
        g = g.at[j].set(cj * g1 + sj * g2).at[j + 1].set(-sj * g1 + cj * g2)
        done = (jnp.abs(g[j + 1]) <= abs_tol) | (hlast < 1e-30)
        return j + jnp.int32(1), V, H, cs, sn, g, mv, done, j

    j, V, H, cs, sn, g, mv, done, last = lax.while_loop(
        cond, body,
        (jnp.int32(0), V, H, cs, sn, g, jnp.int32(0), False, jnp.int32(-1)),
    )
    y = backsolve(H, g, last)
    x = jnp.where(already, jnp.zeros_like(b), y @ V[:restart])
    return x, jnp.where(already, jnp.int32(0), mv)


def _gmres_cgs2(matvec, b, tol, restart: int):
    """GMRES with reorthogonalised classical Gram–Schmidt. Givens and the backsolve match MGS."""
    n = b.size
    dtype = b.dtype
    restart = int(restart)
    normb = jnp.linalg.norm(b)
    abs_tol = jnp.maximum(tol * normb, 1e-14)
    beta0 = normb

    def backsolve(H, g, last):
        y = jnp.zeros((restart,), dtype=dtype)

        def body(t, y):
            i = last - t
            acc = g[i] - jnp.dot(H[i], y)
            return y.at[i].set(acc / jnp.where(jnp.abs(H[i, i]) < 1e-30, 1.0, H[i, i]))

        return lax.fori_loop(0, last + 1, body, y)

    V = jnp.zeros((restart + 1, n), dtype=dtype)
    H = jnp.zeros((restart + 1, restart), dtype=dtype)
    cs = jnp.zeros((restart,), dtype=dtype)
    sn = jnp.zeros((restart,), dtype=dtype)
    g = jnp.zeros((restart + 1,), dtype=dtype).at[0].set(beta0)
    V = V.at[0].set(b / jnp.where(beta0 < 1e-30, 1.0, beta0))
    already = beta0 <= abs_tol
    row = jnp.arange(restart + 1)

    def cond(s):
        j, _V, _H, _cs, _sn, _g, _mv, done, _last = s
        return (j < restart) & (~done) & (~already)

    def body(s):
        j, V, H, cs, sn, g, mv, _done, _last = s
        w = matvec(V[j])
        mv = mv + jnp.int32(1)
        mask = row <= j

        def project(w_):
            h = jnp.where(mask, V @ w_, jnp.zeros((restart + 1,), dtype=dtype))
            return w_ - h @ V, h

        w, h1 = project(w)
        w, h2 = project(w)
        H = H.at[:, j].set(h1 + h2)
        hlast = jnp.linalg.norm(w)
        H = H.at[j + 1, j].set(hlast)
        V = V.at[j + 1].set(w / jnp.where(hlast < 1e-30, 1.0, hlast))

        def rotate_prev(i, H_):
            hi, hip = H_[i, j], H_[i + 1, j]
            H_ = H_.at[i, j].set(cs[i] * hi + sn[i] * hip)
            H_ = H_.at[i + 1, j].set(-sn[i] * hi + cs[i] * hip)
            return H_

        H = lax.fori_loop(0, j, rotate_prev, H)
        den = jnp.maximum(jnp.hypot(H[j, j], H[j + 1, j]), 1e-30)
        cj, sj = H[j, j] / den, H[j + 1, j] / den
        cs = cs.at[j].set(cj)
        sn = sn.at[j].set(sj)
        H = H.at[j, j].set(den).at[j + 1, j].set(0.0)
        g1, g2 = g[j], g[j + 1]
        g = g.at[j].set(cj * g1 + sj * g2).at[j + 1].set(-sj * g1 + cj * g2)
        done = (jnp.abs(g[j + 1]) <= abs_tol) | (hlast < 1e-30)
        return j + jnp.int32(1), V, H, cs, sn, g, mv, done, j

    j, V, H, cs, sn, g, mv, done, last = lax.while_loop(
        cond, body,
        (jnp.int32(0), V, H, cs, sn, g, jnp.int32(0), False, jnp.int32(-1)),
    )
    y = backsolve(H, g, last)
    x = jnp.where(already, jnp.zeros_like(b), y @ V[:restart])
    return x, jnp.where(already, jnp.int32(0), mv)


def _cubic_alpha(a1, phi1, a2, phi2, phi0, phip0):
    """Minimiser of the cubic matching φ(0), φ'(0), φ(a1), φ(a2)."""
    d1 = phi1 - phi0 - phip0 * a1
    d2 = phi2 - phi0 - phip0 * a2
    den = a1 * a1 * a2 * a2 * (a2 - a1)
    den = jnp.where(jnp.abs(den) < 1e-30, 1e-30, den)
    b = (a2 ** 3 * d1 - a1 ** 3 * d2) / den
    c = (a1 * a1 * d2 - a2 * a2 * d1) / den
    disc = jnp.maximum(b * b - 3.0 * c * phip0, 0.0)
    root = jnp.where(
        jnp.abs(c) < 1e-30,
        jnp.where(jnp.abs(b) < 1e-30, 0.5 * a2, -phip0 / jnp.where(jnp.abs(2 * b) < 1e-30, 1.0, 2 * b)),
        (-b + jnp.sqrt(disc)) / (3.0 * c),
    )
    return root


def _quad_alpha(alpha, phi_a, phi0, phip0):
    den = 2.0 * (phi_a - phi0 - phip0 * alpha)
    den = jnp.where(jnp.abs(den) < 1e-30, 1e-30, den)
    return -phip0 * alpha * alpha / den


def backtrack(eval_fn, x, dx, F, extras, alpha_max, phip0):
    """Armijo backtracking. Returns x, F, extras, accepted flag."""
    phi0 = 0.5 * jnp.vdot(F, F)
    c_arm = 2.0e-4

    def cond(s):
        _a, _x, _F, _ex, _phi, trial, accepted, _ap, _pp = s
        return (~accepted) & (trial < 6)

    def body(s):
        alpha, x_b, F_b, ex_b, phi_b, trial, accepted, a_prev, phi_prev = s
        xt = x + alpha * dx
        Ft, ext = eval_fn(xt)
        phit = 0.5 * jnp.vdot(Ft, Ft)
        # A Newton direction can look perfect in the directional derivative and
        # still leave the linear region at α=1. Require a modest fraction of
        # the model decrease φ(α)=(1-α)²φ(0); otherwise halve α.
        pred_dec = phi0 * (2.0 * alpha - alpha * alpha)
        rho = (phi0 - phit) / jnp.maximum(pred_dec, 1e-30)
        ok = (alpha > 1.0e-12) & (phit <= (1.0 - c_arm * alpha) * phi0) & (rho > 0.02)
        first = trial == 0
        aq = jnp.where(
            first,
            _quad_alpha(alpha, phit, phi0, phip0),
            _cubic_alpha(a_prev, phi_prev, alpha, phit, phi0, phip0),
        )
        aq = jnp.where(rho < 0.02, 0.5 * alpha, jnp.clip(aq, 0.1 * alpha, 0.5 * alpha))
        better = ok
        return (
            jnp.where(ok, alpha, aq),
            jnp.where(ok | better, xt, x_b),
            jnp.where(ok | better, Ft, F_b),
            jax.tree.map(lambda a, b: jnp.where(ok | better, a, b), ext, ex_b),
            jnp.where(ok | better, phit, phi_b),
            trial + 1,
            ok,
            alpha,
            phit,
        )

    alpha, x_b, F_b, ex_b, phi_b, trial, accepted, _ap, _pp = lax.while_loop(
        cond, body,
        (alpha_max, x, F, extras, phi0, jnp.int32(0), False, alpha_max, phi0),
    )
    return x_b, F_b, ex_b, accepted, trial


def newton_krylov(eval_fn, x0, n_psi: int, max_iter: int, tol, restart: int = 40,
                  trust_frac: float = 0.3, eta0: float = 0.1, orth: str = "mgs",
                  mode: str = "newton"):
    """Solve F(x) = 0. ``eval_fn`` returns ``(F, extras)``.

    ``mode="ptc"`` is pseudo-transient continuation: full steps on (J + I/τ),
    no line search. The default Newton path is unchanged apart from counting
    GMRES cycles that run out to ``restart``.
    """
    if mode == "ptc":
        return _newton_ptc(eval_fn, x0, tol, restart, orth)
    F0, ex0 = eval_fn(x0)
    n = x0.size
    sqrtn = jnp.sqrt(float(n))
    nrm0 = jnp.linalg.norm(F0)

    def converged(F, nrm):
        return (nrm / sqrtn < tol) | (jnp.max(jnp.abs(F)) < 1e-9)

    state = (
        x0, F0, ex0, nrm0, nrm0, jnp.int32(0), jnp.int32(0),
        jnp.zeros(N_HIST), converged(F0, nrm0), False, jnp.int32(1), jnp.int32(0),
    )

    # When neither the line search nor the Picard step is accepted, x is
    # unchanged and the next iteration repeats the same rejected step.
    def cond(s):
        _x, F, _ex, nrm, _np, k, _ng, _rh, done, stalled, _ne, _nf = s
        return (k < max_iter) & (~done) & (~stalled) & (~converged(F, nrm))

    def body(s):
        x, F, extras, nrm, nrm_prev, k, ng, rh, _done, _stalled, n_ev, n_full = s
        ratio = nrm / jnp.where(nrm_prev < 1e-30, 1.0, nrm_prev)
        eta = jnp.where(k == 0, eta0, jnp.clip(0.9 * ratio ** 2, 1e-4, 0.1))

        # Linearise once per Newton step; every Krylov product then costs only
        # the tangent map, not another primal residual evaluation.
        _f, matvec = jax.linearize(lambda z: eval_fn(z)[0], x)

        dx, n_mv = gmres(matvec, -F, eta, restart, orth)
        n_full = n_full + (n_mv == jnp.int32(restart)).astype(jnp.int32)
        dF = matvec(dx)
        phip = jnp.vdot(F, dF)
        psi_scale = jnp.max(jnp.abs(x[:n_psi])) + 1e-12
        step_scale = jnp.max(jnp.abs(dx[:n_psi])) + 1e-30
        alpha_max = jnp.minimum(1.0, trust_frac * psi_scale / step_scale)
        descent = phip < -1e-8 * jnp.maximum(nrm * nrm, 1e-30)
        alpha_use = jnp.where(descent, alpha_max, 1.0)

        def do_search(_):
            return backtrack(eval_fn, x, dx, F, extras, alpha_use, phip)

        def no_search(_):
            return x, F, extras, False, jnp.int32(0)

        x_ls, F_ls, ex_ls, ok, n_bt = lax.cond(descent, do_search, no_search, None)

        def picard(_):
            xp = x.at[:n_psi].add(-0.4 * F[:n_psi])
            Fp, ep = eval_fn(xp)
            return xp, Fp, ep, jnp.linalg.norm(Fp)

        def keep(_):
            return x_ls, F_ls, ex_ls, jnp.linalg.norm(F_ls)

        x_p, F_p, ex_p, nrm_p = lax.cond(~ok, picard, keep, None)
        use_p = (~ok) & (nrm_p < jnp.linalg.norm(F_ls))
        x_n = jax.tree.map(lambda a, b: jnp.where(use_p, a, b), x_p, x_ls)
        F_n = jnp.where(use_p, F_p, F_ls)
        ex_n = jax.tree.map(lambda a, b: jnp.where(use_p, a, b), ex_p, ex_ls)
        nrm_n = jnp.where(use_p, nrm_p, jnp.linalg.norm(F_ls))
        rh = rh.at[k].set(nrm_n)
        done = converged(F_n, nrm_n)
        stalled = (~ok) & (~use_p)
        # linearize evaluates the residual once; backtracking and the Picard fallback add the rest.
        n_ev = n_ev + jnp.int32(1) + n_bt + jnp.where(~ok, jnp.int32(1), jnp.int32(0))
        return x_n, F_n, ex_n, nrm_n, nrm, k + 1, ng + n_mv, rh, done, stalled, n_ev, n_full

    x, F, extras, nrm, _np, k, ng, rh, done, _stalled, n_ev, n_full = lax.while_loop(
        cond, body, state)
    # A solve that starts converged reports zero iterations.
    k = jnp.where(converged(F0, nrm0), jnp.int32(0), k)
    done = converged(F, nrm)
    extras = dict(extras)
    extras["n_gmres_full"] = n_full
    return x, F, extras, nrm, k, ng, done, rh, n_ev


def _newton_ptc(eval_fn, x0, tol, restart: int, orth: str, max_iter: int = 40):
    """Pseudo-transient continuation. Full step, no line search.

    Each iteration solves (J + I/τ) dx = −F. τ starts at 1e-2 and follows
    the switched evolution relaxation τ ← τ |F_prev| / |F|, capped at 1e6.
    Convergence is the same residual test as Newton.
    """
    F0, ex0 = eval_fn(x0)
    n = x0.size
    sqrtn = jnp.sqrt(float(n))
    nrm0 = jnp.linalg.norm(F0)
    tau0 = jnp.float64(1.0e-2)
    cap = jnp.float64(1.0e6)

    def converged(F, nrm):
        return (nrm / sqrtn < tol) | (jnp.max(jnp.abs(F)) < 1e-9)

    def cond(s):
        _x, F, _ex, nrm, _np, k, _ng, _ne, _tau, _nf = s
        return (k < max_iter) & (~converged(F, nrm))

    def body(s):
        x, F, extras, nrm, nrm_prev, k, ng, n_ev, tau, n_full = s
        _f, matvec = jax.linearize(lambda z: eval_fn(z)[0], x)
        inv_tau = 1.0 / tau

        def mv(v):
            return matvec(v) + v * inv_tau

        ratio = nrm / jnp.where(nrm_prev < 1e-30, 1.0, nrm_prev)
        eta = jnp.where(k == 0, jnp.float64(0.1), jnp.clip(0.9 * ratio ** 2, 1e-4, 0.1))
        dx, n_mv = gmres(mv, -F, eta, restart, orth)
        n_full = n_full + (n_mv == jnp.int32(restart)).astype(jnp.int32)
        x_n = x + dx
        F_n, ex_n = eval_fn(x_n)
        nrm_n = jnp.linalg.norm(F_n)
        # SER: τ_{k+1} = τ_k · |F_{k−1}| / |F_k|, with the residual just obtained as |F_k|.
        tau_n = jnp.minimum(tau * nrm / jnp.maximum(nrm_n, 1e-30), cap)
        n_ev = n_ev + jnp.int32(2)
        return x_n, F_n, ex_n, nrm_n, nrm, k + jnp.int32(1), ng + n_mv, n_ev, tau_n, n_full

    state = (
        x0, F0, ex0, nrm0, nrm0, jnp.int32(0), jnp.int32(0), jnp.int32(1), tau0, jnp.int32(0),
    )
    x, F, extras, nrm, _np, k, ng, n_ev, _tau, n_full = lax.while_loop(cond, body, state)
    k = jnp.where(converged(F0, nrm0), jnp.int32(0), k)
    done = converged(F, nrm)
    extras = dict(extras)
    extras["n_gmres_full"] = n_full
    return x, F, extras, nrm, k, ng, done, jnp.zeros(N_HIST), n_ev
