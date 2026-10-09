"""The traced kernels of the pure engine against their host counterparts, and one full step."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from cedes.pure import ops as P


def _peaked_u(q0=0.8, q_edge=4.0, Phi_b=0.5):
    rho = np.linspace(0.0, 1.0, 65)
    h = rho[1] - rho[0]
    rho_h = 0.5 * (rho[1:] + rho[:-1])
    q = q0 + (q_edge - q0) * rho_h ** 2
    du = rho_h * Phi_b / (np.pi * q)
    u = np.concatenate([[0.0], np.cumsum(du * h)])
    return rho, u - u[-1] + 0.3, Phi_b


def test_pchip_matches_resample():
    from cedes.equilibrium.profiles import resample
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 1, 65))
    x[0], x[-1] = 0.0, 1.0
    y = np.cumsum(rng.normal(size=65))
    xq = np.linspace(-0.2, 1.2, 301)
    assert np.allclose(np.asarray(P.pchip(jnp.asarray(x), jnp.asarray(y), jnp.asarray(xq))),
                       resample(x, y, xq), rtol=0, atol=1e-13)


def test_sawtooth_kernels_match_host():
    from cedes.cde import sawtooth as H
    for q0 in (0.6, 0.8, 0.95, 0.99):
        rho, u, Phi_b = _peaked_u(q0=q0)
        a = H.clamp(rho, u, Phi_b, 0.97, 1.0)
        b = P.clamp(jnp.asarray(rho), jnp.asarray(u), Phi_b, 0.97, 1.0)
        assert bool(b[2]) == a[2] and abs(float(b[1]) - a[1]) < 1e-12
        assert np.allclose(np.asarray(b[0]), a[0], atol=1e-14)
        ka = H.kadomtsev(rho, u, Phi_b, 0.97, 0.03, 0.15)
        kb = jax.jit(P.kadomtsev)(jnp.asarray(rho), jnp.asarray(u), Phi_b, 0.97, 0.03, 0.15)
        assert bool(kb[3]) == ka[3]
        assert abs(float(kb[1]) - ka[1]) < 1e-10 and abs(float(kb[2]) - ka[2]) < 1e-10
        assert np.allclose(np.asarray(kb[0]), ka[0], atol=1e-12)


def test_vs_and_fit_match_host():
    from cedes.control.vs_pid import PidState, vs_voltage
    from cedes.coupling.ip_fit import FitSpec, FitState, fit_update
    rng = np.random.default_rng(2)
    cfg = dict(kp=2.5e4, ki=2e5, kd=2e4, vmax=150, deadband_m=0.001, deriv_tau_s=0.001,
               slew_v_per_ms=100, start_ms=558, sign=1, z_ref_m=0.0)
    vs = dict(start_ms=558.0, z_ref=0.0, dead=0.001, kp=2.5e4, ki=2e5, kd=2e4, sign=1.0, vmax=150.0,
              tau_ms=1.0, slew=100.0, kick=0.0)
    for _ in range(100):
        st = PidState(*rng.normal(0, [1e-3, 3e-3, 3e-3, 60]), fresh=bool(rng.random() < 0.2))
        z, t = rng.normal(0, 4e-3), (800.0 if rng.random() < 0.9 else 500.0)
        v, ns = vs_voltage(st, z, t, 1.0, cfg)
        pv, pn = P.vs_voltage(jnp.asarray(st.as_array()), z, t, 1.0, vs)
        assert abs(float(pv) - v) < 1e-9 and np.allclose(np.asarray(pn), ns.as_array(), atol=1e-12)
    spec = FitSpec("chi_shape", 50.0, 40.0, 5.0, -1.0, -0.9, 6.0, 0.05, -0.6, 1.0, 0.3, 0.15)
    fs = dict(kp=50.0, ti_ms=40.0, tf_ms=5.0, sign=-1.0, lo=-0.9, hi=6.0, rate=0.05, x_init=-0.6)
    st, px, pe, have = None, 0.0, 0.0, False
    for _ in range(30):
        err = float(rng.normal(0, 0.01))
        st = fit_update(spec, st, err, 1.0)
        px, pe = P.fit_update(fs, px, pe, have, err, 1.0)
        have = True
        assert abs(float(px) - st.x) < 1e-13 and abs(float(pe) - st.e_f) < 1e-15


def test_anderson_matches_host():
    from cedes.numerics.anderson import Anderson
    G = lambda x: np.cos(x) + 0.3 * np.sin(np.roll(x, 1)) - 0.5 * x
    A = Anderson(m=4, beta=0.5)
    st = P.anderson_init(10, 4)
    x1, x2 = np.zeros(10), jnp.zeros(10)
    for _ in range(15):
        x1 = A.step(x1, G(x1))
        x2, st = P.anderson_step(st, x2, jnp.asarray(G(np.asarray(x2))), 0.5)
    assert np.allclose(np.asarray(x2), x1, atol=1e-12)


def test_pure_step_matches_host_step():
    """One 14795 step from the 800 ms checkpoint, both engines."""
    import cedes.coupling.step as S
    from cedes.config import Config
    from cedes.pure import driver as D
    from cedes.run import build_initial_state
    cfg = Config.load("configs/14795.yaml")
    state, b = build_initial_state(cfg)
    args = (b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0)
    state, _ = S.advance(state, *args)
    model = D.build(cfg, b, state)
    ps = D.to_pure(state, cfg)
    inp = D.inputs(cfg, b, float(state.t_ms), 1)
    ps2, rec = jax.jit(model.run, static_argnums=(3,))(D.default_params(cfg), ps, inp, 1)
    host, hr = S.advance(state, *args)
    assert not bool(rec["failed"][0])
    assert abs(float(rec["Ip"][0]) - hr.Ip) < 1e-3
    assert abs(float(rec["R_A"][0]) - hr.R_A) < 1e-9 and abs(float(rec["Z_A"][0]) - hr.Z_A) < 1e-9
    assert abs(float(rec["q0"][0]) - hr.q0) < 1e-9 and abs(float(rec["lam"][0]) - hr.lam) < 1e-9
    assert np.allclose(np.asarray(ps2.psi_pl), host.psi_pl, rtol=0, atol=1e-10 * np.max(np.abs(host.psi_pl)))


def test_pure_engine_refuses_bootstrap():
    import pytest
    from pathlib import Path
    from cedes.config import Config
    from cedes.pure.driver import _check
    root = Path(__file__).resolve().parents[1]
    base = ["ip_fit.scalar=chi_shape"]
    _check(Config.load(root / "configs/14795.yaml", base + ["cde.bootstrap=false"]))
    for v in ("sauter", "redl", "true"):
        with pytest.raises(ValueError, match="bootstrap"):
            _check(Config.load(root / "configs/14795.yaml", base + [f"cde.bootstrap={v}"]))
