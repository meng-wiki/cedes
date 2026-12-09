"""Handoff sign, bumpless transfer, divertor latch and snapshot round trip."""

from __future__ import annotations

import numpy as np

from cedes.control.kmc import SampleHold, StateSpace, bumpless_state
from cedes.control.power_supply import PowerSupply
from cedes.control.sequence import Sequence
from cedes.control.vs_pid import PidState
from cedes.coupling.state import State
from cedes.io.adapters.dina_equil import UnitScale
from cedes.io.adapters.dina_handoff import load_handoff, map_passives
from cedes.startup.flattop_start import load_runtime, save_runtime


def _equil(path, tpl=-15.0, pf=(30.0, -40.0), tcam=(7.0, -8.0)):
    n_tab = 3
    nums = [74.978, tpl, n_tab, 0.0, 0.5, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    nums += [2, *tcam, 2, *pf, 620.0, 12.4]
    nums += [0.0, 0.0, 0.0, 2, 2]
    nums += [1, 2, 3, 4, 0.1, 0.2, 0.3, 0.4, 200.0, 800.0, 0.0, 1.7]
    path.write_text(" ".join(str(v) for v in nums))


def test_sign_scale_and_passive_map(tmp_path):
    _equil(tmp_path / "equil.txt")
    units = UnitScale(k_psi=1.0e5, k_p=2.0, k_f=-3.0, i_circ=1.0e3, i_pass=1.0e3)
    hand = load_handoff(tmp_path, units)
    # tpl is kA in the file. The reader makes amperes, then flips the DINA sign.
    assert hand.Ip == 15.0e3
    assert np.allclose(hand.I_circ, [-30.0e3, 40.0e3])
    assert np.allclose(hand.I_pass, [-7.0e3, 8.0e3])
    assert np.allclose(hand.pprime, [2.0, 4.0, 6.0])
    assert np.allclose(hand.ffprime, [-12.0, -15.0, -18.0])
    assert abs(hand.R_mag - 6.20) < 1.0e-12
    src = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    dst = src.copy()
    idx, how = map_passives(src, dst)
    assert how == "identity"
    assert np.array_equal(idx, [0, 1, 2])
    swapped = src[::-1].copy()
    idx, how = map_passives(src, swapped)
    assert how == "nearest"
    assert np.array_equal(idx, [2, 1, 0])


def test_bumpless_matches_output():
    rng = np.random.default_rng(7)
    n, n_in, n_out = 5, 3, 2
    raw = rng.normal(size=(n, n))
    A = raw / (2.0 * np.max(np.abs(np.linalg.eigvals(raw))))
    B = rng.normal(size=(n, n_in))
    C = rng.normal(size=(n_out, n))
    D = rng.normal(size=(n_out, n_in))
    u0 = rng.normal(size=n_in)
    x_true = np.linalg.solve(np.eye(n) - A, B @ u0)
    y = C @ x_true + D @ u0
    block = StateSpace(A=A, B=B, C=C, D=D, x=np.zeros(n), source="synthetic")
    x, rel = bumpless_state(block, u0, y)
    assert np.linalg.norm(C @ x + D @ u0 - y) < 1.0e-8
    assert rel < 1.0e-8


def test_sequence_stays_latched():
    seq = Sequence(
        phase="diverted", divertor_latched=True, t_div_s=12.0, ref_ramp_s=3.0,
    )
    assert seq.limiter_weight(74.978) == 0.0
    seq.observe_ip(74.978, 15.0e6)
    assert seq.t_div_s == 12.0
    assert seq.divertor_latched


def _state():
    z = np.zeros(4)
    te = np.linspace(1000.0, 100.0, 4)
    return State(
        t_ms=74978.0, psi_pl=np.ones((3, 3)), psi_pl_prev=np.full((3, 3), 2.0),
        I_e=np.arange(6.0), Iy=np.arange(4.0), Iy_prev=np.arange(4.0) + 1.0,
        lam=1.0, u=np.linspace(0.0, 1.0, 5), Phi_b=0.2,
        s_ff=np.linspace(0.0, 1.0, 5), ffprime=np.ones(5),
        s_ck=np.linspace(0.0, 1.0, 4), pprime_ck=np.ones(4),
        pid=PidState(0.1, -0.002, 0.0, 3.0, False),
        alpha_te=2.0, beta_te=1.0, te0=te[0], ne0=2.0e19, r0=6.2, t0_ms=74978.0,
        R_A=6.2, Z_A=0.05, psi_A=0.4, psi_B=0.1, sign_ip=1.0, F_edge=32.0,
        ip=15.0e6, te=te, ti=te * 0.9, ne_c=np.full(4, 2.0e19),
        V_half_c=np.ones(3), chi_amp=1.0, t_temp_on_ms=74978.0, temp_init="dina",
        n_d=np.full(4, 1.8e19), n_t=np.full(4, 1.0e17), n_alpha=np.zeros(4),
        h_mode=0, iter_phase="diverted", t_handover_ms=74978.0,
    )


def test_resume_roundtrip(tmp_path):
    state = _state()
    n, n_in, n_out = 3, 2, 2
    rng = np.random.default_rng(1)

    def hold(seed):
        block = StateSpace(
            A=np.eye(n) * 0.5, B=rng.normal(size=(n, n_in)),
            C=rng.normal(size=(n_out, n)), D=rng.normal(size=(n_out, n_in)),
            x=rng.normal(size=n), source=seed,
        )
        h = SampleHold(block, 0.01)
        h.y = rng.normal(size=n_out)
        h.acc = 0.004
        h.n_updates = 3
        return h

    vert = StateSpace(
        A=np.eye(2) * 0.2, B=np.eye(2), C=np.eye(2), D=np.zeros((2, 2)),
        x=np.array([0.3, -0.2]), source="vert",
    )
    supply = PowerSupply(
        v_max=np.ones(13) * 10.0, i_max_A=np.ones(11) * 50.0e3, turns=np.ones(12),
        v=np.arange(13.0),
    )
    controllers = {
        "lim": hold("lim"), "div": hold("div"), "cur": hold("cur"),
        "vert": vert, "vert_hl": None,
        "z_prev": 0.01, "v_shape": np.arange(11.0), "y_lim_frozen": np.zeros(11),
        "sat_count": np.arange(11.0), "sat_steps": 4,
        "u_shape": 1.5, "u_coil": 2.5, "u_all": 4.0, "supply_init": True,
        "z_ref": 0.124,
    }
    sequence = Sequence(
        phase="diverted", divertor_latched=True, t_div_s=12.5, ref_ramp_s=3.0,
        t_term_s=None,
    )
    save_runtime(tmp_path, state, supply, controllers, sequence)
    supply2 = PowerSupply(
        v_max=np.ones(13), i_max_A=np.ones(11), turns=np.ones(12), v=np.zeros(13),
    )
    controllers2 = {
        "lim": hold("lim"), "div": hold("div"), "cur": hold("cur"),
        "vert": StateSpace(
            A=vert.A.copy(), B=vert.B.copy(), C=vert.C.copy(), D=vert.D.copy(),
            x=np.zeros(2), source="vert",
        ),
        "vert_hl": None,
        "z_prev": None, "v_shape": None, "y_lim_frozen": None,
        "sat_count": np.zeros(11), "sat_steps": 0,
        "u_shape": 0.0, "u_coil": 0.0, "u_all": 0.0, "supply_init": False,
    }
    # The loaded blocks must already have the right shapes. Replace x after load.
    got, seq = load_runtime(tmp_path, supply2, controllers2)
    assert np.allclose(got.psi_pl, state.psi_pl)
    assert got.t_ms == state.t_ms
    assert got.temp_init == "dina"
    assert np.allclose(got.n_d, state.n_d)
    assert got.iter_phase == "diverted"
    assert np.allclose(supply2.v, supply.v)
    assert controllers2["z_prev"] == 0.01
    assert np.allclose(controllers2["div"].block.x, controllers["div"].block.x)
    assert np.allclose(controllers2["div"].y, controllers["div"].y)
    assert controllers2["div"].acc == controllers["div"].acc
    assert np.allclose(controllers2["vert"].x, vert.x)
    assert seq.divertor_latched
    assert seq.t_div_s == 12.5
    assert seq.limiter_weight(74.978) == 0.0
    assert got.h_mode == 0
