"""Numerics of the ramp-down items: Ip boundary, quench time, contact hysteresis, rescue continuity."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling.step import (
    StepError,
    _continuity_ip0,
    _ff_blend,
    _handover_weight,
    _window_ff_weight,
    _ip_bc_setup,
    _mono_diag,
    first_current_quench,
    ip_boundary,
    keep_previous_contact,
    rescue_continuous,
    track_target,
)


def test_ip_boundary_hard_and_held_gauge():
    a0, a1, delta = 1.0e5, -2.0e4, 3.0e-3
    # Outside the window the gauge is held and the current is a0 + a1 (u_b + δ).
    a0p, a1p, ub1, dnew = ip_boundary(a0, a1, -0.01, delta, None, 1.0)
    assert a0p == pytest.approx(a0 + a1 * delta)
    assert a1p == pytest.approx(a1)
    assert ub1 == pytest.approx(-0.01 + delta)
    assert dnew == pytest.approx(delta)
    # Hard boundary: 2D current is I_t, 1D edge carries I_t, δ is the gauge offset.
    it = 2.0e5
    u_b = -0.02
    a0p, a1p, ub1, dnew = ip_boundary(a0, a1, u_b, delta, it, 1.0)
    assert a0p == pytest.approx(it) and a1p == pytest.approx(0.0)
    assert ub1 == pytest.approx((it - a0) / a1)
    assert dnew == pytest.approx(ub1 - u_b)
    # Soft blend sits between the held gauge and the hard boundary.
    a0p, a1p, ub1, _ = ip_boundary(a0, a1, u_b, delta, it, 0.25)
    assert a0p == pytest.approx(0.75 * (a0 + a1 * delta) + 0.25 * it)
    assert a1p == pytest.approx(0.75 * a1)


def test_ip_bc_rejected_in_predictive_mode():
    cfg = Config(raw={
        "mode": "predictive",
        "ip_bc": {"end_ms": 620, "start_ms": 520},
    }, root=".")

    class _S:
        ip_bc_delta = 0.0

    with pytest.raises(ValueError, match="predictive"):
        _ip_bc_setup(cfg, None, _S(), 540.0, 1.0)


def test_ip_bc_window_smooths_and_freezes():
    t = np.linspace(500.0, 700.0, 401)
    ip = 1.0e5 + 2.0e3 * (t - 500.0)

    class Exp:
        def scalar(self, name, t_ms):
            assert name == "Ip"
            return float(np.interp(t_ms, t, ip))

    class St:
        t_ms = 549.0
        ip_bc_delta = 0.01

    cfg = Config(raw={"mode": "interpretive", "ip_bc": {
        "start_ms": 520, "end_ms": 620, "smooth_ms": 0, "tau_ms": 0, "freeze_fit": True,
    }}, root=".")
    inside = _ip_bc_setup(cfg, Exp(), St(), 550.0, 1.0)
    assert inside["in_window"] and inside["freeze_fit"]
    assert inside["i_target"] == pytest.approx(abs(Exp().scalar("Ip", 550.0)))
    assert inside["w"] == pytest.approx(1.0) and inside["delta"] == pytest.approx(0.01)
    outside = _ip_bc_setup(cfg, Exp(), St(), 630.0, 1.0)
    assert not outside["in_window"] and outside["i_target"] is None and not outside["freeze_fit"]


def test_quench_looks_forward_past_a_spike():
    t = np.arange(1370.0, 1384.0, 0.5)
    ip = np.full(t.shape, 277.0e3)
    ip[t >= 1376.5] = 277.0e3
    # One sample spikes, then the current falls by more than 30 % within 2 ms.
    ip[np.isclose(t, 1376.5)] = 400.0e3
    ip[t >= 1378.0] = 100.0e3
    found = first_current_quench(t, ip, drop=0.30, window_ms=2.0)
    assert found is not None and found < 1378.0
    flat = np.full(t.shape, 277.0e3)
    assert first_current_quench(t, flat) is None


def test_contact_hysteresis_and_rescue_continuity():
    span = 0.1
    eps = 2.0e-3 * span
    assert keep_previous_contact(1, 4, 0.0, 0.5 * eps, span)
    assert not keep_previous_contact(1, 4, 0.0, 3.0 * eps, span)
    assert not keep_previous_contact(-1, 4, 0.0, 0.0, span)
    assert rescue_continuous(1.0e5, 1.004e5, 1.20, 1.205, 0.25)
    assert not rescue_continuous(1.0e5, 1.02e5, 1.20, 1.205, 0.25)
    assert not rescue_continuous(1.0e5, 1.001e5, 1.20, 1.22, 0.25)
    assert not rescue_continuous(5.57e4, 5.51e4, 1.194, 1.189, 0.25)
    assert not rescue_continuous(4.95e5, 5.60e5, 1.10, 1.10, 0.25)
    with pytest.raises(StepError):
        ip_boundary(1.0, 0.0, 0.0, 0.0, 10.0, 1.0)


class _HandoverState:
    def __init__(self, t_ms, t_h, ff_ck):
        self.t_ms = t_ms
        self.t_handover_ms = t_h
        self.ip_bc_delta = 0.0
        self.ff_ck = ff_ck


def test_ff_edge_clip_only_in_the_handover_window():
    s = np.linspace(0.0, 1.0, 11)
    ff = np.where(s > 0.8, -0.2, 0.4)

    class _Geo:
        pass

    class _Ctx:
        def __init__(self, t_next):
            self.t_next = t_next
            self.w_ff = 1.0

    class _State:
        t_handover_ms = 520.0
        ff_ck = None

    geo = _Geo()
    geo.s = s
    inside = _ff_blend(_Ctx(530.0), _State(), geo, ff)
    assert np.all(inside[s <= 0.8] == 0.4)
    assert np.all(inside[s > 0.8] == 0.0)
    outside = _ff_blend(_Ctx(540.0), _State(), geo, ff)
    assert np.all(outside[s > 0.8] == -0.2)


def test_window_ff_weight_holds_then_matches_the_old_blend():
    st = _HandoverState(520.0, 520.0, np.ones(4))
    cfg = Config(raw={"handover_relax": {"ff_ms": 5.0, "ff_hold_ms": 20.0}}, root=".")
    assert _window_ff_weight(cfg, st, 524.0, 1.0) == 0.0
    assert _window_ff_weight(cfg, st, 535.0, 1.0) == 0.0
    mid = _window_ff_weight(cfg, st, 537.5, 1.0)
    assert mid == pytest.approx(0.5)
    assert _window_ff_weight(cfg, st, 540.0, 1.0) == 1.0
    assert _window_ff_weight(cfg, st, 560.0, 1.0) == 1.0
    bare = _HandoverState(520.0, 520.0, None)
    assert _window_ff_weight(cfg, bare, 524.0, 0.4) == 0.4
    plain = Config(raw={"handover_relax": {"ff_ms": 5.0}}, root=".")
    assert _window_ff_weight(plain, st, 524.0, 0.7) == 0.7


def test_handover_smoothstep_and_ip_tau():
    st = _HandoverState(520.0, 520.0, np.ones(4))
    cfg = Config(raw={"handover_relax": {"ff_ms": 5.0}}, root=".")
    assert _handover_weight(cfg, st, 520.0) == 0.0
    assert _handover_weight(cfg, st, 525.0) == 1.0
    assert _handover_weight(Config(raw={"handover_relax": {"ff_ms": 0.0}}, root="."), st, 522.0) == 1.0
    assert _handover_weight(cfg, _HandoverState(520.0, 520.0, None), 522.0) == 1.0
    eps = 1e-7
    for t in (520.0, 525.0):
        dw = (_handover_weight(cfg, st, t + eps) - _handover_weight(cfg, st, t - eps)) / (2.0 * eps)
        assert abs(dw) < 1e-6
    t = np.linspace(500.0, 700.0, 401)
    ip = 1.0e5 + 2.0e3 * (t - 500.0)

    class Exp:
        def scalar(self, name, t_ms):
            return float(np.interp(t_ms, t, ip))

    raw = {"mode": "interpretive", "ip_bc": {"start_ms": 520, "end_ms": 620, "smooth_ms": 0, "tau_ms": 0},
           "handover_relax": {"ip_tau0_ms": 3.0, "ip_tight_ms": 10.0}}
    cfg = Config(raw=raw, root=".")
    at_h = _ip_bc_setup(cfg, Exp(), _HandoverState(519.0, 520.0, None), 520.0, 1.0)
    at_end = _ip_bc_setup(cfg, Exp(), _HandoverState(529.0, 520.0, None), 530.0, 1.0)
    later = _ip_bc_setup(cfg, Exp(), _HandoverState(539.0, 520.0, None), 540.0, 1.0)
    # w = dt / (τ + dt), so τ = dt/w − dt.
    assert 1.0 / at_h["w"] - 1.0 == pytest.approx(3.0)
    assert at_end["w"] == pytest.approx(1.0) and later["w"] == pytest.approx(1.0)


def test_track_target_is_critically_damped_and_keeps_the_initial_slope():
    # A constant m is approached from below without crossing it. The continuous
    # tail at 10τ is (1+10)e^{-10} ≈ 5e-4; the implicit step is in that range,
    # and under 1e-4 by 15τ for both step lengths.
    for dt in (0.25, 1.0):
        T, Td = 1.0, 0.0
        m, tau = 2.0, 2.0
        prev = T
        n10 = int(round(10.0 * tau / dt))
        for i in range(int(round(15.0 * tau / dt))):
            T, Td = track_target(T, Td, m, dt, tau)
            assert T <= m + 1e-9
            assert T >= prev - 1e-12
            prev = T
            if i + 1 == n10:
                assert abs(T - m) < 3.0e-3
        assert abs(T - m) < 1.0e-4
    s, dt, tau = 1.5, 0.25, 2.0
    _T, Td = track_target(100.0, s, 100.0, dt, tau)
    assert abs(Td - s) / abs(s) < 2.0 * (1.0 / tau) * dt


def test_target_tau_zero_matches_the_unfiltered_boundary():
    t = np.linspace(500.0, 700.0, 401)
    ip = 1.0e5 + 2.0e3 * (t - 500.0)

    class Exp:
        def scalar(self, name, t_ms):
            return float(np.interp(t_ms, t, ip))

    class St:
        t_ms = 549.0
        ip_bc_delta = 0.01
        t_handover_ms = 520.0
        ip_tgt = float("nan")
        ip_tgt_dot = float("nan")

    base = {"mode": "interpretive", "ip_bc": {
        "start_ms": 520, "end_ms": 620, "smooth_ms": 0, "tau_ms": 0,
    }, "handover_relax": {"ip_tau0_ms": 0.0, "ip_tight_ms": 0.0}}
    plain = _ip_bc_setup(Config(raw=base, root="."), Exp(), St(), 550.0, 1.0)
    keyed = _ip_bc_setup(Config(raw={**base, "handover_relax": {
        **base["handover_relax"], "target_tau_ms": 0.0}}, root="."), Exp(), St(), 550.0, 1.0)
    for key in ("in_window", "i_target", "i_target_prev", "w", "freeze_fit", "delta"):
        assert plain[key] == keyed[key]
    assert keyed["tgt"] is None
    St.ip_tgt, St.ip_tgt_dot = 1.4e5, 2.0e3
    tracked = _ip_bc_setup(Config(raw={**base, "handover_relax": {
        **base["handover_relax"], "target_tau_ms": 2.0}}, root="."), Exp(), St(), 550.0, 0.25)
    assert tracked["i_target_prev"] == pytest.approx(1.4e5)
    assert tracked["tgt"][0] == pytest.approx(tracked["i_target"])
    assert tracked["i_target"] != pytest.approx(plain["i_target"])


class _GapState:
    def __init__(self, t_ms, ip):
        self.t_ms = t_ms
        self.ip = ip
        self.ip_bc_delta = 0.0
        self.t_handover_ms = float("nan")
        self.ip_tgt = float("nan")
        self.ip_tgt_dot = float("nan")


def test_running_min_envelope_drops_a_spike_and_never_rises():
    def ip_of(t):
        base = 400.0e3 - 1.0e3 * (float(t) - 1200.0)
        return base + 61.0e3 if abs(float(t) - 1337.0) < 1e-9 else base

    class Exp:
        def scalar(self, name, t_ms):
            assert name == "Ip"
            return ip_of(t_ms)

    cfg = Config(raw={"mode": "interpretive", "ip_bc": {
        "start_ms": 1200, "end_ms": 1416, "smooth_ms": 0, "tau_ms": 0, "freeze_fit": True,
        "envelope": "running_min",
    }}, root=".")
    prev = None
    at_spike = None
    for t_next in np.arange(1200.0, 1346.0 + 1e-9, 1.0):
        out = _ip_bc_setup(cfg, Exp(), _GapState(t_next - 1.0, 1.0), t_next, 1.0)
        if prev is not None:
            assert out["i_target"] <= prev + 1e-6
        prev = out["i_target"]
        if abs(t_next - 1337.0) < 1e-9:
            at_spike = out["i_target"]
    pre = ip_of(1336.5)
    assert at_spike == pytest.approx(pre)
    assert at_spike < ip_of(1337.0) - 1.0e3
    # A falling trace with no spike is its own running minimum.
    plain = _ip_bc_setup(cfg, Exp(), _GapState(1299.0, 1.0), 1300.0, 1.0)
    assert plain["i_target"] == pytest.approx(ip_of(1300.0))


def _window_mean(ip_of, t, smooth):
    tt = float(t) + np.linspace(-0.5, 0.5, 7) * smooth
    return abs(float(np.mean([ip_of(x) for x in tt]))), tt


def _running_min_target(ip_of, start, t, smooth):
    def m_at(tc):
        return _window_mean(ip_of, tc, smooth)[0]
    grid = np.arange(start, float(t) + 1e-9, 0.5)
    return min(min(m_at(tc) for tc in grid), m_at(t)) if grid.size else m_at(t)


def test_clip_at_end_defaults_off_and_holds_samples_inside_the_window():
    """Missing the key keeps the old target bit for bit. With it, late samples stop at end_ms."""
    end = 1416.0
    smooth = 3.0
    start = 1200.0
    edge = end - 0.5 * smooth

    def ip_of(t):
        t = float(t)
        if t <= end:
            return 155.0e3
        return 155.0e3 - 80.0e3 * (t - end)

    class Exp:
        def __init__(self):
            self.seen = []

        def scalar(self, name, t_ms):
            assert name == "Ip"
            self.seen.append(float(t_ms))
            return ip_of(t_ms)

    block = {
        "start_ms": start, "end_ms": end, "smooth_ms": smooth, "tau_ms": 0,
        "freeze_fit": True, "envelope": "running_min",
    }
    bare = Config(raw={"mode": "interpretive", "ip_bc": block}, root=".")
    explicit = Config(raw={"mode": "interpretive", "ip_bc": {**block, "clip_at_end": False}}, root=".")
    clipped = Config(raw={"mode": "interpretive", "ip_bc": {**block, "clip_at_end": True}}, root=".")
    plain_block = {k: v for k, v in block.items() if k != "envelope"}
    plain = Config(raw={"mode": "interpretive", "ip_bc": plain_block}, root=".")
    plain_clip = Config(raw={"mode": "interpretive", "ip_bc": {**plain_block, "clip_at_end": True}}, root=".")

    for t_next in (1410.0, edge - 0.25, edge, edge + 0.25, 1415.71, end):
        st = _GapState(t_next - 0.25, 155.0e3)
        off = _ip_bc_setup(bare, Exp(), st, t_next, 0.25)
        same = _ip_bc_setup(explicit, Exp(), st, t_next, 0.25)
        want = _running_min_target(ip_of, start, t_next, smooth)
        want_prev = _running_min_target(ip_of, start, st.t_ms, smooth)
        assert off["i_target"] == want and off["i_target_prev"] == want_prev
        assert same["i_target"] == off["i_target"] and same["i_target_prev"] == off["i_target_prev"]
        bare_plain = _ip_bc_setup(plain, Exp(), st, t_next, 0.25)
        assert bare_plain["i_target"] == _window_mean(ip_of, t_next, smooth)[0]
        assert bare_plain["i_target_prev"] == _window_mean(ip_of, st.t_ms, smooth)[0]

        seen = Exp()
        on = _ip_bc_setup(clipped, seen, st, t_next, 0.25)
        assert seen.seen and max(seen.seen) <= end + 1e-9
        if t_next <= edge + 1e-9:
            assert on["i_target"] == off["i_target"]
            assert on["i_target_prev"] == off["i_target_prev"]
        else:
            assert on["i_target"] > off["i_target"]
            _, late = _window_mean(ip_of, t_next, smooth)
            assert float(np.max(late)) > end

        seen_plain = Exp()
        on_plain = _ip_bc_setup(plain_clip, seen_plain, st, t_next, 0.25)
        assert seen_plain.seen and max(seen_plain.seen) <= end + 1e-9
        if t_next <= edge + 1e-9:
            assert on_plain["i_target"] == bare_plain["i_target"]
            assert on_plain["i_target_prev"] == bare_plain["i_target_prev"]
        else:
            assert on_plain["i_target"] == pytest.approx(155.0e3)
            assert on_plain["i_target"] > bare_plain["i_target"]


def test_gap_tau_decays_one_step_at_a_time_and_zero_matches_the_old_target():
    t = np.linspace(500.0, 700.0, 401)
    ip = 1.0e5 + 2.0e3 * (t - 500.0)

    class Exp:
        def scalar(self, name, t_ms):
            return float(np.interp(t_ms, t, ip))

    class St:
        t_ms = 549.0
        ip = 1.9e5
        ip_bc_delta = 0.01
        t_handover_ms = float("nan")
        ip_tgt = float("nan")
        ip_tgt_dot = float("nan")

    block = {"start_ms": 520, "end_ms": 620, "smooth_ms": 0, "tau_ms": 0, "freeze_fit": True}
    plain = _ip_bc_setup(Config(raw={"mode": "interpretive", "ip_bc": block}, root="."), Exp(), St(), 550.0, 1.0)
    zero = _ip_bc_setup(Config(raw={"mode": "interpretive", "ip_bc": {
        **block, "gap_tau_ms": 0, "envelope": "", "ni_from_target": False,
    }}, root="."), Exp(), St(), 550.0, 1.0)
    for key in ("in_window", "i_target", "i_target_prev", "w", "freeze_fit", "delta", "tgt"):
        assert plain[key] == zero[key]
    assert plain["ni_from_target"] is False and zero["ni_from_target"] is False

    # Flat measured current, so the only change is the decaying gap.
    m = 1.0e5
    gap0 = -2.1e3

    class Flat:
        def scalar(self, name, t_ms):
            return m

    cfg = Config(raw={"mode": "interpretive", "ip_bc": {
        "start_ms": 1200, "end_ms": 1416, "smooth_ms": 0, "tau_ms": 0,
        "gap_tau_ms": 5, "freeze_fit": True,
    }}, root=".")
    factor = float(np.exp(-1.0 / 5.0))
    st_ip = m + gap0
    for k in range(1, 6):
        out = _ip_bc_setup(cfg, Flat(), _GapState(1199.0 + k, st_ip), 1200.0 + k, 1.0)
        assert out["i_target"] == pytest.approx(m + gap0 * factor ** k)
        assert out["i_target_prev"] == pytest.approx(st_ip)
        st_ip = out["i_target"]


def test_shots_other_than_14793_leave_the_new_keys_off():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for shot in (14794, 14795):
        cfg = Config.load(root / f"configs/{shot}.yaml")
        blocks = [
            cfg.get("rampup", "step", "ip_bc") or {},
            (cfg.get("rampup", "rampdown") or {}).get("ip_bc") or {},
        ]
        for block in blocks:
            assert "envelope" not in block
            assert "gap_tau_ms" not in block
            assert "ni_from_target" not in block
            assert "clip_at_end" not in block
        zr = ((cfg.get("rampup", "rampdown") or {}).get("vs_pid") or {}).get("z_ref") or {}
        assert "ramp_ms" not in zr
        eccd = cfg.get("rampup", "step", "ip_fit", "by_scalar", "eccd")
        assert "shape_relax_ms" not in eccd and "filter_ms" not in eccd
        assert eccd["tau_ms"] == 5
    kept = Config.load(root / "configs/14794.yaml")
    assert kept.get("rampup", "step", "handover_relax", "ff_hold_ms") == 20
    flat = Config.load(root / "configs/14795.yaml")
    assert flat.get("rampup", "flattop", "solver", "outer_accept") == 0.01
    shot = Config.load(root / "configs/14793.yaml")
    step_bc = shot.get("rampup", "step", "ip_bc")
    assert "envelope" not in step_bc and "gap_tau_ms" not in step_bc and "ni_from_target" not in step_bc
    assert "clip_at_end" not in step_bc
    rd = shot.get("rampup", "rampdown", "ip_bc")
    assert rd["start_ms"] == 1200 and rd["end_ms"] == 1416
    assert rd["envelope"] == "running_min" and rd["gap_tau_ms"] == 5 and rd["ni_from_target"] is True
    assert rd["clip_at_end"] is True
    assert shot.get("rampup", "rampdown", "vs_pid", "z_ref", "ramp_ms") == 20
    assert shot.get("rampup", "step", "handover_relax").get("ff_hold_ms") is None
    # Round-5 shorts did not meet the 760 ms Rmin gate, so 14793 stays on the round-4 PI.
    eccd = shot.get("rampup", "step", "ip_fit", "by_scalar", "eccd")
    assert eccd["tau_ms"] == 5
    assert "shape_relax_ms" not in eccd and "filter_ms" not in eccd
    assert shot.get("rampup", "flattop", "solver", "lam_tol") == 0.2
    assert shot.get("rampup", "rampdown", "solver", "lam_tol") == 0.35


def test_continuity_subtracts_the_prescribed_target_change():
    moved = {"in_window": True, "i_target": 101.0e3, "i_target_prev": 100.0e3}
    ip0 = _continuity_ip0(100.0e3, 1.0, moved)
    assert rescue_continuous(ip0, 101.0e3, 1.20, 1.20, 0.25)
    still = {"in_window": True, "i_target": 100.0e3, "i_target_prev": 100.0e3}
    ip0 = _continuity_ip0(100.0e3, 1.0, still)
    assert not rescue_continuous(ip0, 101.0e3, 1.20, 1.20, 0.25)


def test_mono_diag_reports_negative_f2():
    n = 65
    geo = type("G", (), {})()
    geo.surf_rho = np.linspace(0.0, 1.0, n)
    geo.surf_rho[20] = geo.surf_rho[19]
    geo.surf_s = np.linspace(0.0, 1.0, n)
    geo.surf_q = np.ones(n)
    geo.surf_L = np.linspace(0.0, 2.0, n)
    geo.surf_F = np.full(n, 0.2)
    geo.F_edge = 0.2
    text = _mono_diag(geo, np.full(n, -1.0), 0.1, 0.0)
    value = float(text.split("minF2=")[1].split()[0])
    assert value < 0.0
    assert "k=20" in text


@pytest.fixture(scope="module")
def flat_bundle():
    from pathlib import Path
    from cedes.run import build_initial_state
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root / "configs/14795.yaml", ["ip_fit=off"])
    state, bundle = build_initial_state(cfg)
    return cfg, state, bundle


def test_geom_reject_drops_one_trial_and_a_persistent_failure_reports_rho(monkeypatch, flat_bundle):
    """A single broken trial is backed off; a step that never has a surface still fails."""
    import copy
    from cedes.coupling import step as stepmod
    from cedes.coupling.step import _NotAccepted, _prepare, advance

    cfg, state, b = flat_bundle
    assert state.ff_ck is None and np.isnan(state.t_handover_ms)
    ctx = _prepare(state, b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0)
    assert ctx.w_ff == 1.0
    raw = copy.deepcopy(cfg.raw)
    raw["solver"] = {**raw.get("solver", {}), "outer_tol": 1e-12}
    tight = Config(raw=raw, root=cfg.root)

    real = stepmod._frozen_map
    calls = {"n": 0}

    def once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise _NotAccepted("rho_tor is not monotonic (injected)", geom=True)
        return real(*args, **kwargs)

    monkeypatch.setattr(stepmod, "_frozen_map", once)
    _st, rec = advance(state, b["tables"], b["solver"], b["exp"], b["ts"], tight, b["R_phys"], 1.0)
    assert calls["n"] >= 2 and rec.n_geom_reject == 1

    def always(*args, **kwargs):
        raise _NotAccepted("rho_tor is not monotonic (injected)", geom=True)

    monkeypatch.setattr(stepmod, "_frozen_map", always)
    with pytest.raises(StepError, match="rho_tor"):
        advance(state, b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0)


def test_ni_from_target_defaults_to_the_measured_current(flat_bundle):
    import copy
    from cedes.coupling.step import _prepare

    cfg, state, b = flat_bundle
    st = copy.deepcopy(state)
    st.fit_scalar = "eccd"
    st.fit_x = 0.4
    st.fit_err = 0.0
    st.ip = abs(float(st.ip)) - 2.1e3
    raw = copy.deepcopy(cfg.raw)
    raw["ip_fit"] = {
        "scalar": "eccd", "eccd_profile": "uniform", "sigma_base": 1.0, "ecrh_channels": [],
        "by_scalar": {"eccd": {"tau_ms": 5, "rate_per_ms": 0.02, "min": 0.0, "max": 1.0}},
    }
    raw["ip_bc"] = {
        "start_ms": 0.0, "end_ms": 1.0e9, "smooth_ms": 0.0, "tau_ms": 0.0,
        "freeze_fit": True, "gap_tau_ms": 5,
    }
    bare = Config(raw=raw, root=cfg.root)
    ctx = _prepare(st, b["tables"], b["solver"], b["exp"], b["ts"], bare, b["R_phys"], 1.0)
    t_next = float(st.t_ms) + 1.0
    measured = abs(float(b["exp"].scalar("Ip", t_next)))
    assert ctx.i_ni == 0.4 * measured
    assert ctx.ipbc["ni_from_target"] is False
    keyed = copy.deepcopy(raw)
    keyed["ip_bc"] = {**raw["ip_bc"], "ni_from_target": False}
    ctx_off = _prepare(st, b["tables"], b["solver"], b["exp"], b["ts"],
                       Config(raw=keyed, root=cfg.root), b["R_phys"], 1.0)
    assert ctx_off.i_ni == ctx.i_ni
    on = copy.deepcopy(raw)
    on["ip_bc"] = {**raw["ip_bc"], "ni_from_target": True}
    ctx_on = _prepare(st, b["tables"], b["solver"], b["exp"], b["ts"],
                      Config(raw=on, root=cfg.root), b["R_phys"], 1.0)
    assert ctx_on.i_ni == 0.4 * float(ctx_on.ipbc["i_target"])
    assert ctx_on.i_ni != ctx.i_ni


def test_ff_ms_zero_matches_a_step_without_the_blend(flat_bundle):
    import copy
    from cedes.coupling.step import advance

    cfg, state, b = flat_bundle
    raw = copy.deepcopy(cfg.raw)
    raw["handover_relax"] = {"ff_ms": 0.0, "ip_tau0_ms": 0.0, "ip_tight_ms": 0.0}
    cfg0 = Config(raw=raw, root=cfg.root)
    s1, r1 = advance(state, b["tables"], b["solver"], b["exp"], b["ts"], cfg, b["R_phys"], 1.0)
    s0, r0 = advance(state, b["tables"], b["solver"], b["exp"], b["ts"], cfg0, b["R_phys"], 1.0)
    assert r0.Ip == r1.Ip and r0.w_ff == 1.0 and r1.w_ff == 1.0
    assert np.array_equal(s0.psi_pl, s1.psi_pl)
    assert np.array_equal(s0.u, s1.u)
    assert np.array_equal(s0.ffprime, s1.ffprime)
