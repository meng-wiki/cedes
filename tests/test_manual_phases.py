"""Manual phase times and the uniform-disk start of the first free-boundary solve."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.startup import disk_start as ds
from cedes.startup import rampup as ru
from cedes.startup.seed_current import SeedShape, disk_fraction, seed_weights

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tables():
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    m = load_machine(ROOT / "data/exl50u/machine/tokamak_config.dat", ROOT / "data/exl50u/machine/gridrange.flat")
    return build_tables(m, cache_dir=ROOT / "data/exl50u/tables_cache")


def test_disk_is_uniform_inside_and_zero_outside(tables):
    R0, Z0, a = 0.6, -0.04, 0.25
    w = seed_weights(tables, SeedShape(R0, Z0, kind="disk", radius=a)).reshape(
        np.asarray(tables.RR)[1:-1, 1:-1].shape)
    RR = np.asarray(tables.RR)[1:-1, 1:-1]
    ZZ = np.asarray(tables.ZZ)[1:-1, 1:-1]
    d = np.hypot(RR - R0, ZZ - Z0)
    h = 0.75 * max(float(tables.dR), float(tables.dZ))
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w[d > a + h] == 0.0)
    core = w[d < a - h]
    assert np.ptp(core) == pytest.approx(0.0, abs=1e-15)
    cell = float(tables.dR) * float(tables.dZ)
    assert core[0] / cell == pytest.approx(1.0 / (np.pi * a * a), rel=0.02)
    assert float(np.sum(w * RR)) == pytest.approx(R0, abs=2e-3)
    assert float(np.sum(w * ZZ)) == pytest.approx(Z0, abs=2e-3)


def test_disk_fraction_area_matches_circle(tables):
    a = 0.2
    f = disk_fraction(tables, 0.7, 0.0, a)
    assert float(f.sum()) * float(tables.dR) * float(tables.dZ) == pytest.approx(np.pi * a * a, rel=0.01)


def test_unknown_seed_kind_raises(tables):
    with pytest.raises(ValueError):
        seed_weights(tables, SeedShape(0.6, 0.0, kind="ring"))


def test_manual_phases_parse_and_validate():
    assert ds.ManualPhases.from_cfg(Config(raw={"rampup": {}}, root=ROOT)) is None
    assert ds.ManualPhases.from_cfg(Config(raw={"rampup": {"phases": {"mode": "auto"}}}, root=ROOT)) is None
    ph = ds.ManualPhases.from_cfg(Config(raw={"rampup": {"phases": {
        "mode": "manual", "breakdown_ms": 500, "rampup_ms": 540, "flattop_ms": 800, "end_ms": 1200}}}, root=ROOT))
    assert (ph.breakdown_ms, ph.rampup_ms, ph.flattop_ms, ph.end_ms) == (500.0, 540.0, 800.0, 1200.0)
    assert ph.rampdown_ms == 1200.0
    ph2 = ds.ManualPhases.from_cfg(Config(raw={"rampup": {"phases": {
        "mode": "manual", "breakdown_ms": 500, "rampup_ms": 540, "flattop_ms": 800,
        "rampdown_ms": 1200, "end_ms": 1430}}}, root=ROOT))
    assert ph2.rampdown_ms == 1200.0 and ph2.end_ms == 1430.0
    with pytest.raises(ValueError):
        ds.ManualPhases.from_cfg(Config(raw={"rampup": {"phases": {
            "mode": "manual", "breakdown_ms": 540, "rampup_ms": 500}}}, root=ROOT))
    with pytest.raises(ValueError):
        ds.ManualPhases.from_cfg(Config(raw={"rampup": {"phases": {
            "mode": "manual", "rampdown_ms": 700, "end_ms": 800}}}, root=ROOT))


def test_14795_uses_manual_phases_and_disk():
    cfg = Config.load(ROOT / "configs/14795.yaml", [])
    ph = ds.ManualPhases.from_cfg(cfg)
    assert (ph.breakdown_ms, ph.rampup_ms, ph.flattop_ms, ph.rampdown_ms, ph.end_ms) == (
        500.0, 520.0, 800.0, 1200.0, 1430.0)
    disk = ds.DiskParams.from_cfg(cfg.get("rampup", "disk"))
    assert disk.radius_m == pytest.approx(cfg.get("startup", "phase_b", "disk_radius_m"))
    assert cfg.get("startup", "phase_b", "shape") == "disk"


def test_run_dispatches_to_manual(monkeypatch):
    seen = {}

    def fake(cfg, ph, t_end, out_dir, verbose, save_at=()):
        seen["ph"] = ph
        return {"manual": True}

    monkeypatch.setattr(ru, "run_manual", fake)
    monkeypatch.setattr(ru, "prepare", lambda *a, **k: pytest.fail("the criteria path must not run"))
    cfg = Config(raw={"rampup": {"phases": {"mode": "manual"}}}, root=ROOT)
    assert ru.run(cfg, 1200.0, None, False) == {"manual": True}
    assert seen["ph"].rampup_ms == 540.0


def test_rescue_relaxes_lam_tol_only_on_the_last_try(monkeypatch):
    from cedes.coupling.step import StepError
    seen = []

    def fake_advance(state, tj, solver, exp, ts, cfg, R_phys, dt):
        lam_tol = float(cfg.get("solver", "lam_tol", default=0.2))
        seen.append((dt, lam_tol, float(cfg.get("solver", "outer_accept", default=0.01))))
        if lam_tol < 0.35:
            raise StepError("λ left the trusted range")
        return state, "rec"

    monkeypatch.setattr(ru, "advance", fake_advance)
    ctx = {"tj": None, "solver": None, "experiment": None, "ts": None, "R_phys": None}
    cfg = Config(raw={"solver": {"lam_tol": 0.2, "outer_accept": 0.01}}, root=ROOT)
    st, recs, halved, kind = ru.step_adaptive("s", ctx, cfg, 1.0, 0.25, rescue_accept=0.1, rescue_min_ms=0.125,
                                              rescue_lam_tol=0.35)
    assert halved == "rescued" and kind == "relaxed" and recs == ["rec"]
    # Halve to min_ms, then Picard+frozen mask, then the relaxed accept. Not below 0.25 ms.
    assert [x[0] for x in seen] == [1.0, 0.5, 0.25, 0.25, 0.25]
    assert seen[-1][1:] == (0.35, 0.1) and all(x[1] == 0.2 for x in seen[:-1])
    assert seen[-2][1:] == (0.2, 0.01)
    with pytest.raises(StepError):
        ru.step_adaptive("s", ctx, cfg, 1.0, 0.25, rescue_accept=0.1, rescue_min_ms=0.125)


def test_disk_start_14795_maps_the_chord_and_hands_over():
    from cedes.startup import initial_eq as ie
    cfg = Config.load(ROOT / "configs/14795.yaml", [])
    ph = ds.ManualPhases.from_cfg(cfg)
    cab = Config(raw=ru._merge(cfg.raw, {"startup": {"phase_b": {"t_bd_ms": ph.breakdown_ms}}}), root=cfg.root)
    ctx = ru.prepare(cab, ph.rampup_ms)
    assert ctx["phase_b"].meta["t_bd_ms"] == 500.0 and ctx["phase_b"].meta["kind"] == "disk"
    res, info = ds.c0_from_disk(ctx, cfg, ru.step_config(cfg), ph.rampup_ms, ie.C0Params(),
                                ds.DiskParams.from_cfg(cfg.get("rampup", "disk")))
    i = ctx["phase_b"].at(ph.rampup_ms)
    assert res.ok
    assert ctx["phase_b"].meta["ip_mode"] == "linear"
    assert res.meta["target_iter"] == 0
    assert res.Ip == pytest.approx(ctx["phase_b"].meta["I_target_A"], rel=1e-3)
    disk, c0 = info["passes"][0], info["passes"][-1]
    assert np.isfinite(disk["rho_ch"]).sum() >= 8
    # Flux-conserving C0 sits slightly off the chord: the innermost mapped ρ is still in the core.
    assert np.all(np.isfinite(c0["rho_ch"])) and float(np.nanmin(c0["rho_ch"])) < 0.2
    # With the coils fixed the static solve stops converging below the chord's axis pressure;
    # the first steps blend the rest in.
    assert -1.0 < c0["pressure_error"] <= 0.01 and c0["p0_eq_Pa"] > 10.0
    state, _geo, table = ru.handover(ctx, cfg, sw_probe(res, ph.rampup_ms))
    # Flux-conserving passives leave the vessel; the phase-B currents are not copied.
    assert table["passives"] == "flux_conserving" and not table["passive_identical"]
    assert table["Ip_eq_A"] == pytest.approx(table["Ip_target_A"], rel=1e-3)


def sw_probe(res, t_ms=540.0):
    from cedes.startup import switching as sw
    return sw.Probe(float(t_ms), float(res.Ip), float("nan"), res, {}, True, {"trigger": "manual"})


def test_three_shots_keep_the_14795_disk_and_ksigma_cap():
    """Ramp-down is added on the frozen 14795 disk radius and k_σ cap. End times come from each CSV."""
    expect = {14793: 1420.0, 14794: 1382.0, 14795: 1430.0}
    for shot, end in expect.items():
        cfg = Config.load(ROOT / f"configs/{shot}.yaml", [])
        ph = ds.ManualPhases.from_cfg(cfg)
        assert (ph.breakdown_ms, ph.rampup_ms, ph.flattop_ms, ph.rampdown_ms, ph.end_ms) == (
            500.0, 520.0, 800.0, 1200.0, end)
        assert cfg.get("rampup", "step", "vs_pid", "start_ms") == pytest.approx(520.0)
        assert cfg.get("rampup", "disk", "radius_m") == pytest.approx(0.25)
        assert cfg.get("startup", "phase_b", "disk_radius_m") == pytest.approx(0.25)
        fit = cfg.get("rampup", "step", "ip_fit")
        assert fit["scalar"] == "eccd"
        assert fit["by_scalar"]["sigma_corr"]["max"] == pytest.approx(4.0)
        assert fit["by_scalar"]["eccd"]["min"] == pytest.approx(0.0)
        assert "ip_fit" not in (cfg.get("rampup", "flattop") or {})
        assert "ip_fit" not in (cfg.get("rampup", "rampdown") or {})
        assert cfg.get("startup", "phase_b", "ip", "mode") == "linear"
        assert cfg.get("rampup", "rampdown", "solver", "ip_range_kA") == [1, 800]
        assert cfg.get("rampup", "ip_target") == "synthetic"


def test_rampdown_step_lands_on_1200_and_then_follows_ip():
    rows = [type("R", (), {"t_ms": 1198.0, "Ip": 5.0e5})(), type("R", (), {"t_ms": 1199.0, "Ip": 5.0e5})()]
    dt = ru.next_dt(1199.0, 1430.0, rows, in_flattop=True, in_rampdown=False, flattop_ms=800.0,
                    rampdown_ms=1200.0, dt_max=1.0, dt_min=0.25, frac=0.02, dt_flat=1.0)
    assert dt == pytest.approx(1.0)
    # A fast Ip drop asks for a shorter step; the flat-top 1 ms clock is not kept.
    rows = [type("R", (), {"t_ms": 1200.0, "Ip": 4.0e5})(), type("R", (), {"t_ms": 1201.0, "Ip": 2.0e5})()]
    dt = ru.next_dt(1201.0, 1430.0, rows, in_flattop=True, in_rampdown=True, flattop_ms=800.0,
                    rampdown_ms=1200.0, dt_max=1.0, dt_min=0.25, frac=0.02, dt_flat=1.0)
    assert dt == pytest.approx(0.25)
    # A resume has no previous step, so the first ramp-down step keeps the flat-top 1 ms clock.
    dt0 = ru.next_dt(1200.0, 1430.0, [], in_flattop=True, in_rampdown=True, flattop_ms=800.0,
                     rampdown_ms=1200.0, dt_max=1.0, dt_min=0.25, frac=0.02, dt_flat=1.0)
    assert dt0 == pytest.approx(1.0)


def test_flattop_checkpoint_is_a_copy(tmp_path):
    from cedes.coupling.state import State
    from cedes.control.vs_pid import PidState
    state = State(
        t_ms=1200.0, psi_pl=np.ones((2, 2)), psi_pl_prev=np.ones((2, 2)),
        I_e=np.arange(4.0), Iy=np.arange(3.0), Iy_prev=np.arange(3.0),
        lam=1.0, u=np.linspace(0, 1, 4), Phi_b=0.1,
        s_ff=np.linspace(0, 1, 4), ffprime=np.ones(4),
        s_ck=np.linspace(0, 1, 3), pprime_ck=np.ones(3), pid=PidState(),
        alpha_te=2.0, beta_te=1.0, te0=400.0, ne0=1e19, r0=1.0, t0_ms=800.0,
        R_A=0.8, Z_A=0.0, psi_A=0.05, psi_B=0.01, sign_ip=1.0, F_edge=0.6,
        ip=5.0e5, fit_x=1.8,
    )
    path = ru._save_flattop_checkpoint(state, tmp_path / "checkpoint_flattop")
    state.t_ms = 1201.0
    state.psi_pl[:] = 0.0
    state.fit_x = 9.0
    got = State.load(path.parent)
    assert got.t_ms == pytest.approx(1200.0)
    assert got.fit_x == pytest.approx(1.8)
    assert np.all(got.psi_pl == 1.0)


def test_resume_does_not_replay_startup(monkeypatch, tmp_path):
    from cedes.control.vs_pid import PidState
    from cedes.coupling.state import State
    z = np.zeros(2)
    state = State(
        t_ms=1200.0, psi_pl=np.ones((2, 2)), psi_pl_prev=np.ones((2, 2)),
        I_e=np.arange(4.0), Iy=z, Iy_prev=z, lam=1.0, u=z, Phi_b=0.1,
        s_ff=z, ffprime=z, s_ck=z, pprime_ck=z, pid=PidState(),
        alpha_te=2.0, beta_te=1.0, te0=400.0, ne0=1e19, r0=1.0, t0_ms=800.0,
        R_A=0.8, Z_A=0.0, psi_A=0.05, psi_B=0.01, sign_ip=1.0, F_edge=0.6,
        ip=5.0e5, table_hash="", fit_x=1.7,
    )
    state.save(tmp_path / "checkpoint_flattop")
    monkeypatch.setattr(ru, "prepare", lambda *a, **k: pytest.fail("startup must not run"))
    monkeypatch.setattr(ru, "run_manual", lambda *a, **k: pytest.fail("startup must not run"))
    monkeypatch.setattr(ru, "host_context", lambda cfg: {"experiment": object(), "tables": None})

    def fake_loop(out, cfg, scfg, t_end, *a, **k):
        assert out["resumed"] is True and out["state"].t_ms == pytest.approx(1200.0)
        assert out["state"].fit_x == pytest.approx(1.7)
        assert k.get("resume_flat") is True and t_end == pytest.approx(1430.0)
        out["wall_loop_s"] = 0.0
        return out

    monkeypatch.setattr(ru, "loop", fake_loop)
    cfg = Config.load(ROOT / "configs/14795.yaml", [])
    ru.run_resume(cfg, tmp_path / "checkpoint_flattop", 1430.0, None, verbose=False)


def test_auto_mode_rejects_linear_breakdown():
    cfg = Config.load(ROOT / "configs/14795.yaml", ["rampup.phases.mode=auto"])
    with pytest.raises(ValueError, match="manual"):
        ru.run(cfg, 600.0, None, verbose=False)


def test_held_rows_are_interpolated(tmp_path):
    import pandas as pd
    from cedes.io.experiment import COIL_COLS, held_rows, interpolate_held
    t = np.arange(6) * 1e-3
    df = pd.DataFrame({"time": t, **{c: 10.0 * np.arange(6) for c in COIL_COLS},
                       "IP_EXP": np.arange(6, dtype=float), "Z_EXP": np.arange(6, dtype=float)})
    for c in COIL_COLS + ["IP_EXP"]:
        df.loc[3, c] = df.loc[2, c]
    assert held_rows(df).tolist() == [False, False, False, True, False, False]
    out, n = interpolate_held(df)
    assert n == 1 and out.loc[3, "CS_EXP"] == pytest.approx(30.0) and out.loc[3, "IP_EXP"] == pytest.approx(3.0)
    assert out.loc[3, "Z_EXP"] == 3.0
