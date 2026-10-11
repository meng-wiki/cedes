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
    with pytest.raises(ValueError):
        ds.ManualPhases.from_cfg(Config(raw={"rampup": {"phases": {
            "mode": "manual", "breakdown_ms": 540, "rampup_ms": 500}}}, root=ROOT))


def test_14795_uses_manual_phases_and_disk():
    cfg = Config.load(ROOT / "configs/14795.yaml", [])
    ph = ds.ManualPhases.from_cfg(cfg)
    assert (ph.breakdown_ms, ph.rampup_ms, ph.flattop_ms, ph.end_ms) == (500.0, 540.0, 800.0, 1200.0)
    disk = ds.DiskParams.from_cfg(cfg.get("rampup", "disk"))
    assert disk.radius_m == pytest.approx(cfg.get("startup", "phase_b", "disk_radius_m"))
    assert cfg.get("startup", "phase_b", "shape") == "disk"


def test_run_dispatches_to_manual(monkeypatch):
    seen = {}

    def fake(cfg, ph, t_end, out_dir, verbose):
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
    st, recs, halved = ru.step_adaptive("s", ctx, cfg, 1.0, 0.25, rescue_accept=0.1, rescue_min_ms=0.125,
                                        rescue_lam_tol=0.35)
    assert halved == "rescued" and recs == ["rec"]
    assert [x[0] for x in seen] == [1.0, 0.5, 0.25, 0.125, 0.125]
    assert seen[-1][1:] == (0.35, 0.1) and all(x[1] == 0.2 for x in seen[:-1])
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
    i = ctx["phase_b"].at(540.0)
    assert res.ok and res.Ip == pytest.approx(ctx["phase_b"].Ip[i], rel=1e-6)
    disk, c0 = info["passes"][0], info["passes"][-1]
    assert np.isfinite(disk["rho_ch"]).sum() >= 8
    assert np.all(np.isfinite(c0["rho_ch"])) and float(np.nanmin(c0["rho_ch"])) < 0.1
    # With the coils fixed the static solve stops converging below the chord's axis pressure;
    # the first steps blend the rest in.
    assert -1.0 < c0["pressure_error"] <= 0.01 and c0["p0_eq_Pa"] > 10.0
    state, _geo, table = ru.handover(ctx, cfg, sw_probe(res))
    assert table["Ip_rel"] < 1e-4 and table["passive_identical"]


def sw_probe(res):
    from cedes.startup import switching as sw
    return sw.Probe(540.0, float(res.Ip), float("nan"), res, {}, True, {"trigger": "manual"})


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
