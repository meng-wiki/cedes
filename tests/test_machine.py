"""Inductance symmetry and the external field of the stored equilibrium."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.equilibrium.residual import external_flux
from cedes.io.adapters.equil_txt import UnitScale, load_equil_txt
from cedes.io.adapters.tokamak_config import load_machine
from cedes.machine.tables import build_tables

ROOT = Path(__file__).resolve().parents[1]


def _tables():
    cfg = Config.load(ROOT / "configs" / "14795.yaml")
    machine = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    tables = build_tables(machine, cache_dir=cfg.path(cfg.get("machine", "tables_cache")))
    return cfg, tables


def test_efit_clock_places_800ms():
    from cedes.compare import efit_for
    from cedes.io.experiment import load_experiment, load_turns
    cfg, _unused = _tables()
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))
    exp = load_experiment(cfg.path(cfg.get("experiment", "csv")), turns,
                          t_offset_ms=float(cfg.get("experiment", "t_offset_ms")))
    fit = efit_for(exp, cfg)
    assert fit["t_ms"][0] == 600.0
    assert 700.0 not in fit["t_ms"]
    i = int(np.where(np.isclose(fit["t_ms"], 800.0))[0][0])
    assert abs(fit["R_out"][i] - 1.296367) < 1e-5
    assert abs(fit["R_in"][i] - 0.27000087) < 1e-5
    assert abs(fit["kappa"][i] - 1.6015899) < 1e-5


def test_inductance_symmetric():
    _cfg, tables = _tables()
    M = np.asarray(tables.M_ee)
    assert M.shape == (193, 193)
    assert np.max(np.abs(M - M.T)) == 0.0
    # A random positive combination of the diagonal must be positive.
    assert np.all(np.diag(M) > 0.0)


def test_external_field_against_checkpoint():
    cfg, tables = _tables()
    units = UnitScale.from_json(cfg.path(cfg.get("machine", "units")))
    ck = load_equil_txt(cfg.path(cfg.raw["resume_from"]), units)
    ext = np.asarray(external_flux(tables.to_jax(), ck.I_circ[:13], ck.I_pass[:180]))
    plasma = ck.psi - ck.psi_pl
    rel = np.linalg.norm(ext - plasma) / np.linalg.norm(plasma)
    assert rel < 2e-3
