"""Linear ρ interpolation of the Thomson chord, and the rejection rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cedes.transport.ts_interp import load_chord, rho_from_s


def _rho_map(path: Path, n_ch: int, s_ch: np.ndarray) -> None:
    s = np.linspace(0.0, 1.0, 11)
    np.savez(path, t_ms=np.array([500.0, 800.0]), s_ch=np.vstack([s_ch, s_ch]),
             s=np.vstack([s, s]), rho=np.vstack([s, s]))


def _frame(times, n_ch, te, ne, te_err=0.02, ne_err=0.02):
    rows = []
    for t in times:
        for c in range(1, n_ch + 1):
            rows.append({"shot": 1, "time": t, "channel": c, "r": 0.8, "z": 0.1 - 0.04 * (c - 1),
                         "te": te[t][c - 1], "te_error": te_err, "ne": ne[t][c - 1], "ne_error": ne_err})
    return pd.DataFrame(rows)


def test_edge_is_zero_and_core_is_held(tmp_path):
    s_ch = np.array([0.2, 0.5, 0.8])
    _rho_map(tmp_path / "rho.npz", 3, s_ch)
    te = {0.0: [0.8, 0.4, 0.2], 0.2: [0.8, 0.4, 0.2]}
    ne = {0.0: [0.5, 0.4, 0.3], 0.2: [0.5, 0.4, 0.3]}
    _frame([0.0, 0.2], 3, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    rho = np.array([0.0, 0.2, 0.5, 0.9, 1.0])
    y, d = ch.on_rho("te", 700.0, rho)
    assert y[0] == pytest.approx(800.0) and d[0] == pytest.approx(0.0)
    assert y[1] == pytest.approx(800.0) and d[1] == pytest.approx(0.0)
    assert y[-1] == pytest.approx(0.0) and d[-1] == pytest.approx(0.0)
    # 0.2 → 0.5 is 800 → 400 eV, slope −400/0.3
    assert y[2] == pytest.approx(400.0)
    assert y[3] == pytest.approx(100.0)
    assert d[3] == pytest.approx((0.0 - 200.0) / 0.2)


def test_time_midpoint_is_linear(tmp_path):
    s_ch = np.array([0.3, 0.6])
    _rho_map(tmp_path / "rho.npz", 2, s_ch)
    te = {0.0: [0.4, 0.2], 0.2: [0.8, 0.4]}
    ne = {0.0: [0.2, 0.2], 0.2: [0.4, 0.4]}
    _frame([0.0, 0.2], 2, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    y, _ = ch.on_rho("te", 600.0, np.array([0.3]))
    assert y[0] == pytest.approx(600.0)


def test_bad_points_are_dropped_and_same_surface_is_averaged(tmp_path):
    # channels at ρ = 0.10, 0.11 (cluster), 0.40, 0.70, plus a 4 keV spike and a 80% error
    s_ch = np.array([0.10, 0.11, 0.40, 0.70, 0.50, 0.55])
    _rho_map(tmp_path / "rho.npz", 6, s_ch)
    te_row = [1.0, 3.0, 0.5, 0.2, 4.0, 0.4]
    err = [0.1, 0.1, 0.02, 0.02, 0.1, 0.4]
    rows = []
    for t in (0.0, 0.2):
        for c, (tv, e) in enumerate(zip(te_row, err), start=1):
            rows.append({"shot": 1, "time": t, "channel": c, "r": 0.8, "z": 0.0,
                         "te": tv, "te_error": e, "ne": 0.3, "ne_error": 0.02})
    pd.DataFrame(rows).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    kr, ky = ch.knots("te", 600.0)
    # spike and 80% error are gone; the two close channels average by inverse variance: (1+3)/2 = 2 keV
    assert kr[0] == pytest.approx(0.105, abs=1e-6)
    assert ky[0] == pytest.approx(2000.0)
    assert 4.0e3 not in ky
    assert kr[-1] == pytest.approx(1.0) and ky[-1] == pytest.approx(0.0)


def test_hollow_te_is_flattened_and_edge_stays_zero(tmp_path):
    s_ch = np.array([0.05, 0.15, 0.25, 0.55, 0.70, 0.85])
    _rho_map(tmp_path / "rho.npz", 6, s_ch)
    hollow = [0.10, 0.12, 0.11, 0.40, 0.45, 0.50]
    peaked = [0.90, 0.80, 0.70, 0.40, 0.30, 0.20]
    te = {0.02: hollow, 0.10: peaked}
    ne = {0.02: [0.2] * 6, 0.10: [0.4] * 6}
    _frame([0.02, 0.10], 6, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    assert ch.hollow_times_ms() == [520.0]
    kr, ky = ch.knots("te", 520.0)
    assert np.all(ky[:-1] == pytest.approx(ky[0]))
    assert ky[-1] == pytest.approx(0.0)
    # 560 ms is halfway from the flat median to the peaked chord at ρ = 0.05
    y, _ = ch.on_rho("te", 560.0, np.array([0.05]))
    med = float(np.median(hollow)) * 1.0e3
    assert y[0] == pytest.approx(0.5 * (med + 900.0))


def test_boundary_cell_is_not_a_knot(tmp_path):
    s_ch = np.array([0.40, 0.70, 0.97])
    _rho_map(tmp_path / "rho.npz", 3, s_ch)
    te = {0.0: [0.8, 0.4, 0.9], 0.2: [0.8, 0.4, 0.9]}
    ne = {0.0: [0.3, 0.3, 0.3], 0.2: [0.3, 0.3, 0.3]}
    _frame([0.0, 0.2], 3, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    kr, ky = ch.knots("te", 600.0)
    assert kr[-2] == pytest.approx(0.70)
    assert ky[-1] == pytest.approx(0.0)
    y, _ = ch.on_rho("te", 600.0, np.array([0.97]))
    assert y[0] == pytest.approx(400.0 * (1.0 - 0.97) / 0.30)


def test_chord_outside_the_core_stays_flat(tmp_path):
    s_ch = np.array([0.95, 0.97])
    _rho_map(tmp_path / "rho.npz", 2, s_ch)
    te = {0.0: [0.12, 0.16], 0.2: [0.12, 0.16]}
    ne = {0.0: [0.04, 0.05], 0.2: [0.04, 0.05]}
    _frame([0.0, 0.2], 2, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    y, d = ch.on_rho("te", 600.0, np.array([0.0, 0.5, 1.0]))
    assert y == pytest.approx([140.0, 140.0, 140.0])
    assert d == pytest.approx([0.0, 0.0, 0.0])


def test_outlier_beyond_neighbours_is_removed(tmp_path):
    s_ch = np.linspace(0.10, 0.34, 6)
    _rho_map(tmp_path / "rho.npz", 6, s_ch)
    te_row = [0.50, 0.48, 2.0, 0.46, 0.44, 0.42]
    rows = []
    for t in (0.0, 0.2):
        for c, tv in enumerate(te_row, start=1):
            rows.append({"shot": 1, "time": t, "channel": c, "r": 0.8, "z": 0.0,
                         "te": tv, "te_error": 0.02, "ne": 0.3, "ne_error": 0.02})
    pd.DataFrame(rows).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    _, ky = ch.knots("te", 600.0)
    assert np.max(ky) < 600.0


def test_live_rho_puts_the_axis_channel_on_axis(tmp_path):
    # Stored map holds Te = 0.78 keV from the axis out to ρ = 0.46.
    # The live map puts that same channel on the magnetic axis.
    s_ch = np.array([0.46, 0.70, 0.85])
    _rho_map(tmp_path / "rho.npz", 3, s_ch)
    te = {0.0: [0.78, 0.40, 0.20], 0.2: [0.78, 0.40, 0.20]}
    ne = {0.0: [0.4, 0.3, 0.2], 0.2: [0.4, 0.3, 0.2]}
    _frame([0.0, 0.2], 3, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    y_old, _ = ch.on_rho("te", 600.0, np.array([0.0, 0.20]))
    assert y_old == pytest.approx([780.0, 780.0])
    s_nodes = np.linspace(0.0, 1.0, 11)
    rho_ch = rho_from_s(np.array([0.0, 0.40, 0.70]), s_nodes, s_nodes)
    kr, ky = ch.knots("te", 600.0, rho_ch=rho_ch)
    assert kr[0] == pytest.approx(0.0)
    assert ky[0] == pytest.approx(780.0)
    y_new, _ = ch.on_rho("te", 600.0, np.array([0.0, 0.20]), rho_ch=rho_ch)
    assert y_new[0] == pytest.approx(780.0)
    assert y_new[1] == pytest.approx(780.0 + (400.0 - 780.0) * (0.20 / 0.40))


def test_live_rho_ignores_the_stored_hollow_rewrite(tmp_path):
    s_ch = np.array([0.05, 0.15, 0.25, 0.55, 0.70, 0.85])
    _rho_map(tmp_path / "rho.npz", 6, s_ch)
    hollow = [0.10, 0.12, 0.11, 0.80, 0.70, 0.60]
    peaked = [0.90, 0.80, 0.70, 0.40, 0.30, 0.20]
    te = {0.02: hollow, 0.10: peaked}
    ne = {0.02: [0.2] * 6, 0.10: [0.4] * 6}
    _frame([0.02, 0.10], 6, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    assert ch.hollow_times_ms() == [520.0]
    kr, ky = ch.knots("te", 520.0)
    assert np.all(ky[:-1] == pytest.approx(ky[0]))
    # Live ρ reverses the chord: the 0.60 keV channel sits at ρ = 0.05, so the core is that point.
    rho_live = np.array([0.85, 0.70, 0.55, 0.25, 0.15, 0.05])
    y, _ = ch.on_rho("te", 520.0, np.array([0.0]), rho_ch=rho_live)
    assert y[0] == pytest.approx(600.0)


def test_live_rho_flattens_a_hollow_sample_before_time_interpolation(tmp_path):
    s_ch = np.array([0.05, 0.15, 0.25, 0.55, 0.70, 0.85])
    _rho_map(tmp_path / "rho.npz", 6, s_ch)
    peaked = [0.90, 0.80, 0.70, 0.40, 0.30, 0.20]
    hollow = [0.10, 0.12, 0.11, 0.40, 0.45, 0.50]
    te = {0.0: peaked, 0.02: hollow}
    ne = {0.0: [0.3] * 6, 0.02: [0.3] * 6}
    _frame([0.0, 0.02], 6, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"))
    med = float(np.median(hollow))
    y, _ = ch.on_rho("te", 510.0, np.array([0.05, 0.85]), rho_ch=s_ch)
    assert y[0] == pytest.approx(0.5 * (900.0 + med * 1.0e3))
    assert y[1] == pytest.approx(0.5 * (200.0 + med * 1.0e3))


def test_sqrt_psi_above_one_is_outside(tmp_path):
    s = np.linspace(0.0, 1.0, 5)
    rho = rho_from_s(np.array([0.0, 0.5, 1.2]), s, s)
    assert rho[0] == pytest.approx(0.0)
    assert rho[1] == pytest.approx(0.5)
    assert np.isnan(rho[2])


def test_hollow_keep_uses_the_measured_chord(tmp_path):
    s_ch = np.array([0.05, 0.15, 0.25, 0.55, 0.70, 0.85])
    _rho_map(tmp_path / "rho.npz", 6, s_ch)
    hollow = [0.10, 0.12, 0.11, 0.40, 0.45, 0.50]
    te = {0.02: hollow, 0.10: hollow}
    ne = {0.02: [0.2] * 6, 0.10: [0.2] * 6}
    _frame([0.02, 0.10], 6, te, ne).to_csv(tmp_path / "ts.csv", index=False)
    ch = load_chord(str(tmp_path / "ts.csv"), str(tmp_path / "rho.npz"), flatten_hollow=False)
    assert ch.hollow_times_ms() == []
    for rho_ch in (None, s_ch):
        kr, ky = ch.knots("te", 520.0, rho_ch)
        assert ky[:-1] == pytest.approx(np.array(hollow) * 1.0e3)
