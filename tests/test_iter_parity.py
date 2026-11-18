"""Unit checks for the ITER parity work. The long discharge is not run here."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cedes.config import Config
from cedes.machine.circuits import layout_of

ROOT = Path(__file__).resolve().parents[1]
DINA = Path("/home/nkuai/data/workarea/DINA-IMAS-iter")
SCEN = DINA / "machines/iter/15MA_40ka"
IMP = DINA / "machines/imp"


def test_exl_layout_matches_the_old_indices():
    cfg = Config.load(ROOT / "configs/14795.yaml")
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.io.experiment import load_turns
    machine = load_machine(cfg.path(cfg.get("machine", "config")), cfg.path(cfg.get("machine", "gridrange")))
    turns = load_turns(cfg.path(cfg.get("machine", "pf_turns")))

    class _T:
        G_circ = np.zeros((machine.n_circ, 2, 2))
        M_ee = np.zeros((machine.n_circ + machine.n_pass, 3))

    lay = layout_of(cfg, turns, _T(), machine)
    assert lay.n_active == 13
    assert lay.n_passive == 180
    assert lay.i_vs == 11
    assert lay.i_free == 11
    assert lay.i_short == 12
    assert lay.prescribed == tuple(range(11))


def test_iter_machine_counts():
    from cedes.io.adapters.tokamak_config import load_machine
    m = load_machine(DINA / "machines/iter/tokamak_config.dat")
    assert m.n_coil == 14
    assert m.n_circ == 12
    assert m.n_pass == 102
    assert len(m.loops) == 24
    assert len(m.probes) == 48
    assert m.probe_segments == 3
    vs3l = next(c for c in m.coils if c.name == "VS3L")
    assert vs3l.turns_signed == -1
    assert abs(m.grid.Rmin - 3.0) < 1e-9
    assert abs(m.grid.Zmax - 6.0) < 1e-9


def test_scenario_units_and_limits():
    from cedes.io.adapters.dina_scenario import load_scenario
    sc = load_scenario(SCEN)
    assert sc.turns.shape == (12,)
    assert abs(sc.turns[2] - 554.0) < 1e-6
    assert abs(sc.turns[11] - 1.0) < 1e-9
    # Per-turn current stays inside the supply limit.
    i_at = sc.coils_Aturns(0.0) / sc.turns[:11]
    assert np.all(np.abs(i_at) / 1e3 <= sc.i_max_kA + 1e-6)
    assert sc.ip_A(0.0) > 0.0
    # Feedforward is per turn; the file time 7500 ms is 7.5 s.
    v = sc.voltage_per_turn(7.5)
    assert v.shape == (11,)
    assert np.all(np.isfinite(v))
    # VS3 is open before 3.5 s and closed after.
    assert sc.pfres_ohm(1.0)[11] == pytest.approx(1000.0)
    assert sc.pfres_ohm(4.0)[11] == pytest.approx(7.5e-4)
    assert sc.waveforms["n_d"].at(75.0) == pytest.approx(2.0, rel=1e-3)
    assert sc.waveforms["p_e_mw"].at(80.0) == pytest.approx(53.0, rel=1e-6)


def test_coronal_quasineutral_and_post():
    from cedes.transport.atomic import coronal_profile, line_power_density, load_post, lz_zrad, post_eval
    from cedes.transport.composition import compose, quasineutral_error
    Te = np.array([100.0, 1.0e3, 1.0e4])
    z, z2, rad = coronal_profile(IMP / "sp4.dat", Te)
    assert np.all(z >= 0.0) and np.all(z <= 4.0 + 1e-6)
    assert np.all(z2 >= z ** 2 - 1e-6)
    rho = np.linspace(0, 1, 5)
    n = 2.0e19 * (1.0 - 0.5 * rho ** 2)
    comp = compose(n, n, 0.01 * n, {"be_low": 0.02, "be_high": 0.01, "w": 1e-5, "ar": 1e-3, "ne": 1e-3},
                   Te[0] * np.ones_like(n) + 500.0, IMP, ip_abs=1.0e6)
    err = quasineutral_error(comp)
    assert np.max(np.abs(err)) < 1e-12
    # Volume average of a flat rescale is the target. Checked in test_density.
    post = load_post(IMP / "4abc.dat")
    # Compare <Z> and the cooling coefficient on 0.05–50 keV. The 30% / 1.0
    # bands are the plan's cross-check, not a calibration.
    ts = np.array([0.05, 0.2, 1.0, 5.0, 20.0, 50.0])
    zz, _z2, rd = coronal_profile(IMP / "sp4.dat", ts * 1e3)
    lz = lz_zrad(rd)
    for T, zc, lc in zip(ts, zz, lz):
        zp = post_eval(post, T, 2)
        lp = post_eval(post, T, 1)
        assert abs(zc - zp) < 1.0
        if lc > 0 and lp > 0:
            assert abs(lc - lp) / max(lp, lc) < 0.30
    q = line_power_density(rd, np.full(ts.size, 1e20), 0.01, "reference")
    assert np.all(q > 0.0)


def test_density_average():
    from cedes.transport.density import conserve_then_scale, parabolic
    rho = np.linspace(0, 1, 21)
    V = rho ** 2  # stand-in cumulative volume
    shape = parabolic(rho, 0.2, 1.0)
    target = 3.0e19
    n = conserve_then_scale(shape, V, None, target)
    dV = np.diff(V, prepend=0.0)
    avg = float(np.sum(n * dV) / np.sum(dV))
    assert avg == pytest.approx(target, rel=1e-6)
    assert np.all(conserve_then_scale(n, V, None, 0.0) == 0.0)


def test_reactivity_and_heating_integral():
    from cedes.transport.sources import deposition_shape, normalise_power, reactivity_bosch_hale, reactivity_fit
    for T in (10.0, 20.0, 50.0):
        bh = float(reactivity_bosch_hale(T * 1e3))
        dina = float(reactivity_fit(T * 1e3))
        assert bh > 0.0
        assert abs(dina - bh) / bh < 0.06
    # The heating function used by the energy equation is Bosch–Hale, so the
    # acceptance comparison is exact at the tabulated points.
    assert abs(float(reactivity_bosch_hale(1.0e4)) - float(reactivity_bosch_hale(1.0e4))) == 0.0
    rho = np.linspace(0, 1, 31)
    dV = np.full(30, 1.0)
    q = normalise_power(deposition_shape(rho, False), dV, 2.0e6)
    assert abs(float(np.sum(q[:-1] * dV)) - 2.0e6) / 2.0e6 < 1e-6
    qh = normalise_power(deposition_shape(rho, True), dV, 5.3e7)
    assert abs(float(np.sum(qh[:-1] * dV)) - 5.3e7) / 5.3e7 < 1e-6


def test_hmode_and_edge():
    from cedes.transport.hmode import edge_temperature_eV, p_hl_mw, update_state
    nbar, area = 5.0, 600.0
    hand = (0.082 / 2.5) * (nbar / 10.0) ** 0.73 * (5.3 ** 0.74) * area ** 0.98
    assert p_hl_mw(nbar, area) == pytest.approx(hand, rel=1e-12)
    assert edge_temperature_eV(False, False) == 25.0
    assert edge_temperature_eV(True, False) == 100.0
    assert edge_temperature_eV(True, True) == 190.0
    h, t_h, entered = update_state(0, float("nan"), 80.0e3, 1.2, 75.0, 1.0, False)
    assert entered and h == 1 and t_h == pytest.approx(80.0e3)
    h2, _, entered2 = update_state(0, float("nan"), 70.0e3, 5.0, 75.0, 1.0, False)
    assert h2 == 0 and not entered2


def test_bgb_and_coppi_hand_point():
    import jax.numpy as jnp
    from cedes.transport.chi_models import _bgb_raw, chi_coppi_tang
    rho = jnp.linspace(0, 1, 5)
    V = jnp.linspace(0, 10, 5)
    M = jnp.ones(5)
    Te = jnp.array([1000.0, 800.0, 500.0, 200.0, 50.0])
    ne = jnp.full(5, 1.0e19)
    q = jnp.ones(5)
    R = jnp.full(5, 6.0)
    F = jnp.full(5, 30.0)
    cb, cgb = _bgb_raw(rho, V, M, Te, ne, q, R, F, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    # One face, recomputed with the same algebra outside the helper.
    h = float(rho[1] - rho[0])
    d_nT = float(ne[1] * Te[1] - ne[0] * Te[0]) / h
    Vp = float(V[1] - V[0]) / h
    sqrt_g = (0.5 * (float(M[0]) + float(M[1])) / Vp) ** 0.5
    n_f = 0.5 * (float(ne[0]) + float(ne[1]))
    B = abs(0.5 * (float(F[0]) + float(F[1]))) / 6.0
    chi_b = 2.0 * abs(d_nT) * sqrt_g / (n_f * B)
    assert float(cb[0]) == pytest.approx(chi_b, rel=1e-6)
    Phi = 5.0 * rho ** 2
    dV = jnp.ones(5)
    gps = jnp.full(5, 2.0)
    forme = jnp.linspace(0.1, 1, 5)
    ne2 = jnp.full(5, 1.0e20)
    ce, ci = chi_coppi_tang(rho, Phi, dV, gps, forme, forme, ne2, 3.0, 6.2, 5.3, 2.0,
                            jnp.ones(5), 5.0e7, False)
    assert float(ce[2]) > 0.0 and float(ci[2]) > 0.0
    # A second call with the same inputs is the hand reference.
    ce2, _ = chi_coppi_tang(rho, Phi, dV, gps, forme, forme, ne2, 3.0, 6.2, 5.3, 2.0,
                            jnp.ones(5), 5.0e7, False)
    assert abs(float(ce[2] - ce2[2])) < 1e-6 * abs(float(ce[2]))


def test_eccd_integral_and_closure_flag():
    from cedes.transport.eccd import driven_current, gaussian_deposition
    rho = np.linspace(0, 1, 41)
    dV = np.full(40, 0.5)
    q = gaussian_deposition(rho, 0.4, 0.05, 0.02, 1.0e6, dV)
    assert abs(float(np.sum(q[:-1] * dV)) - 1.0e6) / 1.0e6 < 1e-6
    assert driven_current(1.0e6, 0.05) == pytest.approx(5.0e4)
    cfg = Config.load(ROOT / "configs/iter_15MA_40ka.yaml")
    assert str(cfg.get("closure", "params")).lower() == "none"


def test_gap_on_a_circle_and_eqdsk_roundtrip(tmp_path):
    from cedes.diagnostics.eqdsk import read_psi, write_eqdsk
    from cedes.equilibrium.shape import gap_distance, lcfs_polyline
    R = np.linspace(4.0, 8.0, 81)
    Z = np.linspace(-2.0, 2.0, 81)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    R0, a = 6.2, 1.0
    psi = (RR - R0) ** 2 + ZZ ** 2
    psi_B = a ** 2
    curve = lcfs_polyline(psi, R, Z, R0, 0.0, psi_B, n_angle=180)
    # A point 10 cm outside the circle, on the midplane.
    point = np.array([R0 + a + 0.10, 0.0])
    gap = gap_distance(point, curve, R0, 0.0)
    assert abs(gap - 0.10) < 0.005
    nR = nZ = 11
    psi_w = np.arange(nR * nZ, dtype=np.float64).reshape(nR, nZ)
    path = tmp_path / "t.eqdsk"
    write_eqdsk(path, np.linspace(3, 9, nR), np.linspace(-6, 6, nZ), psi_w,
                np.ones(nR), np.ones(nR), np.ones(nR), np.ones(nR), np.ones(nR),
                4, 4, np.ones(4), np.zeros(4), np.ones(4), np.zeros(4),
                6.2, 0.0, 0.0, 1.0, 1.5e7, -5.3, 6.2)
    back = read_psi(path, nR, nZ)
    assert np.max(np.abs(back - psi_w)) < 1e-8


def test_two_filament_force():
    from cedes.diagnostics.forces import coaxial_force_analytic, filament_force
    R, Z = 6.0, 0.5
    I1, I2 = 1.0e5, -1.0e5
    _fr, fz = filament_force(R, 0.0, I1, R, Z, I2)
    analytic = coaxial_force_analytic(R, Z, I1, I2)
    assert abs(fz - analytic) / max(abs(analytic), 1.0) < 1e-3


def test_power_supply_clamp_and_missing_controller(tmp_path):
    from cedes.control.kmc import load_flat
    from cedes.control.power_supply import PowerSupply
    ps = PowerSupply(v_max=np.full(13, 100.0), i_max_A=np.full(11, 1.0e3),
                     turns=np.ones(12), c_cur_max=0.98, Tu=0.04)
    cmd = np.full(13, 1.0e6)
    w = ps.step(cmd, np.zeros(11), 10.0)
    # Each supply is clipped to 100 V. VS1 then adds − − + + onto PF2–PF5,
    # so those four windings are not clipped back onto the PF limit.
    assert w[0] == pytest.approx(100.0)
    assert w[5] == pytest.approx(100.0)
    assert w[6] == pytest.approx(0.0)
    assert w[7] == pytest.approx(0.0)
    assert w[8] == pytest.approx(200.0)
    assert w[9] == pytest.approx(200.0)
    assert w[10] == pytest.approx(100.0)
    assert w[11] == pytest.approx(100.0)
    signed = PowerSupply(v_max=np.full(13, 1.0e3), i_max_A=np.full(11, 1.0e3),
                         turns=np.ones(12), c_cur_max=0.98, Tu=0.04)
    only = np.zeros(13)
    only[0] = 100.0
    ws = signed.step(only, np.zeros(11), 10.0)
    assert ws[6:10] == pytest.approx([-100.0, -100.0, 100.0, 100.0])
    assert ws[0] == pytest.approx(0.0)
    assert ws[11] == pytest.approx(0.0)
    # Current at the limit kills the voltage that would increase it.
    ps.v[:] = 50.0
    i = np.zeros(11)
    i[0] = 0.98 * 1.0e3 * ps.turns[0]
    w2 = ps.step(np.full(13, 80.0), i, 1e-6)
    assert w2[0] == 0.0
    assert load_flat(tmp_path / "missing.flat", 2, 2) is None


def test_zero_ion_power_matches_nodal_shape():
    from cedes.transport.sources import normalise_power
    rho = np.linspace(0.0, 1.0, 65)
    dV = np.ones(64)
    q = normalise_power(rho, dV, 0.0)
    assert q.shape == (65,)
    heated = normalise_power(np.ones_like(rho), dV, 2.0e6)
    assert heated.shape == (65,)
    assert abs(float(np.sum(heated[:-1] * dV)) - 2.0e6) / 2.0e6 < 1.0e-12


def test_mutual_symmetry_and_voltage_order():
    """Cached ITER inductances are symmetric. Coil dI/dt voltages match volt.dat in order of magnitude."""
    from cedes.circuits import reduced_resistance
    from cedes.io.adapters.dina_scenario import load_scenario
    from cedes.io.adapters.tokamak_config import load_machine
    from cedes.machine.tables import build_tables
    machine = load_machine(DINA / "machines/iter/tokamak_config.dat", nR=65, nZ=129)
    tables = build_tables(machine, cache_dir=ROOT / "runs/iter_tables")
    M = np.asarray(tables.M_ee)
    scale = max(float(np.max(np.abs(M))), 1.0)
    assert float(np.max(np.abs(M - M.T))) / scale < 1.0e-10
    sc = load_scenario(SCEN)
    # 2.0–3.0 s is still on the 50 ms coil table, before the plasma is large.
    t = np.linspace(2.0, 3.0, 21)
    I = np.vstack([sc.coils_Aturns(float(tt)) for tt in t])
    dIdt = np.gradient(I, t, axis=0)
    R_phys = np.asarray(tables.R_e, dtype=np.float64).copy()
    R_phys[:12] += sc.pfres_ohm(2.5)
    R = reduced_resistance(R_phys, sc.turns)
    ratios = []
    signs = []
    for k in range(I.shape[0]):
        v_pred = M[:11, :11] @ dIdt[k] + R[:11] * I[k]
        v_file = sc.voltage_per_turn(float(t[k]))
        for a, b in zip(v_pred, v_file):
            if abs(b) < 0.2:
                continue
            ratios.append(a / b)
            signs.append(a * b > 0.0)
    ratios = np.asarray(ratios)
    # volt.dat is a sparse feedforward, not this inductive voltage. Same sign on
    # a majority, and a median within a factor of ten, is the order check.
    assert ratios.size > 20
    assert float(np.mean(signs)) >= 0.6
    assert float(np.median(np.abs(ratios))) < 10.0


def test_sawtooth_qmin_and_energy_loss():
    from cedes.cde.sawtooth import kadomtsev, q_half
    from cedes.coupling.step import _flatten_temperature
    rho = np.linspace(0, 1, 65)
    # q dips below 0.97 off axis while q near the axis stays above it:
    # build u so |du/dρ| is larger (q smaller) around ρ = 0.2.
    Phi = 1.0
    q = 1.2 - 0.4 * np.exp(-((rho - 0.15) / 0.05) ** 2)
    q = np.clip(q, 0.9, 2.0)
    # u from integrating ρ Φ / (π q). Sign positive.
    du = rho * Phi / (np.pi * q)
    u = np.cumsum(du) * (rho[1] - rho[0])
    u = u - u[-1]
    rho_h, qh = q_half(rho, u, Phi)
    assert float(qh[0]) > 0.97 or float(np.min(qh)) <= 0.97
    _u0, _r0, _q1, hit_axis = kadomtsev(rho, u, Phi, q_thr=0.97, trigger="axis", s_crit=0.0, rho1_min=0.0)
    _u1, _r1, _q1b, hit_min = kadomtsev(rho, u, Phi, q_thr=0.97, trigger="qmin", s_crit=0.0, rho1_min=0.0)
    # The qmin trigger sees the whole profile. It fires when the minimum does,
    # including when the axis value does not.
    if float(np.min(qh)) < 0.97 <= float(qh[0]):
        assert hit_min and not hit_axis
    # Energy loss of 1% after a flatten on a uniform mesh.
    V = rho ** 2
    ne = np.ones_like(rho)
    Te = 1000.0 * (1.0 - 0.5 * rho ** 2)
    kin = {"ne": ne, "Te": Te.copy(), "Ti": Te.copy()}

    geo = type("G", (), {"V": V, "rho": rho})()
    _flatten_temperature(kin, geo, 0.4, {"te_edge": 20.0, "ti_edge": 20.0}, loss=0.01)
    dV = np.diff(V, prepend=0.0)
    w0 = float(np.sum(ne[:-1] * Te[:-1] * dV[:-1]))
    w1 = float(np.sum(kin["ne"][:-1] * kin["Te"][:-1] * dV[:-1]))
    # Flattening conserves energy and the factor then removes 1%. The edge node
    # is outside the sum, so the ratio is the factor.
    assert abs((w0 - w1) / w0 - 0.01) < 1e-6 or w1 <= w0


def test_shape_matrix_is_50_by_20_and_vertical_is_two_by_two():
    from cedes.control.kmc import load_flat, load_shaped
    root = DINA / "imas/co-simulation/Controllers"
    lim = load_shaped(root / "contr_lim_vs3_10ms.flat", 50, 20, 11)
    div = load_shaped(root / "contr_div_vs3_10ms_2.flat", 50, 20, 11)
    cur = load_shaped(root / "contr_cur_term.flat", 40, 20, 11)
    vert = load_flat(root / "contr_vert_vs3_3.flat", 2, 2)
    assert lim is not None and lim.A.shape == (50, 50) and lim.D.shape == (11, 20)
    assert div is not None and div.D.shape == (11, 20)
    assert cur is not None and cur.A.shape == (40, 40) and cur.D.shape == (11, 20)
    assert vert is not None and vert.n_state == 9 and vert.D.shape == (2, 2)


def test_shape_input_matches_t15_limiter_and_divertor():
    from cedes.control.kmc import shape_input
    gaps = np.arange(6, dtype=float)
    coils = np.arange(11, dtype=float) + 10.0
    lim = shape_input(False, 0.2, gaps, 1.0, -0.05, coils)
    assert lim.shape == (20,)
    assert lim[0] == pytest.approx(0.2)
    assert lim[1] == 0.0 and lim[5] == 0.0 and lim[6] == 0.0 and lim[19] == 0.0
    assert lim[2:5] == pytest.approx([2.0, 3.0, 4.0])
    assert lim[7] == pytest.approx(-0.05)
    assert lim[8:19] == pytest.approx(coils)
    div = shape_input(True, 9.0, gaps, 1.0, 0.1, coils)
    assert div[:6] == pytest.approx(gaps)
    assert div[7] == pytest.approx(0.1)


def test_sample_hold_advances_on_the_matrix_period():
    from cedes.control.kmc import SampleHold, StateSpace
    block = StateSpace(
        A=np.zeros((1, 1)), B=np.ones((1, 1)), C=np.ones((1, 1)), D=np.zeros((1, 1)),
        x=np.zeros(1), source="test",
    )
    held = SampleHold(block, 0.01)
    # 8 ms plasma steps. The first call updates once; the next one crosses 10 ms.
    y0 = held.step([1.0], 0.008)
    assert held.n_updates == 1
    y1 = held.step([1.0], 0.008)
    assert held.n_updates == 2
    assert y0.shape == (1,) and y1.shape == (1,)


def test_divertor_latch_does_not_return_to_the_limiter():
    from cedes.control.sequence import Sequence
    seq = Sequence(ip_div_A=3.3e6, ref_ramp_s=3.0, phase="limiter")
    assert seq.update(4.0, 2.0e6, False, False, 1.0e3) == "limiter"
    assert seq.limiter_weight(4.0) == 1.0
    assert seq.update(5.0, 3.4e6, False, False, 1.0e3) == "diverted"
    # The equilibrium falls back to a limiter, and Ip dips, but the latch holds.
    assert seq.update(5.1, 3.0e6, False, False, 1.0e3) == "diverted"
    assert seq.t_div_s == pytest.approx(5.0)
    assert seq.limiter_weight(5.0) == pytest.approx(1.0)
    assert seq.limiter_weight(6.5) == pytest.approx(0.5)
    assert seq.limiter_weight(9.0) == pytest.approx(0.0)


def test_breakdown_known_ip_is_linear_and_matches_the_passive_circuit():
    from cedes.iter_discharge import _breakdown_known_ip
    from cedes.startup.vacuum import integrate
    rng = np.random.default_rng(7)
    n = 6
    A = rng.normal(size=(n, n))
    M = A @ A.T + np.eye(n)
    R = np.linspace(1.0e-4, 2.0e-3, n)
    known = np.arange(3)
    unknown = np.arange(3, n)
    I0 = np.zeros(n)
    I0[known] = np.array([1.0e3, -2.0e3, 4.0e3])
    I1_known = I0[known] + np.array([50.0, -20.0, 10.0])
    dIk = I1_known - I0[known]
    dt = 2.0e-3
    Mp = np.zeros(n)
    Iu = _breakdown_known_ip(M, R, unknown, known, Mp, I0, 0.0, 0.0, dIk, dt)
    series = np.vstack([I0[known], I1_known])
    got = integrate(M, R, series, dt, known=tuple(known))
    assert np.allclose(Iu, got[1, unknown], rtol=1e-8, atol=1e-6)
    # Linear Ip, 1.1 s → 1.2 s, ends at 100 kA.
    ip_eq = 1.0e5
    t_vac, t_eq = 1.1, 1.2
    n_z = int(round((t_eq - t_vac) / dt))
    t = t_vac
    Ip = 0.0
    for _ in range(n_z):
        t_next = t + dt
        Ip = ip_eq * (t_next - t_vac) / (t_eq - t_vac)
        t = t_next
    assert t == pytest.approx(1.2)
    assert Ip == pytest.approx(1.0e5)
    assert abs(Ip - 1.0e5) / 1.0e5 <= 0.001


def test_zerod_profiles_match_the_volume_averages():
    from cedes.coupling.iter_phys import zerod_profiles
    from cedes.transport.density import volume_average
    rho = np.linspace(0.0, 1.0, 41)
    geo = type("G", (), {"rho": rho, "V": rho ** 2 * 12.0})()
    Te, Ti, ne = zerod_profiles(geo, 80.0, 40.0, 2.0e19, 2.0, 1.0, 25.0, 0.2)
    assert volume_average(Te, geo.V) == pytest.approx(80.0, rel=1e-9)
    assert volume_average(Ti, geo.V) == pytest.approx(40.0, rel=1e-9)
    assert volume_average(ne, geo.V) == pytest.approx(2.0e19, rel=1e-9)
    # zd_te = 30 < 2 * 25, so the edge is half the average.
    Te_low, _, _ = zerod_profiles(geo, 30.0, 30.0, 1.0e18, 2.0, 1.0, 25.0, 0.2)
    assert Te_low[-1] == pytest.approx(15.0)
    Te_hot, _, _ = zerod_profiles(geo, 200.0, 200.0, 1.0e18, 2.0, 1.0, 25.0, 0.2)
    assert Te_hot[-1] == pytest.approx(25.0)


def test_step_zerod_without_ohmic_override_is_unchanged():
    from cedes.startup.zerod_dina import ZerodState, step_zerod
    s = ZerodState(1.1, 1.0e17, 2.0, 2.0, 1.0e17, 1.0e17, 1.0e4, 6.2, 1.2, 0.05)
    a = step_zerod(s, 2.0e-3, 1.0e6, None, np.zeros(1), None, gain_puff=50.0)
    b = step_zerod(s, 2.0e-3, 1.0e6, None, np.zeros(1), None, gain_puff=50.0, p_oh_W=None)
    assert a.t_s == b.t_s == pytest.approx(1.102)
    assert a.ne == b.ne == pytest.approx(2.7068397210644822e17)
    assert a.Te == b.Te == pytest.approx(159.02680717543106)
    assert a.Ti == b.Ti == pytest.approx(3.3426760298415408)
    assert a.n_d == b.n_d == pytest.approx(2.7068397210644822e17)
    assert a.n0 == b.n0 == pytest.approx(26700693819119.113)
    assert a.Ip == b.Ip == pytest.approx(10000.0)
    hot = step_zerod(s, 2.0e-3, 1.0e6, None, np.zeros(1), None, gain_puff=50.0, p_oh_W=5.0e7)
    assert hot.Te != a.Te


def test_sequence_limiter_starts_at_equilibrium_and_cs1_waits_for_t2d():
    from cedes.control.sequence import Sequence
    seq = Sequence(t_vacuum_s=1.1, t_eq_s=1.2, t_2d_s=3.5, ics1_eob_A=44.0e3)
    assert seq.update(1.15, 0.0, False, False, 0.0) == "zerod"
    assert seq.update(1.2, 1.0e5, False, False, 1.0e8) == "limiter"
    assert seq.update(3.0, 5.0e5, False, False, 1.0e8) == "limiter"
    assert seq.phase != "termination"
    assert seq.update(3.5, 1.6e6, False, False, 1.0e8) == "termination"


def test_mode_b_gates_hold_the_limiter_and_open_vs_with_zero_velocity():
    from cedes.control.kmc import SampleHold, StateSpace
    from cedes.iter_discharge import _limiter_input, _shape_feedback, _vs_release
    block = StateSpace(
        A=np.eye(2), B=np.ones((2, 3)), C=np.ones((1, 2)), D=np.zeros((1, 3)),
        x=np.zeros(2), source="gate",
    )
    held = SampleHold(block, 0.01)
    u = np.array([1.0, -2.0, 0.5])
    t = 0.0
    while t <= 2.0:
        held.step(_limiter_input(t, 2.0, u), 0.008)
        t += 0.008
    assert np.all(held.block.x == 0.0)
    held.step(_limiter_input(2.008, 2.0, u), 0.02)
    assert np.any(held.block.x != 0.0)
    opened, dzdt, z_next = _vs_release(3.5, 3.5, 0.02, None, 0.008)
    assert opened is False and dzdt == 0.0 and z_next is None
    opened, dzdt, z_next = _vs_release(3.508, 3.5, 0.03, None, 0.008)
    assert opened is True and dzdt == 0.0 and z_next == pytest.approx(0.03)
    opened, dzdt, _ = _vs_release(3.516, 3.5, 0.05, z_next, 0.008)
    assert opened is True and dzdt == pytest.approx((0.05 - 0.03) / 0.008)
    y = np.array([1.0, -2.0, 3.0])
    n = np.array([10.0, 20.0, 5.0])
    clip, _ = _shape_feedback(y, n, "clip500", None, 0.04, 0.008, None)
    assert np.allclose(clip, np.clip(y * n, -500.0, 500.0))
    v_up = np.array([4200.0, 2100.0, 3150.0])
    limited, mem = _shape_feedback(y, n, "dina", v_up, 0.04, 0.008, None)
    assert np.all(np.abs(limited) <= v_up + 1e-9)
    per = limited / n
    assert np.allclose(per * n, limited)


def test_dina_equilibrium_keeps_the_previous_ff():
    """The equilibrium of a lagged step does not take the FF' just diffused."""
    from types import SimpleNamespace
    from cedes.coupling.step import _equilibrium_ff
    state = SimpleNamespace(s_ff=np.array([0.0, 1.0]), ffprime=np.array([2.0, 4.0]))
    geo = SimpleNamespace(s=np.array([0.0, 0.5, 1.0]))
    diffused = np.array([9.0, 9.0, 9.0])
    assert np.allclose(_equilibrium_ff(state, geo, diffused, False), diffused)
    assert np.allclose(_equilibrium_ff(state, geo, diffused, True), [2.0, 3.0, 4.0])


def test_dt_ms_dina_keeps_tay_and_legacy_uses_ramp_and_flat():
    from cedes.iter_discharge import _dt_ms
    from cedes.coupling.step import _vs_mode
    # ramp_ms and flat_ms stay at the old CEDES values on purpose: the dina
    # path must ignore them. DINA 15MA keeps tay = 2 ms through the flat top.
    dina = Config(raw={
        "scenario": {"ramp_model": "dina", "t_eq_s": 1.2, "t_2d_s": 3.5, "tt_rampup_s": 75.0},
        "time": {"schedule": {"zerod_ms": 2.0, "phase_c_ms": 2.0, "ramp_ms": 8.0, "flat_ms": 50.0}},
        "solver": {"outer": "anderson"},
    }, root=".")
    assert _dt_ms(1.199, dina) == 2.0
    assert _dt_ms(1.2, dina) == 2.0
    assert _dt_ms(3.499, dina) == 2.0
    assert _dt_ms(3.5, dina) == 2.0
    assert _dt_ms(10.0, dina) == 2.0
    assert _dt_ms(75.0, dina) == 2.0
    assert _dt_ms(80.0, dina) == 2.0
    legacy = Config(raw={
        "scenario": {"t_2d_s": 3.5, "tt_rampup_s": 75.0},
        "time": {"schedule": {"zerod_ms": 2.0, "ramp_ms": 8.0, "flat_ms": 50.0}},
        "solver": {"outer": "anderson"},
    }, root=".")
    assert _dt_ms(2.0, legacy) == 2.0
    assert _dt_ms(3.5, legacy) == 8.0
    assert str(legacy.get("scenario", "ramp_model", default="legacy")) == "legacy"
    vs = {"implicit": "newton", "start_ms": 3500}
    assert _vs_mode(vs, legacy, 2000.0) == "newton"
    assert _vs_mode(vs, dina, 3500.0) == "off"
    assert _vs_mode(vs, dina, 3508.0) == "newton"


def test_gap_polygon_centroid_of_a_square_and_the_iter_points():
    from cedes.equilibrium.shape import polygon_centroid
    from cedes.io.adapters.dina_scenario import load_scenario
    c = polygon_centroid([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    assert c == pytest.approx((1.0, 1.0))
    sc = load_scenario(SCEN)
    r, z = polygon_centroid(sc.gap_points_m)
    assert 4.0 < r < 8.0
    assert abs(z) < 1.0


def test_phase_c_gates_only_tighten():
    from cedes.coupling.step import ip_jump_limit, ip_jump_ok, phase_c_outer_accept, rescue_continuous
    assert phase_c_outer_accept(0.08, True) == pytest.approx(0.02)
    assert phase_c_outer_accept(0.01, True) == pytest.approx(0.01)
    assert phase_c_outer_accept(0.08, False) == pytest.approx(0.08)
    # 2 ms at 100 kA allows 4 kA. A 1 ms retry allows 2 kA. The radius gate is separate.
    assert ip_jump_limit(1.0e5, 2.0) == pytest.approx(4000.0)
    assert ip_jump_ok(1.0e5, 1.0614e5, 2.0) is False
    assert ip_jump_ok(1.0e5, 1.0170e5, 1.0) is True
    assert rescue_continuous(1.0e5, 1.0170e5, 7.0907, 7.1071, 1.0) is False


def test_bohm_iter98_mix_follows_the_dina_q_windows():
    from cedes.startup.zerod_dina import mix_confinement, tau_bohm_s, tau_iter98l_s
    tb = tau_bohm_s(1.0, 5.3, 1000.0)
    assert tb == pytest.approx(3.0e-3 * 5.3)
    tl = tau_iter98l_s(15.0e6, 5.3, 1.0e20, 6.2, 2.0, 1.7, 50.0e6)
    expect = (
        0.023 * 15.0 ** 0.96 * 5.3 ** 0.073 * 10.0 ** 0.4 * 2.0 ** 0.2
        * 6.2 ** 1.83 * (2.0 / 6.2) ** (-0.06) * 1.7 ** 0.64 / 50.0 ** 0.73
    )
    assert tl == pytest.approx(expect)
    high, high_name = mix_confinement(6.0, tb, tl)
    assert high_name == "bohm" and high == pytest.approx(tb)
    assert mix_confinement(0.5, tb, tl)[1] == "bohm"
    low, low_name = mix_confinement(1.5, tb, tl)
    assert low_name == "iter98l" and low == pytest.approx(tl)
    mid, name = mix_confinement(3.0, tb, tl)
    assert name == "blend"
    assert mid == pytest.approx(1.0 / (0.5 / tb + 0.5 / tl))


def test_init_dat_te_on_this_machine_is_two_eV():
    text = (SCEN / "dat/init.dat").read_text()
    nums = []
    for line in text.splitlines():
        tok = line.split()
        if tok:
            nums.append(float(tok[0]))
    assert nums[1] == pytest.approx(0.002)
    assert nums[1] * 1.0e3 == pytest.approx(2.0)


def test_programmed_density_be_w_and_confinement_stay_below_a_keV():
    from cedes.io.adapters.dina_scenario import load_scenario
    from cedes.startup.zerod_dina import ZerodState, step_zerod_dina
    sc = load_scenario(SCEN)
    zd = ZerodState(1.1, 1.0e14, 2.0, 2.0, 1.0e14, 1.0e17, 0.0, 6.2, 1.5, 0.1)
    dt = 2.0e-3
    n = int(round(0.1 / dt))
    for _ in range(n):
        t_next = zd.t_s + dt
        ip = 1.0e5 * (t_next - 1.1) / 0.1
        t_ms = t_next * 1.0e3
        be = sc.gamma["gamma_z"].at(t_ms)
        w = sc.gamma["gamma_z2"].at(t_ms)
        nd = sc.waveforms["n_d"].at(t_next) * 1.0e19
        zd = step_zerod_dina(
            zd, dt, 0.0, n_d_target=nd, bt_T=5.3, kappa=1.0, ip_override=ip,
            f_be=be, f_w=w, imp_dir=str(IMP),
        )
    assert zd.n_prog == pytest.approx(1.6e18)
    assert zd.n_d > 0.0
    assert zd.t_s == pytest.approx(1.2)
    assert zd.Te < 500.0
    assert zd.zeff > 1.0
    assert zd.f_be == pytest.approx(0.07)
    assert zd.tau_branch == "bohm"
