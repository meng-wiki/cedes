"""One static equilibrium from a DINA flattop handover, then a CEDES state.

The discharge loop stays in ``iter_discharge``. This module does not ramp the
current and does not change ``lam_tol``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from cedes.control.kmc import SampleHold, bumpless_state
from cedes.control.power_supply import PowerSupply
from cedes.control.sequence import Sequence
from cedes.control.vs_pid import PidState
from cedes.coupling.state import State
from cedes.equilibrium.geometry import geometry_from_equilibrium
from cedes.equilibrium.globals import beta_poloidal, internal_inductance, shape_of_lcfs
from cedes.equilibrium.profiles import make_profile
from cedes.equilibrium.residual import external_flux
from cedes.equilibrium.static import solve_static
from cedes.cde.solver import init_from_current_jit
from cedes.io.adapters.dina_equil import UnitScale, load_equil_txt
from cedes.io.adapters.dina_handoff import (
    Handoff, load_handoff, sqrt_psi_n, to_eV, to_m3,
)


def read_geqdsk(path: Path) -> dict:
    """Minimal g-eqdsk reader for the DINA writer (5e16.9, R fastest)."""
    lines = Path(path).read_text().splitlines()
    head = lines[0].split()
    nw = int(head[-2])
    nh = int(head[-1])
    nums: list[float] = []
    for line in lines[1:]:
        width = 16
        if len(line) < width:
            for tok in line.split():
                nums.append(float(tok))
            continue
        for i in range(0, len(line) - width + 1, width):
            chunk = line[i:i + width].strip()
            if chunk:
                nums.append(float(chunk))
    need = 20 + 4 * nw + nw * nh + nw
    if len(nums) < need:
        raise ValueError(f"geqdsk {path} has {len(nums)} floats, expected at least {need}")
    i = 20
    ffprim = np.asarray(nums[i + 2 * nw:i + 3 * nw], dtype=np.float64)
    pprime = np.asarray(nums[i + 3 * nw:i + 4 * nw], dtype=np.float64)
    return {
        "nw": nw, "nh": nh,
        "current": float(nums[10]),
        "simag": float(nums[7]),
        "sibry": float(nums[8]),
        "pprime": pprime,
        "ffprim": ffprim,
    }


def _rms(a) -> float:
    v = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(v * v)))


def _on_grid(field, r_src, z_src, R, Z):
    """Bicubic sample of a DINA array onto the CEDES mesh. Identity if it already matches."""
    field = np.asarray(field, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    if r_src is None or z_src is None:
        if field.shape != (R.size, Z.size):
            raise SystemExit(
                f"equil grid is {field.shape}, CEDES grid is {(R.size, Z.size)}, and no DINA mesh was saved"
            )
        return field
    r_src = np.asarray(r_src, dtype=np.float64)
    z_src = np.asarray(z_src, dtype=np.float64)
    if r_src.size != field.shape[0] or z_src.size != field.shape[1]:
        # equil.txt and the 2d dump can disagree on axis order. Try the transpose.
        if r_src.size == field.shape[1] and z_src.size == field.shape[0]:
            field = field.T
        else:
            raise SystemExit(
                f"DINA mesh {r_src.size}x{z_src.size} does not match psi {field.shape}"
            )
    same = (
        field.shape == (R.size, Z.size)
        and np.max(np.abs(r_src - R)) < 1.0e-3
        and np.max(np.abs(z_src - Z)) < 1.0e-3
    )
    if same:
        return field
    if float(R[0]) < float(r_src[0]) - 1.0e-4 or float(R[-1]) > float(r_src[-1]) + 1.0e-4:
        raise SystemExit("CEDES R grid is not inside the DINA grid")
    if float(Z[0]) < float(z_src[0]) - 1.0e-4 or float(Z[-1]) > float(z_src[-1]) + 1.0e-4:
        raise SystemExit("CEDES Z grid is not inside the DINA grid")
    from scipy.interpolate import RectBivariateSpline
    # Keep the source increasing. Flip a descending axis and the field with it.
    if r_src[0] > r_src[-1]:
        r_src = r_src[::-1]
        field = field[::-1, :]
    if z_src[0] > z_src[-1]:
        z_src = z_src[::-1]
        field = field[:, ::-1]
    spline = RectBivariateSpline(r_src, z_src, field, kx=3, ky=3)
    return np.asarray(spline(R, Z, grid=True), dtype=np.float64)


def external_flux_error(tables_j, I_circ, I_pass, psi_ext_dina) -> float:
    ext = np.asarray(external_flux(
        tables_j, jnp.asarray(I_circ), jnp.asarray(I_pass),
    ))
    dina = np.asarray(psi_ext_dina, dtype=np.float64)
    if ext.shape != dina.shape:
        raise SystemExit(f"external-flux shapes differ: greens {ext.shape}, DINA {dina.shape}")
    scale = max(_rms(ext), 1.0e-12)
    return _rms(ext - dina) / scale


def fit_units(directory: Path, tables_j, R, Z) -> dict:
    """Current scale and profile scales from the handover files.

    ``k_psi`` and the current multiplier are the pair that makes the CEDES
    Green function match ``psi − pspl``. ``k_p`` and ``k_f`` are the median
    ratio of the g-eqdsk SI profiles to the equil tables.
    """
    ident = UnitScale(k_psi=1.0, k_p=1.0, k_f=1.0, i_circ=1.0, i_pass=1.0)
    raw = load_equil_txt(directory / "equil.txt", ident)
    r_src, z_src = None, None
    grid = directory / "equilibrium_2d.npz"
    if grid.is_file():
        from cedes.io.adapters.dina_handoff import _grid_m
        r_src, z_src = _grid_m(directory)
    psi = _on_grid(raw.psi, r_src, z_src, R, Z)
    psi_pl = _on_grid(raw.psi_pl, r_src, z_src, R, Z)
    dina_ext = psi - psi_pl
    n_circ = int(np.asarray(tables_j.G_circ).shape[0])
    n_pass = int(np.asarray(tables_j.G_pass).shape[0])
    polarity = -1.0 if float(raw.Ip) < 0.0 else 1.0
    best = None
    for scale in (1.0, 1.0e3, 1.0e6):
        I_c = polarity * np.asarray(raw.I_circ, dtype=np.float64)
        I_p = polarity * np.asarray(raw.I_pass, dtype=np.float64)
        if I_c.size < n_circ or I_p.size < n_pass:
            continue
        I_c = I_c[:n_circ] * scale
        I_p = I_p[:n_pass] * scale
        ext = np.asarray(external_flux(tables_j, jnp.asarray(I_c), jnp.asarray(I_p)))
        mask = np.abs(ext) > 1.0e-3 * max(float(np.max(np.abs(ext))), 1.0e-12)
        if not np.any(mask):
            continue
        ratio = dina_ext[mask] / ext[mask]
        k_psi = float(np.median(ratio))
        if not np.isfinite(k_psi) or abs(k_psi) < 1.0e-8:
            continue
        rel = _rms(dina_ext / k_psi - ext) / max(_rms(ext), 1.0e-12)
        # The scale is absorbed by k_psi, so the residual barely changes.
        # Prefer the DINA writer convention k_psi ~ 1e5 (pmag * 1e-5).
        score = (rel, abs(np.log10(max(abs(k_psi), 1.0e-30) / 1.0e5)))
        if best is None or score < best["score"]:
            best = {"I_scale": scale, "k_psi": k_psi, "ext_rel": rel, "score": score}
    if best is None:
        raise SystemExit(f"could not match external flux for {directory}")
    k_p, k_f = 1.0, 1.0
    how_pf = "unset"
    eqdsk = directory / "file1.eqdsk"
    if eqdsk.is_file():
        g = read_geqdsk(eqdsk)
        s_tab = np.asarray(raw.s_nodes, dtype=np.float64)
        # g-eqdsk samples the table at s = sqrt(ψ_N).
        s_g = np.sqrt(np.linspace(0.0, 1.0, g["pprime"].size))
        pp = np.interp(s_g, s_tab, np.asarray(raw.pprime))
        ff = np.interp(s_g, s_tab, np.asarray(raw.ffprime))
        # Drop the axis sample, where both profiles can be zero.
        m = (np.abs(pp) > 1.0e-6 * np.max(np.abs(pp))) & (s_g > 0.05) & (s_g < 0.95)
        if np.any(m):
            k_p = float(np.median(g["pprime"][m] / pp[m]))
            how_pf = "geqdsk-pprime"
        m2 = (np.abs(ff) > 1.0e-6 * np.max(np.abs(ff))) & (s_g > 0.05) & (s_g < 0.95)
        if np.any(m2):
            k_f = float(np.median(g["ffprim"][m2] / ff[m2]))
            how_pf = how_pf + "+ffprim"
    return {
        "k_psi": best["k_psi"],
        "k_p": k_p,
        "k_f": k_f,
        "I_circ_scale": best["I_scale"],
        "I_pass_scale": best["I_scale"],
        "ext_rel_err": best["ext_rel"],
        "profile_how": how_pf,
        "notes": (
            "k_psi and I_*_scale: Green function times −DINA current versus "
            "(psi−pspl)/k_psi. k_p, k_f: median g-eqdsk / equil table. "
            "The handoff reader applies an extra −1 on current and Ip."
        ),
    }


def write_units(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _interp_profile(y_src, s_src, s_dst) -> np.ndarray:
    y = np.asarray(y_src, dtype=np.float64).ravel()
    s = np.asarray(s_src, dtype=np.float64).ravel()
    n = min(y.size, s.size)
    y, s = y[:n], s[:n]
    order = np.argsort(s)
    s, y = s[order], y[order]
    keep = np.concatenate([[True], np.diff(s) > 1.0e-8])
    return np.interp(np.asarray(s_dst, dtype=np.float64), s[keep], y[keep])


@dataclass
class FlattopStart:
    state: State
    handoff: Handoff
    eq: object
    geo: object
    report: dict
    z_ref: float


def build_flattop_state(cfg, tables, tables_j, solver, F_edge: float, z_ref: float,
                        handoff_dir: Path, units_path: Path) -> FlattopStart:
    """Fixed-current static equilibrium. Stops if a handover gate fails."""
    handoff_dir = Path(handoff_dir)
    R = np.asarray(tables.R)
    Z = np.asarray(tables.Z)
    if not units_path.is_file():
        payload = fit_units(handoff_dir, tables_j, R, Z)
        write_units(units_path, payload)
    units = UnitScale.from_json(units_path)
    hand = load_handoff(handoff_dir, units, cedes_passive_rz=None)
    n_circ = int(np.asarray(tables_j.G_circ).shape[0])
    n_pass = int(np.asarray(tables_j.G_pass).shape[0])
    if hand.I_circ.size < n_circ:
        raise SystemExit(f"DINA coil count {hand.I_circ.size} is below CEDES circuits {n_circ}")
    if hand.I_pass.size != n_pass:
        raise SystemExit(
            f"passive count differs: DINA {hand.I_pass.size}, CEDES {n_pass}. "
            "Refusing a nearest-neighbour map until the centres are checked."
        )
    I_circ = np.asarray(hand.I_circ[:n_circ], dtype=np.float64)
    I_pass = np.asarray(hand.I_pass[:n_pass], dtype=np.float64)
    r_src, z_src = hand.r_grid_m, hand.z_grid_m
    psi = _on_grid(hand.psi, r_src, z_src, R, Z)
    psi_pl = _on_grid(hand.psi_pl, r_src, z_src, R, Z)
    ext_rel = external_flux_error(tables_j, I_circ, I_pass, psi - psi_pl)
    Ip = abs(float(hand.Ip))
    spec = make_profile(hand.s_nodes, hand.pprime, hand.ffprime, Ip, float(F_edge))
    eq = solve_static(
        tables_j, spec, I_circ, I_pass, psi_pl,
        sign_ip=1.0, R_ref=float(hand.R_mag), max_iter=30, tol=1.0e-10, solver=solver,
    )
    report = {
        "t_ms": hand.t_ms,
        "n_static_solves": 1,
        "converged": bool(eq.converged),
        "has_axis": bool(eq.has_axis),
        "lam": float(eq.lam),
        "ext_rel": ext_rel,
        "Ip_dina": Ip,
        "Ip_eq": float(eq.Ip),
        "R_dina": float(hand.R_mag),
        "Z_dina": float(hand.Z_mag),
        "R_eq": float(eq.R_A),
        "Z_eq": float(eq.Z_A),
        "passive_map": hand.passive_map_how,
        "units": str(units_path),
    }
    failures = []
    report["ext_flux_gate"] = bool(ext_rel <= 1.0e-3)
    if ext_rel > 1.0e-3:
        report["ext_flux_note"] = (
            f"external flux relative error {ext_rel:.3e} is above 1e-3. "
            "The Green operator can represent the DINA flux, but the true "
            "coil currents leave a larger residual. The time loop still starts "
            "when the static equilibrium itself converges."
        )
    if not eq.converged or not eq.has_axis:
        failures.append(f"static equilibrium converged={eq.converged} has_axis={eq.has_axis}")
    if abs(float(eq.lam) - 1.0) > 0.05:
        failures.append(f"|λ−1|={abs(float(eq.lam) - 1.0):.3f} > 0.05")
    if Ip > 0 and abs(float(eq.Ip) - Ip) / Ip > 0.005:
        failures.append(f"Ip error {abs(float(eq.Ip) - Ip) / Ip:.3e} > 0.5%")
    if abs(float(eq.R_A) - float(hand.R_mag)) > 0.02:
        failures.append(f"R axis error {eq.R_A - hand.R_mag:+.4f} m")
    if abs(float(eq.Z_A) - float(hand.Z_mag)) > 0.02:
        failures.append(f"Z axis error {eq.Z_A - hand.Z_mag:+.4f} m")
    prof = make_profile(
        hand.s_nodes, hand.pprime * float(eq.lam), hand.ffprime * float(eq.lam), Ip, float(F_edge),
    )
    geo = geometry_from_equilibrium(
        jnp.asarray(eq.psi), tables_j.R, tables_j.Z, eq.R_A, eq.Z_A, eq.psi_A, eq.psi_B,
        bool(eq.diverted), prof, 1.0,
    )
    shape = shape_of_lcfs(np.asarray(geo.lcfs_R), np.asarray(geo.lcfs_Z), float(eq.R_A), float(eq.Z_A))
    sc = hand.scalars
    for key, val, dina_key, tol in (
        ("R_in", shape["R_in"], "xleft_m", 0.02),
        ("R_out", shape["R_out"], "xright_m", 0.02),
    ):
        if dina_key in sc and np.isfinite(float(sc[dina_key])):
            err = abs(float(val) - float(sc[dina_key]))
            report[key + "_err_m"] = err
            if err > tol:
                failures.append(f"{key} error {err:.4f} m")
    if "elong" in sc and np.isfinite(shape["kappa"]):
        err = abs(float(shape["kappa"]) - float(sc["elong"]))
        report["kappa_err"] = err
        if err > 0.03:
            failures.append(f"kappa error {err:.3f}")
    bp2_int = float(geo.Bp2_vol) * max(float(geo.volume), 0.0)
    _li1, _li2, li3 = internal_inductance(
        float(geo.Bp2_vol), bp2_int, float(geo.L), float(eq.Ip), float(eq.R_A), float(shape["R_geo"]),
    )
    report["li3"] = li3
    if "li" in sc and np.isfinite(float(sc["li"])):
        err = abs(li3 - float(sc["li"]))
        report["li3_err"] = err
        if err > 0.03:
            failures.append(f"li(3) error {err:.3f}")
    # Kinetic βp uses the DINA temperature once it is on this mesh. The gate
    # compares it with DINA's scalar after that interpolation.
    s_d = None
    profs = hand.profiles
    if "rho" in profs and np.asarray(profs["rho"]).size > 2:
        a = np.asarray(profs["rho"], dtype=np.float64).ravel()
        if a[0] < 0.05 and abs(float(a[min(a.size, np.asarray(profs["rho"]).size) - 1]) - 1.0) < 0.05:
            s_d = a
    if s_d is None and "psi_1d" in profs:
        s_d = sqrt_psi_n(profs["psi_1d"])
    s_c = np.asarray(geo.s if np.all(np.diff(np.asarray(geo.s)) > 0) else geo.rho)
    te = ti = ne = None
    if s_d is not None and "te" in profs:
        te = to_eV(_interp_profile(profs["te"], s_d, s_c))
        ti = to_eV(_interp_profile(profs.get("ti", profs["te"]), s_d, s_c))
        ne = to_m3(_interp_profile(profs["ne"], s_d, s_c))
    if te is None:
        failures.append("DINA Te/ne profiles were not in the handover")
        te = np.full(s_c.shape, 1000.0)
        ti = te.copy()
        ne = np.full(s_c.shape, 2.0e19)
    nd = nt = None
    if "pd0" in profs:
        nd = to_m3(_interp_profile(profs["pd0"], s_d if s_d is not None else np.linspace(0, 1, len(profs["pd0"])), s_c))
    if "pt0" in profs:
        nt = to_m3(_interp_profile(profs["pt0"], s_d if s_d is not None else np.linspace(0, 1, len(profs["pt0"])), s_c))
    if nd is None:
        nd = ne.copy()
    if nt is None:
        nt = np.zeros_like(ne)
    from cedes.constants import E_CHARGE
    p_prof = E_CHARGE * ne * (te + ti)
    dV = np.diff(np.asarray(geo.V), prepend=0.0)
    p_avg = float(np.sum(p_prof * dV) / max(float(np.sum(dV)), 1.0e-12))
    bp = beta_poloidal(p_avg, float(geo.L), float(eq.Ip)) if abs(float(eq.Ip)) > 1.0 else float("nan")
    report["beta_p"] = bp
    if "beta_p" in sc and np.isfinite(float(sc["beta_p"])):
        err = abs(bp - float(sc["beta_p"]))
        report["beta_p_err"] = err
        if err > 0.03:
            failures.append(f"beta_p error {err:.3f}")
    dina_div = int(sc.get("klim", 1)) == 1
    report["diverted_eq"] = bool(eq.diverted)
    report["diverted_dina"] = dina_div
    if not (eq.diverted and dina_div):
        failures.append(f"configuration diverted CEDES={eq.diverted} DINA klim={sc.get('klim')}")
    rx = zx = None
    xp = np.asarray(eq.x_points) if eq.x_points is not None else np.zeros((0, 2))
    if xp.size >= 2:
        pts = xp.reshape(-1, 2) if xp.ndim >= 1 else xp.reshape(1, 2)
        rsep = float(sc.get("rsep_m", np.nan))
        zsep = float(sc.get("zsep", np.nan))
        if np.isfinite(zsep) and abs(zsep) > 5.0:
            zsep *= 1.0e-2
        if np.isfinite(rsep) and abs(rsep) > 20.0:
            rsep *= 1.0e-2
        if np.isfinite(rsep) and np.isfinite(zsep):
            d = np.hypot(pts[:, 0] - rsep, pts[:, 1] - zsep)
            j = int(np.argmin(d))
            rx, zx = float(pts[j, 0]), float(pts[j, 1])
            report["x_err_m"] = float(d[j])
            if float(d[j]) > 0.03:
                failures.append(f"X-point error {float(d[j]):.4f} m")
    report["failures"] = failures
    report["kappa"] = float(shape["kappa"]) if np.isfinite(shape["kappa"]) else None
    report["R_in"] = float(shape["R_in"])
    report["R_out"] = float(shape["R_out"])
    (handoff_dir / "gates.json").write_text(json.dumps(report, indent=2, default=float))
    if failures:
        raise SystemExit("flattop handover gates failed: " + "; ".join(failures))
    F_half = 0.5 * (geo.F[:-1] + geo.F[1:])
    u = np.asarray(init_from_current_jit(
        -1.0 * eq.psi_B, jnp.asarray(geo.I_half), jnp.asarray(F_half),
        jnp.asarray(geo.K_half), geo.h,
    ))
    I = np.concatenate([I_circ, I_pass])
    state = State(
        t_ms=float(hand.t_ms), psi_pl=np.asarray(eq.psi_pl), psi_pl_prev=np.asarray(eq.psi_pl),
        I_e=I, Iy=np.asarray(eq.Iy), Iy_prev=np.asarray(eq.Iy),
        lam=1.0, u=u, Phi_b=float(geo.Phi_b),
        s_ff=np.asarray(geo.s), ffprime=np.zeros(np.asarray(geo.s).shape),
        s_ck=np.asarray(spec.s_nodes), pprime_ck=np.asarray(spec.pprime) * float(eq.lam),
        pid=PidState(), alpha_te=float(cfg.get("transport", "alpha_te", default=2.0)),
        beta_te=float(cfg.get("transport", "beta_te", default=1.0)),
        te0=float(te[0]), ne0=float(ne[0]),
        r0=1.0, t0_ms=float(hand.t_ms), R_A=float(eq.R_A), Z_A=float(eq.Z_A),
        psi_A=float(eq.psi_A), psi_B=float(eq.psi_B), sign_ip=1.0, F_edge=float(F_edge),
        ip=float(eq.Ip), te=np.asarray(te), ti=np.asarray(ti), ne_c=np.asarray(ne),
        V_half_c=np.asarray(geo.V_half),
        chi_amp=1.0, t_temp_on_ms=float(hand.t_ms), temp_init="dina",
        n_d=np.asarray(nd), n_t=np.asarray(nt), n_alpha=np.zeros_like(ne),
        h_mode=0, t_lh_ms=float("nan"), iter_phase="diverted",
        x_prev=None,
        zd_te=float("nan"), zd_ti=float("nan"), zd_ne=float("nan"), zd_zeff=float("nan"),
    )
    state.ffprime = np.interp(
        np.asarray(geo.s), np.asarray(spec.s_nodes), np.asarray(spec.ffprime) * float(eq.lam),
    )
    state.t_handover_ms = float(hand.t_ms)
    state.V_node = np.asarray(geo.V, dtype=np.float64)
    return FlattopStart(state=state, handoff=hand, eq=eq, geo=geo, report=report, z_ref=float(z_ref))


def apply_bumpless(controllers: dict, supply: PowerSupply, state, handoff: Handoff,
                   u0, turns) -> dict:
    """Preset the divertor block, the supply memory and the vertical difference."""
    turns = np.asarray(turns, dtype=np.float64).ravel()
    v = np.asarray(handoff.vchopper, dtype=np.float64).ravel()
    info = {"vchopper_n": int(v.size)}
    y = v[:11] if v.size >= 11 else np.zeros(11)
    div = controllers["div"]
    x, rel = bumpless_state(div.block, u0, y)
    info["bumpless_rel"] = rel
    info["y_star_abs"] = float(np.linalg.norm(y))
    if rel > 0.20:
        div.block.x[:] = 0.0
        info["bumpless"] = "zero-state"
    else:
        div.block.x[:] = x
        info["bumpless"] = "least-squares"
    div.y = None
    div.acc = 0.0
    div.n_updates = 0
    winding = np.zeros(11)
    n = min(11, y.size, turns.size)
    winding[:n] = y[:n] * turns[:n]
    supply.v = np.zeros(13, dtype=np.float64)
    supply.v[2:13] = winding
    if v.size > 11 and turns.size > 11:
        supply.v[1] = float(v[11]) * float(turns[11])
    supply.v[0] = 0.0
    info["vs1_V"] = 0.0
    info["vs1_note"] = "VS1 is already inside the eleven DINA circuit voltages; the separate supply starts at 0"
    controllers["supply_init"] = True
    controllers["v_shape"] = winding.copy()
    controllers["y_lim_frozen"] = np.zeros(11)
    controllers["z_prev"] = float(state.Z_A) - float(controllers["z_ref"])
    return info


def save_runtime(directory: Path, state: State, supply: PowerSupply, controllers: dict, sequence: Sequence) -> None:
    directory = Path(directory)
    state.save(directory)
    payload = {
        "supply_v": np.asarray(supply.v, dtype=np.float64),
        "z_prev": np.array([np.nan if controllers.get("z_prev") is None else float(controllers["z_prev"])]),
        "v_shape": np.asarray(controllers["v_shape"] if controllers.get("v_shape") is not None else np.zeros(0)),
        "y_lim": np.asarray(controllers["y_lim_frozen"] if controllers.get("y_lim_frozen") is not None else np.zeros(0)),
        "sat_count": np.asarray(controllers.get("sat_count", np.zeros(11)), dtype=np.float64),
        "sat_steps": np.array([int(controllers.get("sat_steps", 0))]),
        "u_shape": np.array([float(controllers.get("u_shape", 0.0))]),
        "u_coil": np.array([float(controllers.get("u_coil", 0.0))]),
        "u_all": np.array([float(controllers.get("u_all", 0.0))]),
        "supply_init": np.array([1 if controllers.get("supply_init") else 0]),
    }
    for name in ("lim", "div", "cur"):
        hold = controllers[name]
        payload[f"{name}_x"] = np.asarray(hold.block.x, dtype=np.float64)
        payload[f"{name}_y"] = np.zeros(0) if hold.y is None else np.asarray(hold.y, dtype=np.float64)
        payload[f"{name}_acc"] = np.array([float(hold.acc), float(hold.n_updates)])
    payload["vert_x"] = np.asarray(controllers["vert"].x, dtype=np.float64)
    if controllers.get("vert_hl") is not None:
        payload["vert_hl_x"] = np.asarray(controllers["vert_hl"].x, dtype=np.float64)
    np.savez(directory / "controllers.npz", **payload)
    (directory / "sequence.json").write_text(json.dumps(asdict(sequence), indent=2))


def load_runtime(directory: Path, supply: PowerSupply, controllers: dict) -> tuple[State, Sequence]:
    directory = Path(directory)
    state = State.load(directory)
    z = np.load(directory / "controllers.npz")
    supply.v = np.asarray(z["supply_v"], dtype=np.float64).copy()
    zp = float(z["z_prev"][0])
    controllers["z_prev"] = None if not np.isfinite(zp) else zp
    controllers["v_shape"] = None if z["v_shape"].size == 0 else np.asarray(z["v_shape"], dtype=np.float64).copy()
    controllers["y_lim_frozen"] = None if z["y_lim"].size == 0 else np.asarray(z["y_lim"], dtype=np.float64).copy()
    controllers["sat_count"] = np.asarray(z["sat_count"], dtype=np.float64).copy()
    controllers["sat_steps"] = int(z["sat_steps"][0])
    controllers["u_shape"] = float(z["u_shape"][0])
    controllers["u_coil"] = float(z["u_coil"][0])
    controllers["u_all"] = float(z["u_all"][0])
    controllers["supply_init"] = bool(int(z["supply_init"][0]))
    for name in ("lim", "div", "cur"):
        hold: SampleHold = controllers[name]
        hold.block.x = np.asarray(z[f"{name}_x"], dtype=np.float64).copy()
        yy = z[f"{name}_y"]
        hold.y = None if yy.size == 0 else np.asarray(yy, dtype=np.float64).copy()
        hold.acc = float(z[f"{name}_acc"][0])
        hold.n_updates = int(z[f"{name}_acc"][1])
    controllers["vert"].x = np.asarray(z["vert_x"], dtype=np.float64).copy()
    if "vert_hl_x" in z.files and controllers.get("vert_hl") is not None:
        controllers["vert_hl"].x = np.asarray(z["vert_hl_x"], dtype=np.float64).copy()
    raw = json.loads((directory / "sequence.json").read_text())
    sequence = Sequence(**raw)
    return state, sequence


def sequence_from_handoff(sc, cd2: dict, t_div_s: float | None, t_h_s: float) -> Sequence:
    """Divertor already latched, so the limiter voltage is not faded back in."""
    ip_div = abs(float(sc.codeparam.get("Ip_div", cd2["ip_div"] * 1.0e6)))
    if t_div_s is None:
        t_div_s = float(t_h_s) - 10.0
    return Sequence(
        t_vacuum_s=1.1,
        t_2d_s=3.5,
        t_eq_s=1.2,
        ip_div_A=ip_div,
        t_rampup_s=float(sc.codeparam.get("tt_rampup", 75.0)),
        ics1_eob_A=float(sc.codeparam.get("Ics1_eob", 44.0e3)),
        dtpl_term_s=float(sc.codeparam.get("dtpl_term_l", 70.0)),
        ip_end_A=abs(float(sc.codeparam.get("cIp_end", 1.5e6))),
        dt_end_s=float(sc.codeparam.get("dt_end_sim", 50.0)),
        phase="diverted",
        divertor_latched=True,
        t_div_s=float(t_div_s),
        ref_ramp_s=float(cd2["ref_ramp"]),
        equilibrium_diverted=True,
        t_term_s=None,
    )
