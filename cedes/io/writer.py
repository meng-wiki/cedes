"""Evolution table written after a discharge."""

from __future__ import annotations

from pathlib import Path

COLUMNS = [
    "t_ms", "Ip", "Ip_1d", "lam", "R_A", "Z_A", "R_in", "R_out", "a", "kappa",
    "delta_u", "delta_l", "volume", "beta_p", "li1", "li2", "li3", "q0", "q95",
    "te0", "ne0", "rho_ts", "te_ts", "ne_ts", "te_target", "ne_target",
    "vloop", "p_ohm", "v_vs", "i_vs", "i13", "i_ves", "Phi_b",
    "n_newton", "n_gmres", "n_geo", "converged",
    "chi_c", "chi0", "te_peak", "tau_e_ms", "p_oh_shape", "p_ec",
    "fit", "fit_err", "sigma_scale", "i_ni", "i_bs", "f_bs",
    "n_outer", "outer_conv", "outer_res", "picard", "n_newton_tot", "saw", "rho_mix", "rho_q1", "s1",
    "n_lam_reject", "n_geom_reject", "w_ff", "z_ref", "ip_target", "vs_hold", "v_miss", "ip_bc", "post_cq",
    "n_gmres_tot", "n_eval_tot",
    "ti0", "te_avg", "ti_avg", "w_th", "p_oh_int", "p_ei", "p_rad", "p_edge",
    "chi_e_mid", "chi_i_mid", "temp_res", "tau_e_dyn_ms",
]


def write_summary(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(COLUMNS)]
    for row in rows:
        lines.append(",".join(str(getattr(row, name)) for name in COLUMNS))
    path.write_text("\n".join(lines) + "\n")
