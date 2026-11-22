"""Build ``libdinatap.so``: LD_PRELOAD wrappers around DINA subroutines.

Every listed Fortran subroutine is called through the PLT inside
``libdina.base.so``. The wrapper calls a registered callback with
``(id, phase, a0, a1, a2)`` before (phase 0) and after (phase 1) the real
routine, which it finds with ``dlsym(RTLD_NEXT, ...)``. Arguments are
passed through unchanged (Fortran passes every argument by reference, so
six pointer registers cover every routine listed here).
"""
import os
import subprocess

NAMES = [
    "ptoke1_", "ptoke0_", "gen_", "tpl_cal_", "pp_calc_", "pff_calc_", "pl_integ_",
    "map_ps_", "en_01_", "en_01_min_", "time_step_", "time_step_00_", "psi_pl_",
    "cur_dens_", "ppx_pffx_", "ppx_pffx_corr2_", "transf_b_tor_", "psi_tot_",
    "bound_coor_", "psi_b_", "pom_lim_", "psi_plb_", "br_bz_rus_kav_", "g_calc_",
    "bound_pet_", "b_temp_", "into_imp_kav_", "index_calc_", "trian_", "dfmax_calc_",
    "bta_", "q_calc_", "v_sec_", "time_gen_", "to_0d_", "en_loss_", "den_imp_bal_",
    "den_imp_0d_", "into_impu_", "dopp_00_", "enit_kav_", "dopp_kav_", "equil_",
    "shape_pfres_", "loopflux_", "probefield_", "kmc_step_standalone",
    "cur_prof_",
    # equil2 phase (tt > tt_kavin)
    "equil2_", "energy_", "enit_", "tp_", "progpm_", "oiter_", "fiter_", "dens_prog_dt_",
    "dopp_", "zyb_", "li_d_", "tem_con2_", "vic_t_edge_", "vic_dens_dt_", "gamma_z1_read_",
    "gamma_z2_read_", "gamma_z3_read_", "gamma_z4_read_", "shape_emo_", "den_read_t_",
    "z_cur_calc_", "time_st_ppx_pffx_", "time_out_", "write_prof0_", "write_surf_", "vic_tay_",
    "bet_li_dat_", "dens_prof_", "n_dd_read_", "zrad_", "p_loss_", "coppi_", "bohm_gb_",
    "anom_e_read_", "min_dist_", "min_dist_pfw_", "w_filter_", "ppx_pffx_save_",
    # diverted plasma (no-argument routines only: stack arguments are not forwarded)
    "second_sep_", "separ_coor2_lim_", "separ_coor_", "separ_coor2_", "get_gaps_",
]

HDR = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
typedef void (*fn6)(void*,void*,void*,void*,void*,void*);
typedef void (*tapcb)(int,int,void*,void*,void*);
static tapcb tap_cb = 0;
void tap_set_callback(tapcb cb){ tap_cb = cb; }
static void* libs[2];
static fn6 resolve(const char* n){
  fn6 f=(fn6)dlsym(RTLD_NEXT,n);
  const char* paths[2]={getenv("TAP_WRAPPER"),getenv("TAP_BASE")};
  for(int k=0;k<2 && !f;k++){
    if(!libs[k] && paths[k]) libs[k]=dlopen(paths[k],RTLD_LAZY|RTLD_NOLOAD);
    if(libs[k]) f=(fn6)dlsym(libs[k],n);
  }
  if(!f){fprintf(stderr,"tap: no %s\n",n); abort();}
  return f;
}
"""

TPL = r"""
static fn6 real_{i};
void {n}(void*a,void*b,void*c,void*d,void*e,void*f){{
  if(!real_{i}) real_{i}=resolve("{n}");
  if(tap_cb) tap_cb({i},0,a,b,c);
  real_{i}(a,b,c,d,e,f);
  if(tap_cb) tap_cb({i},1,a,b,c);
}}
"""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "dinatap.c")
    with open(src, "w") as fh:
        fh.write(HDR)
        for i, n in enumerate(NAMES):
            fh.write(TPL.format(i=i, n=n))
        fh.write("const char* tap_names[] = {" + ",".join(f'"{n}"' for n in NAMES) + "};\n")
        fh.write(f"int tap_count = {len(NAMES)};\n")
    out = os.path.join(here, "libdinatap.so")
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", out, src, "-ldl"], check=True)
    print(out)


if __name__ == "__main__":
    main()
