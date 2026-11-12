# Scenario_1a_2MA `--coil-drive scr`：0–1.30 s 记录

实现按 `docs/cedes-iter-scenario-1a-plan.md`。第 1 节里“`DINA_ROOT` 的 HEAD 必须是 `91f28d3`”按后续约定改成：记下实际 HEAD，行号用临时克隆。其余门槛不放宽。A3、A4 未过，停在 1.30 s，没有跑 3.60 s、6.00 s 或 66 s，也没有第二处物理改动。

## 起点

- 分支从 `cursor/iter-scenario-1a-plan-13eb`（`c33dff4`，父提交 `56b7559`）拉出。改前 `git diff --stat 56b7559 HEAD -- cedes tests tools` 为空。八个文件的 md5 与方案第 1 节一致。
- `DINA_ROOT=/home/nkuai/data/workarea/DINA-IMAS-iter` 的 HEAD 是 `d68cd639a023b72ace304207c086747aa0fe6711`，不是 `91f28d3`。场景文件 md5 与方案列出的 `scr_data.dat`、`volt.dat`、`turn.dat`、`control_data*.dat`、`tt_kavin*.dat`、`elong_ref.dat`、`general_data.dat`、`dina_data.dat` 一致。
- 行号核对用临时克隆 `/tmp/dina-release-3.4-91f28d3`，`release/3.4` = `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。方案第 2 节引用的 `params_dat.f`、`camloop.f`、`dina_imas.f90`、`n_dina_imas33.f`、`read_pf.c`、`t15_2.c`、`read_volt_wrapper.c`、`imas/interface/Makefile` 在这些行上与方案描述一致。没有改 `DINA_ROOT`。
- 改前 `pytest tests/dina -q`（未设 `DINA_ROOT`）：48 passed，11 skipped。改后设了 `DINA_ROOT`：70 passed。

## 回归

两条都过了，才跑 1a。都没有传 `--coil-drive`。

- 15MA：`python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_scr --checkpoint 4.0 10.40 11.20`。`history.csv` md5 `8cc7c2482366783476a9fc72c319ff50`，2551 行、135 列。`csv_diff --key t_s --exact --strict-columns` 对 `runs/s0_15_seed/history.csv` 退出码 0。`summary.json` 与种子逐键相同。
- ohmic：`python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1a_ohm130 --checkpoint 1.21 1.30`。对 `/home/nkuai/data/workarea/cedes-iter-dina-py-338e/runs/s1q_vf130/history.csv` 每列 `n_diff = 0`，`csv_diff` 退出码 0。651 行。

## 场景目录

`python tools/scenario_overlay.py --target $DINA_ROOT/machines/iter/Scenario_1a_2MA --base $DINA_ROOT/machines/iter/7.5MA_30ka_ohmic --out runs/scen1a_root`

`runs/scen1a_root/manifest.json`：41 个文件，取自 1a 的 20 个，取自 base 的 19 个，改写过的 2 个（`codeparam_dina.xml`、`codeparam_kmc.xml`）。`general_data.dat` 不在输出里。`turn.dat` 的 17 个数与 7.5MA 那一行逐个相等，输出用的是 7.5MA 的文件。`load_scenario` 读到 `tt_kavin_s = 3.5`、`tt_rampup_s = 5.6`、`t_tran2d_s = 3.5`、`ip_div_A = 2.95e6`、`ics1_eob_A = 16800`、`bt0_T = 2.65`。机器文件仍是 `$DINA_ROOT/machines/iter/tokamak_config.dat`。这棵树上的 `tokamak_config.dat` 在容器列表里已有 `TRI_SUPP` 和 `INB_RAIL`；1a 的 `dina_data.dat` 另有 `COPP_CLAD`，没有用它。

## 1.30 s

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --end 1.30 --out runs/s1a_scr130
python tools/scr_compare.py --history runs/s1a_scr130/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130/scr_compare.csv
```

目录：`runs/s1a_scr130`。`history.csv` 651 行、135 列。`summary.json`：`stopped = completed`，`t_reached_s = 1.3`，`coil_drive` 为 `scr_data.dat prescribed, 11 circuits; VS3 and vessel passive; Ip from plasma circuit`，没有 `supply_sat_fraction`。日志 `runs/s1a_scr130.log` 没有 KMC 抽取输出。

| 门槛 | 结果 |
|---|---|
| A0 | 过。`completed`，`t_reached_s = 1.3`，651 行，`Ip_A` 无 NaN。 |
| A1 | 过。11 路 `max \|I_c − I_ref\| = 0`。 |
| A2 | 过。`Vff_*`、`Vfb_*`、`Vterm_*` 全为 0，`V_VS3` 全为 NaN。 |
| A3 | 不过。1.10–1.30 s 的 `Ip_A` 为正，但不单调。1.20 s 相对差 0.3792，1.30 s 相对差 0.5690，都大于 0.20。 |
| A4 | 不过。1.098 s 之后第一次越界是 `t = 1.2000000000000002` s，`z_cur` 为 NaN。 |

`Ip` 与表（`np.interp` 后乘 1e6）：

| t (s) | Ip_A | Ip_ref | 相对差 |
|---|---:|---:|---:|
| 1.15 | 3.330844e4 | 5.050000e4 | 0.3404 |
| 1.20 | 6.207628e4 | 1.000000e5 | 0.3792 |
| 1.25 | 7.073727e4 | 1.545455e5 | 0.5423 |
| 1.30 | 9.012210e4 | 2.090909e5 | 0.5690 |

A3 第一次下降：`t = 1.2020000000000002` s，`Ip_A = 119017.0699645031`；下一步 `t = 1.2040000000000002` s，`Ip_A = 82874.35991015115`。

A4 第一次越界的那一行（`t = 1.2000000000000002`）：`eq_mode = ellipse`，`confined = 1`，`a_m = 1.3128035891770002`，`kappa = 0.7292476589208245`（`elong_ref = 1.1`），`Rmin_m = 4.492483610392381`，`Rmax_m = 7.118090788746382`，`Z_m = 0.009874362972731903`，`z_cur = nan`，`lim_R = 8.371096403252434`，`lim_Z = 0.36342070366196405`，`diverted = 0`，`qmin = 4.622098475323868`，`Te0_eV = 664.1319984380278`，`ne0_m3 = 3.0687444087844654e18`，`zeff = 1.5641333473197157`，`E_loop = -599.8178500128286`，`I_VS3 = 0.003174931821556392`，`g1 = 3.5533997033944633`，`g2 = 3.7734222327372353`（`g1_ref = 0`，`g2_ref = 0`），`Ip_A = 62076.27593517464`。

这一行之前，`t = 1.198` s 仍是 `eq_mode = ellipse`，`a_m = 0.5`，`Rmin_m = 5.38`，`z_cur = 0`。再往后 `t = 1.204` s 的 `z_cur = 0.3361830135946371`，`t = 1.206` s 的 `z_cur = 0.35855231370644436`，也都超出 `|z_cur| < 0.3` m。按方案停，不改参数、不换输入、不加 VS 反馈。
