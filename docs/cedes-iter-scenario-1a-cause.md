---
cursor:
  subagentId: "bc-74a0a454-0e15-5ee1-a918-0f570d0f69ae"
---

# Scenario_1a 与 15MA 在 1.200 s 交接贴外侧限制器：是缺文件还是机器参数错？

只做核对。没有改求解器，没有跑放电，没有开 PR。代码看的是 `meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-ip-343e` 的 `5bc32874edcb7f28f4fbd91f47d1a6c14aedf722`；场景文件看 `ref_simulator` 快照，并逐行对过公开仓库 `iterorganization/DINA-IMAS` release/3.4 的 `91f28d3`。

## 结论

**没有 10 倍的单位错误。** DINA 的 `bt0` 单位是 kG（= 0.1 T），CEDES 读入后除以 10，1a 用 2.65 T，15MA 用 5.3 T，和 DINA Fortran 自己的换算一致。贴外侧限制器**也不是缺文件造成的**。1a 缺的文件是由覆盖层从 `7.5MA_30ka_ohmic` 补上的，其中 `for002_kav` 的数和 1a 自己 `dina_data.dat` 里的那一行完全相同。

| | 场景文件里的原始数 | CEDES 乘的系数 | CEDES 实际用的 Bt |
|---|---|---|---|
| Scenario_1a_2MA | `26.5`（1a `dina_data.dat` 第 623 行；覆盖层实际读的是 `7.5MA_30ka_ohmic/dat/for002_kav` 第 2 行，同为 `26.5`） | ÷10（kG→T），取绝对值 | **2.65 T** |
| 15MA_40ka | `53.0`（`15MA_40ka/dat/for002_kav` 第 2 行；快照 `dina_data.dat` 第 6 行同值） | ÷10 | **5.3 T** |

## 依据

**CEDES 怎么读。** `cedes/io/adapters/dina_scenario.py` 第 183–189 行 `_read_for002_kav` 把第一行数字按 `tay (ms), R0 (cm), key_t11, Bt (kG)` 读入；第 243 行读 `dat/for002_kav`，第 265 行 `"bt0_T": abs(float(bt0_kG)) / 10.0`，第 401 行写进 `bt0_T`。测试也写死了这两个值：`tests/dina/test_scenario_params.py` 第 12 行 15MA `bt0_T = 5.3`，第 31 行 ohmic `2.65`；`tests/dina/test_coil_drive_scr.py` 第 156 行 1a 覆盖层 `sc.bt0_T == 2.65`。

**求解器怎么用。** `cedes/dina/a_dina.py` 第 552 行 `bt = float(sc.bt0_T)`，之后只进输运：`q_profile`、`coppi_tang`、`bohm_gyrobohm`、`tau_ohmic_neo`、`break_new_energy`（第 809–895 行），并写到 history 的 `bt` 列和 `meta["bt_T"]`（第 638、1080、1093 行）。自由边界 `equil_step`（第 249 行）和线圈回路的参数表里都没有 Bt。也就是说，Bt 不直接进入径向力平衡，只经过温度、电阻、`β_p` 间接起作用；而 1.2–1.3 s 的 `l_i` 在记录里冻在 0.917。即使 Bt 错 10 倍，首先坏的会是 `q` 和输运（`q_a` 与 Bt 成正比），而不是 1.200 s 的几何。`cedes/io/scenario.py` 第 73 行和 `cedes/iter_discharge.py` 第 374 行读 `wf["bt0"]`（缺省 −5.3），那是旧的 `iter_discharge` 路径，不在 `a_dina` 这条 1a/15MA 路径上。

**DINA 自己的单位。** 公开 `91f28d3`：`src/scenario/params_dat.f` 第 239 行 `read (49,*)tay_c,rs0_c,key_t11_c,bt0_c`，原样读入，不换算；`src/scenario/n_matlab_kav.f` 第 2646 行 `bt0=bt0_c`（第 2611 行的缺省值是 `bt0=53.0d0`，也就是 5.3 T 的 kG 写法）。用的时候才乘 0.1：`src/scenario/a_dina.f` 第 1197 行 `BTOR=bt0*0.1d0`，`src/scenario/eni_imp_H.f` 第 1183 行 `gzero=bt0*0.1*rs0*1.e-2`，`src/scenario/n_dina_imas33.f` 第 366 行 `bt0_xx = bt0_dir*bt0/10.d0`。CEDES 的 ÷10 与这三处一致。快照里 `eni_imp_H.f` 这一行在第 1233 行，其余行号与公开版相同或只是位置平移，内容一致。

**文件。** 公开 `91f28d3`：`machines/iter/15MA_40ka/dat/for002_kav` 第 2 行 `2.0 620.0 1 53.0`；`machines/iter/7.5MA_30ka_ohmic/dat/for002_kav` 第 2 行 `2.0 620.0 0 26.5`；`machines/iter/Scenario_1a_2MA/` 只有 `dat`、`dina_data.dat`、`general_data.dat`，`dina_data.dat` 第 622–623 行是 `tay rs0 key_t11 bt0 !for002_kav` / `2.0 620.0 0 26.5`。1a 方案（`docs/cedes-iter-scenario-1a-plan.md` 第 17、76 行）写明缺的 `for002_kav` 等取自 ohmic，“`Bt = 2.65 T`（26.5 kG）”，所以补进来的值就是 1a 自己的值。26.5 kG = 2.65 T 是 ITER 半场，53.0 kG = 5.3 T 是全场，都在合理量级。没有出现 26.5 T 或 0.265 T。

## 原因（记录已经说明的）

两条路径在 1.200 s 都贴外侧限制器，是同一件事：第一次进入自由边界的那一步，等离子体电流相对于线圈和真空室当时给出的竖直场太大，等离子体被推到外侧，接着 `a` 塌到 0.55 m 以下，退回椭圆支。1a 是给定的 100 kA 加 1.60 m 圆盘，1.200 s 一步 `Rmax = 8.368` m；15MA 是 0.50 m 圆的 `Lp` 换到大几何后回路解跳到 166 kA，1.204 s `Rmax = 8.360` m。15MA 之所以看起来“过了”，是因为 1.214–1.500 s 停在椭圆支，到 `t ≥ 1.5` 才重新进自由边界，而 1.098–1.30 s 这一窗没有门槛；1a 被 A3、A4 在 1.30 s 停下。记录中所有首步自由边界的 `Ip` 都 ≥ 100 kA，全都贴外侧。缺的不是文件也不是参数，而是 1a 在 1.200 s、在 (5.88 m, 0) 附近线圈加真空室实际给出的 `B_z,ext` 和 `B_R,ext`。这两个量没有存下来，因为 `scr` 不允许 `--checkpoint`。详见 `docs/cedes-iter-scenario-1a-handover-why.md` 第 0、2、4 节。
