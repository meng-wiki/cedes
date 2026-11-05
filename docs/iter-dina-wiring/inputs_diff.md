---
cursor:
  subagentId: "bc-225b72c5-8f4b-55ef-93cc-67e581311920"
---

# 15MA_40ka 输入差异

对照两边：

- 独立程序工作目录：`/home/nkuai/data/workarea/dina-flattop-handoff/runs/example/c0/work`（与 `c_io/work`、上一轮 `scheme_c/work` 来自同一份源）
- 源文件：`DINA-IMAS-exl-50u-main@e3442f6` 的 `machines/iter/15MA_40ka/dina_data.dat`、`control_init_1.dat`。工作目录拷贝和这两份字节相同
- 官方：`DINA-IMAS-iter@d68cd63` 的 `machines/iter/15MA_40ka/dat/`、`codeparam_dina.xml`、`codeparam_kmc.xml`

官方 `dat/` 里每个文件的浮点序列，都能在 `dina_data.dat` 或 `control_init_1.dat` 里按原顺序找到。`volt.dat`、`scr_data.dat` 是单独拷进工作目录的，浮点和官方 `dat/` 相同。下面只列方案点名的项，以及格式对不上、只记录的项。

## dina_data.dat

| 项 | 独立程序 | 官方 | 处理 |
| --- | --- | --- | --- |
| 间隙 | 6 点，厘米：422.3 556.5 828.06 750.95 533.15 405.99 / −379.2 −440.4 46.65 299.71 458.04 77.77 | `dat/gaps_data_ramp` 与此相同。`codeparam_dina.xml` 只有 4 个数、单位米：4.223 5.565 7.5095 5.3315 / −3.792 −4.404 2.9971 4.5804，对应 6 点里的第 1、2、4、5 点 | 与 `dat/` 一致。xml 少两点和单位都不同，不塞进独立程序的读入格式 |
| `p` `T_e` `T_i` `gam` `gain_puff` | 0.001，0.002，0.002，0.05，50 | `dat/init.dat` 和 xml 相同 | 已对齐 |
| `bohm_gbohm` | 1 | `dat/bohm_gbohm.dat` 和 xml 相同 | 已对齐 |
| `q_swth` | 文件里没有这一行。`dina_standalone_init.f` 把 `q_test` 设为 0.97，文件中也没有 `q_threshold` 去覆盖 | xml 为 0.97 | 数值相同，没有可换的行 |
| `pcchp_end` | 5.0，注释单位 10¹⁹ m⁻³ | xml `5.0e19`，`dina_params_imas.f90` 乘 `1e-19` 后存 5.0。`dat/pcchp_end.dat` 也是 5.0 | 已对齐 |
| `tt_dina` | 11520000（ms，即 11520 s），读入后被 `dina_standalone_init.f` 忽略 | xml 11520 s，`dat/tran_times.dat` 同数 | 文件已是官方值。忽略发生在 Fortran 读入，换文件无效 |
| `k_ener_ext` `k_dens_ext` `k_ajb_ext` | 文件里 1 1 1，读入哑变量后丢弃，公共块初值保持 0 | xml 三个都是 1，`dat/transp_ext.dat` 同数 | 同上，属于 `dina_standalone_init.f`，这一轮不改 |

`n_d`、`ech`、`emo`、`dens`、`gamma_z` 到 `gamma_z4`、`pfres`、`tay_simul`、`dw`、`tt_kavin`、`tt_kavin2` 的浮点序列和对应的官方 `dat/` 一致。

## control_init_1.dat

标量按 `contr_params_imas.f90` 在 `tpl_dir = −1` 下的换算来对。xml 里的负号乘 `tpl_dir` 之后变成文件里的正号。

| 项 | 文件里的值 | 官方来源 | 处理 |
| --- | --- | --- | --- |
| `tcont2` `dtcont2` `Ip_div` `ref_ramp` `Ip_rd` `trd_ref` `max_VS_lim` `c_a_tpl2_lim` `time_stop` | 2，0.3，3.3，3，4.4，70，0.25，1，75 | xml 的 `Ip_div=−3.3e6`、`Ip_rd=−4.4e6` 乘 `1e-6 * tpl_dir` 得 3.3、4.4。其余与 xml 相同。`dat/control_data2.dat` 同数 | 已对齐 |
| `c_a_tpl1` 到 `c2_y0` | 5.0，1.5，5.0，0.75，0.8，1.8，2.4 | xml 相同 | 已对齐 |
| `t_tran2D` | 3500 | xml 3.5 s 乘 1000 | 已对齐 |
| `dt_end_sim` `dtpl_term_l` `cIp_end` | 50，70，1.5 | xml `cIp_end=−1.5e6` 乘 `1e-6 * tpl_dir` 得 1.5 | 已对齐 |
| `Ics1_eob` `rms_noise` | −44.0，0.6 | xml `Ics1_eob=44e3` 乘 `1e-3 * tpl_dir` 得 −44 | 已对齐 |
| 电压限幅和 `Tu` | 6000，575，2100，2100，4200，2100，2100，2100，3150，3150，3150，3150，2100，0.04 | `contr_params_imas.f90` 写死的 `volt_lim`，`Tu` 被置为 0.04。`dat/control_data.dat` 同数 | 已对齐 |
| `c_cur_max` 和 11 路电流限幅 | 0.98，45×5，48，55×3，52，52 | `c_cur_max` 在外壳里被置为 0.98；电流限幅是写死的 `cur_lim` | 已对齐 |
| 匝数，含 VS3 | 554 ×5，248.6，115.2，185.9，169.9，216.8，459.4，**VS3 = 1**，五个虚线圈为 1 | `dat/turn.dat` 相同。外壳写 `control_init` 时用的 `pf_turn` 数据语句里 VS3 也是 1 | 与官方文件一致，不改成别的数 |
| `elong_ref`、`g1`–`g6` 及 `*_term` | 与 `dat/` 里同名文件的浮点序列一致 | 官方 `dat/` | 已对齐 |

IMAS 控制器源码 `dina_contr.f90` 另有一套不经过这个文件的系数：`pf_turn(12) = 4`，CS1 上下线圈和 VS3 上下线圈的 `vmult` 为 ±0.5。那是 Fortran 常数，不是输入文件。VS3 要到 3.502 s 才接入，方案只允许在第 3 步、而且磁轴 Z 出现漂移时，用包装的第 12 路系数重跑。这一轮停在 3.4 s，没有用这组系数。

## 这一轮没有替换文件

C2 要求“有差异而且格式兼容”才跑。上面能直接换的项已经和官方 `dat/` 一致。xml 的 4 点间隙和独立程序的 6 点厘米读法不兼容，只记录。被读入后丢弃的 `tt_dina` 和三面输运开关，文件内容已经是官方值，换文件不会改变丢弃。所以 C2、C3 都没有跑。
