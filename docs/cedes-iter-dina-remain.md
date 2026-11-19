# 15MA 求解还没对齐的差别

对照 CEDES `c17120d`（`cursor/cedes-iter-dina-align-21c9`）和 DINA 工作区 `ce65c84` 加上未提交改动：`python/core/controller.py`、`python/core/dina_standalone_init.f`、`python/core/a_dina_standalone.f`、`python/core/workflow.py`、`src/controllers/kmc/t15_2.c`、`src/scenario/n_matlab_kav.f`、`src/scenario/n_matlab_kav2.f`、`src/scenario/victor_imp_new1_H.f`、`src/scenario/break_new.f`。只读这些源码，没有跑模拟。燃尽爬降和 EXL-50U 不在这里。

下面这些已经接到同一边，不再单列。自由边界下一拍的 tpl 取 DIFMF 边界上的 `-coef·c2(n)·ψ(n)`（`tpl_edge_kA`，`ntay>1` 且 `t>1.2 s`）。击穿从 1.100 s 的 1 kA 起每 2 ms 加 2 kA，1.200 s 是 101 kA。0–1.1 s 的导体初值是 `scr_data` 第一行。本拍平衡用上一拍的 pp、pff 和 tpl，然后做 en_01 或 ENERGY，再做 DIFMF。1.2 s 前圆盘不跑 DIFMF。新鲜启动的 pp、pff 是 `1e-10`。`n_d.dat` 按 10^19 m⁻³ 读入，和 `n_dd_read` 里 `n_d=n_d*0.1` 的 10^20 单位一致。击穿结束时 `key_equil=0`，未提交改动只在 `key_equil` 为 2 或 3 时清掉 kzref、krref，所以自由边界段钉轴保持开着，和 CEDES 每拍 `hold_axis` 一致。`tt_dw=1e10` 和取消 CS1 燃尽锁存是爬降，不比较。

## 圆盘几何

`equilibrium_si` 的圆盘掩膜是半径 1.6 m 的圆，`ψ_B` 写成网格角点 `total_si[0,0]`（`dina_picard.py` 的 `_fallback_axis`）。进时间循环前的几何用这个 `ψ_B` 找闭合面，得到的不是 `ptoke0` 的圆盘边界。下一步平衡读的等离子体磁通仍是圆盘磁通。

## 真空段的控制器

CEDES 在 0–1.1 s 只对全部导体做 `volt.dat` 的隐式欧拉（`_dina_voltage_vacuum`），不调用 KMC。DINA 的 `workflow.py` 从第一步起每步 `get_voltages`，`a_dina_standalone.f` 在 `i_en>2` 后把这组电压写入 `vchopper`，击穿电路 `gen` 用的是控制器电压。

## 限幅器到偏滤器

未提交的 `t15_2.c` 用 `In1[14]` 切换：下 X 点离开限幅器轮廓超过 5 mm，并且在电流中心之下，连续 5 次后锁存，不再看 `Ip>Ip_div`（`controller.py` 的 `_update_xpoint_flag`）。CEDES 的 `Sequence.observe_ip` 仍在 `|Ip|≥Ip_div` 时锁存。`dina_kmc_v8.on_xpoint` 只在已经锁存之后记下 Z，没有这道壁面判断。

## 垂直电压

切换之后，DINA 的 VS1 用 `sat(Ip·c_a_tpl1/15, 0, 1)`，VS3 用常数 `kmc_div_vs_gain=0.25`，并在 VS3 上加 `1300·(z_cur−z_sw)`，`In1[0]` 是电流中心。CEDES 两个通道都乘 `_vs_gain`（锁存后上限是 1）。`DIV_VS_GAIN=0.25` 写进记录之后没有乘回 `cmd`。附加项用磁轴 `Z_A`。垂直块的输入是 `clip(dZ_A/dt+(Z_A−z_ref)/0.012, ±2)`，3.5 s 之前这路电压保持为 0。

Ip 积分器的系数和 5 s 时间常数已经按未提交的 `t15_2.c` 接上，冻结条件还不一样：DINA 看上一拍已经限幅的 CS1 电压是否贴轨，CEDES 看本拍送进电源之前的 CS1 指令。

## 形状反馈的限幅

`configs/iter_15MA_40ka.yaml` 没有 `shape_limit`。从真空起步的 `run()` 默认 `clip500`：形状反馈先乘匝数，再夹到 ±500 V。DINA 按 `2·Vcspf_up/Tu` 限速，再夹到 `Vcspf_up`。从平顶接续的 `run_flattop` 默认才走这套限速。

## 辅助功率

`victor_imp_new1_H.f` 每步用 0.2 s 滤波，把 `(βp−βp_flat)·(−alfa_p)` 加进 `emoe` 和 `emoq`，`alfa_p=1000`。CEDES 的 ENERGY 把 `emoe` 固定为 `0.2×6.25×10^8`，`emoq` 固定为 0（`dina_energy.py`）。

## 输运跨不过的数

`_dina_energy` 在 Te、Ti 不是有限数时丢掉这一拍，平衡继续用上一拍温度。DINA 的 ENERGY 没有这道丢弃。`_dina_diffusion` 在 `progb` 失败或 u 不是有限数时保留上一拍的 u，tpl 也不更新。1.2–3.5 s 的 en_01 里，CEDES 把 Te、Ti 夹在 0.2–2×10^4 eV；`en_01_c` 没有这个上下限。

## 实施

按上面 8 条改 `iter_15MA_40ka` 这条路径，再从 t = 0 积到 5 s。燃尽（`tt_dw`、CS1 锁存、termination）和 EXL-50U 的 yaml 不动。输出写 `runs/dina-align-5s`，不碰已有的 10 s、30 s history。

每一步等离子体电流和 `scr_data` 第 2 列比。相对误差 `|Ip−Ip_ref|/max(|Ip_ref|, 1 A) > 0.5` 就停。0–1.1 s 还没有圆盘，`scr_data` 这一列是 1 kA 的占位，不拿真空电流 0 去比；比较从圆盘第一步开始。

1. 圆盘边界。`_fallback_axis` 在圆盘上把 `ψ_B` 改成半径 160 cm 圆周的磁通（外中平面取样），不再用网格角点。掩膜仍是这个圆。进时间循环前的几何用这个 `ψ_B`。`psi_pl` 仍是 `ptoke0` 的盘磁通。

2. 真空电路。`_dina_voltage_vacuum` 里的 `feedforward_volts` 是绕组电压，M、R 已经按匝数约化；自由边界步先做 `reduced_voltage`。真空步同样先除以匝数。`tcont2 = 2 s`，垂直通道在 3.5 s 前关闭，所以 0–1.1 s 的形状和垂直反馈是 0。从第 3 个 2 ms 步起仍走同一套电源（对应 `i_en>2` 之后 `get_contr_signals` 写 `vchopper`），初值放在 `volt.dat` 上。

3. 偏滤器切换。dina 路径不再用 `|Ip|≥Ip_div`。边界点离开限幅器折线超过 5 mm，并且在 `z_cur` 之下，连续 5 次控制调用后锁存，之后不退回。5 s 内参考 Ip 远低于 3.3 MA，这次积分预期不会碰到，代码仍按未提交的 `t15_2` 改。

4. 垂直电压。未锁存时两路仍是 `sat(Ip·c_a_tpl1/15, 0, max_VS_lim)`。锁存后 VS1 用上限 1 的同一饱和，VS3 乘 0.25，再加 `1300·(z_cur−z_sw)`。`z_sw` 在锁存后第一次调用记下。垂直块的输入改成 `z_cur` 的差分和 VS3 电流，不再把 `(Z_A−z_ref)/0.012` 折进速度。3.5 s 前这两路保持 0。

5. Ip 积分器。系数和 5 s 时间常数不动。冻结改看上一拍已经限幅的 CS1 绕组电压是否贴轨，不看本拍尚未进电源的指令。

6. 形状限幅。`configs/iter_15MA_40ka.yaml` 写 `control.shape_limit: dina`。`run()` 在 `ramp_model: dina` 且配置没写这项时也用 `dina`：乘匝数、按 `2·Vcspf_up/Tu` 限速、再夹到 `Vcspf_up`。不再默认 `clip500`。

7. 辅助功率。ENERGY 里 `emoe` 初值 `0.2×6.25×10^8`，`emoq` 初值 0。每步 `del = exp(−Δt/0.2)·del + (1−exp(−Δt/0.2))·(βp−βp_flat)·(−1000)`。`del>0` 或 `βp≤βp_flat` 时 `del=0`。然后 `emoe`、`emoq` 都加上 `del·PNOR`，下限 0。`βp_flat` 从 0.5 起，按 `victor_imp_new1_H.f` 在 `βp` 超过 0.5 之后沿用的爬升；5 s 内若 `βp` 还没过 0.5，目标保持 0.5。爬降段（`tt>tt_dw`）不接。

8. 去掉静默夹持。en_01 的三次子步不再把 Te、Ti 夹进 0.2–2×10^4 eV。ENERGY 得到非有限温度时不再换成上一拍。DIFMF 的 `progb` 失败或 u 非有限时不再换成上一拍 u；这一步按现有 `StepError` 停。

另外两处读源码时看到的求解差别一起改。dina 步不再把上一拍的 ψ 按时间外推后送进 `ptoke1`，混合只留在 Picard 的 `omega` 里。dina 路径的外层 Anderson 关掉，同一 dt 最多做 4 次不动点，对应 `int_tok≤3` 时 `it1` 仍强迫再解 `ptoke1`；输运和 DIFMF 仍在这轮平衡之后只做一次。

## 180c5f9 之后还没对齐

对照 CEDES `bd6d93c`（求解改动在 `180c5f9`）和只读的这棵 DINA。上面已经改过的不再重复：圆盘 `ψ_B` 不再取网格角点，真空电压先除以匝数，偏滤器按 5 mm 和连续 5 次锁存，垂直两路的增益和 `1300·(z_cur−z_sw)`，Ip 积分器看上一拍限幅后的 CS1，形状限幅走 `dina`，`emoe`/`emoq` 走 βp 滤波，en_01 不再夹 Te、Ti，非有限的 ENERGY 或 DIFMF 不再换上一拍。

DINA 在 `int_tok≤3` 时把 `it1` 再置 1，`ptoke1` 自己只在 `errm>eps2` 时留下 `it1`，所以 `ptoke1` 加 `gen` 至少做 4 次；接着若 `|Δż|/(|ż|+0.1)>0.05` 且 `int_2000<15`，或 `|tpl−tpl_in|/tpl>10⁻³` 且 `int_2000<10`，就回到标签 2000，平衡和 `tpl_cal` 再做一轮。CEDES 外层最多 4 次，残差小于门限就在第一次返回，DIFMF 只在这轮平衡接受之后做一次。

圆盘电流已经画在半径 1.6 m 的圆里。写下的几何仍是过外中平面那一格 `ψ_B` 的等磁通面；`ptoke0` 的边缘是 `dist≤eu` 的几何圆。这道等磁通面求不出来时，CEDES 还换成高斯圆。

Picard 里积电流用的是磁轴附近的限幅器柱，报出的边界是 `lcfs_and_mask`。`ptoke1` 的 `bound_pet` 用同一条边界既积电流又给出磁面。1.200 s 起 CEDES 报出的边界离开这个圆，后面的 DIFMF 用的就是这条磁面。

0–1.1 s 只把 `volt.dat` 送进一套单独的电源滞后，不跑形状和垂直矩阵；自由边界第一步又按当时的 `volt.dat` 把电源状态重装。DINA 从第一步 `get_voltages`，控制器内部状态留到击穿之后。`gen` 里的 `i_en` 是它自己的调用计数，第一次调用直接返回，不是 CEDES 里“跳过前两个 2 ms 步”。

偏滤器的 5 mm、5 次和 `z<z_cur` 已经接上。CEDES 量的是最靠近限幅器折线的边界采样。DINA 量的是边界定义点 `(rsep,zsep)`，`zsep` 以厘米进入再除以 100。

`M_ee` 按匝数权重是绕组电感，导体电流是安匝；电阻再除以 N²，电压再除以 N，电感矩阵没有跟着除 N²。`gen` 用 `vchopper` 和它自己的 `a_gen`，没有这道分头约化。

1.208 s 电流扩散的 u 不是有限数，这仍是差别，但已经不是“非有限就留下一拍 u”。那条丢掉了：现在这一步以 `StepError` 停住。DINA 的 `DIFMF_3` 和 `progb` 没有非有限判断，也不因此停步。CEDES 这里出现非有限数，是因为送进 `ha²`、`spo` 或相邻 ψ 差的磁面退化了，根子在上面的边界，不在扩散公式多了一道夹持。

## 实施：180c5f9 之后的 6 条

只改 `iter_15MA_40ka` 这条 dina 路径。燃尽和 EXL 的 yaml、矩阵不动。非有限的 u 仍按 `StepError` 停，不改回“留下一拍”。

1. 自由边界的时间步（`t>1.2 s`，`key_equil=0` 的标签 2000）。`advance` 里 dina 现在只做一次平衡和一次 DIFMF。改成：`brad`、`bvert` 每个时间步只乘一次 0.95（`ntay≥next2+1`），不在每次 `ptoke1` 里再乘。然后 `int_tok≤3` 时强迫再解，所以 `ptoke1` 加电路至少 4 次；`errm>eps2` 时继续，上限 20 次，避免 `it1` 不回 0 时这步不返回。每次用上一次的 `ψ`、导体电流和轴。然后算 `zvel=(zmag−zmag0)/tay`，`tay=2`、`z` 用厘米，和 `n_matlab_kav.f` 里 `tay=2`、`tt` 以毫秒计一致。`|Δż|/(|ż|+0.1)>0.05` 且 `int_2000<15`，或 DIFMF 之后 `|tpl−tpl_in|/|tpl|>10⁻³` 且 `int_2000<10`，就回到平衡加电路加 DIFMF。`tpl_in` 是这一拍开始的电流。1.2 s 以前仍是一次 `ptoke0`，不进这个循环。

2. 圆盘几何。1.2 s 前写下的磁面改成圆心 `(5.88 m, 0)`、半径 1.6 m 的同心圆，不再追踪过外中平面那一格 `ψ_B` 的等磁通，也不再在求不出面时换成高斯圆。`psi_pl` 仍是 `ptoke0` 的盘磁通。

3. 一条边界。Picard 积电流和报出的 `ψ_B`、掩膜、磁面用同一次边界。边界点按 `psi_b`：从轴沿射线打到限幅器，取最短的接触；接触磁通和轴之间若有 X 点，改用那个 X 点。不再先用限幅器柱、再用另一套 `lcfs_and_mask`。DIFMF 的磁面用这一条，不再在 `_frozen_map` 里另找一个 O 点。1.208 s 的非有限 u 靠这条磁面去掉；扩散公式不加夹持。

4. 真空到自由边界的控制器。0–1.1 s 和后面的二维步共用同一个 `PowerSupply`。`gen` 的第一次调用只记下电流并返回，这一步导体电流不动；从下一次起电压走电源滞后。不再跳过前两个 2 ms 的滞后，自由边界第一步也不再按当时的 `volt.dat` 重装电源。`tcont2=2 s` 之前形状输入是 0，3.5 s 之前垂直通道关闭，所以这段指令仍是 `volt.dat`，变的是电源状态留在同一套对象里。

5. 偏滤器的点。5 mm、连续 5 次、`z<z_cur` 不动。送进去的点改成第 3 条的边界定义点：`rsep` 用米（Fortran 的厘米乘 `1e-2`），`zsep` 用米（Fortran 先以厘米送出，控制器再除以 100）。不再用离限幅器折线最近的边界采样。

6. 电路归一。dina 路径上，`M_ee[i,j]` 除以 `N_i N_j`，`M_ey` 的每一行除以 `N_i`，和已经除过 `N²` 的电阻、除过 `N` 的电压放在同一套单匝方程里。被动导体的匝数是 1。矩阵本体不改，EXL 和 legacy 仍读原来的 `M_ee`。

## 实施：1.2 s 的 ptoke0 到 ptoke1

只改 `iter_15MA_40ka` 这条 dina 路径。燃尽和 EXL 不动。1.2 s 以前写下的几何圆不动。

DINA 在越过 `t_end = 1200` ms 的那一次调用里，先做完 `ptoke0`：`psi = pspl + psext`，并且 `psi_g = psi`。第一次 `ptoke1` 的 `psi_tot` 是 `omega·(pspl+psext) + (1−omega)·psi_g`。`omega = 1` 时就是这份总磁通；`psi_g` 已经等于它，所以混合结果仍是它。边界是 `pom_lim` 加 `psi_b`：从轴打到限制器，取最短射线，`psep` 是这同一场在接触点的 ψ。

CEDES 写到 1.200 s 的那一步，`t_next` 仍是 1200。平衡已经按 `t ≥ 1.2` 走自由边界，但 `_frozen_map` 在 `t_next ≤ 1201` 时把追踪用的磁通换成 `1 − ((R−5.88)² + Z²) / 1.6²`，`ψ_A` 仍用上一拍圆盘的总磁通。这两个量不是同一场，等值线没有面积，面缩成 R = 5.880 m 的点。

改法：抛物面只留在 `t_next < 1200` 的圆盘步，用来写下几何圆。`t_next ≥ 1200` 追踪的磁通改回 `psi_pl + psi_ext`，也就是圆盘步留下的 `ptoke0` 总磁通；第一次自由边界的 Picard 已经从这一个和出发，`omega = 1`。`ψ_A` 在这同一场的轴上取样，`ψ_B` 取 `plasma_boundary` 最短射线上的值。不再把抛物面和上一拍圆盘的 `ψ_A`、`ψ_B` 配在一起。

## 实施：1.202 s 起的第一次 ptoke1

只改 `iter_15MA_40ka` 这条 dina 路径。燃尽和 EXL 不动。1.2 s 以前的几何圆不动。

1. 边界走限制器最短射线的等磁通折线，电流只积在这条线以内；不要把限制器里全部连通格子当成柱。
2. 这次求解的 tpl 仍用击穿斜坡，tpl_tor 在这次求解之后才写回，不要在同一步用边缘电流替换 Ip。

报出来的 Rmin、Rmax、拉长比取这条等磁通折线，不取网格盒子。ψ_A 用折线里面离 ψ_B 最远的那个值，射线从该处出发。这一步 history 里的 Ip 仍是按击穿斜坡约束出来的电流。tpl_tor 写到下一步的 tpl，不改这一步的 Ip。

3 s 循环在 1.22 s 仍报出 R = 3.003–8.997 m 的盒子。折线从圆盘中心射出，取值是限制器接触点上的 ψ。这条等磁通贴着壁，多数射线在壁前碰不到，折线被当成没闭合。

DINA 先取磁轴上的 pmag，最短射线给出 psep，描的是 pbound = psep + e_sep*(pmag − psep)，e_sep = 5e-3。bound_coor 从磁轴出发。射线改从磁轴出发，第一条等磁通用这个 pbound。

无界爬坡会走到线圈场的极值。1.202 s 因此 Z_A = 2.906 m，垂直漂移停住。DINA 的 spoint 离开种子超过 eu 就改在上一磁轴附近半个网格里找，eu = 160 cm。轴用这个，不爬出 eu。折线在每个方向上不超过限制器距离。

接着 1.22 s 仍报出网格盒子。折线要求至少三分之一的射线碰到等磁通，碰到的更少就整段丢掉，形状退回射线没交到 ψ=1 时的网格边。DINA 的 fluxcont 留下已经描到的那段，pomin 按角度补成折线。不少于 8 条射线碰到就按角度补上。

1.200 s 的折线 Rmin 已是 4.105 m，Rmax 8.254 m，κ 1.070。Z_A 却取了折线里离 ψ_B 最远的格子，落到 2.344 m，垂直漂移停住。报出的磁轴用 spoint 停下的位置，不用那块极值。Rmin、Rmax、κ 仍是这条折线。

DIFMF 再用 ψ_A、ψ_B 追了一次射线。1.202 s 这两个值只差 0.26 Wb，追到的是网格边，周长约 35 m。progb 的 det 在 1.210 s 变成 0，积分停住。壳层改由这条折线从磁轴套出来。ψ_A、ψ_B 仍是原来的磁通，用来算磁通的数值。

3 s 循环停在 1.294 s，Ip 仍是 100649 A，参考 202545 A。DIFMF 的边界用了这一步刚算的 pll 和 tpl 当作 pll0、tpl0，`pll*tpl − pll0*tpl0` 是 0，边缘电流被锁在这一步的 tpl 上。ndop1 是求解之后才把 `pll0=pll`、`tpl0=tpl` 留给下一步。这一步的 DIFMF 用上一步留下的 pll0、tpl0。

第一次自由边界还没有那一对数。填 0 时，1.202 s 给出的 tpl_tor 是 −1.166e8 A，下一步被 0.5–20000 kA 的范围挡下。击穿段 `break_new` 留下的是 `pll0 = L_p = 4π R (ln(8R/a) − 1.5) / 10`，tpl0 是当时的斜坡电流。没有存过的第一步用这个，R = 5.88 m，a = 1.60 m。

这一步在网格边上取 pspl，pll = 2.384e5，而 L_p = 13.9。边界条件把 tpl_tor 打到 5.9 A。`pl_integ` 的平均是边界折线上的 pspl，不是网格边。pll 改在这条折线上取。折线上的 pll 和 L_p 仍然不是一个数，电流还是掉到 5.5 A。没有存过 pll0 的第一步改用这一步折线上的 pll，tpl0 用斜坡电流。从下一步起才用留下的那一对。L_p 不再填进这条边界。

tpl_tor 停在 101 kA，或掉到 35 kA，是同一条边界条件少了线圈磁通。`tpl_cal` 在 DIFMF 之前写 `udd = -(fdd - fdd0) / (tay * 100)`。`fdd = 2π *` 边界上 `psext` 的平均，`fdd0` 是上一步的 `fdd`，和 `pll0`、`tpl0` 一样在求解之后才拷贝。CEDES 把 `udd` 固定成 0。`pll0·tpl0` 等于这一步的 `pll·tpl` 时，边缘没有外来电压，`tpl_tor = -coef·c2(n)·psi(n)` 就停在击穿斜坡的 101 kA。改成用上一步的 `pll0`、`tpl0` 而 `udd` 仍是 0 时，`tpl ≈ tpl0·pll0/pll`，折线上的 pll 一变，1.206 s 的电流从 101 kA 掉到 35 kA，参考在上升。`udd` 改为 `-(fdd-fdd0)/(tay·100)`，`fdd` 在这条折线上对 `psext` 取平均。没有存过 `fdd0` 的第一步令 `udd = 0`。

按这个 `udd` 重跑，1.202 s 的 tpl_tor 仍是 101 kA，1.204 s 的 tpl_tor 变成 −9.0 kA，1.206 s 的 Ip 是 −8959 A，参考 106545 A。这一步折线从 Rmax 8.005 m、z_cur 0.574 m 跳到 Rmax 8.371 m、z_cur −0.017 m。`(fdd−fdd0)/pll` 因此大约是 110 kA，不是 2 ms 线圈爬升对应的约 2 kA。DINA 前后两步的边界几乎是同一条线，这个差才是外磁通的变化。差值改在存 `fdd0` 的那条折线上取：用这一步的 `psext` 在上一条折线上再平均一次，减去 `fdd0`。

改完再跑，1.206 s 的 Ip 是 −16553 A。外磁通跟着 CS1：1.200 s 的 CS1 是 26 MA，1.202 s 是 −27 MA，1.204 s 是 359 MA。Ip 锁在 101 kA 的那次 1.294 s 里 CS1 已经同样在正负之间来回，并且放到 −2 GA。`gen` 在同一步的多次 `ptoke1` 里都用本步开始时的 `t_gen0`，`time_gen` 才在步末把 `t_gen0` 换成刚解出的电流。CEDES 每一次 `ptoke1` 都把刚解出的 `I_e` 当成下一步电路的旧电流，同一段 2 ms 被积分了四次，`fdd` 跟着这组电流走，`udd` 就把 tpl_tor 打到负的。同一步里的电路旧电流改记成这一步开始时的 `I_e`。

这样改之后 CS1 停在几十 MA，不再放到 GA。1.204 s 的 tpl_tor 从 101 kA 掉到 83.3 kA，接着每步再掉，1.212 s 是 56.4 kA，参考 113 kA。这一步 pll 从 2.612e5 升到 2.822e5，`fdd` 的差是 +2.81e6。后面几步 `fdd` 那一项大约是 +2 kA，和 scr 的爬升同一量级；把电流往下带的是 `tpl0·pll0/pll`。`dm0 = 2π×`SI，`pll·tpl` 和 `fdd` 是 `2π×(SI/1e-5)`，`-dmn` 抵消不了 `pll0·tpl0`。折线上的 pspl 又不跟 tpl 成比例，pll 一路升到 5.03e5。`dm0`、`dmn` 改用和 pspl 相同的单位，DIFMF 算完后 `u` 乘回 `1e-5`。

按这个单位再跑，1.214 s 的 Ip 仍是 53338 A，参考 115273 A，相对误差 0.537。`-dmn` 放大以后边缘上的 tpl_tor 几乎没变。1.204 s 的 CS1 仍从 24 MA 跳到 46 MA，这一步边界上的外磁通少了约 4.5 Wb，tpl_tor 先掉到 83 kA。随后 pll 从 2.61e5 升到 5e5，`tpl0·pll0/pll` 把电流继续往下带。折线上 pspl 的平均停在约 42 Wb，不跟 tpl 成比例，所以 pll 会随着电流变小而变大。

`pl_integ` 平均的是数组 `pspl`，`pll = fpl·2π/tpl`。`break_new` 写明 `pll·tpl·1e-5` 是伏秒。R = 5.88 m、a = 1.60 m 时 `fp` 给出 pll ≈ 1280，这个乘积约 1.3 Wb，就是 L·I。CEDES 平均的是 `psi_total − psi_ext`。虚拟场加在总磁通上，这条差在边界上停在约 42 Wb，不随 tpl 变，pll 就从 2.61e5 升到 5e5。外磁通少的那 4.5 Wb 仍只进 `fdd = 2π·mean(psext)`，不混进 pspl。pll 改成对 Picard 解出的 `pspl` 取平均。

只改平均还不够。第一次自由边界把 Picard 跑满 20 次，pspl 的最大值是 2.33e4，约 0.23 Wb，和 `fp` 同一量级。写回下一步的却是 `psi_total − psi_ext`。虚拟场留在这个差里，下一步把它当成 pspl，最大值变成 5.3e6，约 53 Wb，pll = 1.31e5。下一步的等离子体磁通改存 Picard 的 `pspl`，不存 `psi_total − psi_ext`。

按这个再跑，1.202 s 的 tpl_tor 仍是 101 kA，1.206 s 的 Ip 是 −3.398e6 A，参考 106545 A。pspl 不再停在 42 Wb。1.204 s 的 CS1 仍从 24 MA 跳到 46 MA，外磁通少约 4.5 Wb，除以现在的 L·I 之后边缘电流到了 −3.4 MA。

这一步 CS1 从 24.09 MA 到 45.98 MA，是线圈方程把等离子体磁通放大了匝数倍。`gen` 解 `(L + R·tay·1e5) t_gen = L·t_gen0 − (plasma − plasma0) + v·100·tay`。`plasma(k)` 是 `Σ F·fluxarr·coef1`，这一步等离子体在该线圈上的磁通。`time_gen` 在步末才把 `plasma0` 和 `t_gen0` 换成刚解出的值，同一步里的几次 `ptoke1` 都对着步初的那一对。`L` 就是 `pmj`，不再除以 `turn.dat`。

几何文件里 CS、PF 的 `nt` 都是 1。`M_ee`、`M_ey` 已经是这套单匝电感，电流按安匝存，电阻除过 `N²`，电压除过 `N`。`_voltage_currents` 又把 `M_ee` 除以 `N_i N_j`、把 `M_ey` 除以 `N`。CS1 的 `N` 是 554，同样的磁通变化把电流放大 554 倍。1.204 s 磁面从 Rmax 8.39 m 收到 5.87 m，线圈上的等离子体磁通变了零点几 Wb，单匝电感约 6.5 µH，放大前只是几十 kA，放大后 CS1 增加约 22 MA，24 MA 变成 46 MA。

`out.Iy` 还被写成上一步的 `state.Iy`，步末没有把这一步的网格电流存下来。下一步减掉的不是 `gen` 的 `plasma − plasma0`，而是相对初始圆盘的整段磁通。`M_ee`、`M_ey` 不再除 `turn.dat`。这一步的网格电流改存 `j·dA`，同一步里的旧电流仍用步初的那一份。`state.Iy` 是 102 个被动导体的电流，不是这张网格，所以 `plasma0` 另存在 `dina_Iy`。

按这个再跑，1.204 s 的 CS1 不再从 24 MA 跳到 46 MA，从 1.102 s 起就停在 59.77 MA。1.222 s 的 Ip 是 60209 A，参考 124000 A，相对误差 0.514。`scr_data` 在 1.2 s 的 CS1 是 20.4 MA。真空段 `_dina_voltage_vacuum` 仍把同一套单匝 `M_ee` 除以 `N_i N_j`，电压只除了 `N`。`gen` 从 t = 0 起用的就是 `pmj`，不除 `turn.dat`。除过之后 1.1 s 的电流已经是 59.8 MA，自由边界再按不除匝数的电感积分，这组电流就不动了。真空段的 `M_ee` 同样不再除 `turn.dat`。电阻仍除 `N²`，电压仍除 `N`。

真空段改完再跑，CS1 在 1.2 s 是 22.8 MA，参考 20.4 MA。1.204 s 起边界又贴上限制器，R 从 4.085 m 铺到 8.390 m，z_cur 到 3.19 m。1.218 s 的 Ip 是 57754 A，参考 119636 A，相对误差 0.517。

第一次 `ptoke1` 的 `bound_coor` 用 `fluxcont` 追 `pbound` 的等值线。这条线两端的距离大于 `delta0 = 1.2*sqrt(dx²+dy²)` 时，`aval` 只加 `1e-2*(pmag-psep)`，最多十次，追的仍是等值线。`pomin_pet_r` 再按角度从这条线上读 `pom`。没有交点的角度不会被放到限制器上。

CEDES 从磁轴射出线，没碰到 `ψ_b` 的角度用相邻射线插值，再 `min` 到限制器距离。缺的那段就落在壁上。只要有 8 条射线碰到，这条贴壁的折线就被收下。1.200 s 的 Rmax 因此是外限制器 8.39 m，不是等值线。没碰到的角度不再接到限制器上。等值线不闭合时，`aval` 按 `1e-2*(pmag-psep)` 往磁轴收，最多十次，和 `bound_coor` 一样。

按这个再跑，1.202 s 的等离子体电流是 1.65e-7 A。这一步 `pmag = 18.41`、`psep = 18.64`，十次 1% 都没有得到一条包住磁轴的闭曲线，掩膜被清空，求解被 0.5 kA 的下限挡下。

`sort` 从离磁轴最近的交点起链，下一点不超过 `delta0` 才接上。`bound_coor` 在 `inte>10` 时不再重追，直接到 1112，对这条链调用 `pomin_pet_r`，按角度插 `pom`。第十次仍不闭合也留下这条链。缺的角度不放到限制器上，链也不丢掉。

改法：链从离磁轴最近的交点长，链接距离用 `delta0`。十次以内闭合就用闭合的那条；第十次仍开着，仍用这条链按角度读 `pom`。不把缺的角度接到限制器，也不再因为没闭合就返回空掩膜。

按这个再跑，1.234 s 的 Ip 是 68308 A，参考 137091 A，相对误差 0.502。1.200 s 起边界是 R = 3.647–8.746 m，限制器是 3.942–8.394 m，等值线伸到壁外。矩形网格是 R = 3–9 m，比限制器大。`fluxcont` 的交点取在整张网格上，离磁轴最近的那条链顺着壁外的等值线走出去，两端距离小于 `delta0` 时这条大曲线就被收下。DINA 的平衡网格停在壁上，壁外没有交点。壁外的交点不进链。链仍从壁内离磁轴最近的交点长；不闭合就按 `1e-2*(pmag−psep)` 收，最多十次；第十次仍开着也按角度读 `pom`。缺的角度不接到限制器。

壁外的点去掉之后，1.208 s 的 Ip 是 48612 A，参考 108727 A，相对误差 0.553。1.200 s 的 Rmin 是 3.491 m，仍在内限制器 3.942 m 的里面。链没有覆盖的角度被收成端点的半径，端点可以在高处，这个半径画到内中平面就出壁。`pomin_pet_r` 在角度落进链的范围内时，插的是相邻两点的半径，不是把端点半径铺满缺口。

改法：`pom` 取射线和这条链的交点，链的两端用一段直线连上。射线打不中，磁轴就不在这条链围出的区域里，`aval` 继续加 `1e-2*(pmag−psep)`，最多十次。打中才用这条链。缺的角度不接到限制器，也不再铺端点半径。
