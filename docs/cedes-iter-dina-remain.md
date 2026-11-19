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
