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
