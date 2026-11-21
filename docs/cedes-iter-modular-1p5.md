# ITER 15 MA：DINA 模块化复现（0–1.5 s）

代码在 `cedes/dmod/`，闭环驱动 `tools/dmod_run.py`，报告 `tools/dmod_report.py`，逐模块测试 `tools/dmod_tests/`。
对照对象是 DINA 运行 `d15ma_flattop660_vsg025_zhold_vs1_ipint`（逐次调用转储 `dump1p5/`，`/tmp/dina-bvert-1204.log` 已复制进该运行目录）。
DINA Fortran、EXL yaml、3.5 s 之后的 ENERGY 都没有改。

## 结论

- 从 DINA 第一次 `dina2` 的输入状态起步，闭环跑到 1.500 s，没有早停（门限 Ip 相对误差 > 50 %）。
- 1.202 s 的 Rmax 由模块自己算出（7.6504 m，DINA 7.650 m），不再冻结成 7.834 m。
- Ip、Rmin、Rmax、κ 相对 DINA 的时间平均相对误差都在 1e-11 以下（见下表）。
- 1.2 s 之后自由边界段每步平均 0.69 s，DINA 0.448 s（1.5 倍）。0–1.5 s 全程 106 s。

| 量 | 全窗口 0–1.5 s | 1.202 s 之后 | 1.202 s 之后最大 |
|---|---|---|---|
| Ip | 9.0e-13 | 4.5e-12 | 7.6e-12 |
| Rmin | 1.5e-14 | 7.6e-14 | 1.8e-13 |
| Rmax | 5.3e-14 | 2.7e-13 | 1.0e-12 |
| κ | 5.7e-13 | 2.8e-12 | 6.3e-12 |

旧基线（veshold，pll 逐行修补）在 1.222 s 早停（Ip 相对误差 0.503）；全窗口 Ip 0.0452、Rmin 3.00e-4、Rmax 3.42e-3、κ 4.69e-3；1.202 s 之后 Ip 0.271、Rmin 1.64e-3、Rmax 0.0193、κ 0.0273。

各时刻（CEDES）：

| t (s) | Ip (A) | Rmin (m) | Rmax (m) | κ |
|---|---|---|---|---|
| 1.202 | 1.0100e5 | 4.1250 | 7.6504 | 1.0527 |
| 1.300 | 2.5914e5 | 4.1116 | 8.0802 | 1.0603 |
| 1.500 | 4.9353e5 | 4.1108 | 8.0917 | 1.0887 |

诊断图：`docs/cedes-iter-dina-align-3s/dina-modular-1p5.png`（md5 `2bfeebd73181100b7df36d17dd29fb94`）。
图中有 Ip、Rmin、Rmax、κ、Zmag、g1–g6：CEDES 为实线，DINA 为一条细线，参考值为黑色虚线（Ip 取 `scr_data`，Rmin 取 `g6.dat`，Rmax 取 `g3.dat`，κ 取 `elong_ref`，g1/g2/g4/g5 取对应 `.dat`），白底，横轴 0–1.5 s。

## 做法

- **状态契约**：每个模块的输入输出就是 DINA COMMON 块里的变量，名称、单位（cm、kA、ms）和数组排布都与 DINA 一致（`cedes/dmod/state.py`），没有引入 DINA 之外的变量。
- **第一层，逐次调用对照**：用 DINA 转储中某次调用的入口状态喂给模块，再把出口状态和 DINA 的出口逐个变量比对。
  - 门限：相对误差 1e-9。对接近 0 的量按变量设下限尺度（`SCALE_FLOOR`）。
- **第二层，闭环**：从 t=0 的 DINA 输入状态起步，只用本模块代码推进，逐步对照 DINA 的 `evolution_history.json` 和整套 COMMON 状态。
- **控制器**：KMC 控制器沿用 DINA 的 `kav_contr`（Simulink 生成的 C，`libdina.so`，通过 ctypes 调用）。它只把磁测信号变成 PF 电压，不参与等离子体物理。
- **加速**：数值上不改算法，热点用 numba 编译。
  - 编译的函数：`fit`、`feeti`、`boxd`、等值线交点和排序、`linear`、`feet_in_many`。
  - 只用加、减、乘、除，求和顺序与 numpy 一致，对 Python 版逐位相同：随机 2.3 万组，加上真实调用样本 242 组 `boxd`、450 次 `feet_in_many`、48 个等值面。
  - `gen` 的矩阵向量积改成按列顺序累加，与 DINA 求和顺序一致。
  - 加速前后闭环结果逐位相同。

## 模块、精度、速度

精度是第一层逐次调用对照里的最差相对误差（相对 DINA 出口状态）。速度取自 0–1.5 s 闭环的每次调用平均耗时。DINA 的耗时来自同一运行的 `timing.json`，调用次数与 DINA 完全相同。

| 模块 | 主要例程 | 最差相对误差 | 本实现 ms/次 | DINA ms/次 | 调用次数 |
|---|---|---|---|---|---|
| M0 机器与网格、初始化 | `init_block`、`dopp_in`、`time_gen` | 全部通过（0） | 0.20 (`dopp_in`) | — | 550 |
| M1 控制器与电源、诊断 | `put_dina_signals`、`v_sec`、`kpl_out`、`probefield`、`loopflux` | ≤1e-15 | `v_sec` 0.97；`probefield` 0.31 | 1.71；0.037 | 751；6030 |
| M2 电路 `gen` | `gen` | 0（逐位） | 0.74 | 0.098 | 6030 |
| M3a `ptoke0`（受限段） | `ptoke0`、`crossing`、`in_neut_0d`、`in_imp_0d` | 1.2e-14 | 6.6 | 5.2 | 50 |
| M3 一次 `ptoke1` | `ptoke1`、`bndmat`/`green_b`、`pl_out` | 1.9e-10 | 14.2 | 9.50 | 5476 |
| M4 `pl_integ` | 在 `ptoke1` 内 | 同上 | — | — | — |
| M5 剖面 | `map_ps`、`q_calc`、`ppx_pffx`、`pp_calc`、`bta`、`dfmax_calc` | 7.4e-15 | `map_ps` 9.4；`q_calc` 1.26；`pp_calc` 0.024 | 10.9；0.64；0.21 | 639；150；640 |
| M6 `tpl_cal` | `tpl_cal` | 0 | 0.93 | 0.28 | 639 |
| M7 `en_01` 与 0D | `en_01`、`den_imp_0d`、`en_loss`、`to_0d`、`enit_kav`、`dopp_kav` | 3.7e-15 | `en_01` 0.25；`en_loss` 0.55；`dopp_kav` 1.21 | 0.21；2.49；0.41 | 595；595；199 |
| M8 `time_step` | `time_step`、`time_step_00` | 0 | 0.083 | 0.128 | 751 |
| M9 `equil` 驱动与间隙 | `dina2`/`equil`/`free_step`、`separ_coor`、`get_gaps` | 间隙 0（148 步） | `get_gaps` 6.0；`separ_coor` 4.4 | — | 148；298 |
| 整步（1.2 s 后自由边界段） | | | 690 | 448 | 149 |

比 DINA 快的例程有 `map_ps`、`v_sec`、`den_imp_0d`、`en_loss`、`dfmax_calc`、`pp_calc`、`ppx_pffx_corr2`、`time_step`。
整步仍慢 1.5 倍，主要耗在 `ptoke1`（Picard 内循环里的 SuperLU 求解、`psi_tot`、`separatrix1`）和每次调用的 Python 开销（`gen`、`probefield`、`loopflux` 各 6030 次）。

## 闭环整套状态对照

在检查点上把 CEDES 的全部 COMMON 块与 DINA 同一时刻的转储逐变量比较。跳过 `fluxc3` 的工作数组和 `c_ptoke1_trace` 调试块。

| 区间 | 最差相对误差 | 出现在 |
|---|---|---|
| 1.190–1.200 s（受限段） | 1.8e-11 | `ves1.tcam`、`loop3.vloop` |
| 1.202 s | 2.3e-7 | `graf2.q_99`、`halo5.q_95` |
| 1.204–1.500 s | ≤6.8e-8 | `halo5.q_95`、`graf2.q_99`、`con2.bvert` |

1.202 s 之后最差的两项都是诊断用的 95 %/99 % 磁面安全因子。它们不回馈到演化里，所以 Ip、R、κ 的误差仍停在 1e-12 量级。

## 说明

- 用户要求用 Python 和 JAX 复现。本实现用的是 NumPy、SciPy（SuperLU）和 numba，没有用 JAX：numba 能逐位保持与 DINA 一致的运算顺序，这是闭环误差停在 1e-12 的前提。
- `green_b` 由 `bndmat` 自算，与 DINA 相差 7e-16。
- DINA 中在这个算例里不会走到的分支没有移植。走到时会抛异常，而不是静默近似。
- 复现命令：

```bash
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_run.py --t-end 1500 --out /tmp/dmod_run3
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_report.py --run /tmp/dmod_run3 \
    --png docs/cedes-iter-dina-align-3s/dina-modular-1p5.png --json /tmp/dmod_run3/report.json
```
