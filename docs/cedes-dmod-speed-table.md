# CEDES dmod 与 DINA 每步时间对照表

15 MA 参考运行（`15MA_40ka`，`tay = 2 ms`），一个 2 ms 步的墙钟时间，单位 ms/步。阶段和 `docs/cedes-dmod-speedup-plan.md` 第 2 节相同。**表内数字不含控制器**（只计 `dina2` 一次调用）；控制器另列在表下。

| 阶段 | DINA | cedes-iter-v1 | A（A1–A8，A9 部分） | B1（DST 泊松） |
|---|---|---|---|---|
| 真空段（0–1.096 s） | 4.2 | 3.0 | 2.7 | 2.9 |
| ptoke0 电流爬升（1.096–1.200 s） | 24.4 | 16 | 13.2 | 13.9 |
| crossing（1.200 s 起的首个自由边界步） | 566 | 约 2014 | 1631 | 1410 |
| 自由边界初期（1.202–1.210 s） | 635 | 922 | 645 | 548 |
| 自由边界 equil（2.0–2.2 s） | 191 | 263 | 175 | 133 |
| equil2 限制器（5.0–5.2 s） | 166 | 310 | 190 | 149 |
| equil2 偏滤器初期（12.0–12.2 s） | 172 | 379 | 202 | 169 |
| equil2 偏滤器（30.0–30.2 s） | 171* | 377 | 151 | 130 |
| CS1 烧尽后（48.0–48.2 s） | 152* | 305 | 118 | 105 |
| 控制器 `get_voltages`（各段） | — | 5.1–6.2 | 4.1–5.1 | 4.3–5.5 |

\* DINA 这两段只作参考，原因见下面"DINA"一条。

**0–50 s 全程估算（含控制器）。**
- DINA：0–48.2 s 实测 `dina2` 合计 3780 s，控制器合计 174 s；按末段每步时间外推到 50 s，约 66 分钟。22.456 s 以后的轨迹和参考不同。
- v1：约 9000 s，即 2.5 小时（方案第 2 节）。
- A：0–50 s 实测 `dina2` 合计 66.0 分钟，控制器约 2 分钟，共约 68 分钟。约为 v1 的 0.45 倍，和 DINA 相当。
- B1：0–50 s 实测 `dina2` 合计 55.6 分钟，控制器约 2 分钟，共约 58 分钟。约为 v1 的 0.38 倍，DINA 的 0.87 倍。
- 以上全程数都是在约 3 个单线程进程同时运行时测的。

## 计时来源

**DINA。**
- 脚本：`tools/dina_step_timing.py`。配置和 `tools/dina_tap_run.py --py-kmc` 相同：DINA 仓库 `python/core/libdina.so`（链接本机 `libdina.base.so`），控制器用 `cedes.dmod.m1_kmc`，但不加 `LD_PRELOAD`，只用 `perf_counter_ns` 包住 `wf.dina.step` 和 `get_voltages`。没有改 DINA Fortran。
- 步的对齐：`timing.json` 的键是步终点时间，表中统一按步起点归段，和 dmod 一致。DINA 的重步是 1.200→1.202 s 这一步，dmod 也是。
- 共跑了两遍 0–48.2 s，两遍在相同阶段相差 10% 以内：
  - 0–5 s 各段取第二遍（`/tmp/dina_step_timing2`）；
  - 12–48 s 各段取第一遍（`/tmp/dina_step_timing`）；
  - 第一遍的 0–12 s 和十几个比对进程同时在跑，所以不用。
- 所取的两段，机器负载都约为 3（10 核）。
- 本机没有参考运行用的 v8 `libdina.so`，只有 `libdina.base.so`。它没有 `cs1_nturn`，在 22.456 s 就锁存 CS1：
  - 在 22.456 s 之前，这次运行的 Ip、Rmin、κ 和 50 s DINA 参考逐点相同；
  - 之后 Ip 低于参考，30 s 时低 8%，48 s 时低 25%；
  - 所以 30 s、48 s 两段是另一条轨迹上的同类步（equil2 偏滤器），只能作量级参考。
- DINA 列的控制器也是同一个 Python 移植（每步 4.5–7.6 ms），不是 DINA 自带部分，所以不列在对照里。

**cedes-iter-v1。**
- 取方案第 2 节不带剖析器的数（6 段并行，负载约 6）。
- 本次用同一方法复测了一遍：
  - 自由边界、限制器、偏滤器初期、偏滤器、烧尽后依次为 266、312、369、391、310 ms；
  - crossing 1833 ms，自由边界初期 989 ms；
  - 都和方案的数相差 10% 以内。

**A 和 B1。**
- 脚本：`/tmp/dmod_speed/seg.py`（不在仓库里）。早期段从 `start_t2ms.npz` 跑到 1.21 s，其余各段从 v1 的 `ckpt_t*.pkl` 各跑 100 步。
- 环境：`OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`，6 段并行，另有一个 DINA 计时进程在跑。
- 每段在同一进程里跑两遍，取第二遍，以排除 numba 首次编译。
- 每步 Picard 迭代次数（`ptoke1`/步）和 v1 完全相同：crossing 48，初期 51.2，2 s 12.4，5 s 12.8，12 s 12.3，30 s 7.1，48 s 4.4。

## 各版本说明

### A（逐位，相对 v1）

- A1 `second_sep/separ_coor2_lim`：
  - 没有推迟，因为 `r_lim` 会被部分覆盖，推迟后无法逐位；
  - 改为 numba `caet2`，加上向量化的 `boxd` ψ 列（`geom.boxd_psi_many`）；
  - 每次从 0.64 ms 降到 0.05 ms。
- A2：`boxd1`、`spoint`、`separatrix1`、`pomin_m`、`pomin_pet_r` 放进 numba（`cedes/dmod/_nb.py`），标量幂一律调 libm `pow`。
- A3：`z_cur_calc` 放进 numba。A4：`min_dist` 放进 numba。A5：`zrad/_areffm` 放进 numba。
- A6：`map_kav`、`transf_b_tor` 的 `feet_p` 放进 numba。A7：`m9_gaps` 的 `sort` 和 `_gaps_from_points` 放进 numba。
- A8：`pl_out` 的尾部（`fluxc11`、`curr_d`）推迟到首个读者之前，按每次调用的 `npl` 回放；meshgrid 缓存在模块级。
- A9 只做了一部分。KMC 的 `_pf_lookup3`/`_read_volt` 结果是常量，所以缓存起来，控制器每步从 5.6 ms 降到 4.2 ms（50 s 回放）。用 cffi 编译 `t15_2.c` 没有做：要连同 17 个 S 函数一起编成 C，而剩下的收益只有每步约 4 ms。
- 验收：
  - 从 v1 的 0 s 起点（650 步）以及 2、5、12、30、48 s 检查点（各 100 步）出发，逐步比对全部 COMMON 块和 memo 的哈希，全部相同；
  - 50 s 控制器回放逐位相同；
  - 0–50 s 全程见"全程比对"。

**全程比对。** 结果和 OpenBLAS 的线程数有关：
- 旧的 v1 0–50 s 历史（`/tmp/dmod_fresh50d`）是在 OpenBLAS 多线程（默认 10 线程）下跑的；
- 同一份 v1 代码在 `OPENBLAS_NUM_THREADS=1` 下，从 1.202 s 起和它差 1e-12 量级；在默认线程下，0–1.31 s 和它逐位相同；
- A 在单线程下和 v1 单线程的 0–1.31 s（655 步）逐位相同；
- A 的单线程 0–50 s 全程：切换 11.268 s，Ip 相对 DINA 的误差和 v1 同级（50 s 处 3.4e-13）；
- A 在默认线程下的 0–50 s 全程，逐步和 `/tmp/dmod_fresh50d` 比对：还在跑（多线程下每步约 0.6 s），结果随 C1 版记入。

### B1（DST-I 泊松求解，小数值差）

- 改什么：`_buneto` 不再用 SuperLU，改为 Z 方向正交 DST-I（`scipy.fft.dst`），R 方向每个 Z 模式一条三对角方程，追赶法系数预先分解（`cedes/dmod/_poisson.py`，numba）。方程组和 v1 相同。
- 一次求解从 1.57 ms 降到 0.18 ms，和 SuperLU 解的最大相对差 5e-14。
- 开关：`CEDES_DMOD_POISSON=superlu` 回到 v1 的 SuperLU，默认用 DST。
- 验收（0–50 s，单线程，`/tmp/dmod_b1_full`）：
  - 相对 DINA 参考的全程平均相对误差（`tools/dmod_report.py` 的 `full` 列）：Ip 4.2e-12，Rmin 1.8e-12，Rmax 6.3e-13，κ 5.5e-12，g1–g6 在 1.0e-11 到 4.3e-11 之间，都在 1e-10 以内（v1 依次是 1.8e-12、9.3e-13、3.4e-13、4.8e-12、8.7e-12 到 2.8e-11）；
  - 1.202 s 以后的逐点最大相对误差是 v1 的 2–4 倍：Ip 3.4e-10，gaps 最大 1.8e-9（v1 是 8.7e-11 和 6.7e-10）；
  - 偏滤器切换在 11.268 s，CS1 锁存 `tt_dw` = 47191.999 ms，即 47.192 s，都和 v1 相同。
- 每步 Picard 迭代次数和 v1 完全相同。

各版本相对 v1 和 DINA 的倍数（该版 ms/步除以对方 ms/步，v1 用方案的数）：

| 阶段 | A / v1 | A / DINA | B1 / v1 | B1 / DINA |
|---|---|---|---|---|
| 真空段 | 0.90 | 0.64 | 0.97 | 0.69 |
| ptoke0 | 0.83 | 0.54 | 0.87 | 0.57 |
| crossing | 0.81 | 2.88 | 0.70 | 2.49 |
| 自由边界初期 | 0.70 | 1.02 | 0.59 | 0.86 |
| 自由边界 equil | 0.66 | 0.92 | 0.51 | 0.70 |
| equil2 限制器 | 0.61 | 1.15 | 0.48 | 0.90 |
| 偏滤器初期 | 0.53 | 1.17 | 0.45 | 0.98 |
| 偏滤器 30 s | 0.40 | 0.88* | 0.34 | 0.76* |
| 烧尽后 48 s | 0.39 | 0.77* | 0.34 | 0.69* |

真空段和 ptoke0 的 A、B1 之差（2.7 对 2.9，13.2 对 13.9）在测量噪声内，B1 不改这两段的计算。

### C1（Anderson 加速，未通过验收，不作为 C 列）

- 改什么：`cedes/dmod/c1_accel.py`。在 label 2005 内循环里，用 Anderson(m=3) 混合代替 `ptoke1` 末尾的 `pspl = (old + new) / 2`：
  - 设 \(x_k\) 是第 k 次 `ptoke1` 的输入 `pspl`，\(g_k\) 是 `psi_pl` 的输出，残差 \(f_k = g_k - x_k\)；
  - 取最近 m 次的差分 \(\Delta X\)、\(\Delta F\)，用最小二乘解 \(\gamma = \arg\min \lVert f_k - \Delta F\,\gamma \rVert\)；
  - 下一次输入 \(x_{k+1} = x_k + \beta f_k - (\Delta X + \beta\,\Delta F)\gamma\)；
  - 每次进入 label 2005 时清空历史。
- 还试了两个附加项，都不用：
  - 用前两步线性外推 `pspl` 作初值（warm start），迭代次数没有减少；
  - 跨外层 label 2000 保留历史，迭代次数反而翻倍。
- 代码默认关闭（`CEDES_DMOD_C1=off`），即 B1 的行为。`CEDES_DMOD_C1=aa[,eq2]` 和 `CEDES_DMOD_C1_BETA` 用来复现下面三档。
- 验收标准（方案 C 节）：Ip 相对误差 < 1e-4，gaps < 1 mm，切换相差不超过一个控制周期（2 ms），CS1 锁存在 47.192 s 附近。

| 档 | 每步 `ptoke1` 次数（5 s / 30 s） | 第一次超过 Ip 1e-4 的时刻 | Ip 最大相对误差 | 切换 |
|---|---|---|---|---|
| Anderson，β = 1，全程 | 4 / 4（v1：12.8 / 6.9） | 1.30 s（5.9e-4） | 1.09e-3（13.55 s） | 11.268 s |
| Anderson，β = 0.5，全程 | 6 / 6 | 1.30 s（5.9e-4） | 6.4e-4（2.0 s，跑到 3.2 s 停） | — |
| Anderson，β = 0.5，只在 equil2 | 6.1 / — | 11.95 s 前后 | 1.24e-3（12–13 s） | 11.268 s |

- 三档都在 Ip 一项上不通过，所以停在 C1，没有做 C2、C3。
- 不通过的原因不是系统对扰动敏感：
  - 用 DINA 原迭代，从 11 s 检查点把 `pspl` 乘以 \(1 + 10^{-6}\) 再跑到 13.6 s；
  - Ip 差在第一步是 3.7e-8，之后衰减到 1e-10 量级，gaps 差小于 3e-7 mm。
- 所以误差来自 Anderson 迭代本身：12 s 附近的内循环会停滞（`errm` 在 1e-5 到 1e-4 之间来回）；超过 10 次以后 DINA 把 `eps2` 乘以 1.5，等于放宽了容差，收敛到的解偏离 DINA 的迭代路径。
- 作为参考，equil2-only 档每步的时间（不含控制器）：
  - 5 s 限制器 98.8 ms（B1：149）；
  - 12 s 偏滤器初期 143.5 ms（B1：169）；
  - 这两个数不是通过验收的版本，不进主表。
