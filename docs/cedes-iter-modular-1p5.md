# ITER 15 MA：DINA 模块化复现（0–50 s）

代码在 `cedes/dmod/`，闭环驱动 `tools/dmod_run.py`，报告 `tools/dmod_report.py`，逐模块测试 `tools/dmod_tests/`。
对照对象是 DINA 运行 `d15ma_flattop660_vsg025_zhold_vs1_ipint`（逐次调用转储 `dump1p5/`，`/tmp/dina-bvert-1204.log` 已复制进该运行目录）。
DINA Fortran（包括 3.5 s 之后的 ENERGY）和 EXL yaml 都没有改；ENERGY 只是按原样移植成 Python（`cedes/dmod/m10_equil2.py`）。

闭环（`tools/dmod_run.py`）只读仓库里的文件，不打开 DINA 目录，也不加载 `libdina`（strace 核对过，见下文「起点与仓库数据」）。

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
- **控制器**：`cedes/dmod/m1_kmc.py`，DINA KMC 控制器 `kav_contr` / `t15_2` 的 Python 版（见下文「控制器」）。它只把磁测信号变成 PF 电压，不参与等离子体物理。
- **加速**：数值上不改算法，热点用 numba 编译。
  - 编译的函数：`fit`、`feeti`、`boxd`、等值线交点和排序、`linear`、`feet_in_many`。
  - 只用加、减、乘、除，求和顺序与 numpy 一致，对 Python 版逐位相同：随机 2.3 万组，加上真实调用样本 242 组 `boxd`、450 次 `feet_in_many`、48 个等值面。
  - `gen` 的矩阵向量积改成按列顺序累加，与 DINA 求和顺序一致。
  - 加速前后闭环结果逐位相同。

## 0–50 s（限制器 → 偏滤器，CS1 燃尽后的 ramp-down）

- 命令：`tools/dmod_run.py --t-end 50000`，从仓库起点 `start_t2ms.npz` 起步，跑到 50.000 s，没有早停（门限是 Ip 相对误差 > 0.5）。3.5 s 之后平均每步 0.36 s（`OPENBLAS_NUM_THREADS=1`）。
- 这次运行按检查点分四段（0→4、4→22、22→47、47→50 s），每段都在 strace 下跑（`open`、`openat`、`stat`、`newfstatat`、`access`、`execve`），都没有打开任何 DINA、`runs` 或 `libdina` 路径。
- 控制器切换：`KMCController` 在 **11.268 s** 判定下 X 点进入真空室（`In1[14]`），由限制器形状控制切到偏滤器控制，和参考运行 run.log 的时刻相同。tcont2 = 2 s 之前限制器形状增益为 0、|Ip| > 3.3 MA 才允许进入偏滤器，这两条都在 `t15_2` 的 C 移植里；没有用 `observe_xpoint`。
- 相对 DINA 参考运行（`dina_ref_50s.json.gz`）的相对误差，分母同 0–5 s 一节：

| 量 | 全窗口平均 | 1.202 s 之后最大 | 50.000 s |
|---|---|---|---|
| Ip | 1.8e-12 | 8.7e-11 | 2.8e-13 |
| Rmin | 9.3e-13 | 2.1e-11 | 1.0e-12 |
| Rmax | 3.4e-13 | 7.5e-12 | 2.6e-13 |
| κ | 4.8e-12 | 7.4e-11 | 5.5e-12 |
| Zmag | 3.7e-13 | 1.6e-11 | 2.1e-14 |
| g1 | 2.4e-11 | 3.9e-10 | 3.2e-11 |
| g2 | 2.8e-11 | 6.7e-10 | 8.3e-12 |
| g3 | 1.2e-11 | 2.2e-10 | 1.1e-11 |
| g4 | 8.7e-12 | 5.3e-11 | 1.1e-11 |
| g5 | 1.6e-11 | 1.0e-10 | 1.6e-11 |
| g6 | 1.9e-11 | 5.2e-10 | 6.3e-12 |

- 50.000 s 的值（CEDES）：Ip 9.92412e6 A（参考 9.92412e6），Rmin 4.28749 m，Rmax 7.98262 m，κ 1.75543，g1–g6 为 0.168、0.279、0.329、0.794、1.542、0.254 m。
- 图：`docs/cedes-iter-dina-align-3s/dina-modular-50s.png`（md5 `f94dd028fe11da8288e421c1ed6145cf`），横轴 0–50 s。

这段新走到并移植的分支：

- `second_sep_c` / `separ_coor2_lim_c`（含 `caet2`）：分流位形（`ksepa = 1`）下的第二 X 点和限制器交点（`m3_ptoke1.py`），11.254 s 起。
- `DOPP_c` 里 `ksepa = 1` 的 `min_dist_c`、`min_dist_c_pfw`（`c_grib2` 打击点距离和 `ygr` 迹，`m10_equil2.py`）。
- CS1 燃尽锁存：参考运行的 v8 `libdina.so` 在 `pf_turns(3) <= 1` 时用 `pf(3)` 除以 `control_init_1.dat` 里 CS1 的匝数（554，`cs1_nturn`）与 `CS1_eob`（−44）比较。参考运行在 47.192 s 锁存（密度从 47.194 s 开始上升），本地 `libdina.base.so` 没有 `cs1_nturn`，会在 22.456 s 锁存。
- 锁存后的 `vic_dens_dt_c` 密度程序（`dt_term_h = 0` 分支）、`DOPP_c` 的 H→L 标志、`vic_prof_chg1_c` 剖面变化。
- 控制器：工作区的 `t15_2.c` 在参考运行结束（11-19 20:54）后又改过两处（21:33）：40 s 之后 Ip 参考不再在 CS1 燃尽时锁存、S15 的 `c_eob` 增益保持 1。参考运行在 47.192 s 之后 Ip 按锁存值乘 `u_e` 下降，说明它的控制器没有这两处。`tools/kmc_c2py.py` 生成时把它们还原成 HEAD 的写法，其余 v8 改动不变。

验证：

- 控制器：`tools/dmod_tests/test_kmc.py` 用参考历史喂 Python 版，0–50 s 共 24999 次调用的电压与参考运行 `kmc_voltages.dat` 按 `%.15e` 逐字符相同（覆盖 11.268 s 切换和 47.192 s 锁存）。
- 物理：用本地 DINA 物理加 Python v8 控制器录了 11.240–11.300 s 的逐次调用 tap，以及 12、15、20、30、40、50 s 的抽样步。11.254–11.298 s 每步 `ptoke1` 各次迭代的 `ksepa` 序列与 DINA 相同；`c_ramp2`、`vic_008`、`c_separ2_lim`、`c_grib2`、`ygr` 与 DINA 的相对差 ≤ 6e-12（`c_grib2.dist1` 绝对差 1.4e-9 cm）。
- 这个 tap 在 22.456 s 锁存（本地库），CEDES 也按同样判据跑时，到 24 s Ip 与它相差 1.9e-11，锁存后的密度程序和 H→L 分支由此核对。
- 在 5–50 s 的 DINA 调用记录里，新出现的被包例程只有 `min_dist`、`min_dist_pfw`、`separ_coor2_lim`。

## 0–5 s（Python 控制器，仓库起点）

- 命令：`tools/dmod_run.py --t-end 5000`。闭环跑到 5.000 s，没有早停（门限是 Ip 相对误差 > 0.5）。0–5 s 全程约 16 分钟；3.5 s 之后平均每步 0.31 s。
- strace 跟踪了整个运行（`open`、`openat`、`stat`、`access`、`execve`）：没有打开任何 DINA、`runs` 或 `libdina` 路径。
- 从 3.5 s 检查点续跑和从 t=0 重跑，得到的 2500 点历史逐位相同。
- 相对 DINA 参考运行的相对误差。分母是 max(|DINA|, 下限)，Zmag 的下限是 1 cm，g1–g6 是 1 cm：

| 量 | 全窗口平均 | 3.5 s 之后平均 | 3.5 s 之后最大 | 5.000 s |
|---|---|---|---|---|
| Ip | 1.6e-12 | 6.8e-13 | 3.1e-12 | 1.7e-13 |
| Rmin | 2.4e-14 | 1.4e-14 | 7.4e-14 | 8.0e-15 |
| Rmax | 1.5e-13 | 6.9e-14 | 4.8e-13 | 1.2e-13 |
| κ | 1.1e-12 | 5.1e-13 | 4.7e-12 | 8.1e-13 |
| Zmag | 2.5e-12 | 1.6e-12 | 5.9e-12 | 1.8e-12 |
| g1 | 1.4e-12 | 1.0e-12 | 4.1e-12 | 2.4e-12 |
| g2 | 3.7e-12 | 6.6e-13 | 2.9e-12 | 1.6e-12 |
| g3 | 6.1e-12 | 3.3e-12 | 1.3e-11 | 6.7e-12 |
| g4 | 3.1e-12 | 1.9e-12 | 1.1e-11 | 3.0e-12 |
| g5 | 8.0e-13 | 5.3e-13 | 2.9e-12 | 5.3e-13 |
| g6 | 9.9e-12 | 2.3e-12 | 1.0e-11 | 2.0e-12 |

- 5.000 s 的值（CEDES）：Ip 1.99737e6 A，Rmin 4.11349 m，Rmax 8.09043 m，κ 1.15468，g1–g6 为 −1.853、2.112、0.207、1.010、2.370、0.231 m。两边的 Zmag 都只有约 1e-14 m。
- 图：`docs/cedes-iter-dina-align-3s/dina-modular-5s-eq2.png`（md5 `4230fe900a1bb47a5650f274e3260f00`），横轴是实际窗口 0–5 s。旧图 `dina-modular-5s.png` 是停在 3.502 s 的那次运行。

### 2.006 s 第 4 路 PF 电流的分叉

- 上一版写「参考运行用的是 DINA HEAD 的控制器」，这是错的。参考运行加载的是 v8 的 `libdina.so`，它的 `t15_2.c` 带有工作区里未提交的 `kmc_*` 改动：κ 限幅增益 5、Ip 积分、VS3 z 锁存、`div_vs_gain` 0.25。
- 用同一配置录了 2.004–2.010 s 的逐次调用转储。HEAD 和 v8 的控制器从 2.002 s 起输出开始不同（κ 限幅介入），2.006 s 第 4 路 PF 电流的分叉就是这样来的，并不是物理部分某个没走过的分支。
- 改法：按 v8 的 C 源重新生成 `kmc_t15_2.py`，相应修改 `m1_kmc.py` 和 `control_init_1.dat`（见「控制器」）。改完后闭环到 3.5 s 的 Ip 相对误差约 2e-12。

### equil2 阶段（3.5 s 之后）

`tt > tt_kavin`（3.5 s）之后，DINA 的 `dina2` 改调 `equil2`：解一维电子和离子的能量方程（`ENERGY`），输运系数来自 `ENIT_c`，能量平衡由 `DOPP_c` 计算。移植在 `cedes/dmod/m10_equil2.py`，内容包括：

- `equil2_c`：首次调用的初始化块和每步的主路径（label 2323 起）。
- `ENERGY`/`PROGPM`；`ENIT_c`，连同 `ZRAD`/`AReffm`、`bohm_gb`、`p_loss`；`DOPP_c`，连同 `w_filter` 和 `dop_vs_pfw_1.inc`（含 `ygr` 时间迹）。
- 表格和小例程：`shape_emo`、`den_read_t`、`dens_prof`、`bet_li_dat`、`gamma_z1..4_read`、`dens_prog_dt`、`vic_tay`、`vic_t_edge`、`vic_dens_dt`、`z_cur_calc`、`time_st_ppx_pffx`。

DINA 用 `-freal-4-real-8 -fno-automatic` 编译：所有实数都是 double，局部变量在两次调用之间保值，第一次调用前为 0。这些局部变量放在 `st.memo['m10']`。`x**2` 写成 `x*x`，实数指数用 libm 的 `pow`，与 gfortran 的结果逐位相同。

`dina2` 的行为以实际加载的 `libdina.base.so` 为准（反汇编核对），它与工作区的 `a_dina.f` 有两处不同：

- 调 `equil2` 前后都执行 `tay = tay_c`（2 ms），并在调用前设 `eq12.omega = 0.33`。`equil2` 内部前 30 步会把 `tay` 乘 1.2，并调用 `cam_t`、`shape_pfres`、`inv_gen`，但下一步开始前 `tay` 又回到 2 ms。
- CS1 燃尽判据：`libdina.base.so` 用 `pf(3)/pf_turns(3)` 和 `CS1_eob` 比较，越过时锁存 `tt_dw`。参考运行用的 v8 库另有 `cs1_nturn`（见「0–50 s」），CEDES 按 v8。5 s 内都不会触发。

验证：

- 逐次调用：`tools/dmod_tests/test_m10_equil2.py` 在 3.504–3.560 s 的 tap 上（每个例程 30 次调用）比较全部 COMMON 块：`ENERGY`、`ENIT_c` 和各表格例程全部逐位相同。`DOPP_c` 只差 `graf1.tri`（2e-3）和由它派生的 `maksim_03.wr`（1e-7）。这是因为测试从 CEDES 的 3.5 s 检查点取 `tri_filter` 的局部历史，中间少了 DINA 3.500 s 和 3.502 s 两步；闭环里这段历史是连续的。
- 整步：`tools/dmod_tests/diag_eq2.py` 从 DINA 在 3.504–3.512 s 每步的入口状态出发，用 DINA 当步的 `vchopper` 跑完一步 `dina2`，并在每次子调用后比较整套状态。每步末的最大相对误差都在 1e-9 以下，调用顺序和次数与 DINA 一致。
- 这次的 equil2 tap 本身在 3.5 s 与参考运行就差 0.37 %（Ip），所以只用来逐例程校验；0–5 s 的闭环对照的是参考运行的历史（现为 `dina_ref_50s.json.gz`）。

0–50 s 走不到的分支（`key_t11` 2/3、H 模剖面切换 `vic_prof_chg`、`dt_term_h > 0` 的密度程序、下降段时间步 `tay > tay_dw`、电流 ramp-down（label 3323）、`write_equil`、`new_lim`、破裂等）都没有移植，走到时会抛 `NotImplementedError`。

## 控制器

- **对照的版本**：参考运行加载的是 v8 `libdina.so`，它的 `src/controllers/kmc/t15_2.c` 带有工作区里未提交的 `kmc_*` 改动：κ 限幅增益 5、Ip 积分、VS3 z 锁存、`div_vs_gain` 0.25（模型 1.1161，Simulink Coder 8.5 R2013b）。
- **移植方法**：`tools/kmc_c2py.py` 读取工作区的 C 源，逐条语句翻译成 `cedes/dmod/kmc_t15_2.py`（自动生成，不要手改）；参数表 `t15_2_P` 存成 `cedes/dmod/data/kmc/t15_2_params.npz`。
  - 语句顺序、double 运算和 uint32 随机数发生器（`rt_urand`）都保持原样。C 用默认 `-O0` 编译、没有 fast-math，所以逐条翻译后结果逐位相同。
  - 17 个 S-function（读 `control_init_1.dat`、`scr_data.dat`、`volt.dat`）按 C 的读文件顺序重写在 `m1_kmc.py`；`scr_data` 的 `%f` 按 float32 舍入。
- **接口**：`KavContr(c_input1, c_input2)` 与 `kav_contr` 一样：第一次调用时初始化，`a_in = c_input1[0:15] + c_input2[0:123]`，返回 `to_DINA[0:38]`。`KMCController` 的打包、回路映射、X 点标志、NaN 保护和 ±100 V 限幅与独立工作流的 `controller.py` 相同。没有引入新的量。
- **验证**：`tools/dmod_tests/test_kmc.py`。参考运行把每次实际加到线圈上的电压写进 `output/kmc_voltages.dat`（`%.15e`），0–50 s 的这些行存为 `tools/dmod_tests/data/kmc_v8_volt_50s.npz`。用同一段历史喂给 Python 版，24999 次调用按 `%.15e` 逐字符相同。闭环里不调用 libdina；只有 `--record` 录制对照数据时才读 DINA 运行目录。

## 起点与仓库数据

`tools/dmod_pack_start.py` 只运行一次，把下面的数据从 DINA 运行复制进 `cedes/dmod/data/`。以后的闭环只读这些文件：

| 文件 | 内容 |
|---|---|
| `start_t2ms.npz` | 早期 tap `calls_t000002.0.npz` 第 0 个事件（第一次 `equil_` 入口）之后的整套 COMMON（677 块），加上 `static.npz` 的 `init:fluxc1_` |
| `static_used.npz` | 模块经 `Static` 读取的大块：`warm:` 的 `eq3`、`eq10`、`loop5`、`probe4`、`c_pfres`、`ves3`，以及 `init:ves3_` |
| `imp/sp*.dat` | `m7_zerod` 用的原子数据（DINA `machines/imp`） |
| `kmc/{control_init_1,scr_data,volt}.dat` | 控制器的输入文件（取自 dump1p5） |
| `dina_ref_50s.json.gz` | 参考运行 0–50 s 的历史（24999 点，`tools/make_dina_ref.py` 从 `evolution_history.json` 截取），用于早停判断和作图 |
| `ref/{g1..g6,elong_ref}.dat` | 图中参考虚线 |

顺序没有变：先空跑两次 `dina2`，之后每一步用上一拍的输出算控制器电压，再调用 `dina2`。
用 strace 跟踪 0–1.5 s 的运行：没有打开任何 DINA、`runs` 或 `libdina` 路径。运行得到的 750 点历史与改动前（DINA 起点加 libdina 控制器）逐位相同，诊断图的 md5 也相同。
`cedes/dmod/commons.py`（布局缓存 `dina_commons.json` 缺失时才会扫描 DINA 源码）和 `cedes/dmod/fixtures.py`（逐次调用测试读取 DINA 转储）里仍写着 DINA 路径，但闭环不会用到它们。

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
| M10 `equil2`（3.5 s 之后） | `ENERGY`、`ENIT_c`、`DOPP_c`、`z_cur_calc`、表格例程 | 0（`DOPP_c` 见上文） | `ENERGY` 33；`ENIT_c` 30；`DOPP_c` 1.7；`z_cur_calc` 9.9 | — | 每步各 1–2 次 |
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
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_run.py --t-end 1500 --out /tmp/dmod_py1p5
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_report.py --run /tmp/dmod_py1p5 \
    --png docs/cedes-iter-dina-align-3s/dina-modular-1p5-pykmc.png --json /tmp/dmod_py1p5/report.json
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_tests/test_kmc.py   # 控制器对照
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_run.py --t-end 5000 --out /tmp/dmod_full_5s
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_report.py --run /tmp/dmod_full_5s \
    --png docs/cedes-iter-dina-align-3s/dina-modular-5s-eq2.png --json /tmp/dmod_full_5s/report.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_run.py --t-end 50000 \
    --out /tmp/dmod_50s --ckpt-every 1000
PYTHONPATH=$PWD /tmp/cedes-venv/bin/python tools/dmod_report.py --run /tmp/dmod_50s \
    --png docs/cedes-iter-dina-align-3s/dina-modular-50s.png --json /tmp/dmod_50s/report.json
```

`OPENBLAS_NUM_THREADS` 不改算法，但 BLAS 线程数不同时末位会不同；两条不同线程历史的 0–50 s 运行在 50 s 的 Ip 相对误差分别是 2.8e-13 和 1.5e-12。

`--dina-dumps` 会另外做整套状态对照，并和 DINA 比较耗时。这两项要读 DINA 的转储和 `timing.json`，所以默认不做。

Python 控制器版的 1.5 s 诊断图：`docs/cedes-iter-dina-align-3s/dina-modular-1p5-pykmc.png`，md5 `2bfeebd73181100b7df36d17dd29fb94`，与上面 libdina 版的图逐字节相同。
