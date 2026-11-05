---
cursor:
  subagentId: "bc-17eac6e6-225d-5c85-a3e0-22e5dfd27204"
---

# ITER 15MA_40ka 平顶段：DINA 交接、CEDES 续算（第一版方案）

范围：只做平顶段。DINA 从 0 s 跑到平顶起点，存下交接状态；CEDES 从这个状态起算平顶，不再从 1.2 s 冷启动。爬升段和下降段都不做。

代码（只读）：`meng-wiki/cedes` 分支 `cursor/iter-ramp-te-ca86`，提交 `7e26490`。下文 CEDES 行号都指这个提交。
DINA（只读）：`/agent/repos/ref_simulator/DINA-IMAS`（`meng-wiki/ref_simulator` `d6e96e4`）。本机没有 `/home/nkuai/data/workarea/DINA-IMAS-iter`，没读到的文件列在第 10 节。

## 0. 结论：DINA 自带的 ITER 炮，控制器是不是只在前段给电压

**前馈电压是，反馈不是。**

1. `volt.dat` 是前馈。KMC 按时间做线性插值（`t15_2.c:3411–3420`，`Linear_Endpoint`），再乘一个只在下降段才关掉的门（`t15_2.c:3535–3548`，`Divide7 = volt × (1 − LogicalOperator_l)`）。每套场景的 `volt.dat` 最后一个非零节点都在爬升段里，下一个节点电压为零，而且这个零节点就在平顶起点或者更早。**所以平顶段的前馈电压全是零。**
2. 反馈（限制器块、偏滤器块、电流块、垂直块）在 `tcont2` 以后一直开着，后面没有按时间关掉的门（`t15_2.c:3241–3300` 只有 `t > tcont2` 这一个门）。偏滤器段由 `|Ip| > Ip_div` 锁存，下降段由 CS1 电流到 `Ics1_eob × 匝数` 触发（`t15_2.c:326`），这两个都是事件，不是时刻。参考波形也覆盖平顶：`scr_data.dat` 的 Ip 和线圈电流到 660 s（6600 s 那个点只是保持），`g3`–`g6` 到 6100 s。**平顶段的电压完全来自反馈。**
3. 能把平顶截掉的只有 KMC 的 `Time_stop`：`t15_2.c:284–293` 在 `t ≥ Time_stop` 时发停算请求。15MA_40ka 的值是 **75 s**，正好是平顶起点（`control_init_1.dat` 第 2 行第 9 列，`codeparam_kmc.xml` 第 11 行）。**按这套参数，15MA_40ka 在平顶开始时就停，平顶一秒都不跑。**
4. 不过 DINA 实际调 KMC 的路径不看这个停算请求。只有 Simulink 生成的独立主程序 `ert_main.c:82` 读 `rtmGetStopRequested`。Fortran 封装 `kav_contr.f`、Python 的 `KMCController`、IMAS 工作流都不读它。IMAS 工作流按 `wfconfig.xml` 第 60 行的 `time_stop = 1000` s 停（`dina_wf.py:206`），Python 的 `workflow.py` 按调用时给的步数停。所以 DINA 自己能不能跑完平顶，取决于调用方设多长时间，不取决于控制器。

逐套场景如下。平顶起点取电流参考第一次到最大值的节点。平顶结束按 KMC 的下降段条件估：CS1 参考电流（MA·匝，除以 554 匝）在哪一刻到 `Ics1_eob`，用 `scr_data` / `general_data` 节点线性插值。

| 场景 | 前馈最后非零 → 归零 | `tcont2` | `tt_rampup`（平顶起点） | Ip 参考到顶 | 平顶结束（CS1 到 `Ics1_eob`） | `Time_stop` | 能否覆盖整个平顶 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `15MA_40ka` | 21.938 s → 74.978 s（`volt.dat` 第 21–22 行） | 2 s | 75 s（`control_init_1.dat` 第 103 行） | 74.978 s（`scr_data.dat` 第 76 行） | 约 621 s（−44 kA；第 78–79 行 580 s −43.8、660 s −44.1 kA/匝） | **75 s** | 前馈不能，反馈能。按 KMC 参数在平顶起点就停 |
| `Scenario_2madiv_15MA` | 20.396 s → 65.196 s（`volt.dat` 第 22–23 行） | 2 s | 65 s（`tt_kavin2.dat` 第 2 行） | 65.196 s | 约 621 s（−44 kA） | 800 s（`control_data2.dat` 第 2 行） | 能。800 s 晚于约 621 s 的平顶结束加 70 s 下降 |
| `5MA_30ka` | 7.5 s → 20 s（`volt.dat` 第 19–20 行） | 1.9 s | 20 s（`control_init_1.dat` 第 100 行） | 20 s | 参考里到不了（CS1 最大 23.4 kA/匝，门槛 29 kA） | 180 s（`control_init_1.dat` 第 2 行） | 不能。参考平顶到 1000 s，`Time_stop` 在 180 s |
| `7.5MA_30kA_He10p`、`_heat`、`_ohmic` | 7.5 s → 20 s | 1.9 s | 30 s（He10p 的 `codeparam_kmc.xml` 第 22 行） | 30 s | 参考里到不了（22.3 kA/匝，门槛 29 kA） | 100 s（`control_init_1.dat` 第 2 行；He10p 的 `codeparam_kmc.xml` 第 11 行） | 不能。参考平顶到 1000 s，`Time_stop` 在 100 s |
| `Scenario_1a_2MA`、`_1b_2MA` | 3.5 s → 5.6 s（`volt.dat` 第 15–16 行） | 1.7 s | 5.6 s（`tt_kavin2.dat` 第 2 行） | 5.6 s | 参考里到不了（13.8 kA/匝，门槛 16.8 / 14.6 kA） | 120 / 115 s | `Time_stop` 晚于参考表末点。参考表到 66 s 就没有节点了，之后插值保持 2.1 MA |
| `15MA-DT-DINA2016-01`、`15MA DT-DINA2020-04`、`-05` | 20.396 s → 65.196 s（嵌在 `control_init.dat` 里） | 2 s | 65 s（`general_data.dat` 的 `tt_rampup` 段） | 65.196 s | 约 621 s | 文件里没有 | 判不了。没有 `scr_data.dat`、`volt.dat`，`control_init.dat` 第 1–2 行是旧的 5 列格式，现在的 KMC 读不进来 |
| `5MA_20ka` | 7.5 s → 20 s（嵌在 `control_init.dat` 里） | 1.7 s | 20 s | 20 s | 约 41.9 s（−20 kA） | 文件里没有 | 判不了，原因同上 |

补充：

- 15MA_40ka 的 KMC 参数是为爬升段配的：`Time_stop` 和 `tt_rampup` 都等于平顶起点，`dt_term`、`tt_dw` 都没给（`control_init_1.dat` 第 5–6 行只有 `t_tran2D = 3500`）。
- 5MA、7.5MA 三套用 `src/controllers/kmc`。2madiv、1a、1b 各有自己的 `kmc_2madiv`、`kmc_pfpo1_1a`、`kmc_pfpo1_1b`，`Time_stop` 停算写法相同（`t15_2.c` 第 270 / 280 / 271 行）。这三套的前馈门和下降段条件没有逐行核对。
- libdina 链接的是预编译的 `kmc.a`（`build_libdina.sh:410`），本检出里没有这个文件。上面是按 `kmc/t15_2.c` 源码读的。

**对本方案的影响**：交接时刻的前馈本来就是零，平顶段只用反馈，不存在"`volt.dat` 是按 DINA 的 ℓi 设计的"这个问题（爬升段模式 B 就是被它卡住的）。DINA 跑到平顶起点用的是 Python 的 `workflow.py` 路径，`Time_stop = 75 s` 不起作用，由驱动脚本自己按时间停。

## 1. 范围和约束

- 只算 15MA_40ka 平顶：从平顶起点 \(t_\mathrm{SOF}\) 算到平顶结束 \(t_\mathrm{EOF}\)（定义见第 2 节）。到 \(t_\mathrm{EOF}\) 就停，不进下降段。
- 0–\(t_\mathrm{SOF}\) 全部由 DINA 算，CEDES 不跑真空、击穿、1.2 s 平衡和爬升段。
- `lam_tol` 保持 0.5，`outer_accept` 保持 0.08，都不放宽。不加 `dens_ext`、`ener_ext`、`ajb_ext`，不接 IMAS。DINA 用 Python 独立库跑，不走 IMAS 工作流。
- 不改 nkuai 上的 DINA 检出。DINA 在一份拷贝里跑；CEDES 里新加的驱动脚本只在运行时导入 DINA 的 Python 模块，不拷 DINA 文件。

## 2. 时刻怎么定

**平顶起点 \(t_\mathrm{SOF}\) = 74.978 s。**

- 依据：`scr_data.dat` 第 76 行是第一个 15 MA 节点；`volt.dat` 第 22 行在同一刻归零；`control_init_1.dat` 里 `g4`、`g5` 的拐点也是 74.978 s。`tt_rampup = 75 s` 只晚 22 ms，CEDES 用它推算 L–H 时刻（`tt_rampup + 1.1 s = 76.1 s`），保持不动。
- DINA 步长 2 ms（`dina_data.dat` 第 6 行 `tay = 2.0`，KMC 采样 0.002 s，`t15_2.c:7894`）。交接点取 DINA 第一个 `time_ms ≥ 74978` 的已提交步，记下实际时刻 \(t_h\)（应是 74.978 或 74.980 s）。CEDES 从 \(t_h\) 起算。
- 不按"Ip 到 15 MA 的时刻"去找交接点。后面的加热台阶（75.03 s 到 20 MW，75.04 s 到 53 MW，`dina_data.dat` 第 92–93 行）、L–H（76.1 s）、密度爬升（85–115 s，2.0 → 5.05×10¹⁹，第 45–49 行）都按时间排。DINA 在 \(t_h\) 的 Ip 偏离 15 MA 多少，照实记下。

**平顶结束 \(t_\mathrm{EOF}\)**：取两者中先到的一个。

1. CEDES 的 `Sequence` 进入 `termination`，即 \(|I_\mathrm{CS1}|/554 \ge 44\) kA（`sequence.py:76–80`，与 KMC 的 `Ics1_eob` 条件相同）。这是场景本身的"伏秒用完"。
2. 660 s，即 `scr_data.dat` 最后一个真实节点。

按 `scr_data` 的 CS1 参考估，\(t_\mathrm{EOF}\) 约 621 s。CEDES 实际到的时刻要写进报告。

## 3. DINA 侧：跑到平顶起点并保存

### 3.1 怎么跑

1. 在 nkuai 上把 `DINA-IMAS-iter` 整个拷到一个新目录（例如 `/home/nkuai/data/workarea/dina-flattop-handoff`），在拷贝里编译或复用 `python/core/libdina.so`。原检出只读。
2. 新驱动 `tools/dina_flattop_dump.py`（放在 CEDES 仓库）。它在运行时从拷贝的 `python/core` 导入 `DinaCore` 和 `KMCController`，照 `workflow.py` 的主循环跑：先两步预热，然后每步由 KMC 给电压、调 `dina.step(pf_voltages=…)`。区别有两点：一是按 `state["time_ms"]` 停，不按步数；二是在下面这些时刻存点。
   - 交接点 \(t_h\)：全套状态（3.2 节）。
   - 70、72、74 s：同一套状态，作备用交接点，也用于检查 DINA 在平顶前是否平稳。
   - 每步：把 `state` 的标量写进 `history.csv`，和 `workflow.py` 的 `evolution_summary.csv` 同列名；KMC 输出照 `kmc_voltages.dat` 的格式写。
3. 停算条件：到 \(t_h\) 就停；出现 NaN、Fortran STOP（`stop_guard`）、或 \(|I_p|\) 在 2 ms 内掉 30% 以上，都判失败并停。
4. 先只跑到 3.5 s，看每步墙钟和 Ip 对不对；再跑到 \(t_h\)。约 3.75 万步。

### 3.2 要保存的量

全部写在 `handoff_t74978/` 一个目录里。原始格式和换算后的 SI 各存一份，单位和符号写进 `meta.json`。

| 类别 | 量 | 从哪取 | CEDES 怎么用 |
| --- | --- | --- | --- |
| 时刻 | `time_ms`、步号、`tay` | `state` | \(t_h\) |
| DINA 原生重启文件 | `equil.txt`：`tt, tpl`，p′、FF′ 表（`pstab, pptab, fptab`），被动电流 `tcam`，线圈电流 `pf`，磁轴，`dmn`，二维 `psi`、`pspl`，`eu, rout, zout, elong` | `dina.write_equil()`（`sh.f:952–1027`） | 主数据源，CEDES 已有读取器 `cedes/io/adapters/dina_equil.py` |
| 标准平衡 | g-eqdsk：ψ(R,Z)、p′(ψ)、FF′(ψ)、q、边界、限制器 | `dina.write_eqdsk(1)` | 用来交叉核对 equil.txt 的单位 |
| 二维 | `psi2d`、网格、`pmag`、`pbound`、边界点、分界面、X 点（`rsep`, `zsep`） | `get_equilibrium_2d()`、`get_separatrix()` | 核对 |
| 导体 | 12 路电路电流 `pf_currents_A`（A·匝，CS1U+CS1L、VS3U/L 已合并）、102 段被动电流 `passive_currents_A`、`pf0` | `state`、`get_pf_detail()` | `I_e` 初值 |
| 全局量 | Ip（带符号）、`rmag, zmag, z_cur, zvel`、`elong`、`xleft, xright`、`beta_p`、`li`、`q_axis`、`q_edge`、`vloop`、`uact`、`klim` | `state` | 交接门槛（7.1 节） |
| 间隙 | 6 个间隙值和间隙点 | `state["gaps_m"]`、`get_gaps()` | 对 KMC 输入做核对 |
| 一维剖面 | `rho`（DINA 的 `a(i)`）、q、p、Te、Ti、ne、jtor、ψ | `get_profiles_1d()`（`dina_postproc.f90:137–184`） | Te、Ti、ne 初值；q、j 核对 |
| 输运 common | D、T、He 密度（`pd0, pt0`）、杂质份额、Zeff、能量方程各项 | `dump_transport_state("sof", 步号)` | n_D、n_T 初值，Zeff 核对 |
| 控制器 | 本步 KMC 输出 12 路 `vchopper`（每匝伏）；`t15_2_DWork` 整块（含 `Divcontr_DSTATE[32]`、`Limcontr_DSTATE[46]`、`VScontr_DSTATE[9]`、`tdiv`、各个锁存的 Memory） | `kmc_voltages` 行；`ctypes.c_char.in_dll(lib, "t15_2_DWork")`，长度用 `nm -S` 取 | 电源初值；偏滤器锁存时刻；有据可查 |
| 历史 | 0–\(t_h\) 每步标量 | `history.csv` | 判断 DINA 平顶前平稳；顺带补上爬升段缺的 DINA 参考 |
| 版本 | DINA 拷贝的 git 提交、`libdina.so` 和 `kmc.a` 的 sha1、场景目录各文件 md5 | 驱动脚本 | 复现 |

`t15_2_DWork` 的字段偏移，用一个小 C 程序对 `t15_2.h` 打 `offsetof`。如果 `sizeof(D_Work_t15_2)` 和 `nm -S` 量出来的长度不一样，说明 `kmc.a` 不是这份源码编出来的，那就只存原始字节，不解析字段。

## 4. CEDES 侧：读入并作为初值

参照 EXL-50U 现成的做法：`cedes/run.py:46–90` 已经能读 DINA 的 `equil.txt`，在固定导体电流下解一次静态平衡，再从平衡构造 `State`。ITER 沿用这条路，不再走 1.2 s 的 `_solve_bc_trans`。

### 4.1 单位和符号（先做，单独验收）

1. **符号。** DINA 内部 Ip 为负（`controller.py` 的 `TPL_DIR = −1`），KMC 把 −1 × 电路电流和 `scr_data` 比较。所以从 DINA 到 CEDES，电路电流、被动电流和 Ip 都乘 −1。拿 \(t_h\) 的数核对：−`pf_currents_A` 应接近 `scr_data` 在 74.978 s 的 11 路值（例如 CS1 −21.64 MA·匝），差别是 KMC 的跟踪误差，量级在 1–2% 以内。
2. **ITER 的 `units.json`。** EXL-50U 用的是 `data/exl50u/calibration/units.json`（`k_psi`、`k_p`、`k_f`、电流倍数）。ITER 按同样的三条核对另求一份，存到 `data/iter/calibration/units.json`：
   - CEDES 的 Green 函数乘交接时的导体电流，算出外部磁通，和 DINA 的 `psi − pspl` 在公共网格点上比较，相对误差不超过 10⁻³。这一条定 `k_psi` 和电流倍数。
   - 用 p′、FF′ 表在 DINA 平衡上积出 Ip，等于 `tpl`，误差不超过 0.5%。这一条定 `k_p`、`k_f`。
   - g-eqdsk 是标准 SI 格式，和前两条交叉核对。
3. **被动导体。** CEDES 的 ITER 机器描述也是从 `tokamak_config.dat` 读的。先核对被动段数（应为 102）和逐段顺序（比较每段的 R、Z 中心）。一致就一对一；不一致就按位置最近映射，并在报告里写明。

### 4.2 构造初值（新模块 `cedes/startup/flattop_start.py`）

1. 读交接目录（新读取器 `cedes/io/adapters/dina_handoff.py`，内部调用 `load_equil_txt`），得到 SI、CEDES 符号下的导体电流、p′、FF′、Ip、磁轴、`pspl`。
2. **网格。** DINA 网格和 CEDES ITER 网格（65×129）一样，就直接用 `pspl`。不一样就把 `pspl`（等离子体自身磁通，处处光滑）双三次插值到 CEDES 网格。要求 CEDES 计算域在 DINA 计算域以内。
3. **一次静态平衡。** 调 `solve_static(tables, spec, I_circ, I_pass, psi_pl, sign_ip=+1, R_ref=R_A^DINA)`。其中 `spec = make_profile(s, p′, FF′, |Ip|, F_edge)`，导体电流固定为 DINA 值，初猜是 DINA 的 `psi_pl`。只解这一次（`n_static_solves = 1`），不加 Ip 阶梯，不换种子。不收敛或者没过 7.1 节的门槛，就停下报告，不往下跑。
4. **λ 并进剖面。** 和 `run.py` 一样，把 `eq.lam` 乘进 p′、FF′，耦合步的 λ 置 1。要求 \(|\lambda - 1| \le 0.05\)；超过说明单位或符号错了，回到 4.1。
5. **电流扩散变量 `u`。** 用 `init_from_current_jit` 从这份平衡的 `I_half` 算，与 `run.py:84–87` 相同。所得 ℓi(3) 和 DINA 的 `li` 之差要在 0.03 以内。
6. **动力学剖面。** Te、Ti、ne 取 DINA 一维剖面，先把 DINA 的 `a(i)` 换到 CEDES 的 `geo.rho`（两边都换算到 √ψ_N 再插值），再写进 `te`、`ti`、`ne_c`。`n_d`、`n_t` 用输运 common 里的 `pd0`、`pt0`。`temp_init = "dina"`，`t_temp_on_ms = t_h`，`V_half_c` 取自新几何。要核对 DINA 的单位：Te 应为 keV 量级，ne 应在 2×10¹⁹ m⁻³ 上下（`n_d.dat` 75 s 为 2.0）。
7. **离散状态。** `h_mode = 0`（L–H 在 76.1 s，由 `iter_phys.commit` 自己判），`t_lh_ms = NaN`，`iter_phase = "diverted"`，`t_handover_ms = t_h`，`x_prev = None`（第一步不外推）。`zd_*` 全部为 NaN，不再走零维。
8. **放电序列。** `Sequence(phase="diverted", divertor_latched=True)`。`t_div_s` 取 DINA 的锁存时刻：优先用 `t15_2_DWork.tdiv`，取不到就用 DINA 历史里第一次 \(|I_p| \ge 3.3\) MA 的时刻。这样 `limiter_weight` 一开始就是 0。如果让 CEDES 在 \(t_h\) 重新锁存，会在交接后 3 s 里把一个零状态限制器块的输出淡入，这是错的。`t_term_s = None`。
9. **控制器状态。**
   - 电源：`supply.v[2:13]` 取 DINA 在 \(t_h\) 的绕组电压（每匝伏乘匝数），VS1、VS3 两路取 DINA 的值；`supply_init = True`，跳过 `iter_discharge.py:946–952` 里"用 `volt.dat` 初始化电源"那一段。
   - 偏滤器块：DINA 的 KMC 是 32 态、2 ms（`t15_2.h:634`）；CEDES 用的是 `imas/co-simulation/Controllers/contr_div_vs3_10ms_2.flat`，50 态、10 ms。两者状态不能直接对拷。CEDES 这边做无扰切换：在 `cedes/control/kmc.py` 加 `bumpless_state(block, u0, y_target)`，对 \([(I-A);\,C]\,x = [B u_0;\; y^* - D u_0]\) 求最小范数最小二乘解。其中 \(u_0\) 是交接平衡上 `shape_input` 的 20 维输入，\(y^*\) 是 DINA 在 \(t_h\) 的 11 路每匝反馈电压（前馈为零，所以就是 `vchopper` 去掉 VS1 混入 PF2–PF5 的那一份）。残差和 \(|y^*|\) 都写进报告。相对残差超过 20% 就把 x 置零，并标明用的是零状态起步。
   - 垂直块：状态置零，`z_prev = Z_A − z_ref`，让第一步 dZ/dt 为 0（与 `_vs_release` 一致）。
   - `y_lim_frozen`、`v_shape`（DINA 限速记忆）：前者置零，用不到；后者取 DINA 的绕组反馈电压。
10. **入口。** `iter_discharge.py` 加 `--from-dina DIR`。有这个参数时，跳过 `run()` 里真空、零维、1.2 s 平衡、`phase C` 这几段（第 380–580 行），直接进二维时间循环。另加 `--resume DIR`，从 CEDES 自己的平顶存点续算，供分段跑。这时除了 `state.npz`，还要存 `controllers.npz`（各块状态、电源、`z_prev`、`v_shape`）和 `sequence.json`。

## 5. 平顶段用哪套控制

**用模式 B：DINA 的 KMC 偏滤器块加垂直块，前馈取 `volt.dat`（在平顶里恒为零），电压限幅用 `control.shape_limit: dina`。**

理由：

- 这就是 DINA 在平顶用的控制（第 0 节）。偏滤器块的 20 维输入里有 Ip 误差（`shape_input` 第 8 项）、6 个间隙误差和 11 路线圈电流误差。平顶要维持约 550 s，Ip 必须靠反馈拉住。模式 A 把线圈电流按 `scr_data` 给定，没有 Ip 反馈，伏秒消耗和 DINA 稍有不同，Ip 就会漂。
- 爬升段模式 B 的两个毛病在这里不存在。一是 `volt.dat` 前馈和 CEDES 的 ℓi 不匹配：平顶前馈为零。二是 1.2 s 的初值离 DINA 太远：现在初值就是 DINA 的。
- 当初加 `clip500` 是因为爬升段反馈乘匝数后到几十 kV、会把前馈反过来。平顶从 DINA 状态起步、误差小，按 DINA 的 `Vcspf_up` 限幅和 `2 Vcspf_up / Tu` 限速才是一致的做法。

具体设置（新配置 `configs/iter_15MA_40ka_flattop.yaml`，以 `iter_15MA_40ka_kmc.yaml` 为底）：

| 键 | 值 |
| --- | --- |
| `scenario.control` | `voltage` |
| `control.shape_limit` | `dina` |
| `scenario.t_end_s` | 660 |
| `scenario.stop_on` | `termination`（新键：`Sequence` 一进 `termination` 就停，不跑下降段） |
| `time.schedule.ramp_ms`、`flat_ms` | 第一段 8 ms；第二段 50 ms（见第 6 节） |
| `time.snapshot_every_ms` | 10000（平顶存点，供 `--resume`） |
| `vs_pid` | 只在 `contr_vert_vs3_3.flat` 缺失时才用，保持现值 |
| `solver.lam_tol`、`outer_accept` | 0.5、0.08，不动 |
| `transport` | 沿用现有 ITER 配置：程序化密度、Te/Ti 演化、`bgb` / `coppi_tang`、Sauter 电阻率和自举、Kadomtsev 锯齿 |

垂直失稳判停（现在只在 phase C 里检查，`iter_discharge.py:782`）改为整个平顶都检查：\(|Z_A - 0.124| > 0.30\) m 就停，判为破裂。

模式 A 只做诊断（第 6 节 F1-A），不作验收：线圈电流取 \(I_\mathrm{scr}(t) + [I_\mathrm{DINA}(t_h) - I_\mathrm{scr}(t_h)]\)，交接时刻连续，Ip 不受控。它用来把"交接本身有没有跳"和"闭环有没有问题"分开。

## 6. 运行顺序

| 步 | 内容 | 过了才往下 |
| --- | --- | --- |
| F0 | DINA 跑到 3.5 s，再跑到 \(t_h\)，存 3.2 节全部量 | DINA 无失败；\(t_h\) 的 Ip 与 15 MA 之差上报（超过 5% 时标出来，但仍以 DINA 值为初值） |
| F1 | 单位、符号、被动段映射（4.1 节）；静态平衡和交接门槛（7.1 节） | 7.1 节全部门槛 |
| F1-A | 模式 A 从 \(t_h\) 跑到 \(t_h + 5\) s，8 ms 步长 | 只报告：每步 \(|\Delta I_p|/I_p\)、Z_A、Rin、Rout |
| F2 | 模式 B 从 \(t_h\) 跑到 90 s，8 ms 步长。这一段包含加热台阶、L–H 和密度开始上升 | 7.2 节，按 75–90 s 判 |
| F3 | 从 F2 的 90 s 存点 `--resume`，50 ms 步长，跑到 \(t_\mathrm{EOF}\) | 7.2 节全部 |

如果 F3 在 50 ms 下出现垂直问题（单步 \(|\Delta Z_A| > 1\) cm），从最近的存点用 20 ms 重跑。这只是换步长，不改任何门槛，报告里写明。

墙钟按 `iter-15ma-ramp-te/结果.md` 的每步约 2.3 s 估：F2 约 1900 步，1.2 h 左右；F3 约 1.06 万步，7 h 左右。

## 7. 验收

### 7.1 交接门槛（F1，CEDES 静态平衡对 DINA 在 \(t_h\)）

| 量 | 门槛 |
| --- | --- |
| 外部磁通（Green × 导体电流）对 DINA `psi − pspl` | 相对误差 ≤ 10⁻³ |
| 静态解 | 收敛，有磁轴，`n_static_solves = 1` |
| λ | \(|\lambda - 1| \le 0.05\) |
| Ip | \(|\Delta I_p|/I_p \le 0.5\%\) |
| 磁轴 R、Z | 各 ≤ 2 cm |
| Rin、Rout（中平面） | 各 ≤ 2 cm |
| κ | ≤ 0.03 |
| ℓi(3)、βp | 各 ≤ 0.03 |
| 位形 | 两边都是偏滤器位形，X 点位置差 ≤ 3 cm |
| −DINA 线圈电流对 `scr_data`(74.978 s) | 每路上报；超过 5% 的标出来 |

### 7.2 平顶验收（F2 + F3）

| 项 | 门槛 |
| --- | --- |
| **Ip 平均误差** | \(\bar\epsilon = \frac{1}{t_\mathrm{EOF}-t_h}\int_{t_h}^{t_\mathrm{EOF}} \frac{|I_p - 15\,\mathrm{MA}|}{15\,\mathrm{MA}}\,dt < 5\%\)，按时间加权（步长不等）。同时上报最大误差、75–90 s 段的平均误差 |
| **不破裂** | 同时满足：失败步 0（三级重试后仍失败才算）；\(|Z_A - 0.124| \le 0.30\) m；`first_current_quench`（`step.py:190`，2 ms 内掉 30%）没有触发；任何时刻 \(I_p \ge 10.5\) MA（15 MA 的 70%）；始终是偏滤器位形 |
| **跑到平顶结束** | 到 \(t_\mathrm{EOF}\)：`Sequence` 进 `termination`，或者到 660 s。实际 \(t_\mathrm{EOF}\) 和 CS1 轨迹要和参考约 621 s 对照上报，这一项只报告 |
| 交接连续 | 交接后前 1 s 每步 \(|\Delta I_p|/I_p \le 0.5\%\)，\(|\Delta Z_A| \le 1\) cm |
| 约束 | 全程 `lam_tol = 0.5`、`outer_accept = 0.08`；没有 `dens_ext` / `ener_ext` / `ajb_ext` / IMAS |
| 上报（不作门槛） | L–H 时刻；115–120 s 平均的 \(W_\mathrm{th}\)、\(P_\mathrm{fus}\)、βN、ℓi(3)、q95、Zeff；各路电压饱和时间占比；无扰切换的残差；半步重试次数；墙钟 |

### 7.3 回归

- 不带 `--from-dina`、`--resume` 时，`iter_discharge` 与 `7e26490` 逐位相同（模式 A 跑到 1.21 s 比较）。
- EXL-50U 14795 在 801 ms 的一步逐位不变；现有测试全部通过。
- 新单元测试 `tests/test_iter_flattop_handoff.py`，不需要场景文件：
  1. 用合成交接目录：符号翻转、单位倍数、被动段映射都对。
  2. `bumpless_state`：随机稳定的 (A, B, C, D) 上，\(C x + D u_0\) 等于 \(y^*\)，误差 10⁻⁸。
  3. `Sequence` 从交接恢复后，`limiter_weight(t_h) = 0`，第一步不重新锁存。
  4. `--resume` 存进去、读出来，`State`、控制器状态、`Sequence` 逐位相同。

图（SVG，字号够大）：`ip`、`zaxis`、`rmin`、`rmax`、`kappa`、`li3`、`te`、`ne`、`i_cs1`，横轴 70 s 到 \(t_\mathrm{EOF}\)。叠画 DINA 70–\(t_h\) 的历史、`scr_data`、`g3`、`g6`、`elong_ref` 和 0.124 m。

## 8. 改哪些文件

| 文件 | 改什么 |
| --- | --- |
| `tools/dina_flattop_dump.py`（新） | DINA 驱动和存点（第 3 节）；导入 DINA 的 Python 模块，不拷文件 |
| `cedes/io/adapters/dina_handoff.py`（新） | 读交接目录，换成 SI 和 CEDES 符号；复用 `dina_equil.load_equil_txt` |
| `data/iter/calibration/units.json`（新） | ITER 的 DINA 单位倍数，附求法说明 |
| `cedes/startup/flattop_start.py`（新） | 4.2 节第 1–9 步：静态平衡、`State`、`Sequence`、控制器初值 |
| `cedes/control/kmc.py` | `bumpless_state` |
| `cedes/iter_discharge.py` | `--from-dina`、`--resume`；`scenario.stop_on`；整个平顶都判垂直失稳；`snapshot_every_ms` 存点（连同 `controllers.npz`、`sequence.json`）；`run_summary` 加 Ip 平均误差、\(t_\mathrm{EOF}\)、破裂判据各项 |
| `configs/iter_15MA_40ka_flattop.yaml`（新） | 第 5 节的表 |
| `tests/test_iter_flattop_handoff.py`（新） | 7.3 节 |

不动：`cedes/coupling/step.py` 的接受门、`jstate.py`、`jstep.py`、KMC 矩阵文件、EXL-50U 配置、爬升段的 `ramp_model: dina` 路径。

## 9. 不做

- 不做爬升段（0–74.978 s 由 DINA 算），不做下降段（到 `termination` 就停）。
- 不放宽 `lam_tol`、`outer_accept`；不加 `dens_ext`、`ener_ext`、`ajb_ext`；不接 IMAS。
- 交接时只解一次静态平衡，不加阶梯和备用种子。不调 γ、α 去凑 ℓi 或位置。
- 不给 `volt.dat` 加补偿，也不在平顶加任何前馈。
- 不动 KMC 矩阵和 `z_ref = 0.124` m。
- 不改 nkuai 上的 DINA 检出。

## 10. 风险、没读到的文件、未核对

| 项 | 说明 / 对策 |
| --- | --- |
| DINA 自己能否跑到 74.978 s | 本仓库只有 `--steps 4000`（8 s）的用法示例，没有 15MA_40ka 跑到 75 s 的输出。F0 是阻塞项：DINA 跑不到，就停在这里报告 |
| `libdina.so`、`kmc.a` 在 nkuai 上的版本 | 本检出没有 `kmc.a`。DWork 字段只在长度对得上时才解析 |
| 偏滤器块 32 态（DINA）对 50 态（CEDES） | 状态不能对拷，用无扰切换；残差大就零状态起步，报告里写明 |
| 50 ms 步长下垂直控制 | 垂直块按 2 ms 子步、输入保持一整步。出问题就换 20 ms（第 6 节） |
| L–H 和 53 MW 加热在交接后 1–1.1 s 发生 | 放在 8 ms 的 F2 段里；先看这一段 |
| 没读到 | nkuai 上的 `/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka/dat/*`。CEDES 读的是这个 `dat/` 子目录（`dina_scenario.py:182–248`）：`scr_data.dat`、`volt.dat`、`control_data2.dat`、`tt_kavin2.dat`、`turn.dat`、`pfres.dat`、`emo.dat`、`n_d.dat`、`dens.dat`、`init.dat`。本方案用的是本机 `ref_simulator` 里的同名场景：`volt.dat`、`scr_data.dat`、`control_init_1.dat`（拼合版）、`codeparam_*.xml`、`dina_data.dat`。两边数值是否一致没有核对 |
| 没读到 | DINA 任何运行输出（`python/runs/` 不在本检出里）；`imas/co-simulation/Controllers/*.flat` 只看了文件名，没有逐个核对维数 |
| 未核对 | `kmc_2madiv`、`kmc_pfpo1_1a/1b` 的前馈门和下降段条件是否与 `kmc/t15_2.c` 相同；`Scenario_1a/1b` 的 `dt_term.dat`（100 s）在控制器里起什么作用 |
| 未核对 | DINA `get_profiles_1d` 的 `rho = a(i)` 具体是哪种归一化半径，以及 Te、ne 的单位；F1 里用 g-eqdsk 和 `n_d.dat` 定 |
