---
cursor:
  subagentId: "bc-7bbbe5be-70a0-5ff6-b433-1fa9cd739118"
---

# DINA 15MA_40ka 示例：下一版方案（符号定为方案 C，查 Ip 偏高 12% 的来源）

目标不变：DINA 独立程序从 0 s 一次跑到 5.0 s，2.1–5.0 s 各检查点 Ip 和场景差不超过 10%，正常退出。CEDES 平顶不做。不改代码、不开 PR、不改 Fortran 源文件，开关只放在运行目录的包装脚本里。单次测试从 0 s 起跑，`timeout 1200`。10% 验收不放宽。

上一版方案：`docs/cedes-iter-dina-run-plan.md`。这次结果：分支 `cursor/iter-dina-example-a45c` 提交 `c89c289` 的 `docs/iter-dina-example-run/结果.md`。

## 一、结论

1. **符号就定为方案 C（`KMCController.TPL_DIR = +1`，`KMC_IP_SIGN = 1`），不再试别的符号组合。** IMAS 工作流生成 `scr_data.dat`、`volt.dat` 时，Ip、线圈电流、电压参考都乘过 `tpl_dir`（`imas/iwrap/kmc/contr_params_imas.f90` 第 220–260 行）；`dina_contr.f90` 又把测量的 Ip、线圈电流乘同一个 `tpl_dir` 送进去，输出电压再乘回来。也就是说，KMC 内部要求测量和参考在同一个参考系，参考系由 `scr_data.dat` 定：Ip 为正，CS 初始电流为正（约 +22 MA·匝）。三档里只有 C 同时满足 Ip、线圈电流、电压三路同号：C 的 Ip 为正，1.0–2.0 s 的 11 路线圈电流和 `scr_data` 同号、中位误差约 1%。方案 B 只翻了 Ip，线圈和电压还在反的参考系里，属于混合参考系，所以比 C 更差。
2. **上一轮列的“还剩三处差别”大多不起作用，不必再试。** 查 `src/controllers/kmc/t15_2.c`，KMC 只读这些输入：`In1[0]` 电流中心 Z、`In1[2]` 拉长比、`In1[3]` Ip、`In1[5]` xleft、`In1[6]` xright、`In1[8]` 时间，以及 `In2[0,1,3,4]` 四个间隙和 `In2[6..20]` 线圈电流（`t15_2.c` 第 248–305、462–467、1551、1595 行）。
   - 第 2 槽 zmag、第 5 槽 klim、第 8 槽 rsep、第 10 槽 zsep 都不读，强制置 0 没有效果。
   - 间隙：IMAS 和独立程序都来自 DINA 同一个 `get_gaps` 输出（IMAS 经 `boundary_separatrix%gap(24+i)` 原样转送）。KMC 只用第 1、2、4、5 个间隙；第 3、6 个位置换成 xright、xleft，乘 100 变成厘米，对应参考 `g3`、`g6`。“IMAS 按 1,2,2,3,4,4 取间隙”这一说法和代码对不上。
   - xleft/xright：IMAS 用几何轴 R ∓ 小半径，等于边界最左、最右点，和 DINA 的 `xleft_xx`、`xright_xx` 是同一个量。
   - 真正还可能不一致的只有两处：CS1 合并电路的量级（IMAS 只取 CS1L 单线圈电流 × 554 匝，`pf(ncirc(i)) = …` 是覆盖不是累加；独立程序送的是合并电路的 A·匝），以及 VS3（IMAS 取 −I(VS3L) × 4 匝，输出电压 ±0.5 分给上下两个线圈；独立程序的 `control_init_1.dat` 里 VS3 匝数写的是 1）。VS3 在 3.502 s 才接入，只影响第 3 步。
3. **所以 C 的 +12% 只剩三种来源，先离线判断，再上机。** 来源一，CS1（或别的电路）送进 KMC 的电流量级不对，比如合并电路多算了一倍。来源二，`dina_data.dat`、`control_init_1.dat` 用的是独立程序那份，不是官方示例的输入（`gaps_r/z`、`gain_puff`、`gam`、`bohm_gbohm`、`q_swth`、`pcchp_end`、VS3 匝数等都可能不同）。来源三，被控对象本身不同：独立程序里为 EXL-50U 改过的 Phase B/C 0D 模型让等离子体更热、电阻更小，同样的前馈电压把 Ip 推得过高。前两种能在包装和输入层修，第三种要改 Fortran，不在本方案内。
4. **判断的关键是 C 的偏差从什么时候开始。** 2.1 s 时已是 +12.4%，而限制器形状反馈 2.0 s 才开始接入，2.3 s 才全权重。偏差在 2.0 s 前就超过 10%，和形状控制无关，是 Ip 环或被控对象的问题；2.0 s 前不到 10%、之后才拉开，就要看 xright 比 `g3` 大 0.3–0.4 m 时形状控制是否占满了 CS 电压。
5. 只有找到具体、能从 IMAS 外壳或官方输入推出来的不一致，才改开关。每个改动只能是 ±1、0.5、匝数这类有出处的系数，或者换成官方文件，不调增益、不调限幅。

## 二、要加的包装开关（只在运行目录的 `run_example.py`）

在上一轮包装的基础上加三个环境变量，默认值都等于“不改”：

| 变量 | 作用 | 默认 |
| --- | --- | --- |
| `KMC_IO_LOG` | 每个控制步把送进 KMC 的 `input_1[0..14]`、`input_2[0..20]` 和返回的 `output_2[0..37]`，连同 `time_ms` 写一行。截取方式：包一层 `lib.kmc_step_standalone`，或在 `get_voltages` 之后读 `self._last_output2`，输入按 `controller.py` 第 639–694 行的规则在包装里重算 | 不写 |
| `KMC_PF_SCALE` | 12 个逗号分隔系数，只乘在送进 KMC 的 `state["pf_currents_A"]` 副本上，返回给驱动的 state 不变 | 全 1 |
| `KMC_VMULT` | 12 个系数，覆盖 `KMCController.VMULT`（输出电压逐路系数） | 全 1 |

`KMC_TPL_DIR=+1` 固定，`KMC_IP_SIGN=1` 固定，`v_max=0` 不变。日志每步约 75 个数，到 5 s 约 3200 行，开销可忽略。

## 三、步骤

### 第 0 步：离线核对（nkuai，不跑 DINA）

数据在 `/home/nkuai/data/workarea/dina-flattop-handoff/runs/example/scheme_{a,c}/out/` 和 `kmc_voltages.dat`。

1. **偏差从哪里开始**：画 C 和 A 的 Ip / `scr_data` 插值 − 1，时间 0–3.4 s。记下 C 第一次超过 +5%、+10% 的时刻，以及 A、C 两条 Ip 第一次差出 1% 的时刻。
2. **CS 电压在 2.0 s 前是否已经贴限幅**：C 的 CS1、CS2U、CS2L 在 0.5–2.0 s 的电压和 ±7.58 V/匝（CS1 是 4200 V ÷ 554）对比。Ip 已经高于场景、CS 仍朝推高 Ip 的方向，说明 Ip 反馈或量级不对；CS 已朝压低 Ip 的方向、但幅度不够，说明被控对象比官方的“更容易推”。
3. **C 和 A 的 Te0**：1.2–2.1 s 两档的磁轴 Te 比一比。C 明显更热，和 Ip 偏高互为因果，要靠第 1 步的 IO 日志拆开。
4. **输入文件对比**：
   - `dina_data.dat`：独立程序那份和官方 `DINA-IMAS-iter@d68cd63` 的 15MA_40ka 那份（`dat/` 下或 `codeparam_dina.xml`）逐项对比。重点看 `gaps_r`、`gaps_z`（官方 422.3 556.5 828.06 750.95 533.15 405.99 / −379.2 −440.4 46.65 299.71 458.04 77.77）、`p`、`T_e`、`T_i`、`gam`、`gain_puff`、`bohm_gbohm`、`q_swth`、`pcchp_end`，并核对 `dina_standalone_init.f` 读进去之后有没有覆盖。
   - `control_init_1.dat`：标量行（`tcont2` 到 `rms_noise`、电压限幅、`c_cur_max`）和官方 `codeparam_kmc.xml`、`contr_params_imas.f90` 写死的两行对比。`elong_ref`、`g1`–`g6` 的时间表官方来自 pulse_schedule IDS；有 IMAS 跑出的 `control_init_1.dat` 就逐行对，没有就只对标量。已知一处不同：VS3 匝数这里是 1，IMAS 是 4。
   - 把差异列表写进运行目录 `inputs_diff.md`。官方格式和独立程序读法不兼容的项，只记录，不硬塞。
5. **CS1 合并电路的匝数**：在 `tokamak_config.dat` 和 Green 函数里查 CS1U+CS1L 合并成一个电路时按 554 匝还是 1108 匝算。对应的 IMAS 量是单线圈电流 × 554。

### 第 1 步：IO 审计短跑（C，0→2.2 s，约 2.5 分钟）

```bash
KMC_TPL_DIR=1 KMC_IP_SIGN=1 DINA_TT_DW=0 KMC_IO_LOG=$d/kmc_io.txt UNTIL_MS=2200 \
  bash run_dina_example.sh c_io
```

用日志逐项核对：

| 检查 | 期望（IMAS 参考系） | 不符时的唯一允许修法 |
| --- | --- | --- |
| t≈0 的 `In2[6..16]` ÷ 1e6 和 `scr_data` 第 3–13 列 | 同号，比值在 0.98–1.02 | 比值约 2 或 0.5：`KMC_PF_SCALE` 对该路取 0.5 或 2；反号的单路取 −1 |
| `In1[3]` × 1e-6 | 正，等于 `scr_data` 第 2 列附近 | 不应出现，出现就停 |
| 1.0–2.0 s 的 `In2[0,1,3,4]`（m）× 100 和 `g1,g2,g4,g5` | 同量级（厘米），符号一致 | 只记录，2 s 前权重为 0 |
| `In1[6]` × 100 和 `g3` = 773.5 cm | 2 s 前差多少 | 只记录 |
| 0–0.1 s 的 `output_2[0..10]` 和 `volt.dat` 第一行 | 同号，量级相近 | 反号或差 2 倍：`KMC_VMULT` 取 −1 或 0.5/2 |

再从日志算 0–2.2 s 每一步 KMC 输出中 CS 各路有没有贴限幅，与第 0 步第 2 条合起来判断偏差来源。

### 第 2 步：3.4 s 对照（并行，每个约 260 s，同时不超过 3 个进程，`OMP_NUM_THREADS=1`）

| 档 | 设置 | 什么时候跑 |
| --- | --- | --- |
| C0 | 方案 C 原样 + `KMC_IO_LOG` | 必跑；顺带和上一轮 `scheme_c/out/history.csv` 逐行 `cmp`，确认可复现 |
| C1 | C0 + 第 1 步找到的 `KMC_PF_SCALE` / `KMC_VMULT` | 第 1 步有不符项才跑 |
| C2 | C0 + 第 0 步确认可替换的官方输入（`dina_data.dat` 中的 gaps、输运系数；`control_init_1.dat` 中的标量、VS3 匝数） | 第 0 步有差异且格式兼容才跑 |
| C3 | C1 + C2 | C1、C2 都有内容才跑 |

判通过：2.1、2.5、3.0、3.4 s 的 Ip 和场景（0.887、1.100、1.350、1.550 MA）都差不超过 10%；1.0–2.0 s 线圈电流仍与 `scr_data` 同号、中位误差不超过 5%；退出码 0。另外记下 2 s 后 CS 贴限幅的最长连续时间和 xright − `g3`，作为第 3 步验收第 6 条的预判。

多档通过时选 Ip 最大偏差最小的一档。没有一档通过就停在这里，不进第 3 步。

### 停下时要报什么

第 1 步 IO 全部对上、第 0 步输入也已对齐、C0–C3 仍超 10%，说明问题在被控对象（独立程序为 EXL-50U 改过的 Phase B/C 模型），包装层已经没有可改的东西。这时停下，报回：偏差起始时刻、2 s 前 CS 是否贴限幅、C 和 A 的 Te0 对比、IO 日志核对表、输入差异表。下一轮要做的是逐项对照 `break_new.f`、`n_matlab_kav.f`、`dina_standalone_init.f` 和 ITER 原版的差异，是改 Fortran 的一轮，需要另行决定。

### 第 3 步：5.0 s（并行两档，每个约 450 s）

| 档 | 设置 | `UNTIL_MS` |
| --- | --- | --- |
| 主跑 | 第 2 步胜出设置 + `DINA_TT_DW=1e10` + `KMC_IO_LOG` | 5000 |
| 对照 | 同上但 `DINA_TT_DW=0` | 4200 |

- 3.502 s VS3 接入后，用 IO 日志看 `In2[17]`（第 12 路）和 `output_2[11]`：量级与 IMAS 的 −I(VS3L) × 4、输出 ±0.5 分配是否一致。不一致且磁轴 |Z| 出现漂移时，按 IMAS 外壳的系数改 `KMC_PF_SCALE[11]`、`KMC_VMULT[11]`，重跑一次主跑。这是本步唯一允许的重跑理由。
- 主跑段错误：`gdb -batch -ex run -ex bt --args python run_example.py …` 抓一次栈，报函数名和崩溃前 20 步的 Te0、ne、Ip、Z，不改 Fortran，停。
- 对照档用来确认 `tt_dw = 0` 是 3.5 s 后密度下压、Te 失稳的原因。对照档如果也稳，说明上一轮段错误主要是 Ip 太低引起的，记录即可，主跑仍用 `1e10`。

### 第 4 步：复现（约 450 s）

第 3 步主跑原样重跑，`history.csv` 逐位 `cmp`。

## 四、验收（全部满足才算跑通，不放宽）

1. 空目录（无 `equil.txt`）从 0 s 起跑，一个进程到 5.0 s，退出码 0，`status.json` 的 `failed` 为空，日志无 Fortran `STOP`。
2. 进了 Phase D：3.5 s 后至少 750 步；3.502 s 起 VS3 接入。
3. Ip 在 2.1、2.5、3.0、3.5、4.0、5.0 s 与 `scr_data.dat` 插值（0.887、1.100、1.350、1.600、1.713、1.938 MA）差都不超过 10%；3.5 s 后没有单步下降超过 30%。
4. 3.4–5.0 s 磁轴 Te 在 0.1–10 keV，相邻步之比不超过 2；`ne_1e19` 为正，3.5 s 后不低于 3.4 s 的一半。
5. 磁轴 R 在 5.5–6.6 m，|Z| 小于 0.3 m 且不单调漂移；xleft、xright 在第一壁以内。
6. CS 各路电压没有连续 0.5 s 以上贴限幅。
7. 同一库（sha1 `fde27f57…`）、同一设置重跑，`history.csv` 逐位相同。

第 6 条上一轮 C 已经不满足（CS1 连续贴限幅 1.35 s）。只要 Ip 关能过，这一条也要同时过；Ip 过了但这一条不过，同样按没跑通报。

## 五、时间预算

| 步 | 进程数 | 单次墙钟 |
| --- | --- | --- |
| 0 离线 | 0 | — |
| 1 IO 审计 2.2 s | 1 | 约 150 s |
| 2 对照 3.4 s | 最多 3（C3 依赖 C1/C2，可同批） | 约 260 s |
| 3 5.0 s 主跑 + 4.2 s 对照 | 2 | 约 450 s / 300 s |
| 4 复现 | 1 | 约 450 s |

都远低于 1200 s。每次都从 0 s 起跑，不续算，不存检查点，不开 `--debug`；各档用独立工作目录。

## 六、留档

库 sha1、四个 dat 的 md5、`inputs_diff.md`、包装脚本和全部环境变量取值、每档的 `history.csv`、`kmc_voltages.dat`、`kmc_io.txt`。图沿用上一轮的七张，加两张：C 各档 Ip 偏差随时间（0–5 s，标出 ±10% 和 `tcont2`、3.5 s），以及 CS1/CS2L 电压与限幅。

## 七、不做的事

不试新的符号组合；不调 KMC 增益、限幅、`tcont2`；不放宽 GS 收敛、熄灭判据；不夹紧 Te/ne；不拦截段错误后续跑；不改 Fortran；不改 `dina_flattop_dump.py`；不改 `tay_c = 2 ms` 步长钳制（官方 `tau_sim = 10 ms`，留到 12 s 那一关再议）。
