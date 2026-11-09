---
cursor:
  subagentId: "bc-9e463644-6a57-5f91-9def-8e0d98abc49d"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二份方案（真空门槛重写 + 击穿到 4.0 s）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `04ed461`（第一片停在真空段）。下文 CEDES 行号都指 `04ed461`。上一份方案是 `docs/cedes-iter-py-75ma-ohmic-plan.md`（`205b068`），本文只替换它的 V2，其余门槛、约束、后续切片照旧。

上游只读：`iterorganization/DINA-IMAS` `release/3.4@91f28d3`，场景 `machines/iter/7.5MA_30ka_ohmic`。文件哈希已核对：`volt.dat` `42925b09ebf0b963`，`scr_data.dat` `7bbdceb660b7d038`，`pfres.dat` `1de29e5591b0b984`，和 §1.6 一致。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不调用 libdina。不拟合电导，不加 ECCD，不开粒子方程。不把线圈电流设成 `scr_data`，不靠饱和电压钉电流，VS3 不除以 4。不调增益，不放宽门槛。不合并，不开 PR。单次测试墙钟 ≤ 20 分钟。

## 0. 结论

**PF2 顶限幅是场景文件自己的指令，不是 CEDES 的 bug。按原样写的 V2（0–1.1 s 每路连续顶限幅 ≤ 50 ms）在任何忠实于 DINA 的实现里都过不了。**PF2 的前馈本身从 4 ms 到 1149 ms 就在限幅上，所以它的下限约是 1080 ms。V2 换成下面 §3 的五条检查。它们查的是原 V2 想抓的那几类 bug：电流离开 `scr_data`、反馈叠加方式错、匝数或列错位、时间单位错、符号错。门槛数没有放宽，50 ms 原样保留，只是改成只统计文件解释不了的那部分顶限幅。

## 1. 证据

### 1.1 `volt.dat` 自己就在限幅上

`volt.dat` 第 0 列是毫秒，第 1–11 列依次是 CS3U、CS2U、CS1、CS2L、CS3L、PF1、PF2、PF3、PF4、PF5、PF6 的每匝电压。下面这些节点值正好等于该线圈的 `Vmax/N`（`control_data.dat` × `turn.dat`）：

| 线圈 | 文件值（V/匝） | Vmax/N | 落在限幅上的节点（ms） |
| --- | --- | --- | --- |
| PF2 | −27.34375 | 3150/115.2 = 27.34375 | 4、168、331、495、659、822、986、1149（全部 8 个） |
| CS3U | +3.790614 | 2100/554 | 168、331（4 ms 为 0.99997） |
| CS2L | −3.790614 | 2100/554 | 986、1149 |
| CS3L | −3.790614 | 2100/554 | 986 |
| PF3 | −16.94459 | 3150/185.9 | 822、986、1149 |
| PF4 | −18.54032 | 3150/169.9 | 659、822、986、1149 |
| PF5 | −14.52952 | 3150/216.8 | 659、822、986、1149 |
| PF6 | −4.571180 | 2100/459.4 | 659、822、986、1149 |

CS1（最大 0.832·Vmax）和 PF1（0.995）不在限幅上。每一列只碰到**它自己那路**的 Vmax/N，从不超过。列或匝数错位一格，就会有某路超过 Vmax。比如 PF2 那列乘 PF3 的 185.9 匝是 5083 V，大于 3150 V。所以列序和匝数是对的。

来历：`volt.dat` 是 DINA 自己的输出。`green_br_N.f:240-262` 的 `wr_volt` 写 `'time [sec], Volts [V]'` 表头，逐步写入 `pf_volts`，也就是上一次运行**实际加上去的**每匝电压。那次运行本身就是饱和的，所以记下来的波形自带限幅。15MA 的 `volt.dat` 也一样：PF2 在 4 ms 是 −27.33751，168–986 ms 是 −27.34375。这就是 15MA 基线同样连续顶限幅 1080 ms 的原因。

### 1.2 只用文件前馈就能复现实测顶限幅

按 2 ms 步长对 `volt.dat` 线性插值，再乘 N，统计 0–1.1 s 内 |N·v| ≥ 0.999·Vmax 的最长连续段。和 `说明.md` 里的实测值对比：

| 线圈 | 只看文件（ms） | CEDES 实测（ms） |
| --- | --- | --- |
| PF2 | 1098 | 1080 |
| PF3 | 282 | 288 |
| PF4 | 442 | 444 |
| PF5 | 444 | 444 |
| PF6 | 444 | 170 |
| CS2L | 116 | 118 |
| CS3U | 330 | 128 |
| CS2U | 2 | 6 |
| CS3L | 2 | 2 |
| CS1、PF1 | 0 | 0 |

PF2 少的 18 ms 是 `_slew` 从 0 爬到 Vmax 用掉的 Tu/2 = 20 ms。PF6、CS3U 实测更短，是反馈把电压从限幅上拉了回来。比文件多出来的最多只有 6 ms（PF3）。实测的顶限幅几乎全部由文件解释。

### 1.3 上游电压通路和 CEDES 一致

读的是 `src/controllers/kmc/t15_2.c`，也就是 ohmic 用的 KMC：

- **时间**：`Times = 1e-3·In1[8]`（`t15_2.c:248`），单位是秒。`volt.dat` 的断点是 `u01 = 1e-3·volt[:,0]`（`t15_2.c:3314`），也换成秒。查表方式是 `Linear_Endpoint`（`t15_2.c:3411-3420`），端点外取端点值。`read_volt_wrapper.c` 不做单位换算。CEDES `voltage_per_turn` 用 `t_s·1e3` 对毫秒断点插值（`dina_scenario.py:128-130`），两者等价。
- **叠加**：`Sum3 = Divide4_i + Divide5_k + Divide14 + Divide7`（`t15_2.c:3549-3552`）。其中 `Divide4_i = u_f·Saturation_k` 是电流、Lim、Div 反馈（`t15_2.c:2721`）。`Divide7 = volt·(1 − LogicalOperator_l)` 是前馈（`t15_2.c:3537-3548`）。`LogicalOperator_l` 是终止段锁存（`t15_2.c:2652`），爬升段为 0，`Saturation_k = 1`。**上游也是“反馈 + 文件前馈”，没有在饱和时扣掉前馈。**CEDES `kmc.py:178-179` 的 `cmd = fb + volt` 和它一样。
- **匝数和限幅**：`Divide4_b = ntur·Divide6_l`（`t15_2.c:3951`），即先乘匝数，再进电源块的斜率限制和限幅。`ntur` 由 `read_tt_kavin2` 从 `turn.dat` 读（`read_tt_kavin2_wrapper.c`），PF2 是 115.2。Vmax 来自 `control_data.dat`。CEDES `kmc.py:180-182` 的顺序也是电流软限 → 乘 N → `_slew`（斜率 2Vmax/Tu，再限幅）。
- **`pfres_hold`**：`pfres.dat` 在 0 s 和 3.000 s 两行完全相同，PF2–PF5 的电阻都是 0。0–1.1 s 里不管是保持还是插值，结果都一样，所以和这次顶限幅无关。
- **Bt**：不进真空电压通路。

### 1.4 文件不能证明的：符号

文件能证明列序、匝数和时间单位，但不能证明 CEDES 电路方程里电压的符号对不对。V1 过了（1.1 s 最大偏差 0.0073 MA·匝），说明符号多半对。但如果符号反了，反馈也可能补回来，只是那样顶限幅会落在相反一侧。所以 §3 加两条：反向顶限幅计数（V2b），以及开环复现（V2d）。

### 1.5 R11 不受影响

2.2–4.0 s 里文件前馈的 max |N·v|/Vmax 是 0.963（PF4），没有一路落在限幅上。所以 R11（2.2–4.0 s 主电源连续顶限幅 ≤ 50 ms）照原样保留，有意义。1.1–2.2 s 里文件又有 CS2L、PF2–PF6 到 1.0，这一段原方案没有限幅门槛，本文只加报告项（§4.3）。

## 2. 要写的代码（只加记录和检查，不改控制律）

### 2.1 `cedes/dina/kmc.py`，`KMC.step`

在 `kmc.py:178-195` 里加几个只写不读的属性，不改任何算式：

- `self.last_ff = volt.copy()`（每匝，V）
- `self.last_fb = fb.copy()`（每匝，V，进 `_current_limit` 之前）
- `self.last_terminal = terminal.copy()`（端电压，V，`_slew` 之后）
- `self.ff_rail = np.abs(volt * self.turns) >= self.vmax * 0.999`

`__init__` 里把这四个初始化成 11 维零（`ff_rail` 是 False）。

### 2.2 `cedes/dina/a_dina.py`

- `drive`（`a_dina.py:445-462`）：把 `kmc.last_ff`、`last_fb`、`last_terminal`、`ff_rail`、`I[:11]` 放进 `z_state`。
- `_row`（`a_dina.py:212-272`）：在 `E_loop` **之后**追加 55 列，k = 0…10：`I_c{k}`（A·匝）、`Vff_{k}` = N·ff（V）、`Vfb_{k}` = N·fb（V）、`Vterm_{k}`（V）、`ffrail_{k}`（0/1）。老列不改名、不改顺序。

### 2.3 新工具 `tools/vacuum_rail_audit.py`

函数 `audit(history_csv, scenario, t0=0.0, t1=1.1) -> dict`，命令行打印表格，并写出 `<run>/vacuum_audit.json`。对每一路 k 算：

- `raw_rail_ms`：原 V2 的值，即 `rail_{k}` 的最长连续段（只报告）。
- `ff_rail_ms`：`ffrail_{k}` 的最长连续段（只报告）。
- `excess_rail_ms`：V2a 用，定义见 §3。
- `wrong_side_steps`：V2b 用。
- `max_track_err`：V2c 用，取 max_t |`I_c{k}` − `scr_data`_k(t)|。`scr_data` 用 `sc.coils_Aturns(t)`，和 `I_c` 同一时刻比。

步长取 history 相邻 `t_s` 之差。`history_dt` 必须是 0（每步一行），否则直接抛错。

### 2.4 新工具 `tools/vacuum_open_loop.py`

函数 `open_loop(scenario, machine, t_end=1.1, dt=2e-3) -> dict`。只用来查单位，不进 `run`。

- 电磁模型用 `build_em(machine, sc.turns, ...)`，缓存与 `run` 相同。初值 `I[:11] = sc.coils_Aturns(0)`，真空室为 0。
- 每步 `V[:11] = sc.voltage_per_turn(t + dt)[:11]`，`V[11:] = 0`。不加反馈，不做斜率限制。先断言 |N·v| ≤ Vmax·(1 + 1e-5)。
- 用 `I = step_conductors(em.M, _resistances(em, sc, t + dt), I, V, dt)` 推进，和 `a_dina.py:482-492` 完全同一条路，只是电压换成纯文件值。
- 输出每路 `dI_open = I(1.1) − I(0)`、`dI_scr = scr(1.1) − scr(0)` 和二者之比，写到 `<out>/open_loop.json`。

### 2.5 新测试 `tests/dina/test_vacuum_voltage_path.py`

没有 `DINA_ROOT` 就 skip。V2e 由前三项组成：

1. **时间单位**（ohmic 场景）：`voltage_per_turn(0.004)[6] == -27.34375`；`voltage_per_turn(1.313091)[6] == 7.367759`；`voltage_per_turn(0.001)` 全是 0（早于第一个 2 ms 节点，取端点值）；`voltage_per_turn(1.2)[6]` 等于 1149.455 ms 和 1313.091 ms 两节点之间的手算线性插值。相对误差都 ≤ 1e-12。
2. **列和匝数**（ohmic 和 15MA 都做）：每一路 max_rows |v_k|·N_k/Vmax_k ≤ 1 + 1e-5。ohmic 的 CS3U、CS2L、CS3L、PF2、PF3、PF4、PF5、PF6 这个最大值 ≥ 0.99999，CS1、PF1 < 0.999。反例：把 `turns` 循环移一位（`np.roll`），断言至少一路 > 1.01，证明这条测试真的能抓到错位。
3. **指令组成**：用 ohmic 场景构造 `KMC`，从 0 s 按 2 ms 走到 0.5 s，每步把 `I[:11]` 设成 `scr_data(t+dt)`（这是测试里喂给控制器的测量值，不是推进电路），其他输入全为 0。断言：
   - 每步 `last_fb` 的绝对值 ≤ 1e-6 V/匝（零误差、零初态）；
   - `last_ff == sc.voltage_per_turn(t+dt)[:11]`；
   - 从 0.024 s 起，PF2 的 `last_terminal == -3150.0`，`ff_rail[6]` 为 True；
   - 在 0.3 s 那一步给 PF2 加 +0.05 MA·匝的测量误差，断言 `last_terminal` 等于对 `N·(fb + ff)` 做 `_current_limit`、`_slew` 后的值。斜率状态用该步之前的 `v_hold` 副本，手工重放一遍来比。
4. `tests/dina/test_no_forcing.py` 加一条：grep `cedes/dina/` 里没有任何地方把 `I[:11]` 赋值成 `coils_Aturns`，`a_dina.py:379` 的 t = 0 初值除外。

## 3. 新 V2：替换原 V2，V1 不变

| 编号 | 时段 | 指标 | 要求 | 抓什么 bug |
| --- | --- | --- | --- | --- |
| V1 | 1.1 s | 每路 \|I − scr_data\| | ≤ 0.30 MA·匝（不变） | — |
| **V2a** | 0–1.1 s | 每路“超出文件的顶限幅”最长连续段 | **≤ 50 ms** | 反馈自己把电源推上限幅；反馈叠加方式错 |
| **V2b** | 0–1.1 s | 反向顶限幅步数 | **0** | 符号错（反馈和前馈对着打） |
| **V2c** | 0–1.1 s 全程 | 每路 max_t \|I − scr_data(t)\| | **≤ 0.30 MA·匝** | 电流在顶限幅期间离开 `scr_data`（V1 只看 1.1 s 一个点） |
| **V2d** | 0–1.1 s | 开环 dI_open/dI_scr，只算 \|dI_scr\| ≥ 0.5 MA·匝 的路：CS2U、CS1、CS2L、CS3L、PF1、PF2、PF6 | 每路在 **[0.5, 2.0]** | 符号（比值 < 0）、匝数（比值差 ~N 倍）、毫秒当秒（比值 ≈ 0） |
| **V2e** | — | §2.5 第 1–3 项 | 全过 | 时间单位、列序、匝数、指令组成 |

定义（每一步 j 用 KMC 被调用的时刻 t_j = t + dt）：

- `rail_j` = |Vterm_j| ≥ 0.999·Vmax，和原 V2 用的 `sat_count` 一样。
- `ffok_j` = `ffrail_j` 为真，而且 sign(Vterm_j) = sign(Vff_j)。
- `excess_j` = `rail_j` 为真，而且 `ffok_j` 为假。
- `wrong_j` = `rail_j` 为真，|Vff_j| ≥ 0.5·Vmax，而且 sign(Vterm_j) ≠ sign(Vff_j)。

说明：

- V2a 的 50 ms 和原 V2 是同一个数。唯一的变化是不再把**文件自己的限幅**算成 CEDES 的过错。原 V2 的数（`raw_rail_ms`）继续写在说明里，不删。
- V2c 比 V1 严：同一个 0.30 MA·匝，从一个时刻扩展到整段。
- V2d 的 [0.5, 2] 是按 bug 的特征定的，不是按实测定的，实现者在看到结果之前就要写进测试。三类 bug 的特征：符号错 → 比值为负；匝数错 → 差 115–554 倍；ms/s 错 → 文件被读成 0–1.1 ms，比值 ≈ 0。它不是性能门槛，**不许**为了过它调任何数。
- 按 §1.2，预期 V2a 最多 6 ms（PF3）。这只是预期，不是门槛。

## 4. 第一片：真空门槛 → 击穿 → 4.0 s

### 4.1 步骤

1. 写 §2.5 的第 1、2 项（只读文件，不跑电路），跑 `pytest tests/dina/test_vacuum_voltage_path.py -q`。不过就是读数 bug，停下来修 `dina_scenario.py`。
2. 写 §2.1、§2.2 的记录代码和 §2.5 的第 3、4 项。`pytest tests/dina -q` 全绿。
3. **回归**（加列后）：
   ```bash
   python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_v2 --checkpoint 4.0 10.40 11.20
   python tools/csv_diff.py runs/base15_a11322e/history.csv runs/s0_15_v2/history.csv --key t_s --exact
   python -m cedes.dina --end 1.12 --out runs/s1_vac_v2
   python tools/csv_diff.py runs/s1_vac/history.csv runs/s1_vac_v2/history.csv --key t_s --exact
   ```
   两边共有的列，最大绝对差必须都是 0。不是 0 就停，查是哪一条记录代码碰了状态。
4. **真空门槛**：
   ```bash
   python tools/vacuum_rail_audit.py runs/s1_vac_v2/history.csv
   python tools/vacuum_open_loop.py --out runs/s1_openloop
   ```
   按 §3 填 V1、V2a–V2e。另外对 15MA 的 `runs/s0_15_v2` 也跑一次 audit，只报告，不作门槛，用来确认两个场景的 `excess_rail_ms` 是同一个量级。
5. 真空门槛全过以后：
   ```bash
   python -m cedes.dina --end 4.0 --out runs/s1_ohmic --checkpoint 1.30 2.20 4.0
   python tools/ramp_compare.py runs/s1_ohmic/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
   python tools/vacuum_rail_audit.py runs/s1_ohmic/history.csv --t1 1.1
   ```
   用 `runs/s1_ohmic` 的 0–1.1 s 再核一遍 V1 和 V2a–c，结果必须和 `runs/s1_vac_v2` 相同。

### 4.2 击穿和 4.0 s 的门槛：原样不变

B1–B4、R1–R14 的数字和时段都照 `205b068` §4.4，一个都不改。R11 照原定义算，即原始的 `rail_{k}` 连续段，不扣文件部分，理由见 §1.5。

### 4.3 新增报告项（不作门槛）

- 每路的 `raw_rail_ms`、`ff_rail_ms`、`excess_rail_ms`，分 0–1.1、1.1–2.2、2.2–4.0 s 三段。
- 0–1.1 s 每路 ∫|Vfb| dt / ∫|Vff| dt，即反馈占比。
- 开环每路 dI_open、dI_scr 和比值，11 路都写。
- §4.4 原有的报告项（场零点、E_loop、Te、Zeff、P_oh、g1/g2 偏差、线圈偏差）。

### 4.4 停止条件

- §2.5 第 1、2 项不过：是读数 bug（时间单位、列或匝数）。修 `cedes/io/adapters/dina_scenario.py` 的 `voltage_per_turn` 或 `load_scenario` 里读 `volt.dat`、`turn.dat` 的那几行（`dina_scenario.py:282-285, 360-362`），对照上游修，修完重跑 S0 回归。
- 回归不是 0 差：停，查记录代码。
- V2a 或 V2b 不过：是 CEDES 电压通路的 bug。用 `Vfb_k`、`Vff_k`、`Vterm_k` 找出是哪一路、哪一段把电源推上了限幅，再和 `t15_2.c:2721, 3537-3552, 3579, 3951` 逐项对照（反馈怎么叠加、`_current_limit` 的位置、先乘 N 再 `_slew`）。只改和上游不一致的地方，改在 `kmc.py` 的 `KMC.step`、`_current_limit`、`_slew` 里，原 V2a/V2b 门槛保留。不调增益。
- V2c 不过，或者 V1 不过：停在真空段，写出每路误差最大的时刻、那一刻的 Vff/Vfb/Vterm，以及真空室电流的最大值。不钉电流，不调增益。
- V2d 不过，但 V2a/b/c/e 都过：停，写出 11 路的比值和开环下真空室电流的峰值，交给下一份方案判断是不是真空室模型的问题。不改电压通路。
- B 类、R 类：按 `205b068` §4.5 原样处理。

### 4.5 完成的定义

- `pytest tests/dina -q` 全绿，包括 `test_vacuum_voltage_path.py`。
- 15MA 0–11.5 s 和 ohmic 0–1.12 s 两次回归，老列都是 0 差。
- V1、V2a–V2e 有数，每项有过或不过。全过就接着跑 0–4.0 s，§4.2 表逐项填数。
- 更新 `docs/iter-dina-py-75ma-ohmic-s1/说明.md`：追加一节“真空门槛重写”，内容是 §1 的证据摘要、§3 的表和 §4.3 的报告项。原 V2 那一行改成“原 V2：1080 ms（PF2），文件前馈自身在限幅上，由 V2a–V2e 替换”，不删原数。图照原规格重画，到 4.0 s。
- 提交到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 后续切片：不变

S2（t < 0 充电）、S3（4.0–10.4 s 锁存前）、S4（锁存）、S5（爬到 7.55 MA）、S6（30–100 s 平顶）、S7（串起来）都照 `205b068` §5、§6 原样，第一片通过后再细化。有一处要提前说明：S4 和 S5 的“每路主电源连续顶限幅 ≤ 50 ms”在跑之前先用 `vacuum_rail_audit.py` 的 `ff_rail_ms` 查一下对应时段的文件前馈是否也落在限幅上。如果是，由那一轮的方案按本文的办法重写，不在跑完之后临时放宽。
