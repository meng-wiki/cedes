---
cursor:
  subagentId: "bc-9d746b0e-1325-5d2a-91d2-0c5f4b933bd4"
---

# CEDES ITER 纯 Python：换到 DINA 7.5MA_30ka_ohmic 的第一份方案

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `a11322e`（15MA 第八轮）。下文 CEDES 行号都指 `a11322e`。

上游只读：`iterorganization/DINA-IMAS` 分支 `release/3.4`，提交 `91f28d3`。场景目录 `machines/iter/7.5MA_30ka_ohmic`。上游行号都指这个提交。nkuai 上同一棵树在 `/home/nkuai/data/workarea/DINA-IMAS-iter`，用之前先按 §1.6 核对文件哈希。

本方案只是计划，本轮不改仿真代码、不跑任何算例。

## 约束（每一片都适用）

- CEDES 的 ITER 部分只写 Python。不写 C++/Fortran，不编译、不链接、不调用 DINA/libdina，不整文件拷贝 DINA。只借算法，自己重写。
- 不拟合电导（Sauter 乘子固定 1），不加 ECCD。`ech.dat` 只作击穿段零维能量方程里的加热功率，不产生驱动电流。
- 不把线圈电流设成 `scr_data`，不靠饱和电压钉线圈电流。t = 0 的线圈电流取 `scr_data` 第一行，只是初值，和 DINA 一样；之后线圈电流只由电路方程决定。
- VS3 不除以 4。KMC 输出端电压，CEDES 安匝模型把这个端电压当每匝电压用（`kmc.py:169-175` 的注释和 `test_vs3_upstream_chain` 保持不变）。
- 15MA 时期放弃的做法一律不搬过来：饱和电压钉电流、VS3/4、`--g5-sep`、`--paint-frac`。也不给 Lim/Div/VS 矩阵乘系数，不给间隙反号、限速或滤波，锁存切换不加无扰切换。
- 只有输入里真的有粒子输运方程时才开粒子方程。这个场景没有（§1.2），所以不开。
- 不合并到 main，不开 PR。
- 单次测试墙钟 ≤ 20 分钟；超过就拆成带检查点的几段。验收数不放宽。

## 0. 一句话结论

1. 7.5MA_30ka_ohmic 是半场（2.65 T）、无辅助加热的欧姆放电：0–30 s 爬到 7.55 MA，30–100 s 平顶，KMC 在 100 s 停。所有输运、密度都由场景自己给，不依赖外部 IDS。
2. CEDES 现在的 `cedes/dina/` 有十几处写死的 15MA 数（§2）。其中三处直接让 ohmic 算错：Bt 写死 5.3 T、间隙测点写死 15MA 的坐标、L 模热导写死 Bohm/gyro-Bohm。
3. 第一片（S0 + S1）：先把这些数改成从场景读，用 15MA 0–11.5 s 逐位回归证明没改坏；再接上 ohmic 的热导模型，跑 ohmic 0–4.0 s（真空 → 1.1 s 击穿 → 1.3 s 交给自由边界 → 1.9–2.2 s 形状控制接入 → 早期爬升），按 §4.4 的数字验收。
4. 偏滤锁存在这个场景里同样存在（Ip > 3.2 MA，按参考约 10.5 s），但不在第一片里。和 15MA 不同的是：锁存时 g1、g2 的参考是 0.85 m、0.20 m，不是 0；Lim→Div 的过渡是 1 s，不是 3 s。详见 §6。

## 1. 场景读下来是什么

### 1.1 和 15MA_40ka 的主要区别

| 量 | 15MA_40ka | 7.5MA_30ka_ohmic | 出处 |
| --- | --- | --- | --- |
| Bt | 53.0 kG = 5.3 T | **26.5 kG = 2.65 T** | `dat/for002_kav` 第 4 列 |
| 0D→自由边界 `tt_kavin` / KMC `t_tran2D` | 3.5 s | **1.3 s** | `codeparam_dina.xml`、`codeparam_kmc.xml` |
| 爬升结束 `tt_rampup` | 75 s | **30 s**（只在 `codeparam_kmc.xml` 里） | 同上 |
| KMC 结束 `time_stop` | 75 s | **100 s** | `codeparam_kmc.xml` |
| 偏滤锁存 `Ip_div` | 3.3 MA | **3.2 MA** | 同上 |
| Lim→Div 过渡 `ref_ramp` | 3.0 s | **1.0 s** | 同上 |
| 形状控制接入 `tcont2` / `dtcont2` | 2.0 s / 0.3 s | **1.9 s** / 0.3 s | 同上 |
| 锁存前 VS 增益上限 `max_VS_lim` | 0.25 | **0.3** | 同上 |
| VS 增益系数 `c_a_tpl1` | 5（Ip·5/15） | 5（不变） | 同上 |
| EOB 阈值 `Ics1_eob` | 44 kA | **29 kA** | `codeparam_*.xml`、`tt_kavin2.dat` |
| 输运开关 `bohm_gbohm` / `key_t11` | 1 / 1 | **0 / 0** | `codeparam_dina.xml`、`for002_kav` |
| 外部输运 `ener_ext/dens_ext/ajb_ext` | 1/1/1，`tt_dina` = 11.52 s | **0/0/0**，`tt_dina` = 50 s | `codeparam_dina.xml`、`transp_ext.dat` |
| 辅助加热 `emo.dat` | 2–53 MW | **全 0** | `dat/emo.dat` |
| `ech.dat` | 1.5–10 s 2 MW | **1.1–1.6 s 为 1** | `dat/ech.dat` |
| 氚 `dens.dat` | 爬到 5.05 | **1e-10（等于没有）** | `dat/dens.dat` |
| g1、g2 参考 | 恒 0 | **g1 85 cm、g2 20 cm 到 10.5 s，再线性到 0（g1 14 s，g2 13 s）** | `dat/g1.dat`、`dat/g2.dat` |
| g1、g2 测点（m） | (4.223, −3.792)、(5.565, −4.404) | **(4.245, −3.747)、(5.565, −4.254)** | `codeparam_dina.xml <gaps>` |
| Be 份额（Ip > 1.5 MA） | 0.095 → 0.002 | **1.3–12 s 为 0.4**，22 s 降到 0 | `dat/gamma_z1.dat` |
| `pfres` 中 CS1 电阻断开 | 13.002 s | **10.002 s** | `dat/pfres.dat` |

`scr_data.dat` 的 Ip 参考：1.2 s 0.10、1.3 s 0.209、1.5 s 0.427、2.0 s 0.833、3.0 s 1.35、3.5 s 1.60、4.0 s 1.71（3.5→7.5 s 之间只有两个节点，线性插值）、10.5 s 3.20、14 s 3.9、20 s 5.1、30 s 7.55、100 s 7.53 MA。Ip 过 1.5 MA 在 3.3 s，过 3.2 MA 在 10.5 s。t = 0 时五个 CS 都是 16.62 MA·匝（每匝 30 kA），PF1 7.15、PF6 7.09 MA·匝。

`turn.dat`、`control_data.dat`（只差表头）、`gamma_z2/3/4`、`tokamak_config.dat` 和 15MA 相同。

### 1.2 dens_ext = 0 是什么意思，密度怎么给

- `dens_ext` 只在 `tt > tt_dina` 而且 `k_jetto = 0` 时起作用（`a_dina.f:238`）：等于 1 时调用 `transp200`，用外部输运模块（JETTO/ASTRA 的 IDS）的 `pd0/pt0/pne` 覆盖 DINA 自己的密度（`a_dina.f:327-354`，每步再由 `dens_corr` 拷回，`n_matlab_kav2.f:2749-2775`）。
- 这个场景 `dens_ext = 0`（`ener_ext`、`ajb_ext` 也是 0），而且 `tt_dina = 50000 ms`。所以**全程不读外部输运，密度、温度、电流剖面都由 DINA 自己算**。这也意味着 `wfconfig.xml` 里的 `input_transp`（test 库 177/41）不需要。
- DINA 自己的密度：`read_data` 把 `kcchp` 写死成 1（`n_matlab_kav.f:2535`）。`kcchp = 1` 时：
  - 粒子输运方程 `TP` **不调用**（`zu0_w.f:344`：`if(kcchp.eq.0) CALL TP(N)`）。`srs_feed`、`solpszb` 也只在 `kcchp = 0` 时调用（`n_matlab_kav2.f:902-906`）。
  - 每步 `dens_prog_dt`（`ndop1_new2_400.f:4694-4760`）把氘、氚密度剖面整体乘一个系数，使体平均等于给定值。剖面形状沿用上一步，只变幅值。
  - 氘的体平均目标 `pd0_p` 来自 `n_d.dat`（`break_new.f:6689-6755`），氚的 `pt0_p` 来自 `dens.dat`（`sh1_N2.f:1149-1215`）。电子密度 `pne = pd0 + pt0`，杂质另由准中性给。
  - `vic_dens_dt`（`victor_imp_new1_H.f:2745-2875`）只在 `tt > tt_dw` 后改目标值，而 `tt_dw = 1e10`（`a_dina.f:79`），所以不起作用。
- 结论：**密度是给定波形，不是粒子扩散。**氘体平均 = `n_d.dat`（1.1 s 0.16、1.3 s 0.18、10 s 0.25、20 s 0.84、30 s 1.67、60 s 后 1.687，单位 1e19 m⁻³），氚 ≈ 0。CEDES 的 `_scale_densities`（`a_dina.py:474-477`）就是这个做法，形状 1 − 0.5ρ² 只在初始化时给一次。不加粒子方程。

### 1.3 这个场景的 L 模热导

`bohm_gbohm = 0`、`key_t11 = 0`、无辅助加热，DINA 在 `equil2` 里走的是“按欧姆定标归一的热导”：

- 热导形状：`higo = zhib/tego·(0.3 + ρ²)·a²`（`eni_imp_H.f:739-740`），`key_t11 = 0` 时 `x_e = 0.1·higo`（cm²/ms → m²/s），`dxq = 2·dxe`（`eni_imp_H.f:752-756, 790-806`）。也就是 χ_e = zhib·a²·(0.3 + ρ²)/τ_Go，χ_i = 2χ_e。
- `tego` 是 Goldston 时间，按 `tego = alfa4²/wen2` 每步重算（`dop_imp_new.f:513-515`，`wen2` 是储能）。
- `zhib` 每步向欧姆定标靠拢：`zhib ← ½[zhib + zhib·(½ + ½·tene/tepr)]`（`dop_imp_new.f:696-704`），`tene = W/P`（`dop_imp_new.f:455-473`，上限 10 s），`tepr = teoh`（`dop_imp_new.f:599`；无辅助加热时 `(wde+wdq) > 3` 那一支不走）。
- `teoh`（新 Alcator 饱和欧姆定标，`dop_imp_new.f:580-583`）：teoh = 0.14·κ·(a·R)·Bt^1.1·γ/(1 + 0.64·Bt·κ²·γ²) s，γ = n̄₂₀·π·a²/Ip[MA]。SI 单位：a、R 为 m，Bt 为 T。
- `zhib` 初值 0.45（`n_matlab_kav.f:2486`）。
- 击穿段 `break_new` 的零维能量不看这两个开关，CEDES 的 `break_new_energy` 不用改，只要 Bt 换对。

15MA 用的 Bohm/gyro-Bohm（`transport.py:216`）保留给 `bohm_gbohm = 1` 的场景。

### 1.4 KMC 参数在上游怎么用

`contr_params_imas.f90:60-89` 把 `codeparam_kmc.xml` 读进 `t15_2` 的 data store（`t15_2.c:198-240`）。和 CEDES 相关的用法：

- `Ip_div`：Ip 超过就锁存 `tdiv`（`t15_2.c:415-435`）。
- `ref_ramp`：锁存后 Lim 和 Div 输出的混合时间（`t15_2.c:1607, 2580-2600`）。
- `tcont2`、`dtcont2`：电流控制到形状控制的切换和混合（`t15_2.c:3245-3270`）。
- `c_a_tpl1`：VS 增益 Ip·c_a_tpl1/15（`t15_2.c:3738-3745`）。锁存前上限 `max_VS_lim`（`t15_2.c:3826-3840`），锁存后上限 1。
- `t_tran2D`：VS 输入开始的时刻（`t15_2.c:886, 3613`）。
- `Ics1_eob`：CS1 低于 −Ics1_eob·匝数时进 EOB（`t15_2.c:314-340`）。
- `trd_ref`、`Ip_rd`：只在终止段（`g*_term` 参考）用，本方案的四个阶段用不到。

### 1.5 初始状态

DINA 从 `input_start`（test 库 177/1，不公开）读 t = 0 的状态。CEDES 和以前一样：线圈 = `scr_data` 第一行，真空室电流 = 0。这就是“充电后”的状态。DINA 本身不算 t < 0 的充电，S2（§5.1）是 CEDES 自己补的一段。

### 1.6 nkuai 上的 DINA 树先核对

在 nkuai 上对下列文件算 `sha256sum`，前 16 位要和公开 `release/3.4@91f28d3` 相同，不同就停下来问 Meng：

| 文件（相对 `machines/iter/7.5MA_30ka_ohmic/`） | sha256 前 16 位 |
| --- | --- |
| `codeparam_dina.xml` | `51946b50cb649f74` |
| `codeparam_kmc.xml` | `483fecf844b83e0f` |
| `dat/scr_data.dat` | `7bbdceb660b7d038` |
| `dat/volt.dat` | `42925b09ebf0b963` |
| `dat/n_d.dat` | `7a869c8552895039` |
| `dat/pfres.dat` | `1de29e5591b0b984` |
| `dat/for002_kav` | `d611109ce7691e8b` |
| `../tokamak_config.dat` | `dfbd6ab78ee6b7bf` |
| `src/controllers/kmc/t15_2_data.c`（相对仓库根） | `f0e8cf549d06c9f2` |

## 2. CEDES 里写死的 15MA 值

S0 要把下表全部改成从场景读。15MA 场景读出来的值和现在写死的值完全相同，所以 15MA 的结果必须逐位不变。

| 位置（`a11322e`） | 现在 | 改成 | ohmic 的值 |
| --- | --- | --- | --- |
| `a_dina.py:53-55` `SCENARIO/MACHINE/IMPURITY` | nkuai 上 15MA 路径 | 默认 ohmic 路径，15MA 走 `--scenario` | `…/7.5MA_30ka_ohmic` |
| `a_dina.py:313` `bt = sc.wf.get("bt0", -5.3)` | `wfconfig.xml` 里没有 bt0，永远 5.3 T | `sc.bt0_T`，读 `for002_kav` 第 4 列 ÷ 10 | 2.65 T |
| `a_dina.py:312` `t_ramp = codeparam.get("tt_rampup", 75)` | ohmic 的 `codeparam_dina.xml` 没有这个键，会取 75 | 先找 `codeparam_dina`，再找 `codeparam_kmc` | 30 s |
| `a_dina.py:546` `Ip > 3.3e6` | 写死 | `sc.ip_div_A` | 3.2e6 |
| `a_dina.py:512` 热导 | 只有 Bohm/gyro-Bohm | 按 `bohm_gbohm`、`key_t11` 选（§4.2 第 3 条） | 欧姆归一 |
| `ptoke.py:475-476` `_GAP_R/_GAP_Z` | 15MA 坐标 | `sc.codeparam_gaps_m`（`dina_scenario.py:277` 已经读了，没人用） | §1.1 表 |
| `kmc.py:108` `-44.0e3` | 写死 | `-sc.ics1_eob_A` | 29e3 |
| `kmc.py:113` `ip_ma > 3.3` | 写死 | `sc.ip_div_A / 1.0e6` | 3.2 |
| `kmc.py:138, 142` `t > 2.0`、`t <= 2.0` | 写死 | `tcont2` | 1.9 |
| `kmc.py:149` `/ 0.3` | 写死 | `dtcont2` | 0.3 |
| `kmc.py:151` `/ 3.0` | 写死 | `ref_ramp` | 1.0 |
| `kmc.py:130` `t < 3.5` | 写死 | `t_tran2D`（这一支在锁存后才走，两个场景都是死代码，只为一致） | 1.3 |
| `kmc.py:153, 155, 259` `* 5.0 / 15.0` | 写死 | `* c_a_tpl1 / 15.0` | 5 |
| `kmc.py:215` `VSControl.t_2d = 3.5` | 写死 | `t_tran2D` | 1.3 |
| `kmc.py:216` `VSControl.ip_div = 3.3e6` | 写死 | `sc.ip_div_A` | 3.2e6 |
| `kmc.py:256` 锁存前上限 `0.25` | 写死 | `max_VS_lim` | 0.3 |
| `tools/ramp_compare.py` `SCENARIO` | 15MA | 跟 `a_dina.SCENARIO` 一致 | — |

不改的写死值（两个场景相同，写进说明即可）：`t_vac = 1.098`（两个场景的 `n_d.dat`、`ech.dat`、`scr_data` 都在 1.1 s 起步；加一条断言：`n_d.dat` 有 1.1 s 节点，否则抛错），初始等离子体 R0 = 5.88 m、a0 = 0.5 m（`a_dina.py:407`，对应 `read_data` 的 `r0 = 588`），锯齿阈值 0.97（`q_swth`），边界温度 25/100/190 eV，`_fractions` 的 1.5 MA 切换（文件表头就这么写）。

**为了逐位回归，换算要用除法：**`abs(Ip_div)/1.0e6`，不要写成 `* 1e-6`（`3.3e6 * 1e-6` 不等于字面量 3.3）。`ip_ma * c_a_tpl1 / 15.0` 保持和原来一样的运算顺序。

## 3. 阶段划分

| 片 | 时间段 | 内容 | 先决条件 |
| --- | --- | --- | --- |
| **S0** | — | 参数从场景读；15MA 0–11.5 s 逐位回归 | — |
| **S1** | 0 → 4.0 s | ohmic：真空、击穿、1.3 s 交接、形状控制接入、早期爬升；欧姆归一热导 | S0 过 |
| S2 | t < 0 → 0 | 线圈充电（DINA 不算这一段） | S0 过；和 S1 无关，可以并行 |
| S3 | 4.0 → 10.4 s | 锁存前爬升，κ 从 1.1 往 1.6 走，X 点形成 | S1 过 |
| S4 | 10.4 → 14.5 s | 偏滤锁存，g1/g2 进控制，参考走到 0 | S3 的“锁存准备”过 |
| S5 | 14.5 → 30 s | 爬到 7.55 MA | S4 过 |
| S6 | 30 → 100 s | 平顶，KMC 在 100 s 停 | S5 过 |
| S7 | 充电 → 100 s | 一条命令串起来，按检查点分段跑 | S2、S6 过 |

**第一片 = S0 + S1。**下面 §4 是它的完整做法；S2–S7 在 §5，做完 S1 再细化。

## 4. 第一片：S0 + S1

### 4.1 S0：参数从场景读，15MA 不变

**实现者第一步：**用 `git worktree add ../cedes-a11322e a11322e` 在旧提交上后台启动 15MA 基线：

```bash
cd ../cedes-a11322e
python -m cedes.dina --end 11.5 --out runs/base15_a11322e --checkpoint 4.0 10.40 11.20
```

（约 3 分钟。）同时在主工作区开始改下面的文件。

**文件和函数：**

1. `cedes/io/adapters/dina_scenario.py`
   - `DinaScenario` 加字段：`bt0_T`、`key_t11`、`bohm_gbohm`、`transp_ext`（三个整数）、`tt_kavin_s`、`tt_rampup_s`、`ip_div_A`、`ref_ramp_s`、`tcont2_s`、`dtcont2_s`、`max_vs_lim`、`c_a_tpl1`、`t_tran2d_s`、`ics1_eob_A`、`time_stop_s`。
   - 新增 `_read_for002_kav(path) -> (tay_ms, rs0_cm, key_t11, bt0_kG)`：取 `read_numeric_rows` 的第一行 4 个数。`bt0_T = abs(bt0_kG) / 10.0`。
   - 新增 `_param(code, kmc, name)`：先查 `codeparam_dina.xml`，再查 `codeparam_kmc.xml`，都没有就抛 `KeyError`，不给默认值。`ip_div_A = abs(Ip_div)`，`ics1_eob_A = abs(Ics1_eob)`（xml 里单位是 A；`tt_kavin2.dat` 的 −29.0 是 kA，只用来交叉检查）。
   - `bohm_gbohm` 取 `codeparam_dina.xml`，和 `dat/bohm_gbohm.dat` 交叉检查；`transp_ext` 取 xml 的 `ener_ext/dens_ext/ajb_ext`，和 `dat/transp_ext.dat` 交叉检查。不一致就抛错。
2. `cedes/dina/kmc.py`：`KMC.__init__` 从 `sc` 读上面的 KMC 参数，存成属性；`VSControl.__init__` 增加关键字参数 `t_2d=3.5, ip_div=3.3e6, cap_pre=0.25, c_a_tpl1=5.0`，`KMC` 构造时传进去。§2 表里 `kmc.py` 的每一行都换成属性。
3. `cedes/dina/ptoke.py`：`gaps(...)` 和 `signed_div_pair(...)` 的 `points=None` 分支不再用 `_GAP_R/_GAP_Z`，改为调用方必须传 `points`。`a_dina.run` 里 `pts = sc.codeparam_gaps_m`，每次调 `gaps`、`signed_div_pair` 都传进去。`_GAP_R/_GAP_Z` 删掉。
4. `cedes/dina/a_dina.py`：`bt = sc.bt0_T`；`t_ramp = sc.tt_rampup_s`；`use_signed` 用 `sc.ip_div_A`；`SCENARIO` 默认改 ohmic；`main()` 的描述字符串改成“ITER DINA scenario”。热导先保留原样（第 3 条在 S1 做），但如果 `sc.bohm_gbohm == 0` 而且 `key_t11 != 0`，抛 `NotImplementedError`。
5. `cedes/dina/__main__.py`、`a_dina.py` 模块文档：把“15MA_40ka”改成“DINA ITER 场景”，写清默认 ohmic。

**测试：**

- 新建 `tests/dina/test_scenario_params.py`。DINA 根目录从环境变量 `DINA_ROOT` 读，没有就 `pytest.skip`。两个场景各读一次，断言 §1.1 表里的每个值（Bt、tt_kavin、tt_rampup、Ip_div、ref_ramp、tcont2、dtcont2、max_VS_lim、c_a_tpl1、t_tran2D、Ics1_eob、bohm_gbohm、key_t11、dens_ext、两个 g1/g2 测点）。
- `tests/dina/test_kmc_vs.py` 加 `test_kmc_params_from_scenario`：用 ohmic 场景构造 `KMC`，Ip = 3.25 MA 时 `tdiv` 被锁存；锁存 0.5 s 后 Div 权重 = 0.5、1.0 s 后 = 1（ref_ramp = 1）；Ip = 1.2 MA、未锁存时 VS 增益 = min(1.2·5/15, 0.3) = 0.3。
- 已有的 `test_no_forcing.py`、`test_gaps_signed.py`、`test_vs3_upstream_chain` 不改，必须仍然通过。

**S0 回归：**

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15 --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/base15_a11322e/history.csv runs/s0_15/history.csv --key t_s --exact
```

**S0 验收：**`pytest tests/dina -q` 全绿；0–11.5 s 每一列最大绝对差 = 0（包括 11.23 s 锁存之后那几步，这几步走到了 `ref_ramp`、`Ip_div`、上限 1 的路径）。**不是 0 就停下来查，不进 S1。**

### 4.2 S1 要改的物理

1. **Bt = 2.65 T**：S0 已经接好。它进 `q_profile`、`break_new_energy`、热导和 `teoh`。
2. **密度**：不改代码。加一条测试 `tests/dina/test_ohmic_density.py::test_density_prescribed_no_pde`：用 ohmic 场景跑 `_scale_densities` 20 步，每步体平均 nD 等于 `n_d.dat`（相对误差 ≤ 1e-12），nT ≤ 1e10 m⁻³，nD/nD[0] 的形状逐步不变。另外 grep 断言 `cedes/dina/` 里没有粒子扩散求解（没有 `particle`、`TP(` 之类的新函数）。
3. **欧姆归一热导**（`cedes/dina/transport.py`）：
   - `tau_goldston(Ip, R, a, kappa, W, A=2.0)`：照 `dop_imp_new.f:509-515` 的 `duh4`、`alfa4`、`tego = alfa4²/wen2` 转写成 SI，单位换算单独列一张表写进 docstring。`pot = 0.5·(2+3)` 是上游写死的平均质量数，照用。
   - `tau_ohmic_neo(nbar20, Ip, R, a, kappa, Bt)`：§1.3 的公式。
   - `chi_ohmic_scaled(rho, a, zhib, tau_go) -> (chi_e, chi_i)`：χ_e = zhib·a²·(0.3 + ρ²)/τ_Go，χ_i = 2χ_e，单位 m²/s。
   - `update_zhib(zhib, tau_e, tau_oh) -> float`：§1.3 的递推，`tau_e` 上限 10 s。
   - `a_dina.run` 的 L 模分支（第 512 行）：`sc.bohm_gbohm == 1` 走原来的 `bohm_gyrobohm`；`bohm_gbohm == 0 and key_t11 == 0` 走新函数。`zhib` 初值 0.45，放进状态和检查点 blob（`a_dina.py:629-642`），续跑时读回。τ_E = W/P_heat，P_heat 用欧姆功率（无辅助加热），W 用本步的热能（已在第 529 行算出）。`equil2` 第一步（`W_prev = 0`）不更新 `zhib`，对应上游 `ntay > 1`。
   - H 模分支不动（`emo.dat` 全 0，预期不会进 H 模）。
   - **测试** `tests/dina/test_ohmic_chi.py`：(a) `tene == tepr` 时 `zhib` 不变；(b) `tene = 2·tepr` 时 `zhib` 乘 1.25；(c) 一组手算的 R、a、κ、Bt、n̄、Ip，`tau_ohmic_neo` 和手算值相对误差 ≤ 1e-12；(d) χ 的单位：a = 2 m、zhib = 1、τ_Go = 1 s、ρ = 0 时 χ_e = 1.2 m²/s。
4. **新增记录列**（`a_dina._row`）：`eq_mode`（`ellipse` 或 `free`，看第 581 行走哪一支）、`zhib`、`tau_e`、`tau_oh`、`bt`、`g1_ref`、`g2_ref`、`zeff_mean`、`P_oh`、`P_ech`、`E_loop`（R = 6.2 m、Z = 0 处的环向电场，用相邻两步的 ψ 差算）。老列不改名、不改顺序，所以 S0 回归要在加列之前跑完；加列之后再跑一次 15MA 0–11.5 s，比较老列仍是 0 差（`csv_diff` 只比两边都有的列）。
5. **击穿诊断**（只记录，不进控制）：`a_dina.run` 在 1.0 s、1.1 s 各调一次已有的 `ptoke.field_null(em, I)`，把场零点位置和 |Bp| 写进 `summary.json` 的 `breakdown` 段。

### 4.3 S1 运行

```bash
python -m cedes.dina --end 4.0 --out runs/s1_ohmic --checkpoint 1.30 2.20 4.0
python tools/ramp_compare.py runs/s1_ohmic/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
```

默认 2 ms / 10 ms，开关全用 `a11322e` 的默认值（`div_gap=upstream`，`g5_sep`、`paint_frac` 关）。预计墙钟 1–3 分钟。

### 4.4 S1 验收

硬门槛（全部要过）：

| 编号 | 时段 | 指标 | 要求 |
| --- | --- | --- | --- |
| V1 | 1.1 s | 每路线圈 \|I − scr_data\| | ≤ 0.30 MA·匝 |
| V2 | 0–1.1 s | 每路主电源连续顶限幅 | ≤ 50 ms |
| B1 | 1.2 s | Ip | 0.05–0.15 MA（参考 0.10） |
| B2 | 1.3 s | Ip | 0.15–0.27 MA（参考 0.209） |
| B3 | 1.15–1.3 s | Te0 | 一直 > 25 eV，不落到 2 eV 下限 |
| B4 | 1.3 s 起 | `eq_mode` | 最迟 1.5 s 起全是 `free` |
| R1 | 1.3–4.0 s | Ip 相对 `scr_data` 的均方根 | ≤ 0.10 MA |
| R2 | 2.0、3.0、4.0 s | Ip 相对误差 | 各 ≤ 10%（参考 0.833、1.35、1.71 MA） |
| R3 | 全程 | 相邻步 \|ΔIp\| | ≤ 0.02 MA（含 3.3 s 的 Be 份额 0.1 → 0.4 切换） |
| R4 | 1.5–4.0 s | \|z_cur\| | ≤ 0.20 m |
| R5 | 1.5–4.0 s | \|dzdt\| > 1 m/s 的步占比 | ≤ 2% |
| R6 | 4.0 s | \|κ − elong_ref\| | ≤ 0.10（参考 1.126） |
| R7 | 4.0 s | \|Rmax − g3\| | ≤ 0.20 m（参考 7.79 m） |
| R8 | 2.2–4.0 s | Rmin − g6 | −0.02 到 +0.15 m（g6 = 4.105 m，贴内壁） |
| R9 | 1.3–4.0 s | VS3 端电压顶 575 V 的占比 | ≤ 5% |
| R10 | 1.3–4.0 s | \|I_VS3\| 最大 | ≤ 0.24 MA·匝 |
| R11 | 2.2–4.0 s | 每路主电源连续顶限幅 | ≤ 50 ms |
| R12 | 4.0 s | τ_E/τ_oh | 0.7–1.3；`zhib` 全程在 0.02–50 |
| R13 | 全程 | `hmode` | 0 |
| R14 | 全程 | 跑到 4.0 s，外迭代失败步数 | 0；墙钟 ≤ 10 分钟 |

报告项（照实写，不作门槛）：1.0、1.1 s 的场零点位置、|Bp| 最小值、E_loop；1.3、2、3、4 s 的 Te0、Te 边界、Zeff、P_oh；`diverted` 第一次为 1 的时刻（可能不在 4 s 内）；1.3 s 起每步的 `g1_up`、`g2_up` 和 g1、g2 参考之差（这时还不进控制）；11 路线圈在 1.3、2.2、4.0 s 相对 `scr_data` 的偏差。

### 4.5 停止条件

- S0 回归不是 0 差：停，查 bug，不进 S1。
- V1 或 V2 不过：停在真空段，不往击穿走。先查 `pfres_hold`、`volt.dat` 的毫秒时间、匝数和 Bt 以外的读数，不调参。
- B1–B3 不过：停在击穿段。把 1.1–1.3 s 每步的 Te、ne、Zeff、P_oh、P_ech、P_rad、τ 写进说明。不调电导、不加 ECCD、不改 `ech.dat` 的含义。
- B4 不过、或者任何一步抛异常：停，写出停止时刻和原因。允许的处理只有一个：把第 581 行椭圆支的结束条件写成显式参数（时刻和 a 的阈值），记进说明。不能用线圈电流去凑闭合面。
- R 类门槛有不过的：照样跑完 4.0 s，把 §4.4 表逐项填数，本片记“未通过”，不进 S3。不为过门槛放宽容差或改控制参数。
- 任何一次测试墙钟 > 20 分钟：停，拆段。

### 4.6 第一片“完成”的定义

- `pytest tests/dina -q` 全绿，包括 S0、S1 新加的测试。
- 15MA 0–11.5 s 回归 0 差（加列前一次、加列后老列一次）。
- ohmic 0–4.0 s 跑完，`runs/s1_ohmic/history.csv` 和 `summary.json` 在，§4.4 表每一项有数和“过/不过”。
- `python -m cedes.dina` 不带参数就是 ohmic，15MA 要显式 `--scenario`。
- 交付 `docs/iter-dina-py-75ma-ohmic-s1/说明.md`（S0 回归结果、§1.2 的密度结论、§4.4 表、报告项、停止原因如果有）和 `75ma-ohmic-s1.svg/png`（Ip 对 `scr_data`、Rmin/Rmax 对 g6/g3、κ 对 `elong_ref`、z_cur、Te0 和边界 Te、VS3 电压和电流，竖线标 1.1、1.3、1.9、2.2、3.3 s）。

全部硬门槛都过才叫“通过”；否则叫“完成，未通过”，由下一份方案决定怎么查。

## 5. 后续切片

### 5.1 S2：线圈充电（t < 0）

DINA 从已经充好电的 t = 0 状态开始（§1.5）。CEDES 要的是全过程，所以自己补这一段，不借上游代码。

- **新文件** `cedes/dina/charging.py`，函数 `charge_coils(em, sc, I0, dt=0.01) -> ChargeResult`（`t`、`I` 历史和 t = 0 的 `I_end`）。
- **做法**：从 I = 0 开始，参考 I_ref(τ) = I0·(1 − cos(π τ/T_r))/2，再平 T_h。每匝电压 = R·I_ref + M_aa·dI_ref/dt（前馈）+ K_p·(I_ref − I)，限幅 ±V_max/匝数（`control_data.dat`）。电阻取 `pfres` 第一行。K_p = diag(M_aa)/1 s。
  - T_r = (π/2)·max_k |(M_aa·I0)_k| / (0.8·V_max,k/N_k)，向上取整到 1 s，保证前馈只用到 80% 电压。
  - T_h = 5·τ_vessel，τ_vessel 取 M_pp⁻¹R_pp 最小特征值的倒数（真空室最慢的那一模）。
  - 电路推进用已有的 `step_conductors`，不带等离子体。
- **接入**：`run(..., charge=False)`，`--charge` 打开时 t = 0 的 `I` 用 `I_end`（含真空室电流），否则照旧。默认关，S7 再打开。
- **验收**：充电全程限幅 0 步；t = 0 时每路 |I − I0| ≤ 1e-3·|I0| + 1 kA·匝；t = 0 时真空室电流最大值 ≤ 充电期间峰值的 1%；从充电后的状态重跑 S1 的 0–4.0 s，Ip(1.3 s)、Ip(4.0 s) 和 S1 相差 ≤ 1%，1.1 s 线圈电流相差 ≤ 0.05 MA·匝。
- **停止**：限幅有一步被碰到就加长 T_r 重算，不靠饱和电压把电流钉到 I0。T_r 超过 1000 s 就停下来报数。
- 如果 Meng 说的“充电”指的是 0–1.1 s 的 CS 放磁通（16.6 → 14.3 MA·匝），那一段已经在 S1 的 V1、V2 里。

### 5.2 S3：4.0 → 10.4 s，锁存前

从 S1 的 4.0 s 检查点续跑：`--restart runs/s1_ohmic/checkpoint_4.00.pkl --end 10.4 --checkpoint 7.5 10.40`。续跑前先做自检：同一检查点跑到 4.5 s，和不续跑的 0–4.5 s 逐位相同。

验收：

- 1.3–10.4 s Ip 均方根 ≤ 0.10 MA；10.4 s 时 Ip ≥ 3.0 MA（参考 3.18）。
- 4–10.4 s \|z_cur\| ≤ 0.30 m；\|dzdt\| > 1 m/s 的步占比 ≤ 2%。
- 10.4 s：\|κ − elong_ref\| ≤ 0.10（参考约 1.57）；g4、g5、Rmax − g3、Rmin − g6 的误差各 ≤ 0.10 m。
- VS3 顶限幅占比 ≤ 5%，\|I_VS3\| ≤ 0.24 MA·匝。
- **锁存准备**（S4 的先决条件）：10.4 s 时 \|g1_up − g1_ref\| ≤ 0.13 m，\|g2_up − g2_ref\| ≤ 0.13 m（参考 0.85、0.20 m），目标 ≤ 0.05 m。

锁存准备不过：不跑 S4。用已有的 `tools/gap_audit.py --coil-jacobian runs/s3/checkpoint_10.40.pkl` 列出每路线圈对 g1、g2 误差的贡献，再只核对锁存前那条路（`volt.dat` 前馈、`pfres`、Lim 矩阵的输入单位和符号）和上游是否一致。只修不一致的地方。

### 5.3 S4：10.4 → 14.5 s，锁存

KMC 在 Ip > 3.2 MA 时锁存（参考 10.5 s），Div 在 1 s 内接管，g1、g2 参考从 0.85/0.20 m 走到 0（14 s / 13 s）。

验收（沿用 15MA r8 G20 的前几行，数字不放宽）：

- 锁存那一步 \|g1 − g1_ref\|、\|g2 − g2_ref\| ≤ 0.13 m；
- 锁存那一步控制量 g1、g2 的变化 ≤ 0.03 m、≤ 0.06 m；
- 锁存后 0.5 s 内，每路主电源连续顶限幅 ≤ 50 ms，VS3 连续顶限幅 ≤ 50 ms；
- 锁存后 \|dzdt\| > 1 m/s 的步占比 ≤ 0.5%；
- 14.5 s：`diverted` = 1，\|g1\|、\|g2\| ≤ 0.10 m，\|z_cur\| ≤ 0.15 m，\|Ip − 4.0 MA\| ≤ 0.2 MA。

不过就停在诊断：照实填表，写锁存前后 2 s 的 g1、g2、参考、各路电压和限幅。不改 `ref_ramp`、`Ip_div`、增益，不加无扰切换，不钉电流，不除 4。

### 5.4 S5：14.5 → 30 s，爬到 7.55 MA

- Ip(20 s) = 5.1 ± 0.25 MA，Ip(30 s) = 7.55 ± 0.35 MA；
- \|z_cur\| ≤ 0.15 m；κ = 1.72 ± 0.08；g1、g2 ≤ 0.10 m；g3–g6 误差各 ≤ 0.10 m；
- VS3 顶限幅 ≤ 5%，\|I_VS3\| ≤ 0.24 MA·匝；`hmode` = 0；
- CS1 一直高于 −29 kA·554 匝（EOB 阈值）。

注意 `volt.dat` 前馈在 7.5 s 后线性降到 20 s 的 0，之后只剩反馈；1.3–12 s Be 份额 0.4，Zeff 偏高，Ip 跟不上时先报 Zeff 和 P_oh，不调电导。

### 5.5 S6：30 → 100 s，平顶

- 30–100 s Ip = 7.55 ± 0.2 MA，任意 1 s 内下降 ≤ 0.1 MA；
- \|z_cur\| ≤ 0.15 m；g1–g6 误差 ≤ 0.10 m；VS3 顶限幅 ≤ 5%；
- CS1 碰到 EOB 阈值就照实写停止时刻：`KMC.step` 会抛 `NotImplementedError`，本方案不实现 EOB 块。按参考，100 s 时 CS1 是 −12.35 MA·匝（−22.3 kA），不应碰到。
- 墙钟按 S5 的每步耗时估；超过 18 分钟就按 30、50、75 s 检查点拆段，每段 ≤ 20 分钟。

### 5.6 S7：充电 → 100 s

`python -m cedes.dina --charge --end 100 --checkpoint 1.30 4.0 10.40 14.5 30 50 75`，分段跑，按 t 拼接 history。交付整段图（充电段单独一个面板）。验收 = S2 到 S6 的门槛同时成立。

## 6. 偏滤锁存：ohmic 有没有 15MA 那个问题

**有同样的机制，但入口条件不同，而且不在第一片。**

- 机制相同：KMC 在 Ip 第一次超过 `Ip_div` 时锁存 `tdiv`，Div 块开始吃 g1、g2，Lim 块在 `ref_ramp` 内退出。ohmic 的 `Ip_div` = 3.2 MA，按 `scr_data` 是 10.5 s。
- 15MA 死在这里，是因为锁存前 g1、g2 不进控制，而 CEDES 的形状在锁存前已经偏了：r8 在 11.20 s 量到不截壁的 |g1| = 0.484 m、|g2| = 0.307 m，参考却是 0，锁存一来误差全部压到 Div 块上，主电源连续顶限幅，自由边界跑出真空室。
- ohmic 的三点不同：
  1. 锁存时 g1、g2 的**参考不是 0**，而是 0.85 m、0.20 m，锁存后 2.5–3.5 s 内才走到 0。DINA 把参考设成锁存时等离子体大致所在的位置，所以只要 CEDES 锁存前的形状接近 DINA，锁存时的误差本来就小。
  2. `ref_ramp` = 1 s，Lim→Div 的交接比 15MA 的 3 s 快三倍。误差如果大，冲击会更猛。
  3. 锁存前 VS 增益上限 0.3（15MA 0.25），锁存后都是 1。
- 所以对 ohmic 来说，关键量是**锁存那一刻的 g − g_ref**，不是 g 本身。S1 起就每步记录 `g1_up − g1_ref`、`g2_up − g2_ref`（不进控制），S3 在 10.4 s 检查点上把它作为进入 S4 的硬门槛（§5.2）。
- 不搬 15MA 的放弃方案：不钉电流，不除 4，不开 `--g5-sep`、`--paint-frac`，不调 Div 增益，不加无扰切换。`--div-gap upstream` 保留，它是对齐上游的测量定义（`neq0_sep_lim_32.f:6068-6145`、`g_gaps_rus.f:87-231`），不是补丁。符号规则 `znak = sign(k − 1.5)·sign(vecpro)`（`g_gaps_rus.f:204-213`）在 `_signed_div_gap` 里已经照写；ohmic 的 g1 参考是正的 0.85 m，S3 之前要在 `test_gaps_signed.py` 里加一个用 ohmic 测点的算例，确认正号对应的方向。

## 7. 不做的事

- 不写 C++/Fortran，不编译、不链接、不调用 DINA/libdina，不整文件拷贝。
- 不拟合电导，不加 ECCD，不改 `ech.dat` 的用法。
- 不把线圈电流设成 `scr_data`，不靠饱和电压钉电流，VS3 不除以 4。
- 不开粒子输运方程（这个场景的 DINA 不解，§1.2）。
- 不给控制矩阵乘系数，不改 `Ip_div`、`ref_ramp`、`max_VS_lim`、`c_a_tpl1` 的场景值。
- 不放宽任何验收数；门槛不过就停在诊断。
- 不合并到 main，不开 PR。

## 8. 交付清单（第一片）

- 代码：`cedes/io/adapters/dina_scenario.py`、`cedes/dina/kmc.py`、`cedes/dina/ptoke.py`、`cedes/dina/a_dina.py`、`cedes/dina/transport.py`、`cedes/dina/__main__.py`、`tools/ramp_compare.py`。
- 测试：`tests/dina/test_scenario_params.py`、`tests/dina/test_ohmic_density.py`、`tests/dina/test_ohmic_chi.py`、`tests/dina/test_kmc_vs.py::test_kmc_params_from_scenario`。
- 文档：`docs/iter-dina-py-75ma-ohmic-s1/说明.md`、`75ma-ohmic-s1.svg/png`。
- 运行目录 `runs/base15_a11322e`、`runs/s0_15`、`runs/s1_ohmic` 按惯例不提交。
