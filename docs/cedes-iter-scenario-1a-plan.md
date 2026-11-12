---
cursor:
  subagentId: "bc-759474e3-0b72-5565-a4a5-2001c61b13eb"
---

# CEDES ITER 纯 Python：Scenario_1a_2MA 电流驱动方案（线圈电流取 `scr_data.dat`，不用电压驱动）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `56b7559`（`56b75599c7fbea3cf191788fd48fb8dcd363f816`，S1aa 方案）。上游只读：`iterorganization/DINA-IMAS` release/3.4，提交 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`，下文行号都指这个提交。`ref_simulator` 里的 `DINA-IMAS/machines/iter/Scenario_1a_2MA/` 是把 `dat/` 摊平的拷贝，`scr_data.dat`、`volt.dat`、`general_data.dat`、`tt_kavin.dat` 与上游逐字节相同（`cmp` 已核）。其它分叉的行号不作依据。

本文只是方案。不改求解器，不跑放电，不开 PR，不合入 `main`。只写 Python，不编译、不调用 DINA，不改 Fortran。

## 0. 结论

- **上游没有"电流驱动"开关。** release/3.4 的 DINA 电路永远是电压驱动（`gen`）。`scr_data.dat` 有两个用处：DINA 只读第一行作线圈初值；整张表交给 KMC 控制器当 `Ip` 和 11 路线圈电流的参考，KMC 用 `volt.dat` 前馈加反馈算电压。Scenario_1a 对应的控制器库是链接时选的 `kmc_pfpo1_1a.a`（可执行文件 `test_dina_pfpo1a`），不是运行时参数。
- **CEDES 选一条路：`python -m cedes.dina` 加新开关 `--coil-drive scr`。** 11 路线圈电流每步直接设成 `scr_data.dat` 在 `t+dt` 的线性插值。VS3 与真空室是被动导体（电压 0）。`Ip` 照旧由等离子体回路方程解出，不给定。不构造 KMC，不读 `tools.dina_kmc_extract`，`volt.dat` 不进 `V`。这等于"线圈电流跟踪无限硬"的理想化，不是上游那条 KMC 路径，结果要按这个读。
- **开关默认 `kmc`，默认路径一行不变。** 新代码全部在 `coil_drive == "scr"` 分支里。`history.csv` 的 135 列和 `summary.json` 的键在默认路径下不增不减。15MA 回归仍要求 `history.csv` md5 `8cc7c2482366783476a9fc72c319ff50`；ohmic 回归仍对 `runs/s1q_vf130/history.csv` 每列 `n_diff = 0`。`scr` 与 `--ip-schedule upstream`、`--bnd-motion`、`--ptoke0-eu`（非默认值）、`--checkpoint`、`--restart` 同时给时 `run` 开头抛 `ValueError`。
- **Scenario_1a 目录缺 CEDES 读场景必需的文件**（`codeparam_dina.xml`、`for002_kav`、`pfres.dat`、`n_d.dat` 等）。不改 `load_scenario`；新写一个只在 `runs/` 下拼目录的工具，缺的文件全部取自 `7.5MA_30ka_ohmic`（同为半场 2.65 T、同一个 1.098 s 击穿时刻、本分支已经跑过），清单和 md5 写进 `manifest.json`。
- **第一次放电只跑 0 → 1.30 s。** 门槛：11 路线圈电流与 `scr_data.dat` 逐行相等；`Ip` 在 1.20 s、1.30 s 与表里的值相差不超过 20%；等离子体一直 confined，`|z_cur| < 0.3 m`。都过了才跑 0 → 3.60 s，再过才跑 0 → 6.00 s。66 s 全程另写方案。

## 1. 起点与只读核对（P0，改代码前做）

- `git rev-parse HEAD` 是 `56b75599c7fbea3cf191788fd48fb8dcd363f816`（或本方案提交，其父是它）。`git diff --stat 56b7559 HEAD -- cedes tests tools` 没有输出。
- md5：`cedes/dina/a_dina.py` `f6250d4f606c8c57d21dafc98f929dc0`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/dina/kmc.py` `49d924eec4d9575b31f93b48bf2381bc`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`cedes/dina/bdiag.py` `b9030c28d82ee84c787c33f2a2a886e2`。
- `DINA_ROOT=/home/nkuai/data/workarea/DINA-IMAS-iter`，`git -C $DINA_ROOT rev-parse HEAD` 是 `91f28d3…`。`$DINA_ROOT/machines/iter/Scenario_1a_2MA/dat/` 下 md5：`scr_data.dat` `de05a398553595a93b44be5ba16bdd12`，`volt.dat` `e240203eb60bebaeabd5664663bdc7b6`，`turn.dat` `d0b3e2adef4532cf8713044365b5bb8a`，`control_data.dat` `f0b8a23b92e180d445d1e2f792dab81b`，`control_data2.dat` `dd984066c8b21dee082b36b4a36336c9`，`tt_kavin.dat` `0e720255dd893b490d45aceb46cad610`，`tt_kavin2.dat` `660305c96450eebed168f1f531e13c54`，`elong_ref.dat` `cefe25fb2a1fc6cdf23bca5b06489191`；目录根上 `general_data.dat` `15e1b17d214215f1cbcc0f747e1b6cd0`，`dina_data.dat` `3e387163d1a4300c24ecaa67df92e5fd`。
- 改前 `pytest tests/dina -q` 记下通过数 N。

## 2. 上游怎么在电流驱动和电压驱动之间选

| 位置（`91f28d3`） | 内容 |
|---|---|
| `src/scenario/params_dat.f:406, 429, 437, 439` | `general_data_read` 打开 `scr_data.dat`，只读一行，`pf(i)=a(2+i)*1.e3`、`pf_c1(i)=pf(i)`：线圈初值。 |
| `src/scenario/camloop.f:631–632, 640` | 打开 `scr_data.dat`、`general_data.dat` 的两行都注释掉了，`pf(i)=pf_c1(i)`。`general_data.dat` 不被读。 |
| `imas/interface/dina_imas.f90:280` | IMAS 接口里 `!call general_data_read()` 也是注释，初值改由 `src/scenario/n_dina_imas33.f:2006, 2015` 从 IMAS `pf_active` 换算。 |
| `src/controllers/kmc_pfpo1_1a/read_pf.c:31` | KMC 打开整张 `scr_data.dat`。 |
| `src/controllers/kmc_pfpo1_1a/t15_2.c:375, 389` | 第 1 列查表得 `Ipref`。 |
| `src/controllers/kmc_pfpo1_1a/t15_2.c:1060, 1096, …, 1420` | 第 2–12 列逐列查表，作 11 路线圈电流参考。 |
| `src/controllers/kmc_pfpo1_1a/read_volt_wrapper.c:65`；`t15_2.c:167–174` | KMC 读 `volt.dat` 作前馈。 |
| `imas/interface/Makefile:77` | `test_dina_pfpo1a` 链接 `kmc_pfpo1_1a.a`。场景到控制器的对应是链接时定的。 |

所以上游的"电流驱动"指 KMC 反馈去跟踪 `scr_data.dat`，线圈电压仍由电路方程积分。没有"把线圈电流钉成表值"的开关。本方案的 `scr` 模式是把这个跟踪当作完美。`general_data.dat` 里那张在 3.5 s 后分岔的表，上游正常运行不读，本方案也不读、不拷。

另外：CEDES 现有的 KMC（`cedes/dina/kmc.py` + `tools/dina_kmc_extract.py`）抽的是 15MA 用的 `src/controllers/kmc` 矩阵，不是 `kmc_pfpo1_1a`。这也是 1a 不走 KMC 的理由之一。

## 3. CEDES 现有的给定电流做法

- `cedes/dina/circuit.py` `step_prescribed_ip`：给定 `Ip`（上游 1.100–1.202 s 的 `tpl`），线圈和真空室照电路解。只在 `--ip-schedule upstream` 下用（ohmic 那条）。
- `cedes/dina/a_dina.py`：线圈初值 `I[:11] = sc.coils_Aturns(0.0)`（第 500 行）；之后线圈只受 KMC 电压驱动（模块文档第 13–16 行）。
- `cedes/iter_discharge.py` 模式 A（`configs/iter_15MA_40ka.yaml`：`scenario.control: prescribed`，`circuits.known_current: [1..11]`）：11 路线圈取 `scr_data.dat`，`_breakdown_system`（第 186–201 行）把已知线圈列移到右端，解被动导体加等离子体环。

选 `cedes.dina` 而不是模式 A：15MA md5 回归和 7.5MA ohmic 的求解器都定义在 `cedes.dina` 上。模式 A 是另一套平衡引擎（65×129、Anderson），还带 VS PID 和击穿段线性给定 `Ip`。用它就多出第二处物理差别，而且它 0–12 s 的验收没有通过（`docs/cedes-iter-full-results.md`）。本方案只借模式 A 的分块思路（已知线圈列移到右端），换成 `cedes.dina` 的磁通守恒写法。

## 4. 场景输入：1a 给了什么，缺什么，从哪取

单位：`scr_data.dat` 第 1 列是时间 s，第 2 列 `Ip` 是 MA，第 3–13 列是 MA·匝（`dina_scenario.py:4` 与 `coils_Aturns` 的约定；上游 `pf=a*1e3` 是 kA·匝）。核对：`max|I|/turns` 在全表上不超过 `control_data.dat` 的 `curr_max`（CS 45 kA，PF1 48，PF2–4 55，PF5–6 52）。例如 t = 0 时 CSU3 11.08 MA·匝 / 554 = 20.0 kA，平顶 CSU2 −10.96 / 554 = −19.8 kA。

新工具 `tools/scenario_overlay.py`（只写 `runs/` 下，`runs/` 不进 git）：

```
python tools/scenario_overlay.py \
  --target $DINA_ROOT/machines/iter/Scenario_1a_2MA \
  --base   $DINA_ROOT/machines/iter/7.5MA_30ka_ohmic \
  --out    runs/scen1a_root
```

`--target` 既接受上游的 `dat/` 布局，也接受 `ref_simulator` 的摊平布局。输出 `runs/scen1a_root/{codeparam_dina.xml, codeparam_kmc.xml, wfconfig.xml, dat/…, manifest.json}`。`manifest.json` 逐个文件写来源路径、md5 和"取自 1a / 取自 base / 改写过"。

| 文件 | 来源 | 说明 |
|---|---|---|
| `scr_data.dat` | 1a | 线圈与 `Ip` 表，0–66 s。 |
| `control_data.dat`、`control_data2.dat` | 1a | 电压、电流上限；`Ip_div 2.95`、`tcont2 1.7` 等。 |
| `tt_kavin.dat`、`tt_kavin2.dat` | 1a | `t_tran2D = 3500 ms`；`tt_rampup = 5600 ms`、`Ics1_eob = −16.8 kA`。 |
| `g1–g6.dat`、`g1–g6_term.dat`、`elong_ref.dat`、`dt_term.dat` | 1a | 只进 `g1_ref`、`g2_ref` 等诊断列，`scr` 模式下不进控制。 |
| `volt.dat` | 1a | `load_scenario` 要求存在。只用于开头打印的单位核对 `_unit_check`，不进 `V`。 |
| `turn.dat` | base | 1a 的 `turn.dat` 分成两行（5 个 + 12 个），`load_scenario` 取"≥12 个数的第一行"会读错。工具检查 1a 两行拼起来的 17 个数与 base 那一行逐个相等，相等才用 base 的文件，否则报错。 |
| `codeparam_dina.xml`、`codeparam_kmc.xml` | base，改写 | 只改这些标签：`tt_kavin 3.5`、`t_tran2D 3.5`、`tt_rampup 5.6`、`Ics1_eob 16800.0`（两份 xml 都改）、`Ip_div −2950000.0`、`ref_ramp 1.0`、`tcont2 1.7`、`dtcont2 0.3`、`max_VS_lim 0.2`、`c_a_tpl1 5.0`、`time_stop 120`。数值全部来自 1a 的 `tt_kavin*.dat`、`control_data2.dat`。缺口点（gap 点坐标）留 base 的。 |
| `for002_kav`、`bohm_gbohm.dat`、`transp_ext.dat`、`pfres.dat`、`n_d.dat`、`dens.dat`、`gamma_z*.dat`、`emo.dat`、`ech.dat`、`gaps_data_ramp`、`init.dat`、`dw.dat`、`kpr.dat`、`wfconfig.xml` | base | 上游 1a 目录没有这些。`Bt = 2.65 T`（26.5 kG）；输运 `bohm_gbohm = 0`、`key_t11 = 0`；`n_d` 在 1.1 s 是 0.16×10¹⁹，5 s 前 0.18×10¹⁹；`ech` 1.100–1.600 s 为 1 MW；`pfres` 的 VS3 在 3.502 s 前是 1000 Ω、之后 7.5×10⁻⁴ Ω。 |
| `general_data.dat` | 不拷 | 测试断言它不在输出目录。 |
| `dina_data.dat`（1a 根目录） | 不用 | 它比 `tokamak_config.dat` 多三块被动结构（`TRI_SUPP`、`COPP_CLAD`、`INB_RAIL`）。机器仍用 `$DINA_ROOT/machines/iter/tokamak_config.dat`，与 15MA、ohmic 相同。只记差别。 |
| `imp/`（`ref_simulator` 里才有） | 不用 | 杂质表仍用 `$DINA_ROOT/machines/imp`。 |

借来的输入不是求解器改动，但它们定了 1a 的密度、加热和 VS3 电阻，结果要带着这份清单读。

## 5. 唯一的电流驱动路径：`--coil-drive scr`

改四个文件，加一个比对工具。默认 `kmc` 时每一处新分支都不执行。

1. **`cedes/dina/circuit.py` 新函数 `step_prescribed_coils(M, R, I, V, dt, Mp, lp, rp, Ip, ibs, psi_c_old, psi_p_old, I_act_new, n_act=11)`**。已知 `a = 0..10`，未知 `p = 11..`（VS3 + 真空室）与 `Ip`：

   - 被动行：`(M_pp + dt·diag(R_p)) I_p + Mp_p Ip = psi_c_old_p + dt·V_p − M_pa I_a_new`
   - 等离子体行：`Mp_p·I_p + (lp + dt·rp) Ip = psi_p_old + dt·rp·ibs − Mp_a·I_a_new`

   返回 `I_new`（前 11 个就是 `I_act_new`）、`Ip_new`，以及按全部行重算的 `psi_c`、`psi_p`。同一个文件加 `step_conductors_prescribed`（无等离子体行，真空段用）和 `flux_residual_passive`（只算被动行和等离子体行的残差）。已有三个函数不改。

2. **`cedes/dina/a_dina.py`**：
   - `run(..., coil_drive="kmc")`，`main` 加 `--coil-drive {kmc,scr}`，默认 `kmc`。
   - `scr` 时：不调 `kmc_extract`/`kmc_check`/`KMC`；`drive()` 换成返回全零 `V` 的函数，`z_state` 里 `last_ff/last_fb/last_terminal` 为零，`v`、`v1`、`v3t` 为 NaN。
   - 真空段 `step_conductors` → `step_conductors_prescribed(..., sc.coils_Aturns(t+dt))`。
   - 椭圆支 `step_with_plasma` → `step_prescribed_coils`。
   - `_one_equil` 里 `ip_fixed is None` 那一支：`scr` 时换成 `step_prescribed_coils` 和 `flux_residual_passive`。收敛判据（`dpsi`、`dI`、`eps`）、`picard_update`、拓扑冻结、椭圆支条件都不动。
   - 三处读 KMC 状态的地方：`use_signed` 改成只看 `Ip > sc.ip_div_A`；`_ellipse_zcur_live` 的 `kmc.vs.t_2d` 改成 `sc.t_tran2d_s`；`meta["supply_sat_fraction"]` 不写。
   - `meta["coil_drive"]` 在 `scr` 时写 `"scr_data.dat prescribed, 11 circuits; VS3 and vessel passive; Ip from plasma circuit"`，默认时保持原字符串。
   - `switch` 只在 `ip_given` 时为真，`scr` 下 `ip_given` 恒为 `None`。所以虚拟场、导体冻结、`--bnd-motion` 都不会进 `scr` 路径。
   - 互斥检查在 `run` 开头（见第 0 节）。

3. **`tools/scenario_overlay.py`**：见第 4 节。

4. **`tools/scr_compare.py`**：读 `history.csv` 和 `scr_data.dat`，在每一行的 `t_s` 上用 `np.interp` 得 `Ip_ref`、`I_ref[k]`（×10⁶），写 `scr_compare.csv`，打印汇总。`history.csv` 的列不改。

5. **`tests/dina/test_coil_drive_scr.py`**：
   - 随机正定 `M` 上，`step_prescribed_coils` 返回的前 11 路与给定值逐位相等，被动行和等离子体行残差 < 1e-12（相对）。
   - `n_act = 0` 时与 `step_with_plasma` 结果相同。
   - `scr` 与 `ip_schedule="upstream"`、`bnd_motion=True`、`ptoke0_eu_m != 0.50`、`checkpoint_at`、`restart` 各自同时给时抛 `ValueError`。
   - `main([])` 解析出 `coil_drive == "kmc"`。
   - 设了 `DINA_ROOT` 时：overlay 输出能被 `load_scenario` 读；`tt_kavin_s == 3.5`、`tt_rampup_s == 5.6`、`ip_div_A == 2.95e6`、`ics1_eob_A == 16800`、`bt0_T == 2.65`；`general_data.dat` 不在输出里；`coils_Aturns(0.0)` 等于 1a 表第一行 ×10⁶；全表 `max|I|/turns ≤ curr_max`。

先前几轮方案里"不把线圈电流设成 `scr_data`"的约束，只在 `--coil-drive scr` 下解除。15MA 和 ohmic 不受影响。

## 6. 开关与回归（改完、跑 1a 之前）

线程都限制为 1（`OPENBLAS/MKL/NUMEXPR/VECLIB/OMP`）。

- `pytest tests/dina -q`：N + 新增条数，全过。
- **15MA**：`python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_scr --checkpoint 4.0 10.40 11.20`。不传 `--coil-drive`、`--ip-schedule`、`--ptoke0-eu`、`--bnd-motion`。要求：`history.csv` md5 是 `8cc7c2482366783476a9fc72c319ff50`；`csv_diff --key t_s --exact --strict-columns` 对 `runs/s0_15_seed/history.csv` 退出码 0（2551 行，135 列）；`summary.json` 与 `runs/s0_15_seed/summary.json` 逐键相同。
- **ohmic**：`python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1a_ohm130 --checkpoint 1.21 1.30`。要求对 `runs/s1q_vf130/history.csv` 每列 `n_diff = 0`。

两条都过才跑第 7 节。任一条不过，退回改动，不跑 1a。

## 7. 第一次测试：0 → 1.30 s

### 命令

```
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
DINA_ROOT=/home/nkuai/data/workarea/DINA-IMAS-iter
python tools/scenario_overlay.py --target $DINA_ROOT/machines/iter/Scenario_1a_2MA \
  --base $DINA_ROOT/machines/iter/7.5MA_30ka_ohmic --out runs/scen1a_root
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --end 1.30 \
  --out runs/s1a_scr130 2>&1 | tee runs/s1a_scr130.log
python tools/scr_compare.py --history runs/s1a_scr130/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130/scr_compare.csv
```

`--machine`、`--impurity`、`--dt-early 2 ms`、`--dt-2d`、`--nR 49`、`--nZ 97`、`--ptoke0-eu 0.50` 都用默认值，与 15MA 相同。从 t = 0 起跑，不续跑。ohmic 同长度的运行墙钟是 6–9 s。

### 为什么停在 1.30 s

0–1.098 s 是真空段，线圈电流全按表走，真空室感应电流由此定。1.098–1.200 s 是击穿（表上 `Ip` 0.001 → 0.0505 → 0.1 MA）。1.200 s 交给自由边界。1.30 s 多看 50 步交接后的行为。这三段是全程最容易断的地方，跑得也最快。

### 比什么

`scr_compare` 输出：

- `Ip_A` 对 `Ip_ref`：每行的绝对差、相对差；在表节点 1.15、1.20、1.25、1.30 s 列表。
- `I_c0…I_c10` 对 `I_ref[0…10]`：每路在全部行上的最大绝对差。
- 历史里已有的平衡量，在 1.10、1.15、1.20、1.25、1.30 s 列表：`eq_mode`、`confined`、`a_m`、`kappa`（参考 `elong_ref` = 1.1）、`Rmin_m`、`Rmax_m`、`Z_m`、`z_cur`、`lim_R`、`lim_Z`、`diverted`、`qmin`、`Te0_eV`、`ne0_m3`、`zeff`、`E_loop`、`I_VS3`、`g1`、`g2`（参考 `g1_ref`、`g2_ref`）。1a 没有 DINA 输出可比，所以这些只列不判，只有下面 A4 用到其中几列。

### 门槛（A0–A4 全过才跑更长）

- **A0** `summary.json` 的 `stopped == "completed"`，`t_reached_s == 1.30`，`history.csv` 651 行，没有 NaN 的 `Ip_A`。
- **A1** 每一行、每一路 `|I_c{k} − I_ref[k]| ≤ 1e-6` A·匝。两边用同一个 `np.interp`，预期是 0。
- **A2** 没有电压驱动的痕迹：日志里没有 KMC 抽取的输出；`Vff_*`、`Vfb_*`、`Vterm_*` 全为 0；`V_VS3` 全为 NaN；`summary.json` 没有 `supply_sat_fraction`，`coil_drive` 是 `scr` 那条字符串。
- **A3** `Ip_A` 为正，1.10–1.30 s 单调不减；1.20 s 和 1.30 s 两个节点上 `|Ip_A − Ip_ref| / Ip_ref ≤ 0.20`。20% 是本方案定的工程门槛，不是上游给的。
- **A4** 1.098 s 以后每一行 `confined = 1`，`0.3 < a_m < 2.5`，`Rmin_m ≥ 4.0`，`|z_cur| < 0.3 m`（VS3 在 3.502 s 前是 1000 Ω，等于开路，竖直位置没有任何反馈）。

A3 或 A4 不过：记下第一次越界的时刻和那一行，停。本方案不调参数、不换输入、不加 VS 反馈。下一份方案再定原因。

## 8. 之后两段（各自从 t = 0 起跑，门槛不过就停）

- **B：0 → 3.60 s**，`--out runs/s1a_scr360`。越过 `t_tran2D = 3.5 s` 进入 `equil2`，也越过 VS3 电阻在 3.502 s 的切换。门槛：A0–A2 照旧（行数按 2 ms 步长算）；1.5、2.0、2.5、3.0、3.5 s 节点上 `Ip` 相对差 ≤ 10%；1.5 s 以后 `eq_mode == "free"`；A4 的几何条件照旧。
- **C：0 → 6.00 s**，`--out runs/s1a_scr600`。到爬升结束（5.6 s，2.1 MA）。门槛：5.6 s `Ip` 相对差 ≤ 10%；`kappa` 对 `elong_ref`（5.6 s 起 1.0）只列不判；其余同 B。
- **D：0 → 66 s** 不在本方案。C 过了以后另写，那时再定平顶上要比哪些量。

## 9. 不做的事

- 不用 `volt.dat` 驱动，不构造 KMC，不加 VS3 或任何电压反馈。
- 不读 `general_data.dat`，不用 1a 的 `dina_data.dat` 机器描述。
- 不动 ohmic 那套：虚拟场（1.200 s 交接）、导体冻结、`--bnd-motion` 打印、`--ip-schedule upstream`、`--ptoke0-eu 1.60`。不重开 S1 系列的实验。
- 不给定 `Ip`。`Ip` 是要拿去和表比的结果。
- 第一次测试里不加第二处物理改动（不换电导率、不改输运、不改网格）。
- 不合入 `main`，不开 PR。

## 10. 风险

- **竖直不稳定。** 没有 VS 反馈。1a 前 3.5 s `elong_ref` 是 1.1，靠内壁限制，增长率应当小，但没有算过。A4 的 `|z_cur|` 门槛就是为它设的。
- **击穿和交接用的是 15MA 那条路**（`Ip` 由回路解、`ptoke0` 半径 0.50 m、1.2 s 不加虚拟场）。它在 15MA 上能过 1.2 s，在 2 MA、0.1 MA 交接上没有试过。
- **借来的密度、ECH、VS3 电阻是 7.5MA 场景的值。** `Ip` 偏差可能有一部分来自这里，第 4 节的清单要跟结果一起报。
- **上游 KMC 跟踪不完美。** DINA 里线圈实际电流会偏离 `scr_data.dat`。完美跟踪下 `Ip` 与表的差，不能直接当成 CEDES 等离子体模型的误差。
