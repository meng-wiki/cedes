---
cursor:
  subagentId: "bc-da1db1ba-cbeb-5a1f-8d36-5701695b5c16"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十一份方案（S1g：1.100–1.202 s 按上游给定等离子体电流）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `44c4937`。下文 CEDES 行号对 `44c4937` 成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「击穿圆用上游半径」一节为准（`runs/s1f_eu`、`runs/s0_15_eu`），B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不拟合增益，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，不读 `scr_data` 的 Ip 波形来给等离子体电流，VS3/VS4 不动，不加无条件锁存，不给 zhib 加上下限，不放宽门槛，不改 R12 的定义（`tau_e` 仍是 W/P_oh）。第四种杂质的电荷数、冷却曲线、χ、`update_zhib`、`tau_conductive`、χ 的分母都不动。击穿圆半径不再动：ohmic 仍传 `--ptoke0-eu 1.60`，15MA 仍是 0.50。不在几何上加第二处改动。15MA 0–11.5 s 原有各列保持逐位相同。不进 4–10 s。不合并，不开 PR。

## 0. 结论

1. **上游确实给定 `tpl`，但只给到 1.202 s，不是到 1.3 s。** 上一份方案 §0.3 和说明末尾交接写的「1001 之后的自由边界段照样加（`:690-692`），一直到 `tt_kavin` = 1.3 s」与源码不符。`:690-692` 只在切换的那一次调用里执行一次（那次 `i_en2 = 1`）。之后每次调用 `i_en2 > 1`，`:687` 直接跳到 `2323`，`tpl` 在 `:1812` 由 `tpl_cal()` 算。`tpl_cal` 在 `ntay ≤ next`（`next = 1`）时不改 `tpl`，在 `ntay > next` 时取磁链守恒解出的 `tpl_tor`。所以 1.200 s、1.202 s 是 101 kA，1.204 s 起上游解电路。`tt_kavin` 只在 `a_dina.f:416-430` 选择调 `equil` 还是 `equil2`，不碰 `tpl`。源码行见 §0.1。
2. **时间表能从源码写出来，不需要编。** 1.100–1.198 s 的第 k 行（k = 1…50）是 `tpl = 1 + 2(k − 1)` kA，1.200 s 和 1.202 s 都是 101 kA，1.204 s 起不给定。逐行推导见 §0.2。
3. **实现片只改这一处：在 1.100–1.202 s 这 52 行里，等离子体电流用上游时间表；线圈和真空室照样解电路，只去掉等离子体那一行。** 加标志 `--ip-schedule {circuit,upstream}`，默认 `circuit`，即现在的电路解。15MA 不传，逐位不变。上游的 15MA 走的也是同一段代码（`read_data_c` 写死这些常数，与场景无关），但这一片不给 15MA 开。
4. **B1 在这一片按构造就会过（1.2 s = 0.101 MA），不能当证据。** 1.198→1.200 s 和 1.200→1.202 s 两步的 |ΔIp| 也是构造出来的（2 kA 和 0）。真正要看的是 1.202→1.204 s 和 1.204→1.206 s 两步，也就是第一次重新解电路的那两步（F3），以及 1.25 s、1.50 s 的几何（F4，与上一片 E4 相同）。

### 0.1 上游源码（只读）

| 位置 | 内容 | 作用 |
| --- | --- | --- |
| `n_matlab_kav.f:2427` | `next=1` | `read_data_c` 写死 |
| `n_matlab_kav.f:2430-2431` | `tt=0.d0`，`tay=2.d0` | 时间从 0 起，步长 2 ms |
| `n_matlab_kav.f:2610` | `tpl=1.d0` | 初始电流 1 kA |
| `a_dina.f:125` | `call read_data()` | 第一次调用时无条件执行 |
| `n_matlab_kav.f:266, 268` | `t_end=1.2d3`，`tt_br=101.99d0` | 写死，单位 ms |
| `n_matlab_kav.f:279-284` | `tpl_init=tpl`，`tt_end=t_end-tt_br`，再各加 `tt` | `tt_end` = 1098.01 ms，`t_end` = 1200 ms |
| `n_matlab_kav.f:293` | `tpl_imp=tpl+100.d0` | 终值 101 kA |
| `n_matlab_kav.f:405` | `if(tt.gt.tt_end.and.i_imp.eq.0)` | 第一次进给定段，tt = 1100 |
| `n_matlab_kav.f:414` | `nsteps=tt_br/tay` | 整型（`double.inc` 是 `implicit real*8 (a-h,o-z)`，n 开头为整型），int(50.995) = 50 |
| `n_matlab_kav.f:416` | `d_tpl=(tpl_imp-tpl_init)/float(nsteps)` | 100/50 = 2 kA |
| `n_matlab_kav.f:421, 423, 431` | `tpl=tpl_init`，`call ptoke0()`，`ksteps=1` | tt = 1100 这一步是 1 kA |
| `n_matlab_kav.f:494-502` | `i_imp=i_imp+1`；`ksteps.eq.nsteps` 时 `i_imp=1` | 到第 50 步后不再加 |
| `n_matlab_kav.f:508-514` | `i_imp.eq.2` 时 `ksteps=ksteps+1`，`tpl=tpl_init+d_tpl*(ksteps-1)` | 每步加 2 kA |
| `n_matlab_kav.f:535` | `call ptoke0()` | 用新的 `tpl` 铺圆盘 |
| `n_matlab_kav.f:642-656` | `tt.gt.t_end-0.5d0*tay` 时 `key_equil=0`、`i_en2=1`、`go to 1001` | tt = 1200 那次调用切换 |
| `n_matlab_kav.f:687` | `if(i_en2.gt.1) go to 2323` | 之后的调用不再走 690 |
| `n_matlab_kav.f:690-692` | `ksteps=ksteps+1`，`tpl=tpl_init+d_tpl*(ksteps-1)` | 只在切换那次执行：ksteps = 51，101 kA |
| `n_matlab_kav.f:849, 872` | 定 `tpl` 的 `ptoke1` 迭代 | 切换那次不调 `tpl_cal` |
| `n_matlab_kav.f:1019` | `ntay=0` | 切换那次清零 |
| `a_dina.f:465-466` | `ntay=ntay+1`，`tt=tt+tay` | 每次调用末尾加一 |
| `n_matlab_kav.f:1812` | `call tpl_cal()` | 2323 之后每次调用都算 |
| `ndop1_new2_400.f:372-375` | `n_dif.eq.0` 时 `ZDM=tpl*4.*PI/(10.*F(n))` | 先按当前 `tpl` 给边界值 |
| `ndop1_new2_400.f:415-419` | `ntay.gt.next` 时 `ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100.)` | 磁链守恒 |
| `ndop1_new2_400.f:433-434` | `tpl_tor=-coef*c2(n)*psi(n)`；`if(ntay.gt.next)tpl=tpl_tor` | `ntay ≤ 1` 时 `tpl` 不变 |
| `ndop1_new2_400.f:1839-1840` | `pll0=pll`，`tpl0=tpl` | `time_step` 存上一步的 L、I |
| `a_dina.f:416-430` | `tt.le.tt_kavin` 调 `equil`，否则 `equil2` | `tt_kavin` 只选这两个子程序 |

`tt_kavin`：ohmic 是 1.3 s（`machines/iter/7.5MA_30ka_ohmic/codeparam_dina.xml:4`，`dat/tt_kavin.dat` 写 1300），15MA 是 3.5 s。两者都晚于 1.204 s，不影响上表。

### 0.2 逐步时间表

上游每次调用开始时的 `tt` 记作这一行的时间。CEDES 也这样记：等离子体在 t = 1.098 s 以 `Ip = 1.0e3` A 放入（`a_dina.py:539`，就是 `tpl = 1` kA），第一步 1.098→1.100 s 的结果记在 `t_s` = 1.100 的行上。

| 上游 tt (ms) | 走到的行 | ksteps | tpl (kA) | CEDES `t_s` |
| --- | --- | --- | --- | --- |
| 1098 | `tt ≤ tt_end`，仍是真空 | – | – | 1.098（放入） |
| 1100 | 405–431 | 1 | 1 | 1.100 |
| 1102 | 494、508–514 | 2 | 3 | 1.102 |
| 1100 + 2(k−1) | 同上 | k | 1 + 2(k−1) | 1.100 + 0.002(k−1) |
| 1198 | 同上 | 50 | 99 | 1.198 |
| 1200 | 497 不加；642 切换；690–692 | 51 | 101 | 1.200 |
| 1202 | 687→2323；`ntay` = 1，`tpl_cal` 不改 | 51 | 101 | 1.202 |
| 1204 | `ntay` = 2 > `next`，`tpl = tpl_tor` | – | 电路解 | 1.204 |

公式（CEDES，`t_new` = 这一步结束的时间，单位 s）：

- k = round((`t_new` − 1.100)/0.002) + 1。
- 1 ≤ k ≤ 50：Ip = 1000 + 2000·(k − 1) A。
- k = 51 或 52（1.200 s、1.202 s）：Ip = 101000 A。
- 其余：不给定，照常解电路。

常数都来自 §0.1：1000 A 是 `tpl` = 1 kA，2000 A 是 `d_tpl`，50 是 `nsteps`，101000 A 是 `tpl_imp`，1.202 s 是 `next` = 1 那一步。只在 `dt_early` = 2 ms 时成立（上游 `tay` = 2 ms）。

### 0.3 和 CEDES 现在的值对比

`runs/s1f_eu`（1.60 m 圆，电路解）对上游时间表：

| `t_s` | CEDES Ip (MA) | 上游 tpl (MA) |
| --- | --- | --- |
| 1.198 | 0.1247 | 0.099 |
| 1.200 | 0.1582 | 0.101 |
| 1.202 | 0.1122 | 0.101 |
| 1.204 | 0.0841 | 电路解 |

CEDES 在 1.200 s 比上游高 57%，然后两步掉回 0.084 MA。上游在 1.200、1.202 s 把电流按住，到 1.204 s 才从 `pll0·tpl0`（101 kA 和 1.202 s 的电感）开始解电路。同样的线圈场下，1.200 s 的电流少三分之一，向外的环向力也小。我认为这和 1.200 s 就贴到外侧限制器有关。这是推断，F3、F4 会判。

### 0.4 要更正的旧文字

下面几处写的是「一直加到 1.3 s」或「1001 之后照样加」，在说明新一节里写一句更正，原文不删：

- `docs/cedes-iter-py-75ma-ohmic-s1f-plan.md` §0.3。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md`「击穿圆用上游半径」末尾的交接句。

`docs/cedes-iter-py-75ma-ohmic-bd-plan.md:21` 写的是 1.098–1.2 s，没有说到 1.3 s，只是漏了 1.202 s 再保持一步。不算错，不更正。

更正句：「上游只在 1.100–1.202 s 给定 `tpl`（`n_matlab_kav.f:405-431, 494-514, 642-656, 687-692`；`ndop1_new2_400.f:415-434`）：1.100–1.198 s 从 1 kA 每步加 2 kA 到 99 kA，1.200、1.202 s 是 101 kA，1.204 s 起由 `tpl_cal` 解磁链守恒。`tt_kavin` 只选 `equil`/`equil2`（`a_dina.f:416-430`）。」

## 1. 第 0 步：只读核对，不改代码、不跑放电

在 nkuai 上。上游用 `release/3.4` 的 `91f28d3`（`--dina` 指的工作树如果不是这个提交，就另外 `git fetch` 这个分支到临时目录读）。CEDES 用 `44c4937` 的工作区，读已有的 `runs/s1f_eu/history.csv`。

```bash
U=<release/3.4 checkout at 91f28d3>
git -C $U rev-parse HEAD
sed -n '266p;268p;279,284p;293p;405p;414p;416p;421p;423p;431p;494,502p;508,514p;535p;642,656p;687p;690,692p;1019p;1812p;2427p;2430,2431p;2610p' $U/src/scenario/n_matlab_kav.f
sed -n '372,375p;415,419p;433,434p;1839,1840p' $U/src/scenario/ndop1_new2_400.f
sed -n '125p;416,430p;465,466p' $U/src/scenario/a_dina.f
head -3 $U/src/include/double.inc
grep -n "step_with_plasma" cedes/dina/*.py
python - <<'EOF'
import csv
rows = list(csv.DictReader(open("runs/s1f_eu/history.csv")))
sel = [r for r in rows if 1.0975 < float(r["t_s"]) < 1.2065]
print("G n", len(sel))
for r in sel:
    print("G", r["t_s"], r["phase"], r["eq_mode"], r["Ip_A"])
EOF
```

预测（逐条写「对」或「不对」，原样贴进说明新一节）：

- **P0**：`rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`，`sed` 打出的每一行和 §0.1 表里写的一致。`double.inc` 第一行是 `implicit real *8 (a-h,o-z)`。
- **P1**：`step_with_plasma` 只在 `cedes/dina/a_dina.py` 的两处调用（`:127` 在 `_one_equil` 里，`:752` 在椭圆支里），定义在 `cedes/dina/circuit.py:25`。
- **P2**：`G n` 是 55（1.098 到 1.206 s，步长 2 ms）。1.100–1.206 s 的 `phase` 都是 `break`。1.198、1.200、1.202、1.204 s 的 `Ip_A` 是 §0.3 表里的值。
- **P3**（报告）：1.100–1.206 s 每一行的 `eq_mode`。

判定：

- P0 不对：停。写出对不上的行，不改代码。时间表的公式以源码为准，源码与 §0.2 不同就不写这个公式。
- P1 不对：停，写出多出来或少了的调用位置。
- P2 不对：停。时间网格不是 2 ms，§0.2 的 k 对不上行。

## 2. 改动：1.100–1.202 s 按上游时间表给等离子体电流

只有这一件事。函数和参数都是为它加的。

### 2.1 `cedes/dina/circuit.py`

新函数 `step_prescribed_ip(M, resistance, I, voltage, dt, mutual, inductance, Ip_new, psi_c_old)`，返回 `(i_new, ip_new, psi_c, psi_p)`，和 `step_with_plasma` 的前四个返回值同一含义：

- 线圈和真空室的方程与 `step_with_plasma` 的前 n 行相同，只把 Ip 移到右边：`(M + dt·diag(R)) i_new = psi_c_old + dt·V − mutual·Ip_new`。
- `psi_c = M @ i_new + mutual * Ip_new`，`psi_p = inductance * Ip_new + mutual @ i_new`。`psi_p` 留给 1.204 s 第一次解电路用，对应上游的 `pll0·tpl0`。
- 不用 `resistance_p`、`I_bootstrap`。docstring 写一句：上游 1.100–1.202 s 的 `tpl` 是给定的（`n_matlab_kav.f:514, 692`），线圈照样由 `gen` 解。

`step_with_plasma`、`step_conductors`、`flux_residual` 不动。

### 2.2 `cedes/dina/a_dina.py`

- 模块级函数 `_upstream_tpl_A(t_new: float) -> float | None`，按 §0.2 的公式。上面一行注释写出处：`read_data_c` 的 `tpl = 1`、`tay = 2`（`n_matlab_kav.f:2610, 2431`），`tpl_imp = tpl + 100`、`nsteps = tt_br/tay`（`:293, 414-416`），切换那一步 `:690-692`，`next = 1` 时 `tpl_cal` 再保持一步（`ndop1_new2_400.f:434`）。k 用 `round`，并要求 |`t_new` − (1.100 + 0.002(k−1))| < 1e-9，否则返回 None。
- `run(...)` 在 `ptoke0_eu_m` 后面加关键字参数 `ip_schedule: str = "circuit"`。值不是 `"circuit"` 或 `"upstream"` 就 `ValueError`。`"upstream"` 且 |`dt_early` − 2e-3| > 1e-12 也 `ValueError`。
- 主循环里，在 `:747` 的分支前算一次 `ip_given = _upstream_tpl_A(t + dt) if ip_schedule == "upstream" else None`。
- 椭圆支（`:752`）：`ip_given` 不是 None 时调 `step_prescribed_ip(..., ip_given, psi_c)`，否则照旧调 `step_with_plasma`。之后铺电流、`found` 的判断都不动。
- 自由边界支（`:775`）：把 `ip_given` 传给 `equil_step(..., ip_fixed=ip_given)`，再传给 `_one_equil`。`_one_equil` 在 `ip_fixed` 不是 None 时调 `step_prescribed_ip`，残差只算线圈和真空室那 n 行（`flux_residual` 的 `resid_c`），`r_p` 记 0。`ip_fixed` 默认 None，默认时每一行代码路径都和现在一样。`equil_step` 末尾重算 `psi_c`、`psi_p` 的几行不动。
- `main`：`p.add_argument("--ip-schedule", choices=("circuit", "upstream"), default="circuit")`，`run(..., ip_schedule=args.ip_schedule)`。
- 其余都不动：放入时的 `Ip = 1.0e3`、`_paint_ellipse`、回退 `EqResult`、`:748` 的分支条件（1.2、0.55、1.5）、`found.a > 0.3`、`_ellipse_zcur_live`、KMC、VS、`_fractions`、杂质、热导、`update_zhib`、`break_new_energy`（它照样用这一步的 Ip 和 `rp0` 算 P_oh）。history 和检查点不加列、不加键，`summary.json` 不加键。检查点在 1.30 s 之后，`--restart` 不会落在给定段里，不加检查。

`tests/dina/test_no_forcing.py` 会扫 `a_dina.py` 的文本：不要写出含 `integ` 的任何字（包括注释里的 integer、integrate），不要出现 `I[:11] = ...coils_Aturns`。时间表只给等离子体电流，线圈电流仍是解出来的。

### 2.3 测试

新文件 `tests/dina/test_ip_schedule.py`，四项：

- (a) 用 monkeypatch 把 `a_dina.run` 换成记录关键字参数的桩，`main(["--end", "0"])` 时 `ip_schedule == "circuit"`。
- (b) 同上，`main(["--end", "0", "--ip-schedule", "upstream"])` 时 `ip_schedule == "upstream"`。
- (c) `_upstream_tpl_A`：1.098 → None，1.1000000000000001 → 1000.0，1.102 → 3000.0，1.1980000000000002 → 99000.0，1.2000000000000002 → 101000.0，1.2020000000000002 → 101000.0，1.2040000000000002 → None，1.101 → None。
- (d) `step_prescribed_ip`：随机对称正定 M（n = 5）、正电阻、随机 V、`mutual`、`psi_c_old`，返回的 `ip_new` 等于给定值；把结果代回 `flux_residual`，`resid_c` 的最大绝对值 ≤ 1e-9·max|psi_c_old|。

`DINA_ROOT` 指向只读场景树，`pytest tests/dina -q` 50 项全绿（46 + 4）。有不过的就停，不跑放电。

## 3. 回归和重跑

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_ip --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_eu/history.csv runs/s0_15_ip/history.csv --key t_s --exact --strict-columns
```

必须：退出码 0，2551 行，表头相同，每一列最大绝对差 0（nan 对 nan 算相等）。`summary.json` 的 `zhib_final` 仍是 0.45。不传 `--ip-schedule`，也不传 `--ptoke0-eu`。任何一条不成立就停，写出第一处有差的行和列。15MA 传 `--ip-schedule upstream` 不在这一片。

### 3.2 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1g_ip --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1f_eu/history.csv runs/s1g_ip/history.csv --key t_s --exact --strict-columns --tmax 1.099
python tools/ramp_compare.py runs/s1g_ip/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1g_ip/history.csv --t1 1.1
```

然后用 S1f 方案 §1 的 T 表脚本（`docs/cedes-iter-py-75ma-ohmic-s1f-plan.md:52-70`），把文件换成 `runs/s1g_ip/history.csv` 再打一次，和说明里 `runs/s1f_eu` 的 T 表并列。

### 3.3 预测（逐条写「对」或「不对」）

- **F0**：t ≤ 1.099 s 每一行每一列和 `runs/s1f_eu` 相同（真空段）。不对就停。
- **F1**：1.100–1.198 s 50 行的 `Ip_A` 等于 1000 + 2000(k − 1)，1.200 s 和 1.202 s 等于 101000，绝对差都 ≤ 1e-6 A。1.204 s 的 `Ip_A` 不等于 101000。不对就停，这是实现错了。
- **F2**（报告）：1.100–1.212 s 每一行的 `eq_mode`、`a_m`、`Rmin_m`、`Rmax_m`、`lim_R`、`lim_Z`。1.200、1.202、1.204 s 三步的外迭代次数和通量残差。
- **F3**（主判据之一）：1.202 → 1.204 s 和 1.204 → 1.206 s 两步的 |ΔIp| 都 ≤ 0.02 MA。依据：上游在 1.204 s 从 `pll0·tpl0` 起解电路，CEDES 的 `psi_p` 由 `step_prescribed_ip` 按同样的 L·I 留下，所以接上时不应再有 S1f 那种 0.046 MA 的一步。1.198 → 1.200 s（2 kA）和 1.200 → 1.202 s（0）照写，注明是给定的，不判。
- **F4**（主判据之二）：与 S1f 的 E4 相同。1.25 s 和 1.50 s 两行都满足 a ≥ 0.8 m 且 Rmin ≤ 6.5 m。S1f 是 a = 0.318 m、Rmin = 7.736 m 和 a = 0.300 m、Rmin = 7.766 m。依据是 §0.3 的推断，不是保证。
- **F5**（报告）：B1、B2、B3 和 `runs/s1f_eu` 并列。B1 写「过（给定，101 kA，不作证据）」。B2 是 1.204 s 起电路解出来的，照实写。
- **F6**（报告）：B4。1.5000000000000002 s 的 `eq_mode`。`:748` 没动。
- **F7**（报告）：1.3 s 十一路线圈相对 `scr_data` 的偏差，和 S1f 并列。线圈在给定段里仍是解出来的，看给定 Ip 有没有让它们偏得更多。
- **F8**（报告）：4.0 s 的 τ_E/τ_oh 和四个拆分数（`tau_cond/tau_oh`、P_cond/P_oh、P_rad/P_oh、dW/dt/P_oh），zhib 最小和最大及时刻，`zeff_mean` 在 2.0、3.0、4.0 s 的值。R12 不作预测。

### 3.4 停止条件

- `pytest` 有不过：停，不跑放电。
- §3.1 任何一条不成立：停。
- F0 或 F1 不对：停，查改动。
- 任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`、`no plasma current on the previous surfaces`）：停。写出 t、异常文字、最后三行的 `t_s,eq_mode,Ip_A,Te0_eV,a_m,Rmin_m,Rmax_m,lim_R,z_cur,dzdt`。不改第二处，不把给定段延长到 1.3 s，不改分支条件，不改回退 ψ，不换回 `circuit` 再跑别的东西。本片记「完成：停在 t = …」。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 全部重填，一个都不改。F3、F4 不对也照样填。有不过的就记「完成，未通过」。
- F3 或 F4 不对：给定电流不是往外跑的唯一原因。照写，不在这一片再加改动。交接里只写下一个待查的不一致：1.200 s `equil_step` 的初值 ψ 是回退圆的合成 ψ（`a_dina.py:550-551`），上游是 `ptoke0` 解出的 `pspl + psext`（`neqm.f:227`）。

### 3.5 报告项（不作门槛）

- §1 的 P0–P3 打印，§0.1 的源码表，§0.2 的时间表，§0.4 的更正句，原样贴进说明。
- `runs/s1f_eu` 和 `runs/s1g_ip` 的 T 表并列。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄，因为 F0 保证真空段相同。E_loop 在 1.1 s、1.2 s 的值单独写出（S1f 是 0 和 −928 V/m）。
- 1.100–1.206 s 每一行的 `Te0_eV`、P_oh，和 `runs/s1f_eu` 并列（给定段里 P_oh 仍是 `rp0·Ip²`，Ip 变了，P_oh 和 Te0 会跟着变）。
- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A,zeff_mean`，和 `runs/s1f_eu` 同一时刻并列。

## 4. 完成的定义

- `pytest tests/dina -q` 50 项全绿；15MA 0–11.5 s 每一列 0 差；ohmic F0、F1 成立。
- `runs/s1g_ip` 跑到 4.0 s，或按 §3.4 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「1.100–1.202 s 按上游给定电流」。内容：§0.1 源码表，§0.2 时间表，§0.4 更正句（旧文字不删），§1 的 P0–P3，§3.1 回归，F0–F8，§3.4 的结局，§3.5 的报告项和 B/R 表。R12 那一行照实填 dW/dt/P_oh。原有各节不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/dina/circuit.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做

- 15MA 传 `--ip-schedule upstream`。上游 15MA 走同一段代码，但要单独回归、单独一片。
- 把给定段延长到 1.3 s 或 `tt_kavin`。源码不支持（§0）。
- 击穿圆半径的任何改动，或几何上的第二处改动。
- 1.208–1.50 s 回到椭圆支（`:748` 的 `a <= 0.55 and t < 1.5`），以及 1.1–1.2 s 的回退合成 ψ（`:550-551`）。
- 为把 B1、B2 拉回门槛而重调任何东西。
- 杂质电荷数、χ、`update_zhib`、R12。
- 4–10 s 不开始。
