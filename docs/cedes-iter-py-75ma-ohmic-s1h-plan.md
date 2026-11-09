---
cursor:
  subagentId: "bc-d2ae0806-2980-52f5-b899-21f0f9f313fe"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十二份方案（S1h：更正 S1g 的上游行号，照原样实现 1.100–1.202 s 给定等离子体电流）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `61a8443`。`61a8443` 相对 `44c4937` 只多了两份 markdown（S1g 方案和说明里的 S1g 一节），所以下文 CEDES 行号对 `61a8443` 和 `44c4937` 都成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3a7a62abd267f8bd87d2c892b2962ac338`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「击穿圆用上游半径」一节为准（`runs/s1f_eu`、`runs/s0_15_eu`），B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。S1g 方案（`docs/cedes-iter-py-75ma-ohmic-s1g-plan.md`）原文不删不改，本文是它的替代版。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不拟合增益，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，不读 `scr_data` 的 Ip 波形来给等离子体电流，VS3/VS4 不动，不加无条件锁存，不给 zhib 加上下限，不放宽门槛，不改 R12 的定义（`tau_e` 仍是 W/P_oh）。第四种杂质的电荷数、冷却曲线、χ、`update_zhib`、`tau_conductive`、χ 的分母都不动。击穿圆半径不再动：ohmic 仍传 `--ptoke0-eu 1.60`，15MA 仍是 0.50。不在几何上加第二处改动。15MA 0–11.5 s 原有各列保持逐位相同。不进 4–10 s。不合并，不开 PR。

给定等离子体电流只到 1.202 s。线圈和真空室在给定段里照样由电路解。`--ip-schedule` 默认 `circuit`，15MA 不传，逐位不变。ohmic 传 `--ptoke0-eu 1.60 --ip-schedule upstream`。判据是 F3、F4。B1 过是构造出来的，不是证据。F3 或 F4 不对时不做第二处改动。

## 0. 结论

1. **S1g 停机的原因是我在 §0.1 写错了两个行号，不是源码和时间表不符。** 我自己在 `91f28d3` 上读了 `n_matlab_kav.f:265-268`，和实现者报的一样：

   ```
   265|           t_end=1.2d3 
   266|!           read (41,*)
   267|           tt_br=101.99d0
   268|           
   ```

   265 行尾有一个空格，268 是只有空格的空白行。S1g §0.1 把 `t_end=1.2d3` 写在 266、把 `tt_br=101.99d0` 写在 268，各错一行。正确的是 265、267。

2. **时间表不变。** §0.2 用到的只是这两行赋的值（`t_end` = 1200 ms，`tt_br` = 101.99 ms），不是它们的行号。值和 S1g 用的一样，所以每个数都不变，推导见 §0.2。1 kA 起，每步加 2 kA，1.198 s 是 99 kA，1.200 s 和 1.202 s 是 101 kA，1.204 s 起解电路。

3. **另外两处行号也一并改正**，这两处实现者判为「对」或「语句对，条件行号差 1」：
   - S1g 的 `494-502` 改为 `495-502`。494 是空行，`if(tt.gt.tt_end.and.tt.lt.t_end+0.5d0*tay)then` 在 495。
   - S1g 的 `508-514` 改为 `507-514`。`if(i_imp.eq.2)then` 在 507，`i_imp=1` 在 510，`ksteps=ksteps+1` 在 512，`tpl=tpl_init+d_tpl*(ksteps-1)` 在 514。

   其余行号我也对过，都和 S1g 相同（§0.1 的表）。

4. **实现片和 S1g §2 一样**，只是行号用更正后的，运行目录叫 `runs/s1h_ip`。第 0 步只重跑 P0 的 `sed`，用更正后的行号列表，并逐字预测每一行的内容（§1）。P1、P2 在说明的 S1g 一节里已经是「对」，重跑只是为了把打印贴进新一节。

### 0.1 上游源码（只读，更正后）

和 S1g §0.1 不同的行加粗。

| 位置 | 内容 | 作用 |
| --- | --- | --- |
| `n_matlab_kav.f:2427` | `next=1` | `read_data_c` 写死 |
| `n_matlab_kav.f:2430-2431` | `tt=0.d0`，`tay=2.d0` | 时间从 0 起，步长 2 ms |
| `n_matlab_kav.f:2610` | `tpl=1.d0` | 初始电流 1 kA |
| `a_dina.f:125` | `call read_data()` | 第一次调用时无条件执行 |
| **`n_matlab_kav.f:265, 267`** | `t_end=1.2d3`，`tt_br=101.99d0` | 写死，单位 ms。264、266 是注释掉的 `read (41,*)`，268 是空白行 |
| `n_matlab_kav.f:279-284` | `tpl_init=tpl`，`tt_end=t_end-tt_br`，再各加 `tt` | `tt_end` = 1098.01 ms，`t_end` = 1200 ms |
| `n_matlab_kav.f:293` | `tpl_imp=tpl+100.d0` | 终值 101 kA |
| `n_matlab_kav.f:405` | `if(tt.gt.tt_end.and.i_imp.eq.0)then` | 第一次进给定段，tt = 1100 |
| `n_matlab_kav.f:414` | `nsteps=tt_br/tay` | 整型（`double.inc` 是 `implicit real *8 (a-h,o-z)`，n 开头为整型），int(50.995) = 50 |
| `n_matlab_kav.f:416` | `d_tpl=(tpl_imp-tpl_init)/float(nsteps)` | 100/50 = 2 kA |
| `n_matlab_kav.f:421, 423, 431` | `tpl=tpl_init`，`call ptoke0()`，`ksteps=1` | tt = 1100 这一步是 1 kA |
| **`n_matlab_kav.f:495-502`** | 495 `if(tt.gt.tt_end.and.tt.lt.t_end+0.5d0*tay)then`；496 `i_imp=i_imp+1`；497–498 `ksteps.eq.nsteps` 时 `i_imp=1` | 到第 50 步后不再加 |
| **`n_matlab_kav.f:507-514`** | 507 `if(i_imp.eq.2)then`；510 `i_imp=1`；512 `ksteps=ksteps+1`；514 `tpl=tpl_init+d_tpl*(ksteps-1)` | 每步加 2 kA |
| `n_matlab_kav.f:535` | `call ptoke0()` | 用新的 `tpl` 铺圆盘 |
| `n_matlab_kav.f:642-656` | `tt.gt.t_end-0.5d0*tay` 时 `i_imp=0`、`key_equil=0`、`i_en2=1`、`go to 1001` | tt = 1200 那次调用切换 |
| `n_matlab_kav.f:662` | `1001  continue` | 切换后落到这里 |
| `n_matlab_kav.f:687` | `if(i_en2.gt.1) go to 2323` | 之后的调用不再走 690 |
| `n_matlab_kav.f:690-692` | `ksteps=ksteps+1`，`tpl=tpl_init+d_tpl*(ksteps-1)` | 只在切换那次执行：ksteps = 51，101 kA |
| `n_matlab_kav.f:849, 872` | `call ptoke1()`，`if(it1.ne.0.and.niter.lt.200)go to 1` | 切换那次不调 `tpl_cal` |
| `n_matlab_kav.f:1019` | `ntay=0` | 切换那次清零 |
| `n_matlab_kav.f:1161` | `2323	continue` | 之后每次调用从这里起 |
| `a_dina.f:465-466` | `ntay=ntay+1`，`tt=tt+tay` | 每次调用末尾加一 |
| `n_matlab_kav.f:1812` | `call tpl_cal()` | 2323 之后每次调用都算 |
| `ndop1_new2_400.f:372-375` | `n_dif.eq.0` 时 `ZDM=tpl*4.*PI/( 10.*F(n) )` | 先按当前 `tpl` 给边界值 |
| `ndop1_new2_400.f:415-419` | `ntay.gt.next` 时 `ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100. )` | 磁链守恒 |
| `ndop1_new2_400.f:433-434` | `tpl_tor=-coef*c2(n)*psi(n)`；`if(ntay.gt.next)tpl=tpl_tor` | `ntay ≤ 1` 时 `tpl` 不变 |
| `ndop1_new2_400.f:1839-1840` | `pll0=pll`，`tpl0=tpl` | `time_step` 存上一步的 L、I |
| `a_dina.f:416-430` | `tt.le.tt_kavin` 调 `equil`，否则 `equil2`（`ih_imas.eq.4` 且 `i_en.eq.1` 时先调 `equil3`） | `tt_kavin` 只选子程序，不碰 `tpl` |
| `src/include/double.inc:1` | 制表符 + `implicit real *8 (a-h,o-z)`，行尾 CR | `nsteps`、`ksteps`、`ntay`、`next` 都是整型 |

`tt_kavin`：ohmic 是 1.3 s（`machines/iter/7.5MA_30ka_ohmic/codeparam_dina.xml:4`，`dat/tt_kavin.dat` 写 1300），15MA 是 3.5 s。两者都晚于 1.204 s，不影响上表。

### 0.2 逐步时间表（不变）

时间表只用到 `t_end`、`tt_br` 的值。265、267 行赋的值就是 S1g 用的 1200 和 101.99，所以每个数都和 S1g §0.2 相同。下面从更正后的行重算一遍，以便核对：

- `read_data` 在 tt = 0 时执行（`:2430`），`:281-284` 给出 `tt_end` = 0 + (1200 − 101.99) = 1098.01 ms，`t_end` = 0 + 1200 = 1200 ms。
- `nsteps` = int(101.99 / 2) = int(50.995) = 50（`:414`，整型）。`d_tpl` = (101 − 1)/50 = 2 kA（`:293, 416`）。
- tt 每次加 2（`a_dina.f:466`），是整数，double 里精确。tt = 1098 时 1098 > 1098.01 不成立，仍是真空。tt = 1100 是第一次进 `:405`。
- tt = 1100：`:405-431` 给 `tpl` = 1，`ksteps` = 1，`i_imp` 仍是 0。`:495` 成立，`i_imp` = 1；1 ≠ 50。`:507` 不成立。**1 kA。**
- tt = 1102 … 1198（第 k 次，k = 2…50）：`:495` 让 `i_imp` = 2，`ksteps` ≠ 50；`:507-514` 让 `i_imp` = 1，`ksteps` = k，`tpl` = 1 + 2(k − 1)。k = 50（tt = 1198）时 **99 kA**。
- tt = 1200：`:495` 成立（1200 < 1201），`i_imp` = 2，但 `ksteps` = 50 = `nsteps`，`:498` 让 `i_imp` = 1，`:507` 不成立。`:642` 成立（1200 > 1199），`i_en2` = 1，跳到 `:662`。`:687` 不跳（`i_en2` = 1），`:690-692` 让 `ksteps` = 51，`tpl` = 1 + 2·50 = **101 kA**。`:1019` 让 `ntay` = 0，`a_dina.f:465` 加到 1。
- tt = 1202：`i_en2` 在 `:222` 加到 2 以上，`:687` 跳到 2323。`ntay` = 1，不大于 `next` = 1，`tpl_cal` 不改 `tpl`（`ndop1_new2_400.f:434`）。**101 kA。**
- tt = 1204：`ntay` = 2 > 1，`tpl` = `tpl_tor`，**解电路**。

| 上游 tt (ms) | 走到的行 | ksteps | tpl (kA) | CEDES `t_s` |
| --- | --- | --- | --- | --- |
| 1098 | `tt ≤ tt_end`，仍是真空 | – | – | 1.098（放入） |
| 1100 | 405–431、495–502 | 1 | 1 | 1.100 |
| 1102 | 495–502、507–514 | 2 | 3 | 1.102 |
| 1100 + 2(k−1) | 同上 | k | 1 + 2(k−1) | 1.100 + 0.002(k−1) |
| 1198 | 同上 | 50 | 99 | 1.198 |
| 1200 | 497–498 不再加；642–656 切换；690–692 | 51 | 101 | 1.200 |
| 1202 | 687→2323；`ntay` = 1，`tpl_cal` 不改 | 51 | 101 | 1.202 |
| 1204 | `ntay` = 2 > `next`，`tpl = tpl_tor` | – | 电路解 | 1.204 |

CEDES 的对应关系和 S1g 相同：等离子体在 t = 1.098 s 以 `Ip = 1.0e3` A 放入（`a_dina.py:539`），第一步 1.098→1.100 s 的结果记在 `t_s` = 1.100 的行上。

公式（CEDES，`t_new` = 这一步结束的时间，单位 s）：

- k = round((`t_new` − 1.100)/0.002) + 1。
- 1 ≤ k ≤ 50：Ip = 1000 + 2000·(k − 1) A。
- k = 51 或 52（1.200 s、1.202 s）：Ip = 101000 A。
- 其余：不给定，照常解电路。

只在 `dt_early` = 2 ms 时成立（上游 `tay` = 2 ms）。

### 0.3 和 CEDES 现在的值对比（不变）

`runs/s1f_eu`（1.60 m 圆，电路解），说明 S1g 一节的 P2 已核对：

| `t_s` | CEDES Ip (MA) | 上游 tpl (MA) |
| --- | --- | --- |
| 1.198 | 0.1247 | 0.099 |
| 1.200 | 0.1582 | 0.101 |
| 1.202 | 0.1122 | 0.101 |
| 1.204 | 0.0841 | 电路解 |

我推断 1.200 s 多出的 57% 电流和随后贴到外侧限制器有关。这只是推断，由 F3、F4 判。

### 0.4 要更正的文字

在说明的新一节里写下面两句，S1g 方案原文不删：

- 「S1g 方案 §0.1 的 `n_matlab_kav.f:266, 268` 应为 `:265, 267`（266 是注释掉的 `read (41,*)`，268 是空白行）；`:494-502` 应为 `:495-502`，`:508-514` 应为 `:507-514`。赋值的数没有变，时间表不变。」
- S1g 给的更正句照旧有效（说明的 S1g 一节已写），行号范围 `405-431, 494-514` 改成 `405-431, 495-514`：「上游只在 1.100–1.202 s 给定 `tpl`（`n_matlab_kav.f:405-431, 495-514, 642-656, 687-692`；`ndop1_new2_400.f:415-434`）：1.100–1.198 s 从 1 kA 每步加 2 kA 到 99 kA，1.200、1.202 s 是 101 kA，1.204 s 起由 `tpl_cal` 解磁链守恒。`tt_kavin` 只选 `equil`/`equil2`（`a_dina.f:416-430`）。」

## 1. 第 0 步：只读核对，不改代码、不跑放电

在 nkuai 上。`DINA_ROOT` 的工作树是 `d68cd63`，不是 `91f28d3`，所以和 S1g 一样另外检出 `91f28d3` 到临时目录来读，不动 `DINA_ROOT`。CEDES 用 `61a8443` 的工作区。

```bash
U=/tmp/dina-91f28d3
git init -q $U && git -C $U fetch -q --depth 1 https://github.com/iterorganization/DINA-IMAS.git 91f28d3a7a62abd267f8bd87d2c892b2962ac338 && git -C $U checkout -q FETCH_HEAD
git -C $U rev-parse HEAD
sed -n '264,268p' $U/src/scenario/n_matlab_kav.f | cat -A
sed -n '279,284p;293p;405p;414p;416p;421p;423p;431p;495,502p;507p;510p;512p;514p;535p;642,656p;662p;687p;690p;692p;1019p;1161p;1812p;2427p;2430,2431p;2610p' $U/src/scenario/n_matlab_kav.f
sed -n '372,375p;415,419p;433,434p;1839,1840p' $U/src/scenario/ndop1_new2_400.f
sed -n '125p;416,430p;465,466p' $U/src/scenario/a_dina.f
head -1 $U/src/include/double.inc | cat -A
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

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：`rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。
- **P0b**：`sed -n '264,268p' | cat -A` 打出的五行依次是

  ```
  !           read (41,*)$
             t_end=1.2d3 $
  !           read (41,*)$
             tt_br=101.99d0$
             $
  ```

  第二行行尾 `$` 前有一个空格，第五行只有空格。
- **P0c**：第二条 `sed` 打出的每一行和 §0.1 表里对应位置写的语句一致（空白、注释行不算，制表符缩进不算）。`double.inc` 第一行是 `^Iimplicit real *8 (a-h,o-z)^M$`。
- **P1**：`step_with_plasma` 定义在 `cedes/dina/circuit.py:25`，`cedes/dina/` 里只在 `a_dina.py:127`（`_one_equil` 内）和 `:752`（椭圆支）调用。
- **P2**：`G n` 是 55。1.098 s 的 `phase` 是 `vacuum`，1.100–1.206 s 都是 `break`。1.198、1.200、1.202、1.204 s 的 `Ip_A` 换成 MA 后是 0.1247、0.1582、0.1122、0.0841。
- **P3**（报告）：1.100–1.198 s 的 `eq_mode` 是 `ellipse`，1.200–1.206 s 是 `free`（说明 S1g 一节已有，照抄对比）。

判定：

- P0a、P0b 不对：停，写出对不上的行，不改代码。
- P0c 某一行语句不对：停，写出那一行。如果只是行号差、语句在相邻一两行，而且不是 `:265, 267, 293, 414, 416, 514, 692, 2427, 2431, 2610` 这几处赋值，就照写差几行，不停。时间表只依赖这几处赋值的值和 §0.2 推导用到的控制流条件。
- P1 不对：停，写出多出来或少了的调用位置。
- P2 不对：停。时间网格不是 2 ms，§0.2 的 k 对不上行。

## 2. 改动：1.100–1.202 s 按上游时间表给等离子体电流

和 S1g §2 相同，只有这一件事。函数和参数都是为它加的。行号是 `61a8443` 的。

### 2.1 `cedes/dina/circuit.py`

新函数 `step_prescribed_ip(M, resistance, I, voltage, dt, mutual, inductance, Ip_new, psi_c_old)`，返回 `(i_new, ip_new, psi_c, psi_p)`，和 `step_with_plasma` 的前四个返回值同一含义：

- 线圈和真空室的方程与 `step_with_plasma` 的前 n 行相同，只把 Ip 移到右边：`(M + dt·diag(R)) i_new = psi_c_old + dt·V − mutual·Ip_new`。
- `psi_c = M @ i_new + mutual * Ip_new`，`psi_p = inductance * Ip_new + mutual @ i_new`。`psi_p` 留给 1.204 s 第一次解电路用，对应上游的 `pll0·tpl0`（`ndop1_new2_400.f:419, 1839-1840`）。
- 不用 `resistance_p`、`I_bootstrap`。docstring 写一句：上游 1.100–1.202 s 的 `tpl` 是给定的（`n_matlab_kav.f:514, 692`），线圈照样由电路解。

`step_with_plasma`、`step_conductors`、`flux_residual` 不动。

### 2.2 `cedes/dina/a_dina.py`

- 模块级函数 `_upstream_tpl_A(t_new: float) -> float | None`，按 §0.2 的公式。上面一行注释写出处：`read_data_c` 的 `tpl = 1`、`tay = 2`（`n_matlab_kav.f:2610, 2431`），`t_end = 1200`、`tt_br = 101.99`（`:265, 267`），`tpl_imp = tpl + 100`、`nsteps = tt_br/tay`（`:293, 414-416`），每步加 `d_tpl`（`:507-514`），切换那一步 `:690-692`，`next = 1` 时 `tpl_cal` 再保持一步（`ndop1_new2_400.f:434`）。k 用 `round`，并要求 |`t_new` − (1.100 + 0.002(k−1))| < 1e-9，否则返回 None。
- `run(...)` 在 `ptoke0_eu_m` 后面加关键字参数 `ip_schedule: str = "circuit"`。值不是 `"circuit"` 或 `"upstream"` 就 `ValueError`。`"upstream"` 且 |`dt_early` − 2e-3| > 1e-12 也 `ValueError`。
- 主循环里，在 `:747-748` 的分支前算一次 `ip_given = _upstream_tpl_A(t + dt) if ip_schedule == "upstream" else None`。
- 椭圆支（`:752`）：`ip_given` 不是 None 时调 `step_prescribed_ip(..., ip_given, psi_c)`，否则照旧调 `step_with_plasma`。之后铺电流、`found` 的判断都不动。
- 自由边界支（`:775`）：把 `ip_given` 传给 `equil_step(..., ip_fixed=ip_given)`，再传给 `_one_equil`（`:115`）。`_one_equil` 在 `ip_fixed` 不是 None 时调 `step_prescribed_ip`（替换 `:127` 那次调用），残差只算线圈和真空室那 n 行（`flux_residual` 的 `resid_c`），`r_p` 记 0。`ip_fixed` 默认 None，默认时每一行代码路径都和现在一样。`equil_step` 末尾重算 `psi_c`、`psi_p` 的几行不动。
- `main`：`p.add_argument("--ip-schedule", choices=("circuit", "upstream"), default="circuit")`，`run(..., ip_schedule=args.ip_schedule)`。
- 其余都不动：放入时的 `Ip = 1.0e3`（`:539`）、`_paint_ellipse`、回退 `EqResult`、回退合成 ψ（`:550-551`）、`:748` 的分支条件（1.2、0.55、1.5）、`found.a > 0.3`、`_ellipse_zcur_live`、KMC、VS、`_fractions`、杂质、热导、`update_zhib`、`break_new_energy`（它照样用这一步的 Ip 和 `rp0` 算 P_oh）。history 和检查点不加列、不加键，`summary.json` 不加键。检查点在 1.30 s 之后，`--restart` 不会落在给定段里，不加检查。

`tests/dina/test_no_forcing.py` 会扫 `a_dina.py` 的文本：不要写出含 `integ` 的任何字（包括注释里的 integer、integrate），不要出现 `I[:11] = ...coils_Aturns`。时间表只给等离子体电流，线圈电流仍是解出来的。

### 2.3 测试

新文件 `tests/dina/test_ip_schedule.py`，四项：

- (a) 用 monkeypatch 把 `a_dina.run` 换成记录关键字参数的桩，`main(["--end", "0"])` 时 `ip_schedule == "circuit"`。
- (b) 同上，`main(["--end", "0", "--ip-schedule", "upstream"])` 时 `ip_schedule == "upstream"`。
- (c) `_upstream_tpl_A`：1.098 → None，1.1000000000000001 → 1000.0，1.102 → 3000.0，1.1980000000000002 → 99000.0，1.2000000000000002 → 101000.0，1.2020000000000002 → 101000.0，1.2040000000000002 → None，1.101 → None。
- (d) `step_prescribed_ip`：随机对称正定 M（n = 5）、正电阻、随机 V、`mutual`、`psi_c_old`，返回的 `ip_new` 等于给定值；把结果代回 `flux_residual`，`resid_c` 的最大绝对值 ≤ 1e-9·max|psi_c_old|。

改动前先在 `61a8443` 上跑一次 `pytest tests/dina -q`，记下通过项数 N（S1g 写的是 46）。`DINA_ROOT` 指向只读场景树，改动后 N + 4 项全绿。有不过的就停，不跑放电。

## 3. 回归和重跑

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_ip --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_eu/history.csv runs/s0_15_ip/history.csv --key t_s --exact --strict-columns
```

必须：退出码 0，2551 行，表头相同，每一列最大绝对差 0（nan 对 nan 算相等）。`summary.json` 的 `zhib_final` 仍是 0.45。不传 `--ip-schedule`，也不传 `--ptoke0-eu`。任何一条不成立就停，写出第一处有差的行和列。15MA 传 `--ip-schedule upstream` 不在这一片。

### 3.2 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1h_ip --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1f_eu/history.csv runs/s1h_ip/history.csv --key t_s --exact --strict-columns --tmax 1.099
python tools/ramp_compare.py runs/s1h_ip/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1h_ip/history.csv --t1 1.1
```

然后用 S1f 方案 §1 的 T 表脚本（`docs/cedes-iter-py-75ma-ohmic-s1f-plan.md:52-70`），把文件换成 `runs/s1h_ip/history.csv` 再打一次，和说明里 `runs/s1f_eu` 的 T 表并列。

### 3.3 预测（逐条写「对」或「不对」）

- **F0**：t ≤ 1.099 s 每一行每一列和 `runs/s1f_eu` 相同（真空段）。不对就停。
- **F1**：1.100–1.198 s 50 行的 `Ip_A` 等于 1000 + 2000(k − 1)，1.200 s 和 1.202 s 等于 101000，绝对差都 ≤ 1e-6 A。1.204 s 的 `Ip_A` 不等于 101000。不对就停，是实现错了。
- **F2**（报告）：1.100–1.212 s 每一行的 `eq_mode`、`a_m`、`Rmin_m`、`Rmax_m`、`lim_R`、`lim_Z`。1.200、1.202、1.204 s 三步的外迭代次数和通量残差。
- **F3**（主判据之一）：1.202 → 1.204 s 和 1.204 → 1.206 s 两步的 |ΔIp| 都 ≤ 0.02 MA。依据：上游在 1.204 s 从 `pll0·tpl0` 起解电路，CEDES 的 `psi_p` 由 `step_prescribed_ip` 按同样的 L·I 留下，接上时不应再有 S1f 那种 0.046 MA 的一步。1.198 → 1.200 s（2 kA）和 1.200 → 1.202 s（0）照写，注明是给定的，不判。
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
- F3 或 F4 不对：说明给定电流不是往外跑的唯一原因。照写，这一片不再加改动。交接里只写下一个待查的不一致：1.200 s `equil_step` 的初值 ψ 是回退圆的合成 ψ（`a_dina.py:550-551`），上游是 `ptoke0` 解出的 `pspl + psext`（`neqm.f:227`）。

### 3.5 报告项（不作门槛）

- §1 的 P0a–P3 打印，§0.1 的源码表，§0.2 的推导和时间表，§0.4 的两句更正，原样贴进说明。
- `runs/s1f_eu` 和 `runs/s1h_ip` 的 T 表并列。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄，因为 F0 保证真空段相同。E_loop 在 1.1 s、1.2 s 的值单独写出（S1f 是 0 和 −928 V/m）。
- 1.100–1.206 s 每一行的 `Te0_eV`、P_oh，和 `runs/s1f_eu` 并列（给定段里 P_oh 仍是 `rp0·Ip²`，Ip 变了，P_oh 和 Te0 会跟着变）。
- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A,zeff_mean`，和 `runs/s1f_eu` 同一时刻并列。

## 4. 完成的定义

- `pytest tests/dina -q` N + 4 项全绿；15MA 0–11.5 s 每一列 0 差；ohmic F0、F1 成立。
- `runs/s1h_ip` 跑到 4.0 s，或按 §3.4 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「1.100–1.202 s 按上游给定电流（S1h，行号更正后）」。内容：§0.1 源码表，§0.2 推导和时间表，§0.4 两句更正（旧文字不删），§1 的 P0a–P3，§3.1 回归，F0–F8，§3.4 的结局，§3.5 的报告项和 B/R 表。R12 那一行照实填 dW/dt/P_oh。原有各节（包括 S1g 一节）不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/dina/circuit.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做

- 15MA 传 `--ip-schedule upstream`。上游 15MA 走同一段代码，但要单独回归、单独一片。
- 把给定段延长到 1.3 s 或 `tt_kavin`。源码不支持（§0.2）。
- 击穿圆半径的任何改动，或几何上的第二处改动。
- 1.208–1.50 s 回到椭圆支（`:748` 的 `a <= 0.55 and t < 1.5`），以及 1.1–1.2 s 的回退合成 ψ（`:550-551`）。
- 为把 B1、B2 拉回门槛而重调任何东西。
- 把线圈电流钉到 `scr_data`。
- 杂质电荷数、χ、`update_zhib`、R12。
- 4–10 s 不开始。
