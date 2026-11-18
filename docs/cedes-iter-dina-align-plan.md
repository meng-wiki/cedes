# CEDES for ITER 按这一版 DINA 对齐：计划

写给 Meng。任务 CD-158。这一份只排工作顺序。不把“完全对齐”写成一轮可以改完。

改的是 Scenario_1a 那条放电，起点 commit `91a2b7f6a9cf22115f45f3141f2be368069c6298`（分支 `cursor/iter-scenario-1a-4000ms-8f51`）。代码放在新的 git worktree 里，不覆盖那棵工作树，也不动 DINA 克隆。Python 按源码重写，不把 Fortran 文件抄进仓库。控制器不移植、不修改。不做 PR，不 push codeup，不合并到 main。

对照文档是云端 `docs/cedes-iter-vs-dina-algorithms.md`。DINA 以 `/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow` 为准，含未提交改动，HEAD `ce65c8485f13950c39109fe85b46673c328c2808`。算例是这棵树里的 `machines/iter/15MA_40ka`。

每一项单独提交。提交说明写成“对齐：”加上这一项的名字。一项没提交之前不开始下一项。EXL-50U 的配置不走 `scenario.ramp_model: dina`，改动都关在这条分支里，不改 EXL 的默认求解。

## 明确不做

- 控制器：`t15_2.c`、KMC、电压饱和、垂直稳定、间隙反馈。工作流里仍然只是“电压在步进之前已经交给控制器”。`iter_15MA_40ka.yaml` 的 `scenario.control: prescribed` 保持线圈电流跟 `scr_data.dat`。
- 不用外部数组盖掉内部剖面。`dina_data.dat` 里 `k_ener_ext k_dens_ext k_ajb_ext` 是 `1 1 1`，standalone 初始化把它们丢掉，`a_dina.f` 把三个标志设成 0。`ENERGY_corr`、`dens_corr`、`ajb_corr` 不实现。
- 不打开已经关掉的燃尽爬降。CS1 每匝电流低于 `CS1_eob` 时，这一版 DINA 不置 `k_CS1`、`tt_eob`、`tt_dw`。CEDES 不去复现爬降支路，也不去复现那道闩锁。
- 不把 `cedes/dina/` 那套并行移植当成放电主路径。主路径仍是 `iter_discharge.run` 和 `coupling.step.advance`。
- 不改 DINA 源码，不重跑 DINA。

## 已经和这一版 DINA 对上、这一轮不改分段

15MA 的 `dina_data.dat` 没有 `phase_times` 段，所以 `n_matlab_kav.f` 用默认值：`t_end = 1200` ms，`tt_br = 101.99` ms，`time_end = 2.5e5` ms。初始化时若 `tt = 0`，则 `t_end = tt + t_end` 仍是 1200 ms。自由边界在 `tt > t_end − 0.5·tay` 时从 `ptoke0` 切到 `ptoke1`。`tt_kavin = 3500` ms 时 `equil` 换成 `equil2`。

CEDES 这份配置已经是：`t_eq_s = 1.2`，`t_2d_s = 3.5`，`tay` 的初值 2 ms。分段本身不再改。要改的是 3.5 s 之后的步长、每一步里面谁先谁后，以及三个方程。

## 步长：先写清楚，避免按死代码去对齐

`equil2`（`n_matlab_kav2.f` 约 1230 行）里有 `tay = tay * 1.2`，上限 `tay_simul`。15MA 的 `tay_simul = 10` ms。条件是 `ntay > next+1` 且 `ntay < next+30` 且 `tay < 0.99·tay_simul`。`next` 在 `equil` 初始化里写成 1（`n_matlab_kav.f` 约 2489 行），之后没有把 `next` 改到 3500 ms 那一步。`equil2` 开始时 `ntay` 已经大约是 1750，条件不成立。`vic_tay` 只把 `tay_simul` 读进公共块，不把 `tay` 改成 10。

所以这一版 15MA 的物理步长是全程 `tay = 2` ms，包括平顶。`tay * 1.2` 留在源码里，但不在这条路径上执行。对齐时不实现这段放大。

## 要对齐的项

顺序就是提交顺序。后面的项依赖前面的项已经进仓库。

### 1. 步长

DINA 在做什么：每个 `dina2` 步把 `tt` 增加 `tay`，`tay` 来自 `dina_data.dat` 的 2.0 ms，上面说明了为什么不会变成 8 ms 或 50 ms。

CEDES 现在：`iter_discharge.py` 的 `_dt_ms`。`ramp_model == dina` 时，1.2 s 以前用 `zerod_ms`（2），1.2–3.5 s 用 `phase_c_ms`（2），3.5 s 到 75 s 用 `ramp_ms`（8），75 s 以后用 `flat_ms`（50）。

改哪里：`cedes/iter_discharge.py` 的 `_dt_ms`。`ramp_model == dina` 时，3.5 s 之后也返回 2 ms，不再读 `ramp_ms` 和 `flat_ms`。`configs/iter_15MA_40ka.yaml` 的 `time.schedule` 改成和这条规则一致，避免配置文件还写着 8 和 50。legacy 斜坡（没有 `ramp_model: dina` 的配置）保持原样。

这一项不改 Grad–Shafranov、不改能量、不改电流扩散、不改调用顺序。

改之前要核对的只剩一件：`n_c` 和 `ntay` 的起点，确认 3500 ms 时 `ntay` 确实已经大于 `next+30`。`next = 1` 已经读到。

### 2. 一个时间步里的调用顺序

DINA，`tt ≤ 3500` ms，`equil`：零维粒子和能量（`en_01`、`to_0d`、`den_imp_0d`），然后 `ptoke0` 或临近 1.2 s 时 `ptoke1`。`omega = 1`。电路在这个函数后部。

DINA，`tt > 3500` ms，`equil2` 主路径（标号 2000 到 `goto 63` 之后）：

1. 用已经制好的 `ppx`、`pffx` 做 `ptoke1`，直到 `it1 = 0`，或内层 50 次、外层 `int_2000` 到 10 次。`omega = 0.33`。
2. 读杂质表，`dens_prog_dt`。
3. `ENERGY`。
4. `pp_calc`、`pff_calc`，然后 `DOPP` 调到 `DIFMF_3`。新的极向磁通这一拍不再送回 `ptoke1`。
5. `time_step` 推进一步电路。下一步的 `ptoke1` 才用新剖面。

CEDES 现在：`coupling/step.py` 的 `advance` 在一次映射里先冻住几何并推进温度，再把电流扩散的 `a0 + a1 u_b` 和 Grad–Shafranov、电路放进同一次 Newton。`FF'` 在外层 Anderson 里和 `ψ` 一起收敛。

改哪里：`cedes/coupling/step.py`，只在 ITER 的 dina 路径。3.5 s 之后改成上面 1–5 的顺序：平衡只用上一拍的 `p'` 和 `FF'`，能量和扩散在平衡之后，扩散结果存下来供下一拍。1.2–3.5 s 仍是自由边界加零维温度，对应 `equil` 的后半段，混合系数用 1，不在这一拍做一维 `ENERGY`。

这一项先把顺序和“滞后一拍”接上。方程仍可以暂时用 CEDES 现有的离散，提交说明里写明“顺序已对齐，方程还是 CEDES 的”。第 3、4、5 项再换方程。

改之前必须读完、上次没读完的：

- `equil` 标号 1001 之后到 `ptoke1` 的实际调用，确认 1.2–3.5 s 这一段里零维和自由边界谁先谁后。
- `it1` 在 `ptoke1` 里由哪些残差置位，外层 10 次和内层 50 次是否就是 15MA 在走的那个循环（`n_matlab_kav2.f` 1762 行附近）。

### 3. 电流扩散

DINA 的函数是 `ddunew0.f` 的 `DIFMF_3`，由 `DOPP` 间接调用。未知量是极向磁通 `dm0`。读到的系数是：

```text
sig_coef = 1.2 * 2/9 * 1e-7
sig0 = sig_coef * Te^1.5 * (dh1*sigk(i+1) + dh2*sigk(i))
```

`|sigk| ≤ 1e-3` 时 `sigk = 1/Zeff`。非感应项 `aj0 = aj0_ech + aj_cd`。自举乘子 `kbu` 被写成 0，右端不加 `ajb`。`ntay > 1` 时带环向磁通变化 `fi_dot`。轴上是 `x1*dm0(1) + x2*dm0(2) = x3`，`x3` 里留着轴附近的辅助电流。三对角在 `DIFMF_3_c` 1060–1096 行，这次还没有收成一条连续方程。

CEDES 现在：`cde/solver.py`，未知量 `u = −σ ψ`，`σ` 为 Sauter，自举按配置加入 `s_source`，`Ip = a0 + a1 u_b` 和平衡同一次 Newton。

改哪里：dina 路径改用新的 Python 函数，放在 `cedes/cde/` 下的新文件，不覆盖 EXL 仍在用的 `linear_response`。`coupling/step.py` 在第 2 项的滞后位置调用它。Sauter 自举在这条路径上关掉，和 `kbu = 0` 一致。`configs/iter_15MA_40ka.yaml` 里 `cde.bootstrap: sauter` 要改成和实现一致，避免配置还开着自举。

改之前必须读完：

- `sigk` 在进 `DIFMF_3` 之前由谁赋值。
- standalone 里 `aj0_ech` 和 `aj_cd` 是不是零。若不是零，把它们的剖面来源读出来再写进 Python。
- 1060 行之后的轴条件和下三角回代，写成 SI 下的等价离散。`sig_coef` 的 cgs 含义对不上就停在这项，不猜换算。

### 4. 平衡：右端、迭代、磁轴

DINA 的自由边界是 `ptoke1`（`neq0_sep_lim_32.f`）。未知量是 `ψ(i,j)`。外部磁通来自线圈格林函数和容器电流。混合

```text
ψ = omega * ψ_new + (1 - omega) * ψ_old
```

`equil` 里 `omega = 1`，`equil2` 里 `omega = 0.33`。`COEF = 10/(4π)`。电流由 `ppx`、`pffx` 插值，表从 `pp_calc`、`pff_calc` 来。

`pp_calc`（`ndop1_new2_400.f`）已经读到的两行是：

```text
p(i) = (Te + Ti) * ne * 200e-6
pp(i) = -(p(i) - p(i-1)) / (ha(i) * psi(i)) * 2π * rs0
```

`pff_calc` 只读到用 `pp` 和 `pff` 重算总电流的循环，`pff` 本身怎么写上，还没读完。

圆盘 `ptoke0`（`neqm.f`）：半径 `eu`，中心 `(r0,z0)`，盘内密度 `tpl/(π eu²)`，再乘 `tpl/TOK` 使离散电流等于 `tpl`。只在自由边界之前。

磁轴：`tt` 越过 `t_end` 时 `kzref = krref = 1`。松开条件还要求 `key_equil` 为 2 或 3，而交接时 `key_equil` 被写成 0，所以这一版钉住不松开。这是虚场把柱拉向 `rref`、`zref`，不是 KMC。

CEDES 现在：Lackner 离散加 Newton–Krylov，外层 Anderson，`p'` 来自这一步的动力压强，`FF'` 由围道电流反算，轴是 `ψ` 的临界点。网格 65×129。

改哪里：

- 新的 Picard 步放在 `cedes/equilibrium/`，只给 dina 路径用。Newton 和 Anderson 留在其他配置。
- `omega` 按阶段取 1 或 0.33。
- 右端改成上一拍 `pp_calc` / `pff_calc` 的结果，不再在同一次 Newton 里用动力 `p'` 加 λ 缩放 `FF'`。
- 1.2 s 之前用圆盘电流，不用自由边界 Picard。
- 1.2 s 之后把磁轴参考钉上，并且不在 `key_equil = 0` 的这条路径上松开。

改之前必须读完：

- `pff_calc` 余下的部分，直到 `pff(i)` 的赋值。
- `pp`、`pff` 那两行里 `200e-6` 和 `rs0`（厘米）的单位。写成 SI 时每一项的换算都要能指回源码，指不回就停。
- `ptoke1` 的差分模板和 `it1`。网格 `nr`、`nz` 的具体整数。读到之前不改 CEDES 的 65×129。
- `kzref` 非零时虚场加在哪一项上。读完再写钉轴，不把限制器接触钉（`step.py` 里现有的 mask pin）当成同一件事。

### 5. 一维能量

DINA 的函数是 `zu0_w.f` 的 `ENERGY`，在 `dens_prog_dt` 之后、`DIFMF_3` 之前。读到的结构：体积做 `5/3` 和 `2/3` 次幂；`ntay > 2` 时环向磁通变化

```text
df = -(sqrt(dfmax) - sqrt(dfmax0)) / (sqrt(dfmax) * tay)
```

进入压缩。电子和离子各一条。三对角和每个源的系数还没抄。算例里 “Bohm/gyroBohm L-mode” 是 1，它乘进哪个 `XII` 还没追到。`kcchp` 在初始化里是 1，所以 `srs_feed` 和 `solpszb` 那条 `kcchp == 0` 的分支不走，也不要移植。

CEDES 现在：3.5 s 之后 `energy_step`，Sauter 欧姆、交换、韧致、场景里的辅助功率、Bosch–Hale 聚变、L 模 Bohm/gyro-Bohm 与 H 模 Coppi–Tang，外加 Kadomtsev 锯齿。

改哪里：`cedes/transport/energy.py` 增加 dina 路径的一条能量步，由第 2 项的顺序在平衡之后调用。3.5 s 之前仍只把零维温度铺成形状，不推这条一维方程。Kadomtsev 先留着，但第 6 项若读到 DINA 的 `zyb` 在 15MA 不进入，再把它从 dina 路径拿掉，单独提交。

改之前必须读完 `ENERGY` 后半段：χ、欧姆、辐射、交换、辅助加热的离散，以及 Bohm/gyroBohm 标志到 `XII` 的路径。读不完不改这一项。

### 6. 密度，以及零维能量是否还要改

一维段：`dens_prog_dt_c` 在 `kcchp = 1` 时，把氘、氚剖面乘上系数，使体平均等于程序给定的 `pd0_p`、`pt0_p`，然后 `ne = nd + nt`。这是缩放，不是扩散方程。氦灰、`ash_step`、Bosch–Hale 若在 `ENERGY` 里没有对应项，就不要留在 dina 路径上。

零维段：`en_01_c` 把径向点数收成 1。变元里有欧姆、电荷交换、电离、辐射、ECH、环电压。`step_zerod_dina` 现在是电阻欧姆、`pec_W`、交换、韧致、线辐射、Bohm 与 ITER-98L 混合约束时间，燃料密度直接取 `n_d.dat`。两套公式还没逐项对过。

改哪里：密度在 `cedes/coupling/iter_phys.py` 的 dina 分支，或 `transport/density.py` 的新函数。零维在 `cedes/startup/zerod_dina.py`。只有读完 `en_01_c` 并且和现有 `step_zerod_dina` 有公式级差别时才改零维；若差别只在输入表、方程相同，这一项的提交说明写成“零维方程已经相同，未改代码”。

改之前必须读完：

- `pd0_p`、`pt0_p` 的来源（哪张波形、什么单位）。
- `en_01_c` 里各项功率的更新式，以及和 `dina_data.dat` 加热表的对应。
- `zyb` 的进入条件。15MA 若走不进去，锯齿不对齐，在提交说明里写明。

## 一项改完时仓库里应有的样子

| 提交 | 对齐了什么 | 还没对齐 |
|---|---|---|
| 1 | dina 路径全程 2 ms | 顺序、三个方程、磁轴 |
| 2 | 平衡在前，能量和扩散在后，剖面滞后一拍 | 扩散和能量仍是 CEDES 的式子，平衡仍是 Newton |
| 3 | `DIFMF_3` 的离散，自举关闭 | Picard、`pp`/`pff`、`ENERGY`、密度缩放 |
| 4 | Picard、`omega`、右端、圆盘、磁轴钉住 | `ENERGY`、密度、零维公式 |
| 5 | 一维能量 | 密度缩放、零维、锯齿 |
| 6 | 密度缩放；零维和锯齿要么改了，要么写明为什么不改 | 控制器、外部剖面覆盖、燃尽爬降，这三件始终不做 |

第 2 项之后、第 4 项之前，平衡右端仍是 CEDES 的动力 `p'` 和反算 `FF'`，只是改成用上一拍的值。这是故意的中间状态，不把它叫做已经对齐了 Grad–Shafranov。

## 检验

每一项用现有测试里能跑的部分，加上针对新函数的小测试。不重跑 DINA，也不为了对齐去改 DINA 的输出文件。步长这项用 `_dt_ms` 在 0、1 s、2 s、10 s、80 s 上的返回值核对。方程项在测试里用固定剖面走一遍离散，和从 Fortran 读到的系数对照，不把整次放电当测试。
