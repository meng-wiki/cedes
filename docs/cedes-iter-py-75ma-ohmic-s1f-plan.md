---
cursor:
  subagentId: "bc-f5457f76-8741-5d64-bb2b-8a8e228769e8"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十份方案（S1f：`ptoke0` 圆的半径）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `7fade1e`。下文 CEDES 行号对 `7fade1e` 成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「第四种杂质用文件的电荷数」一节为准（`runs/s1e_z4`、`runs/s0_15_z4`），B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，VS3/VS4 不动，不加无条件锁存，不给 zhib 加上下限，不放宽门槛，不改 R12 的定义（`tau_e` 仍是 W/P_oh）。第四种杂质的电荷数、冷却曲线、χ、`update_zhib`、`tau_conductive`、χ 的分母都不再动。15MA 0–11.5 s 原有各列保持逐位相同。不进 4–10 s。不合并，不开 PR。

## 0. 结论

1. **R12 不是这一片的对象，也不能在这条轨迹上过。** 4.0 s 的 τ_E/τ_oh = (`tau_cond`/`tau_oh`) × (P_cond/P_oh) = 1.005444 × 0.381683 = 0.384。P_rad/P_oh 已经降到 0.051753，辐射不再是原因。剩下的是 dW/dt/P_oh = 0.566564：4.0 s 储能还在涨，欧姆功率有 57% 进了 dW/dt，导热只拿到 38%。只要 4.0 s 还在储能，W/P_oh 就落不进 0.7–1.3。电荷数、冷却曲线、χ 都不再为这个比值改，R12 的定义也不改。R12 照填，记不过。
2. **1.204–1.210 s 往外跑的那段，CEDES 有一行和上游不一致：击穿圆的半径。** `cedes/dina/a_dina.py:539` 写死 `R0, Z0, a0 = 5.88, 0.0, 0.50`。上游 `read_data_c` 给的是 `r0 = 588`、`z0 = 0`（`n_matlab_kav.f:2555-2556`）和 `eu = 160`（`:2612`，单位 cm）。`ptoke0` 在半径 `eu` 的圆盘里铺均匀电流（`neqm.f:53, 70-73`）。所以上游的击穿圆是 a = 1.60 m，不是 0.50 m。R0 有出处，a0 = 0.50 没有（§0.1）。
3. **实现片只改这一处：击穿圆半径做成参数，默认 0.50，ohmic 传 1.60。** 15MA 用的是同一个 `read_data`，同样有这个 bug；不传参数时 15MA 逐位不变。之后做 15MA 回归，ohmic 重跑到 4.0 s，B、R 全部重填。

### 0.1 上游的击穿圆

- `a_dina.f:125` 无条件调用 `read_data()`。`read_data_c`（`n_matlab_kav.f:2326` 起）里文件读取都注释掉了，改成写死：`:2555` `r0=588.d0`，`:2556` `z0=0.d0`，`:2610` `tpl=1.d0`，`:2612` `eu=160.d0`，`:2613` `eksk=1.d0`。`:2686-2692` 再把 `rs`、`um`、`rmag` 设成 `r0`。`eu` 经 `/ge7/`（`:2347` 写成 `eu,rs,zout,eksk`，`neqm.f:26` 写成 `eu,rout,zout,elong`，第一项都是 `eu`）共享。
- `ptoke0`（`neqm.f:1`）：`:53` `curd=tpl/(pi*eu**2)`，`:70-73` 到 (`r0`, `z0`) 的距离 ≤ `eu` 的格点放 `curd`，其余为 0。然后解出 `pspl`，`:227` 起 `psi = pspl + psext`。击穿段每一步都调它（`n_matlab_kav.f:423`、`:535`）。
- 同一个 `eu` 进 0D 体积：`n_matlab_kav.f:311` `vol=a(i)*rmag*pi*eu**2*elong`。`pl_bound`（`ndop1_new2_400.f:3373`）用 `rs + eu·cos`、`zout + eksk·eu·sin` 画边界。
- 在 t ≤ 1.2 s 的路径上，没有别的地方改 `eu`。整个 `src/scenario/*.f` 里给 `eu` 赋值的只有：`trian_c`（`add.f:752`，从 `n_matlab_kav.f:1021` 调，属于 1001 之后的自由边界段）、`cur_dens`（`neq0_sep_lim_32.f:4184`，从 `ptoke1` 调）、`eu_calc_c`（`:6058`）、`shape_data_read_c`（`break_new.f:5270`，没有调用者）、`pl_bound_p`（`ndop1_new2_400.f:3336`，调用在 `n_matlab_kav2.f:425` 被注释掉）、`efit_eq`（`edf.f:30`，没有调用者）、`DOPP_in_c`（`dop_pet.f:131, 172`，先存后恢复，净值不变），以及 `read_data_c` 的 `:2612`。没有一处是 50。
- 切换：`n_matlab_kav.f:642` 在 `tt > t_end − tay/2` 时（`t_end` = 1200 ms，`:265`）置 `key_equil=0`、`go to 1001`，同一次调用里走到 `:849` 的 `ptoke1`。它的初值是这一步 `ptoke0` 刚写下的 ψ，也就是 1.6 m 圆盘的 ψ。

以前的方案（`cedes-iter-py-75ma-ohmic-plan.md` 「不改的写死值」、`cedes-iter-py-ramp-next-plan.md:197`、`cedes-iter-py-ramp-r3-plan.md:127`）只把 R0 = 5.88 m 对到 `r0 = 588`，a0 = 0.5 m 从没对过 `eu`。这一条在新的一节里写明，原文不删。

### 0.2 为什么这一行和 1.204–1.210 s 往外跑有关

说明「1.50 s 停止的读数」里的 P4 表（`runs/s1_ohmic`）和「第四种杂质」G7（`runs/s1e_z4`）讲的是同一个过程：

- 1.100–1.198 s，Rmin、Rmax、a 都正好是 5.38 m、6.38 m、0.5 m。也就是说 `a_dina.py:546-553` 走的是回退的 `EqResult`，几何就是这个 0.5 m 圆。按 `_lp`（`a_dina.py:105-106`，li = 0.5）算，Lp = 2.0646×10⁻⁵ H。
- 1.200 s 这一步椭圆支接受 `found`：a = 1.424 m，Rmin = 4.100 m，贴内壁。1.202 s 第一次 `free`：a = 2.113 m，Rmax = 8.363 m，已经贴到外侧限制器。Lp 降到约 1.10×10⁻⁵ H。磁通守恒让 Ip 从 0.0635 MA 跳到 0.1788 MA（R3 里这一步 0.1154 MA）。
- 接下来四步，Rmax 留在 8.36 m，Rmin 从 5.11 m 走到 7.37 m，Ip 回落到 0.075 MA。

上游的电流铺在 1.6 m 圆上，Lp 一开始就接近转入自由边界之后的值。按同一公式，Lp(R = 5.88, a = 1.60, li = 0.5) = 1.2051×10⁻⁵ H。和 1.202 s 的约 1.10×10⁻⁵ H 只差约 10%，而 a = 0.5 时差 1.88 倍。另外，同样的 Ip，大圆需要的竖直场更小，因为 ln(8R/a) 从 4.54 降到 3.38。CEDES 在 1.2 s 有一次「小圆 → 大区域」的几何跳变，Ip 跟着跳了约 2.8 倍，而竖直场还是按原来的电流给的。我认为这就是往外推的来源；上游没有这一跳。这是推断，不是保证，§3 的 E3、E4 会判。

15MA 在同一段的轨迹相同（说明「自由边界之后回到椭圆支」：1.202–1.212 s 是 `free`，Rmax 到 8.36 m，a 从 1.99 m 缩到 0.51 m），因为它走的是同一行 `a0 = 0.50`。bug 在 15MA 上同样存在，所以这一处要加门控，15MA 这一片不改。

### 0.3 这一片不碰的另一处不一致

上游在 1.098–1.3 s 不解等离子体电路。`tpl` 按 `tpl_imp = tpl + 100` kA、`nsteps = tt_br/tay` 每步线性增加（`n_matlab_kav.f:293, 414-416, 514`），1001 之后的自由边界段照样加（`:690-692`），一直到 `tt_kavin` = 1.3 s。CEDES 在这一段用 `step_with_plasma` 解电路。这一点 `cedes-iter-py-75ma-ohmic-bd-plan.md` 已经记下，属于电流的处理方式，不在这一片。如果 §3 的 E3、E4 不对，下一份方案从这里查起。

## 1. 第 0 步：只读核对，不改代码、不跑放电

在 nkuai 上，`7fade1e` 的工作区，读已有的 `runs/s1e_z4/history.csv`。

```bash
grep -n "5.88, 0.0, 0.50" -r cedes tools tests
python - <<'EOF'
import csv, math
MU0 = 4e-7*math.pi
def lp(R, a, li=0.5):
    return MU0*R*(math.log(8*R/max(a, 1e-3)) - 2 + 0.5*li)
rows = list(csv.DictReader(open("runs/s1e_z4/history.csv")))
f = lambda r, k: float(r[k])
pre = [r for r in rows if 1.0995 < f(r, "t_s") < 1.1985]
print("Q1 n", len(pre), "Rmin", {f(r, "Rmin_m") for r in pre}, "Rmax", {f(r, "Rmax_m") for r in pre}, "a", {f(r, "a_m") for r in pre})
print("Q2 lp_a050", lp(5.88, 0.50), "lp_a160", lp(5.88, 1.60))
print("T t_s eq_mode Rmin_m Rmax_m a_m Ip_A z_cur lim_R Lp_li05")
for r in rows:
    t = f(r, "t_s")
    if 1.1975 < t < 1.9205:
        R = 0.5*(f(r, "Rmin_m") + f(r, "Rmax_m"))
        print("T", r["t_s"], r["eq_mode"], r["Rmin_m"], r["Rmax_m"], r["a_m"], r["Ip_A"], r["z_cur"], r["lim_R"], lp(R, f(r, "a_m")))
EOF
```

预测（逐条写「对」或「不对」，原样贴进说明新一节）：

- **Q0**：`grep` 只打出 `cedes/dina/a_dina.py:539` 一行。
- **Q1**：1.100–1.198 s 50 行，Rmin、Rmax、a 各只有一个值：5.38、6.38、0.5。这证明这一段的几何就是回退圆。
- **Q2**：`lp_a050` = 2.0646×10⁻⁵ H（相对误差 ≤ 1e-4，对上说明的 `Lp_li05`），`lp_a160` = 1.2051×10⁻⁵ H。
- **T**（报告，不判）：1.198–1.92 s 每一行，作为本片改动前的基准表，原样贴上。

判定：

- Q0 不对：停。写出多出来的位置，不改代码。
- Q1 不对：停，不改代码。说明 1.1–1.2 s 的几何不是 0.5 m 回退圆，§0.2 的前提不成立。写出 Q1 打印和 `plasma in` 那一行。
- Q2 只核对公式，不阻断。

## 2. 改动：击穿圆半径做成参数

### 2.1 `cedes/dina/a_dina.py`

- `run(...)` 增加关键字参数 `ptoke0_eu_m: float = 0.50`，放在 `paint_frac` 后面。
- `:539` 改成 `R0, Z0, a0 = 5.88, 0.0, float(ptoke0_eu_m)`。上面加一行注释：上游 `read_data_c` 写 `r0 = 588`、`eu = 160` cm（`n_matlab_kav.f:2555, 2612`），`ptoke0` 在半径 `eu` 的圆盘里放电流（`neqm.f:53-73`）；0.50 是原来的取值，15MA 仍用它。
- `main`：`p.add_argument("--ptoke0-eu", type=float, default=0.50)`，`run(..., ptoke0_eu_m=args.ptoke0_eu)`。
- 其余都不动：`_paint_ellipse`、回退 `EqResult`、`:746` 的分支条件（1.2、0.55、1.5）、`:759` 的 `found.a > 0.3`、`_ellipse_zcur_live`、`equil_step`、电路、KMC、VS、`_fractions`、杂质、热导、`update_zhib`。history 和检查点不加列、不加键，`summary.json` 不加键。`--restart` 时几何来自检查点，这个参数不起作用，也不加检查。

**分支随之变化，这不是另一处改动，要写进说明：** a0 = 1.6 时，从 t = 1.198 s 起步的那一步，`t + dt < 1.2` 不成立，`geo.a = 1.6 > 0.55`，所以直接走 `equil_step`。椭圆支在 1.200 s 不再接受 `found`。这和上游一致：上游 tt = 1200 ms 的那一次调用先 `ptoke0`，再在同一次调用里进 `ptoke1`。如果 1.098 s 仍走回退圆，`equil_step` 在 1.200 s 拿到的初值 ψ 是回退圆的合成 ψ（`a_dina.py:548-549`），不是上游那种 `pspl + psext`。这一点不另改，看 E2 的外迭代次数和残差。

### 2.2 测试

新文件 `tests/dina/test_ptoke0_eu.py`，两项。都用 monkeypatch 把 `a_dina.run` 换成一个记录关键字参数的桩，然后调用 `a_dina.main([...])`：

- (a) `main(["--end", "0"])` 时 `ptoke0_eu_m == 0.50`。
- (b) `main(["--end", "0", "--ptoke0-eu", "1.6"])` 时 `ptoke0_eu_m == 1.6`。

`DINA_ROOT` 指向只读场景树，`pytest tests/dina -q` 46 项全绿（44 + 2）。有不过的就停，不跑放电。

## 3. 回归和重跑

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_eu --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_z4/history.csv runs/s0_15_eu/history.csv --key t_s --exact --strict-columns
```

必须：退出码 0，2551 行，表头相同，每一列最大绝对差 0（nan 对 nan 算相等）。`summary.json` 的 `zhib_final` 仍是 0.45。不传 `--ptoke0-eu`，所以 a0 仍是 0.50。任何一条不成立就停，写出第一处有差的行和列。15MA 传 1.60 不在这一片。

### 3.2 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --ptoke0-eu 1.60 --out runs/s1f_eu --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1e_z4/history.csv runs/s1f_eu/history.csv --key t_s --exact --strict-columns --tmax 1.099
python tools/ramp_compare.py runs/s1f_eu/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1f_eu/history.csv --t1 1.1
```

然后用 §1 的脚本把 `runs/s1e_z4` 换成 `runs/s1f_eu` 再打一次 T 表，和 §1 的基准表并列。

### 3.3 预测（逐条写「对」或「不对」）

- **E0**：t ≤ 1.098 s 每一行每一列和 `runs/s1e_z4` 相同（真空段，`--tmax 1.099`）。
- **E1**（报告）：`plasma in` 那一行打出的 R、a，以及 1.100–1.198 s 的 Rmin、Rmax、a。若是 4.28、7.48、1.60，就是回退圆，记「回退」；否则记「found」并写出数值。不作预测。
- **E2**：第一个 `eq_mode = free` 的行是 1.2000000000000002 s，t ≥ 1.200 s 不再出现 a > 0.55 的 ellipse 行。另报这一步的外迭代次数和通量残差，以及 1.200–1.212 s 每一行的 `lim_R`、`lim_Z`。
- **E3**（主判据之一）：1.198 → 1.200 s 和 1.200 → 1.202 s 两步的 |ΔIp| 都 ≤ 0.02 MA（原来 1.200 → 1.202 s 是 0.1154 MA）。依据是 §1 Q2 的 Lp 比：1.2051 对约 1.10，原来是 2.0646 对约 1.10。
- **E4**（主判据之二）：1.21–1.85 s 等离子体不再缩到外侧限制器上。具体是 1.25 s 和 1.50 s 两行都满足 a ≥ 0.8 m 且 Rmin ≤ 6.5 m。原来是 a = 0.302 m、Rmin = 7.77 m。
- **E5**（报告）：1.85–1.92 s 每一行，`tcont2` = 1.9 s 之后是否还有原来那种 a 从 0.31 m 跳到 2 m 的跳变。按 S1e §0.2 错开一行读，报最大单步 `tau_oh` 因子和它所在的行。
- **E6**（报告）：B1、B2、B3 和 `runs/s1e_z4` 并列。a0 从 0.5 变到 1.6 后，几何上 Lp 降到 0.58 倍，Rp 按 R/(a²κ) 降到约 0.1 倍（同 T_e、Zeff 时），所以 1.2 s 的 Ip 预期高于 0.0635 MA，B1 可能出 0.05–0.15。出界就照写，不调任何东西。
- **E7**（报告）：B4。若 1.2–1.5 s a 一直 > 0.55，1.5 s 就不会是 ellipse，B4 会顺带过。这一片没有加锁存，`:746` 没动。
- **E8**（报告）：4.0 s 的 τ_E/τ_oh 和四个拆分数（`tau_cond/tau_oh`、P_cond/P_oh、P_rad/P_oh、dW/dt/P_oh）、zhib 最小和最大及时刻、`zeff_mean` 在 2.0、3.0、4.0 s 的值。R12 不作预测。

### 3.4 停止条件

- `pytest` 有不过：停，不跑放电。
- §3.1 任何一条不成立：停。
- E0 不对：停，查改动。
- 任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`、`no plasma current on the previous surfaces`）：停。写出 t、异常文字、最后三行的 `t_s,eq_mode,Ip_A,Te0_eV,a_m,Rmin_m,Rmax_m,lim_R,z_cur,dzdt`。不改第二处，不换回 0.50 再跑别的东西，不改分支条件，不改回退 ψ。本片记「完成：停在 t = …」。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 全部重填，一个都不改。E3、E4 不对也照样填。有不过的就记「完成，未通过」。
- E3 或 E4 不对：说明这一行不是往外跑的主因，或者不是唯一原因。照写，在交接里指向 §0.3 的 `tpl` 处理。不在这一片再加改动。

### 3.5 报告项（不作门槛）

- §1 的 Q0–Q2 打印、基准 T 表，以及 §3.2 的新 T 表，两张表并列贴上。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄，因为 E0 保证真空段相同。E_loop 在 1.1 s、1.2 s 的值单独写出（原来是 0 和 −950 V/m）。
- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A,zeff_mean`，和 `runs/s1e_z4` 同一时刻并列。
- 交接一句，原样写进说明：「上游在 1.098–1.3 s 按 `tpl_imp = tpl + 100` kA 逐步给定 `tpl`（`n_matlab_kav.f:293, 414-416, 514, 690-692`），CEDES 解电路；本片只改击穿圆半径，15MA 仍用 0.50。」

## 4. 完成的定义

- `pytest tests/dina -q` 46 项全绿；15MA 0–11.5 s 每一列 0 差；ohmic E0 成立。
- `runs/s1f_eu` 跑到 4.0 s，或按 §3.4 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「击穿圆用上游半径」。内容：§0.1 的上游行号和 `eu` 赋值清单，§0.2 的 Lp 对比，旧方案只把 R0 对到 `r0` 的那一处（原文不删），§1 的 Q0–Q2 和基准表，§3.1 回归，E0–E8，§3.4 的结局，§3.5 的报告项和 B/R 表。R12 那一行另写一句：4.0 s 仍在储能（dW/dt/P_oh 照实填），W/P_oh 在这条轨迹上落不进 0.7–1.3。原有各节不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/dina/a_dina.py`、`tests/dina/test_ptoke0_eu.py`、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做

- 1.098–1.3 s 的 `tpl` 给定（§0.3）。
- 15MA 传 `--ptoke0-eu 1.60`。bug 在 15MA 上同样存在，要单独回归、单独一片。
- 1.214–1.50 s 回到椭圆支（`:746` 的 `a <= 0.55 and t < 1.5`），以及 1.1–1.2 s 的回退合成 ψ（`:548-549`）。
- 击穿段的杂质份额（S1e 交接）、`tau_ohmic_neo` 的密度、`wen2` 的离子密度。
- B2、R1、R3、R4、R5、R11、R12：看 E3–E8 之后再定。
- 4–10 s 不开始。
