---
cursor:
  subagentId: "bc-b82d197c-04a9-55e1-93f5-225fcb525cf9"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第三份方案（击穿段：1.50 s 停止的原因和下一片）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `eade75e`。下文 CEDES 行号都指 `eade75e`。上游只读：`iterorganization/DINA-IMAS` `release/3.4@91f28d3`，场景 `machines/iter/7.5MA_30ka_ohmic`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 和 nkuai 上的 `runs/s1_ohmic/history.csv` 为准。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不调用 libdina，不开粒子方程。不拟合电导，不加 ECCD，不改 `ech.dat` 的含义。不用线圈电流去凑闭合面，不钉线圈电流，VS3 不除以 4。不调增益，B、R 两类门槛的数字和时段都不放宽。不合并，不开 PR。单次测试墙钟 ≤ 20 分钟。代码改动只允许 `205b068` §4.5 给的那一处：把椭圆支的结束条件写成显式参数（时刻和 a 的阈值），并记进说明。

## 0. 结论

1. **1.50 s 那一步离开真空室，是因为状态从 1.31 s 起已经是 nan，几何也从那时起冻住了。** nan 的来源在 `cedes/dina/a_dina.py` 的 `run`，椭圆支（`a_dina.py:741-753`）。1.2 s 以后这一支执行 `geo = found`，`found` 由 `ptoke.boundary_geometry` 返回，而这个函数总把 `z_cur` 设成 nan（`ptoke.py:346`）。椭圆支不调用 `current_center`，所以 `geo.z_cur` 一直是 nan，又经 `drive(..., float(geo.z_cur))`（`a_dina.py:729`）送进 `KMC.step`，再到 `VSControl.step`（`kmc.py:274-283`）。在 t ≤ `t_tran2D` 时 VS 输入被置零，nan 没有影响。ohmic 的 `t_tran2D` 是 1.3 s，第一个 t > 1.3 s 的步里 `u[0] = dz/dt = nan` 进了 VS 状态，V_VS3、V_VS1 变成 nan，电路解出 nan，Ip 也成了 nan。说明里的现象和这条链对得上：1.30 s V_VS3 = 0，1.31 s 起为 nan；1.31 s 起 Ip 为 nan；1.5–4.0 s 没有有限的 z_cur 和 dzdt。之后 `boundary_geometry` 在 nan 的 ψ 上找不到边界，`found` 是 None，几何就停在 Rmin = 7.771 m、Rmax = 8.372 m。1.50 s 进入 `equil_step` → `_one_equil` → `ptoke.picard_update`，这时线圈电流和 Ip 都是 nan，`ptoke.py:469-470` 抛出 `free-boundary equilibrium left the vessel`。15MA 没有遇到这个问题，因为它的 `t_tran2D` = 3.5 s，比 1.5 s 晚，自由边界分支在那之前已经由 `picard_update` 把 z_cur 写成有限值。
2. **1.50 s 椭圆支仍在走，是 `a_dina.py:731` 的第二个子句造成的，这个子句在上游没有对应。** 条件是 `t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5`，由 `7e613fd` 为 15MA 加入。从 1.2 s 起，椭圆支只在 `found.a > 0.3` 时才接受新边界（`a_dina.py:744`），a 一路降到 0.3005 m，始终 ≤ 0.55；1.31 s 以后几何又被 nan 冻住，`diverted` 不可能变成 1。所以这一支一直走到 t ≥ 1.5 为止，最后一个 ellipse 行就是 1.49→1.50 s 那一步记下的 1.50 s 行。上游只用一个固定时刻决定 `ptoke0` 什么时候换成 `ptoke1`：`n_matlab_kav.f:265` 写死 `t_end = 1.2d3` ms，`:267` 写死 `tt_br = 101.99` ms（tt_end = 1.098 s，即 CEDES 的 `t_vac`），`:642` 在 `tt > t_end − tay/2` 时置 `key_equil = 0`，之后每步走 `:838-872` 的 `ptoke1` 自由边界迭代。上游不看 a，也不看拓扑。`tt_kavin = 1.3 s` 只决定零维能量方程（`equil`）什么时候换成 `equil2`（`a_dina.f:416-430`），和平衡怎么算无关。
3. **交接时 Ip 只有参考值的一半，有两个来源，下一片只改第二个。**
   - (a) 1.2 s 就已经偏低：0.061 MA，参考 0.100 MA。上游在 1.098–1.2 s 不解等离子体电路，而是在 `ptoke0` 的固定圆上让 `tpl` 每步线性增加，`tpl_imp = tpl + 100` kA（`n_matlab_kav.f:293, 414-416, 514`）。CEDES 这一段用 `step_with_plasma` 解电路。这是电流的处理方式不同，不属于本片允许的改动；只记录，留给下一份方案。B1 已经过了。
   - (b) 1.2–1.3 s 椭圆支不是平衡解。每一步都以上一步的 `R_geo` 为中心画一个椭圆电流（`a_dina.py:738`），解出 ψ 后取 `boundary_geometry`，再用这个边界作为下一步的中心（`:743-748`），中间没有力平衡。到 1.30 s 时边界已经走到外壁：R_geo ≈ 8.07 m，a ≈ 0.30 m。`step_with_plasma` 守恒 ψ_p = L_p·Ip + M_p·I。按 `_lp`（li = 0.5），L_p 在 (5.88 m, 0.50 m) 处是 2.07×10⁻⁵ H，在 (8.07 m, 0.30 m) 处是 3.67×10⁻⁵ H，大了 1.78 倍。外壁处的 M_p 也不同，外加真空室的耦合。这些都会让 Ip 降下来。1.200→1.202 s 的 |ΔIp| = 0.109 MA（R3）发生在第一次接受 `found` 的那一步，时间对得上。**这一条是推断。**history 里没有 L_p、M_p·I，所以按 §2 先读出几何随时间的走向来核实。
4. **下一片只做一处改动，并能从上游说明理由：**把椭圆支的结束条件改成显式参数，在 ohmic 的运行里按上游取 1.2 s（具体写法见 §3.1）。这样平衡从 1.200 s 起走 `equil_step`，这和上游 `ptoke1` 的起始时刻相同。第 1 条里的 nan 链也随之断掉：自由边界分支每步都由 `picard_update` 写 `current_center`（`ptoke.py:471`），不需要另外改 z_cur。默认值保持 1.5 s、0.55 m，15MA 和默认的 ohmic 结果逐位不变。

## 1. 证据对照

| 现象（说明） | 代码位置 | 解释 |
| --- | --- | --- |
| 1.30 s V_VS3 = 0，1.31 s 起 nan | `kmc.py:282-283`：`t_s > t_2d` 时 `u[0] = last_dzdt` | 第一个 t > 1.3 s 的 VS 步 |
| 1.5–4.0 s 没有有限 z_cur、dzdt | `ptoke.py:346` 设 `z_cur = nan`；`a_dina.py:744-748` 不补 | 椭圆支接受 `found` |
| 1.31 s Ip = nan，几何停在 7.771/8.372 m | `a_dina.py:742-753`：`found` 为 None 时保留旧 `geo` | nan ψ 找不到磁轴 |
| 1.50 s `left the vessel`，外迭代失败 1 次 | `ptoke.py:469-470` | 输入已是 nan |
| a ≈ 0.301 m | `a_dina.py:744` 的 `found.a > 0.3` | 接受条件的下限 |
| 1.50 s 仍 ellipse | `a_dina.py:731` 的 `t < 1.5` 子句 | 上游没有这个子句 |
| 1.2 s E_loop = −949 V/m | `a_dina.py:747` 第一次把 `psi` 换成 `trial` | 诊断量的跳变，不是物理电场 |

## 2. 第 0 步：只读已有结果，不跑

在 nkuai 上读 `runs/s1_ohmic/history.csv` 和 `summary.json`。不改代码、不跑放电。

```bash
python - <<'EOF'
import csv, math
mu0 = 4e-7 * math.pi
rows = list(csv.DictReader(open("runs/s1_ohmic/history.csv")))
want = [1.100, 1.150, 1.180] + [round(1.196 + 0.002 * k, 3) for k in range(9)] \
     + [1.220, 1.240, 1.260, 1.280, 1.290, 1.298, 1.300, 1.310, 1.320, 1.400, 1.490, 1.500]
cols = ["t_s", "phase", "eq_mode", "Ip_A", "Rmin_m", "Rmax_m", "a_m", "kappa", "Z_m",
        "z_cur", "dzdt", "V_VS3", "V_VS1", "I_VS3", "vs_gain", "confined", "diverted",
        "lim_R", "lim_Z", "Te0_eV", "E_loop"]
print(",".join(cols + ["R_geo", "Lp_li05", "Lp_Ip"]))
for r in rows:
    t = float(r["t_s"])
    if not any(abs(t - w) < 5e-4 for w in want):
        continue
    rmin, rmax = float(r["Rmin_m"]), float(r["Rmax_m"])
    rg, a, ip = 0.5 * (rmin + rmax), float(r["a_m"]), float(r["Ip_A"])
    lp = mu0 * rg * (math.log(8 * rg / a) - 2 + 0.25) if a > 0 and rg > 0 else float("nan")
    print(",".join([r[c] for c in cols] + [f"{rg:.4f}", f"{lp:.4e}", f"{lp*ip:.4e}"]))
EOF
python -c "import json;s=json.load(open('runs/s1_ohmic/summary.json'));print(s['stopped'],s['t_reached_s'])"
```

把输出原样贴进说明的新一节「1.50 s 停止的读数」。下面四条是代码给出的预测，逐条写“对”或“不对”：

- **P1**：1.198 s 及以前 z_cur 有限；从第一次接受 `found` 的那一行起（1.200 s；如果 t 累加的浮点误差让 `t + dt` 比 1.2 略小，就是 1.202 s），z_cur 一直是 nan。dzdt 比 z_cur 晚一行变成 nan。
- **P2**：V_VS3、V_VS1 到 1.300 s 都是 0，1.310 s 是 nan。
- **P3**：Ip 到 1.300 s 有限，1.310 s 起是 nan；1.310–1.500 s 的 Rmin、Rmax、a 完全不变。
- **P4**：1.100–1.198 s 的 Rmin、Rmax、a 都不变，等于 1.098 s 放入等离子体时的几何（`a_dina.py:533-540`）；1.200–1.300 s 之间 R_geo 增大到约 8.07 m，a 减小到约 0.30 m，Lp_li05 跟着增大，Ip 跟着下降。

判定：

- P1、P2、P3 都对：进入 §3。
- P1、P2、P3 有一条不对：停。不改代码，把读数写进说明，交给下一份方案。
- P4 不对（例如 R_geo 到 1.30 s 仍在 6.5 m 以内）：照样进入 §3，因为改动的理由是上游的切换时刻和 nan 链，不依赖 P4。但要在说明里写明 “B2 偏低的原因 (b) 不成立，未解释”。

## 3. 第一片：一处改动 + 重跑到 4.0 s

### 3.1 改动：`cedes/dina/a_dina.py`

- `run(...)` 新增两个关键字参数，默认值就是现在写死的数：`ellipse_hold_s: float = 1.5`，`ellipse_a_max_m: float = 0.55`。
- 第 731 行改成：
  ```python
  if t + dt < 1.2 or not geo.diverted and geo.a <= ellipse_a_max_m and t < ellipse_hold_s:
  ```
  运算顺序、`1.2` 这个上游常数（`n_matlab_kav.f:265`）、紧跟着的注释都不动。
- `meta["ellipse_hold_s"]`、`meta["ellipse_a_max_m"]` 写进 `summary.json`。
- `main()` 加 `--ellipse-hold`（float，默认 1.5）和 `--ellipse-a-max`（float，默认 0.55），原样传给 `run`。
- 此外不改任何文件。z_cur、VS、电路、热导、`ech`、增益都不改。

ohmic 取 `--ellipse-hold 1.199`，`--ellipse-a-max` 保持 0.55。理由是上游的切换判据 `tt > t_end − tay/2`（`n_matlab_kav.f:642`），t_end = 1200 ms，tay = 2 ms，换算是 1.199 s。按这个值，从 t = 1.198 s 开始的那一步仍走椭圆支（与上游在 1.2 s 的最后一步 `ptoke0` 对应），从 t = 1.200 s 开始的那一步起走 `equil_step`。半步的余量也避开了 t 累加到 1.19999… 时多走一步的浮点问题。t ≥ 1.199 后 a 子句不起作用，0.55 只是记录下来。

### 3.2 测试和回归

- `tests/dina/test_ellipse_end.py`（新建，不需要 `DINA_ROOT`）：用 `inspect.signature(run)` 断言两个默认值是 1.5 和 0.55；用 `pytest.raises(SystemExit)` 包住 `main(["--help"])`，再从 `capsys` 的输出断言 `--ellipse-hold` 和 `--ellipse-a-max` 两个开关都在。`pytest tests/dina -q` 全绿。
- 默认参数逐位回归：
  ```bash
  python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bd --checkpoint 4.0 10.40 11.20
  python tools/csv_diff.py runs/s0_15_v2/history.csv runs/s0_15_bd/history.csv --key t_s --exact
  python -m cedes.dina --end 1.50 --out runs/s1_bd_default
  python tools/csv_diff.py runs/s1_ohmic/history.csv runs/s1_bd_default/history.csv --key t_s --exact
  ```
  两次比较的最大绝对差都必须是 0（nan 对 nan 算相等）。不是 0 就停，查是哪一行碰了状态。

### 3.3 重跑

```bash
python -m cedes.dina --end 4.0 --out runs/s1_bd --checkpoint 1.30 2.20 4.0 --ellipse-hold 1.199 --ellipse-a-max 0.55
python tools/ramp_compare.py runs/s1_bd/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1_bd/history.csv --t1 1.1
```

0–1.198 s 必须和 `runs/s1_ohmic` 逐列相同，因为改动之前这一段走的是同一个分支。用 `csv_diff.py --exact` 只比 `t_s ≤ 1.198` 的行；V1、V2a–V2c 的数照抄，不重新判。

### 3.4 门槛：原样不变

B1–B4、R1–R14 的数字和时段照 `205b068` §4.4，一个都不改。V1、V2a–V2e 照 `c36b16e` §3。

新增的报告项（不作门槛）：

- 第一个 `eq_mode = free` 的行的 t_s。预期是 1.202 s；如果不在 [1.200, 1.204] 内，写出原因。
- 1.202–4.0 s 每行 z_cur、dzdt、V_VS3 是否都有限。有 nan 就写出第一次出现的 t_s 和那一行的 §2 列。
- 1.196–1.212 s 每行的 §2 列（含 R_geo、Lp_li05、Lp_Ip），以及这一段最大的 |ΔIp|。
- 1.3 s 的 Ip 和 1.2 s 的 Ip 之差，与 scr_data 的 0.109 MA 对比。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、g1/g2 偏差、线圈偏差、raw/ff/excess）。

### 3.5 停止条件

- §2 的 P1–P3 有一条不对：不进 §3（见 §2）。
- 回归不是 0 差：停，查改动。
- 1.2 s 以后任何一步抛异常（`left the vessel`、外迭代不收敛、非有限状态）：停。写出 t、上一行的 §2 列、`lim_R`、`lim_Z`，以及 `found` 在 1.200 s 给出的几何（就是 1.200 s 那一行）。不改 `ellipse_hold`，不改求解器，不用线圈电流凑闭合面。交给下一份方案。
- B1–B3 不过：照 `205b068` §4.5，把 1.1–1.3 s 每步的 Te、ne、Zeff、P_oh、P_ech、τ 写进说明；history 没有 P_rad 列，写“无此列”。B2 仍不过时，另写一句：1.2 s 的 Ip 和上游 `tpl` 斜坡差多少（§0 第 3 条 (a)），这一项留给下一份方案，本片不碰。
- B4 不过（1.5 s 起仍有 ellipse 行）：说明参数没有传进去，停，查 `main()` 的传参。
- R 类不过：照样跑完 4.0 s，§3.4 表逐项填数，本片记“完成，未通过”，不进 S3。

### 3.6 完成的定义

- `pytest tests/dina -q` 全绿。15MA 0–11.5 s 和 ohmic 默认 0–1.50 s 两次回归都是 0 差。
- `runs/s1_bd` 跑到 4.0 s，或者按 §3.5 停下并写出停止原因。
- 在 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加两节：「1.50 s 停止的读数」（§2 的输出和 P1–P4 的判定）和「椭圆支结束参数」（两个参数的名字、默认值、ohmic 取的值，以及 `n_matlab_kav.f:265, 642` 的出处，再加上 §3.4 的表和报告项）。原有各节不删不改。图照原规格重画。
- 提交到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 4. 不在这一片里做，留给下一份方案

- 1.098–1.2 s 上游让 `tpl` 按固定斜坡上升，CEDES 解电路（§0 第 3 条 (a)）。要改就是改电流的处理方式，必须先单独写方案。
- 椭圆支接受 `found` 时没有补 `current_center`，而且在 1.2 s 之前就把 `psi` 换成了 `trial`。按 §3.1 的 ohmic 取值，这条路径在 ohmic 里只走 1.198→1.200 s 这一步，而且发生在 VS 接入之前，所以没有后果。15MA 用默认值时，1.2–1.5 s 仍会走这条路径。只有它影响到某个门槛时才处理。
- 击穿段 Te0 到 1.3 s 是 6460 eV，Zeff 5.14，`P_ech` 恒为 1 MW。本片不改 `ech.dat` 的含义，也不改零维能量方程。
