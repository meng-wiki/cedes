---
cursor:
  subagentId: "bc-0a5ffa1d-54d2-553e-a1cd-20eca0c28c7c"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第五份方案（击穿段：椭圆支在 VS 打开前补算 z_cur）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `3d98050`。`3d98050` 的代码和 `20a774c`、`5ec0fa7` 相同，下文 CEDES 行号对三者都成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`，本文不用上游源码作改动的依据。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末节「自由边界之后回到椭圆支」为准。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina，不开粒子方程。不拟合电导，不加 ECCD，不改 `ech.dat`。不重调增益，不钉线圈电流，不用线圈电流去凑闭合面，VS3 不除以 4。B、R 两类门槛的数字和时段都不放宽。不合并，不开 PR。单次测试墙钟 ≤ 20 分钟。

上一份方案的单向锁存不做，无条件和按场景加条件的都不做（理由见 §0 第 3 条）。

## 0. 结论

1. **nan 链只有一个入口：VS 的 dz/dt。** `geo.z_cur` 只有三个读者：`drive` 把它交给 `kmc.step`（`a_dina.py:729, 469`），`kmc.step` 只把它交给 `self.vs.step`（`kmc.py:192`）；`record` 写进 history 的 `z_cur` 列（`a_dina.py:812`）；`z_state["z"]`（`:764`）。`summary.json` 的 `z_cur_max_abs_m` 只统计 t ≥ 4.0 s 的有限值（`:849`）。`VSControl.step` 先算 `last_dzdt = (z − z_ud)/dt_ud`，再把 `z_ud` 改成这一步的 z（`kmc.py:276-277`）。只有 `t_s > self.t_2d` 时 `u[0] = last_dzdt` 才进入 `x` 和 `y`（`kmc.py:282-286`）。`t_s ≤ t_2d` 时 u = 0，增益也是 0（`:291-292`），nan 只留在 `z_ud`、`last_dzdt` 和 history 的 `z_cur`、`dzdt` 两列里，不进入任何别的状态。
2. **ohmic 出事、15MA 不出事，差别只在 `t_tran2D` 落在椭圆窗口里还是外面。** 椭圆支（`a_dina.py:731`）只在 `t + dt < 1.2` 或 `t < 1.5` 的步上走，所以椭圆支写下的 z_cur 记录时刻 t_r 都小于 1.5 + dt。VS 在 t_s 那一步读两个 z：上一条记录的 z 和再上一条的 `z_ud`。所以一个椭圆 z_cur 能进入打开的 VS，当且仅当 t_r + 2·dt_max > t_tran2D（dt_max = max(dt_early, dt_2d)）。ohmic 的 t_tran2D = 1.3 s，椭圆支一直走到 1.500 s，1.300 s 和 1.298 s 那两行的 z_cur 是 nan，于是 1.310 s 那一步 nan 进 VS（说明「1.50 s 停止的读数」P2、P3）。15MA 的 t_tran2D = 3.5 s，椭圆行最晚是 1.5000000000000004 s，dt_early = 0.002 s（这时 t < tt_kavin = 3.5 s），1.5000000000000004 + 2 × 0.01 < 3.5，不可能进入。
3. **不做锁存。** 锁存改的是分支选择，会改 1.212 s 以后的几何、Ip 和电路。不加条件的锁存在 15MA 1.214–1.500 s 的 144 行上会生效（说明 Q3），会动 15MA 的列。按场景加条件的锁存，要说明“15MA 必须保留回退、ohmic 必须不保留”。这个说明给不出来：两边回退的机制完全一样（a 降到 ≤ 0.55 后 `:731` 又成立），回退本身在两个场景里都不是物理上需要的东西。15MA 保留回退的唯一理由是回归要不变，这不是物理理由。另外 ohmic 锁存后从 1.212 s 起走自由边界，a 从 0.446 m 继续往下走，可能提前抛 `left the vessel`，这和 nan 链无关，锁存也不保证避开。
4. **改动：椭圆支在“z_cur 可能被打开的 VS 读到”的步上，用 `geo.j` 补算 `current_center`。** 放入等离子体时（`a_dina.py:543`）和自由边界（`ptoke.py:434, 471`）都是这样算的，`current_center` 的定义就是 DINA 的 `z_cur = Σ j Z / Σ j`（`ptoke.py:196-202`）。补算只写 `geo.r_cur`、`geo.z_cur`，`r_cur` 在仓库里没有读者。门限用的是 VS 自己的 `kmc.vs.t_2d`（就是 `t_tran2D`，`kmc.py:88, 98, 244`），式子里的 2 是 VS 单位延迟的深度（z 和 `z_ud`），不是调出来的数。不引入新的物理常数，不加 CLI 开关。
5. **为什么不能不加门限。** 不加门限的补算不会碰到 15MA 在 3.5 s 以前任何有限的状态（第 1 条：u = 0，x 不变，几何、电路不读 z_cur）。但它会把 15MA 1.200–1.500 s 145 行的 `z_cur` 从 nan 改成有限值，`dzdt` 在 1.202–1.502 s 的 nan 行（1.202、1.204、1.216–1.502 s）也变成有限值。这两列在 nan 对 nan 的比较下不再相同，不满足“每一列逐位相同”。所以要加门限。
6. **15MA 逐位不变是由构造保证的，不是靠数值碰巧。** 15MA 的每一个椭圆步都有 t + dt ≤ 1.5000000000000004，门限条件 `t + dt + 2·dt_max > 3.5` 在每一步都是 False。新加的代码在 15MA 里一次都不执行，其余代码一个字节都不改，所以 15MA 执行的浮点运算序列和 `runs/s0_15_v2` 完全相同。§3 再用 0–11.5 s 的回归确认。
7. **ohmic 的预期。** 按 Python 浮点的实际时间序列（从 0 起每步加 0.002，1.3 s 起每步加 0.01），门限第一次成立是记在 1.2800000000000002 s 的那一步（1.2800000000000002 + 0.02 > 1.3 为 True，1.2780000000000002 + 0.02 > 1.3 为 False）。从这一行起 z_cur 有限。dzdt 在 1.280、1.282 s 仍是 nan（这两步读到的 z 或 `z_ud` 来自 1.278 s 以前的 nan），1.284 s 起有限。1.300 s 以前 VS 的 u 是 0，所以 1.300 s 以前除了 `z_cur`、`dzdt` 两列，每一列都和 `runs/s1_ohmic` 相同。1.310 s 那一步 z（1.300 s）和 `z_ud`（1.298 s）都有限，V_VS1、V_VS3、Ip 应该有限。1.222 s 起几何不变，jg 是在固定的 `geo.Z_axis` 上画的，补出来的 z_cur 每步几乎不变，dz/dt 接近 0。1.500 s 以后椭圆支结束，自由边界从 a = 0.3008 m 的冻结几何起步，仍可能抛 `left the vessel`。这一片只断开 nan 链，不承诺跑过 1.5 s。
8. **前提要先只读核对。** 补算 z_cur 是有限值，前提是 `geo.j` 的和大于 0（否则 `current_center` 返回 nan，`ptoke.py:200-201`）。1.280–1.300 s 的 Ip 有限（说明 P3），`jg *= abs(Ip)/tot` 只在 `tot > 0` 时做（`a_dina.py:740-741`），但 `tot` 本身没有记录。§1 用 1.30 s 检查点核对。

## 1. 第 0 步：只读核对，不跑放电

在 nkuai 上：

```bash
python - <<'EOF'
import csv, math
for path, tvs in (("runs/s1_ohmic/history.csv", 1.3), ("runs/s0_15_v2/history.csv", 3.5)):
    rows = list(csv.DictReader(open(path)))
    ell = [float(r["t_s"]) for r in rows if r["eq_mode"] == "ellipse"]
    live = [t for t in ell if t + 2 * 0.01 > tvs]
    print(path, "last_ellipse_t", repr(max(ell)), "ellipse_rows_gate_true", len(live),
          "first", repr(live[0]) if live else None)
EOF
grep -n "t_tran2D\|tt_kavin" $DINA_ROOT/machines/iter/7.5MA_30ka_ohmic/codeparam_kmc.xml $DINA_ROOT/machines/iter/15MA_40ka/codeparam_kmc.xml
python - <<'EOF'
import pickle, numpy as np
b = pickle.load(open("runs/s1_ohmic/checkpoint_1.30.pkl", "rb"))
g = b["geo"]
print("t", b["t"], "Ip", b["Ip"], "kmc.vs.t_2d", b["kmc"].vs.t_2d, "z_ud", b["kmc"].vs.z_ud)
print("sum_j_pos", float(np.sum(g.j)) > 0, "finite_j", bool(np.all(np.isfinite(g.j))), "Z_axis", g.Z_axis)
EOF
```

如果 `runs/s1_ohmic/checkpoint_1.30.pkl` 不存在，第三段跳过，写“检查点不存在”，前提 Q6 改由 §4 的 F3 判断。

预测（逐条写“对”或“不对”，原样贴进说明新一节「椭圆支补算 z_cur」）：

- **Q5**（15MA）：`ellipse_rows_gate_true` = 0，`last_ellipse_t` = 1.5000000000000004。两个 `codeparam_kmc.xml` 的 `t_tran2D` 分别是 1.3 和 3.5。
- **Q6**（ohmic）：`ellipse_rows_gate_true` = 31（1.280–1.300 s 每 2 ms 一行共 11 行，加 1.310–1.500 s 每 10 ms 一行共 20 行），first = 1.2800000000000002。行数不同就写实数，判定依据只有 first = 1.2800000000000002。检查点：`kmc.vs.t_2d` = 1.3，`sum_j_pos` = True，`finite_j` = True，`z_ud` 是 nan（它是 1.298 s 那一行的 z_cur）。

判定：

- Q5 不对：停，不改代码。门限在 15MA 会生效，改动会动 15MA 的列。写出生效的行。
- Q6 的 first 不对，或 `sum_j_pos`、`finite_j` 是 False：停，不改代码，写出打印，交给下一份方案。
- 都对：进入 §2。

## 2. 第一片：一处改动

### 2.1 `cedes/dina/a_dina.py`

- 在 `_lp` 后面加模块级纯函数：

  ```python
  def _ellipse_zcur_live(t_next: float, dt_max: float, t_vs_on: float) -> bool:
      # VS reads z and its unit-delayed z_ud, so a value stamped at t_next
      # can enter an open VS input within two steps.
      return t_next + 2.0 * dt_max > t_vs_on
  ```

- 椭圆支末尾，`if found is not None and found.a > 0.3 and t + dt >= 1.2: n_outer, resid = 1, 0.0`（`:752-753`）之后、`else:`（`:754`）之前，加：

  ```python
                if _ellipse_zcur_live(t + dt, max(dt_early, dt_2d), kmc.vs.t_2d):
                    geo.r_cur, geo.z_cur = current_center(em, geo.j)
  ```

  接受 `found` 和不接受两条路都走到这里，两条路上 `geo.j` 都已经是这一步的 `jg`（`:746`、`:750`）。`current_center` 已在 `:523` 导入。
- 第 730 行的注释不动。不改 `ptoke.boundary_geometry`（`ptoke.py:346` 仍写 nan），不改 `:731` 的分支条件，不改 `found.a > 0.3`、0.55、1.5、1.2，不改 VS、电路、热导、`ech`、增益、交接处的 ψ_p。检查点、`summary.json`、history 都不加键或列。
- 别的文件只新建一个测试。

### 2.2 测试

`tests/dina/test_ellipse_zcur_gate.py`（新建，不需要 `DINA_ROOT`），只测 `_ellipse_zcur_live`：

| t_next | dt_max | t_vs_on | 期望 |
| --- | --- | --- | --- |
| 1.5000000000000004 | 0.01 | 3.5 | False（15MA 最后一个椭圆行） |
| 1.2000000000000002 | 0.01 | 3.5 | False |
| 1.2000000000000002 | 0.01 | 1.3 | False |
| 1.2780000000000002 | 0.01 | 1.3 | False |
| 1.2800000000000002 | 0.01 | 1.3 | True |
| 1.2980000000000003 | 0.01 | 1.3 | True |
| 1.3 | 0.01 | 1.3 | True |
| 1.31 | 0.01 | 1.3 | True |

`pytest tests/dina -q` 全绿（原有的各项加新的这一项）。

## 3. 回归：15MA 0–11.5 s 必须逐位相同

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_zfill --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_v2/history.csv runs/s0_15_zfill/history.csv --key t_s --exact --strict-columns
```

每一列的最大绝对差都必须是 0（`csv_diff` 把 nan 对 nan 算相等，`tools/csv_diff.py:59-60`），两边列名相同，行数相同。`z_cur` 在 1.200–1.500 s 的 145 行仍是 nan，`dzdt` 在 1.202–1.502 s 原来是 nan 的行仍是 nan。不是 0 就停：这和 §0 第 6 条矛盾，查是哪一行哪一列先变的，不改门限去凑。

## 4. 重跑 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --out runs/s1_zfill --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1_ohmic/history.csv runs/s1_zfill/history.csv --key t_s --exact --tmax 1.279
python tools/csv_diff.py runs/s1_ohmic/history.csv runs/s1_zfill/history.csv --key t_s --exact --tmin 1.279 --tmax 1.3005 --ignore z_cur,dzdt
python tools/ramp_compare.py runs/s1_zfill/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1_zfill/history.csv --t1 1.1
```

预测（逐条写“对”或“不对”）：

- **F1**：t ≤ 1.278 s 的每一行每一列和 `runs/s1_ohmic` 相同。
- **F2**：1.280–1.300 s 除 `z_cur`、`dzdt` 以外每一列相同（VS 的 u 在 t_s ≤ 1.3 时是 0，§0 第 1 条）。
- **F3**：z_cur 从 1.2800000000000002 s 起每行有限，到最后一行。1.200–1.278 s 的椭圆行仍是 nan（门限没到，不处理）。
- **F4**：dzdt 在 1.280、1.282 s 是 nan，1.284 s 起每行有限。
- **F5**：1.310 s 那一行 V_VS1、V_VS3、Ip 都有限。之后到椭圆支结束，Ip 每行有限。
- **F6**（报告，不作门槛）：1.284–1.500 s 的 |dzdt| 最大值，以及 1.310–1.500 s 的 |V_VS1|、|V_VS3| 最大值。按 §0 第 7 条，几何不变时它们应该很小。

V1、V2a–V2e 的数照抄，不重新判（0–1.1 s 由 F1 保证相同）。

### 4.1 停止条件

- §1 判定为停：不进 §2。
- §3 回归不是 0 差：停。
- F1 或 F2 不对：停，补算碰到了 VS 打开以前的状态，查改动。
- F3、F4、F5 任何一条不对：停。写出第一行不符合的 t_s，以及这一行和前两行的 `t_s,eq_mode,Ip_A,Rmin_m,Rmax_m,a_m,diverted,z_cur,dzdt,V_VS3,V_VS1`。
- 1.310 s 以后任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`）：停。写出 t、异常文字、最后三行的上面这些列以及 `lim_R`、`lim_Z`、`kappa`、`Z_m`。不改求解器，不改 0.55、0.3、1.5，不加锁存，不加回退，不用线圈电流凑闭合面。1.500 s 以后自由边界从冻结的几何起步，这个结局是可能的（§0 第 7 条）。这时本片记为“完成：nan 链断开，停在 t = …”，交给下一份方案。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `205b068` §4.4 填，一个都不改。B、R 不过就记“完成，未通过”，不进 S3。

### 4.2 报告项（不作门槛）

- 1.276–1.320 s 每行的 §4.1 那些列。
- 1.200→1.202 s 的 |ΔIp|。F1 成立时它仍是 0.108955 MA。写一句：这个跳变来自交接处 ψ_p 和 L_p 不一致（上一份方案 §0 第 7 条），本片不改。
- 1.3 s 的 Ip，与 scr_data 的 0.209 MA 对比。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、g1/g2 偏差、线圈偏差、raw/ff/excess），能算的照算。

### 4.3 完成的定义

- `pytest tests/dina -q` 全绿；15MA 0–11.5 s 回归 0 差；ohmic F1、F2 成立。
- `runs/s1_zfill` 跑到 4.0 s，或者按 §4.1 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「椭圆支补算 z_cur」：§1 的打印和 Q5、Q6，改动和门限的推导（§0 第 2、6 条），§3 的回归结果，F1–F6，§4.1 的结局，§4.2 的报告项和 B/R 表。原有各节不删不改。跑过 1.50 s 才重画图，否则写“图未重画”。
- 提交到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做，留给下一份方案

- **自由边界之后回到椭圆支。** 两个场景都有（ohmic 65 行，15MA 144 行）。要不要去掉，要连同 15MA 的回归一起另定，不能借 ohmic 的 nan 链来定。
- **1.200–1.278 s 椭圆行的 z_cur 仍是 nan。** 两个场景都在 VS 打开以前，没有后果。去掉门限、一律补算会改 15MA 的 `z_cur`、`dzdt` 两列（§0 第 5 条），需要单独一份带回归基线更新的方案。
- **交接处的 ψ_p**（`a_dina.py:733-736, 745-748, 118-121`），1.200→1.202 s Ip 跳 0.109 MA 的大小没有核实。
- **1.200 s 的 `found` 本身**：a = 1.40 m，Rmin = 4.10 m 贴着内壁，不像等离子体边界。
- **1.222 s 起几何冻结**：`found` 一直不被接受，原因没有记录（history 没有 `found` 本身）。
- 1.098–1.2 s 的 `tpl` 斜坡、击穿段 Te0 和 Zeff 偏高、`P_ech` 恒为 1 MW。
