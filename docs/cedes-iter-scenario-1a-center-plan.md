---
cursor:
  subagentId: "bc-bcce2f30-b98d-5617-9d61-b84dc5750299"
---

# Scenario_1a：打印等离子体中心处的外场及其梯度（1.200 s、1.202 s，只打印）

依据：`docs/cedes-iter-scenario-1a-ip738-plan.md` 第 7 节（事先写定的读法）、`docs/cedes-iter-scenario-1a-ip738-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-ip738-343e`，提交 `10de95f72cda6f1be2b9825b10c27ed973ff0eb0`）。

本文只是方案：不改求解器，不跑放电，不开 PR。Meng 的目标是 Scenario_1a 电流驱动跑到 66 s，方法是“写方案、实现”一轮轮往下走。这一份是下一轮，只加一个打印，不会到 66 s，也不会让轨迹离 66 s 更近。

## 0. 结论

- 上一轮 1.202 s 仍贴外侧限制器（`Rmax = 8.373 m`，`lim_R = 8.371 m`）。事先写定的读法成立：**(5.88 m, 0) 处的单点 Shafranov 平衡不是原因。** 不再降 `Ip`。
- 这一轮唯一的改动：在 1.200 s 和 1.202 s 两个时刻，打印外场在**电流中心**处的 `B_Z`、`B_R` 和四个一阶空间导数。只打印，不进求解；`history.csv` 必须与 `runs/s1a_scr130_ip738/history.csv` 逐列相同。
- 线圈仍取 `scr_data.dat`，击穿末端仍是 73 800 A，`--ptoke0-eu 1.60`，1.200 s 之后 `Ip` 由回路计算，只到 1.30 s。只改 Python。15MA 的 `history.csv` md5 必须仍是 `8cc7c2482366783476a9fc72c319ff50`。

## 1. “等离子体中心”取哪一点

**取电流中心（current centroid），不取磁轴，也不取 `(R_geo, Z_axis)`。** 定义与 `cedes/dina/ptoke.py` 的 `current_center` 完全相同：

`r_c = Σ j·R / Σ j`，`z_c = Σ j·Z / Σ j`，求和在网格上，`j = geo.j`（打印那一步写进 `geo` 的电流密度）。

理由：

1. 外场对等离子体的合力是 `∫ j × B_ext dV`。把 `B_ext` 在某一点展开，只有在电流加权的中心展开时，一阶梯度项对合力的贡献才消掉，单点的 `B_Z`、`B_R` 才代表合力。磁轴是 `ψ` 的极值点，被等离子体自身场的 Shafranov 位移推向外侧，不是外场作用的中心。
2. `z_c` 就是 `history.csv` 里的 `z_cur` 列（A4 门槛用的量，也是 1.200→1.202 s 从 0.199 m 跳到 0.320 m 的那个量）。用同一个点，打印和门槛说的是同一件事。
3. 上一份方案第 7 节写的是 `(R_geo, Z_axis)`。这里改为电流中心，是把“等离子体中心”说准，不是改物理。`R_axis`、`Z_axis`、`R_geo` 的坐标照样打印出来（只打坐标，不在那里求场），以便对照。

1.200 s 和 1.202 s 两步都走自由边界分支（`t + dt = 1.2000000000000002` 不小于 1.2，`a > 0.55`；记录里两行 `eq_mode` 都是 `free`）。区别是 1.200 s 的 `Ip` 是给定的 73 800 A（`ip_given`），1.202 s 起 `Ip` 由回路算出。两步都用当时 `equil_step` 写进 `geo.j` 的 `j`，不另画。

## 2. “外场”是什么，打印哪些量

**外场** = `psi_conductors(em, I)`：所有导体（主动线圈 PF/CS + 真空室）的电流在网格上的磁通，不含等离子体自身场，不含虚拟场（scr 路径 `vf = 0`）。`I` 是这一步解完之后的导体电流，与同一步 `bd` 行用的是同一个数组。按 `bd` 行的拆法分三组：

- `tot`：全部导体（`I` 原样）
- `act`：只留前 `em.n_active` 路（主动线圈）
- `ves`：只留后面各路（真空室）

`tot = act + ves` 按线性逐位成立（第 5 节 I4 核对）。

对每一组，在 `(r_c, z_c)` 处由 `ψ = R·A_φ` 的双三次样条（`RectBivariateSpline(em.R, em.Z, ψ, kx=3, ky=3)`，与 `field_at` 同一种样条）求 `ψ_R, ψ_Z, ψ_RR, ψ_RZ, ψ_ZZ`，然后：

| 打印名 | 公式 |
|---|---|
| `BZ` | `ψ_R / R` |
| `BR` | `−ψ_Z / R` |
| `dBZdR` | `ψ_RR / R − ψ_R / R²` |
| `dBZdZ` | `ψ_RZ / R` |
| `dBRdR` | `−ψ_RZ / R + ψ_Z / R²` |
| `dBRdZ` | `−ψ_ZZ / R` |
| `n` | `−(R / BZ)·dBZdR`（衰减指数；`BZ = 0` 时记 `nan`） |
| `curl` | `dBRdZ − dBZdR`（真空场应接近 0，只作数值核对） |
| `div` | `dBRdR + BR/R + dBZdZ`（真空场应接近 0，只作数值核对） |

`R = r_c`。单位：T、T/m，`n` 无量纲。号的约定与 `bd` 行一致：`Ip > 0` 时 `BZ < 0` 往里拉（`F_R = J_φ·B_Z`），`BR > 0` 往 −Z 推（`F_Z = −J_φ·B_R`）。

## 3. 起点与只读核对（P0）

- 实现分支从本方案的提交拉出（它只比 `10de95f72cda6f1be2b9825b10c27ed973ff0eb0` 多这一份文档）。`git merge-base --is-ancestor 10de95f HEAD` 退出码 0；`git diff --stat 10de95f HEAD -- cedes tests tools` 为空。
- 改前 md5：`cedes/dina/a_dina.py` `9b0edd4b2d4a66851af261d3285f1acf`，`cedes/dina/bdiag.py` `ef3eb9683f235d5955bf4152dee256aa`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`tests/dina/test_bdiag.py` `b98763a599c6fdca26d4a49c5336a57a`。对不上就停。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`；`runs/s1a_scr130_bp/history.csv` md5 `7183e0ee72ecb35e7423d22a3c7e9fef`。
- `runs/s1a_scr130_ip738/history.csv`、`summary.json`、`runs/s1a_scr130_ip738.log` 必须还在。上一份记录没有写这个 `history.csv` 的 md5：**改代码之前**先算出来写进记录，并核对 651 行、135 列。不在就停，不重新生成。
- `DINA_ROOT` 不动，HEAD 照实记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。

## 4. 代码改动（只改 Python）

**`cedes/dina/bdiag.py`：** 新增两个函数，只读，不写任何传入的数组。

1. `field_grad_at(em, psi, r, z) -> dict[str, float]`：按第 2 节的表返回 `BZ, BR, dBZdR, dBZdZ, dBRdR, dBRdZ, n, curl, div`。`r`、`z` 为 NaN 或在网格外时全部返回 NaN，不抛异常。已有的 `field_at` 不改。
2. `ext_lines(em, t, I, geo, r_c, z_c) -> list[str]`：返回 4 行。

```
exc t=1.200 rc=… zc=… rcur=… zcur=… Raxis=… Zaxis=… Rgeo=…
ex t=1.200 part=tot BZ=… BR=… dBZdR=… dBZdZ=… dBRdR=… dBRdZ=… n=… curl=… div=…
ex t=1.200 part=act …（同上各键）
ex t=1.200 part=ves …（同上各键）
```

   数值一律 `:.9e`，时刻 `:.3f`。`rcur`、`zcur` 是 `geo.r_cur`、`geo.z_cur` 原值；`rc`、`zc` 是传进来的电流中心。

**`cedes/dina/a_dina.py`：** 紧接在现有 `bd_line` 打印之后加：

```python
if bnd_motion and coil_drive == "scr" and (abs(t + dt - 1.2) <= 1e-9 or abs(t + dt - 1.202) <= 1e-9):
    r_c, z_c = current_center(em, geo.j)
    for line in ext_lines(em, t + dt, I, geo, r_c, z_c):
        print(line, flush=True)
```

- 只在 `--bnd-motion` 且 `scr` 时打印，所以 15MA、ohmic、upstream 路径的日志也不变。
- 不加命令行参数，不加 `history` 列，不改 `summary.json`，不动 `bd`、`bp` 行。其他一行都不动。
- `current_center` 已在 `a_dina.py` 里使用；若顶层导入有环，就在打印处局部导入（与 `_upstream_seed` 的做法相同）。

**测试（`tests/dina/test_bdiag.py`，用文件里已有的 `_grid()`）：**

- `test_field_grad_vacuum_polynomial`：`ψ = R⁴ − 4R²Z²`（满足 `Δ*ψ = 0`）。解析值 `BZ = 4R² − 8Z²`，`BR = 8RZ`，`dBZdR = 8R`，`dBZdZ = −16Z`，`dBRdR = 8Z`，`dBRdZ = 8R`。在 `(6.2, 0.2)` 处相对差 ≤ 1e-4；`|curl|`、`|div|` ≤ 1e-4·`max|导数|`。
- `test_field_grad_uniform`：`ψ = 0.5·B0·R²`，`BZ = B0`，四个导数 ≈ 0（abs 1e-9），`n` ≈ 0。
- `test_field_grad_matches_field_at`：任取一个 `ψ`，`(5.88, 0)` 处 `BZ`、`BR` 与 `field_at` 的结果完全相等。
- `test_field_grad_nan_outside`：`r = nan` 和 `r = 20` 都返回全 NaN，不抛异常。
- `test_ext_lines_split_linear`：小网格上造一个 `em`（`G` 随机、`n_active = 3`、共 5 路），`ext_lines` 返回 4 行，前缀分别是 `exc t=1.200`、`ex t=1.200 part=tot`、`part=act`、`part=ves`；解析回来后 `tot` 各量与 `act + ves` 相对差 ≤ 1e-10（`n` 除外）。
- `pytest tests/dina -q` 跑两次（不设 `DINA_ROOT`、设上）。上一轮是 71 passed 12 skipped 和 83 passed；这次应各多 5 个 passed。若新测试数不同，照实写，前提是旧测试全过、没有新的失败。

## 5. 回归与运行（只到 1.30 s）

- **R1 15MA：** `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_center --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`。
- **R2 上上轮路径：** 不带 `--scr-breakdown-ip-end-A`，其余同上一轮，输出 `runs/s1a_scr130_bp_r3`。`history.csv` md5 必须是 `7183e0ee72ecb35e7423d22a3c7e9fef`。（它的日志会多 8 行 `ex`/`exc`，照实抄下，不判读。）
- **运行：** 与上一轮命令逐字相同，只换输出目录：

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --scr-breakdown-ip-end-A 73800 --bnd-motion --end 1.30 \
  --out runs/s1a_scr130_center 2>&1 | tee runs/s1a_scr130_center.log
```

线程环境照上一轮，所有运行在同一个 shell。

### 实现核对（I）

- **I0 轨迹不变：** `runs/s1a_scr130_center/history.csv` 与 `runs/s1a_scr130_ip738/history.csv` md5 相同；`tools/csv_diff.py --key t_s --exact --strict-columns` 全 651 行退出码 0；`summary.json` 逐键相同。
- **I1 日志：** `^exc t=` 恰好 2 行（`1.200`、`1.202`），`^ex t=` 恰好 6 行。去掉这 8 行后，`^bd t=`、`^bp t=` 各行与 `runs/s1a_scr130_ip738.log` 逐字节相同。日志没有 Python 报错。
- **I2 中心一致：** 每个时刻 `zc` 与 `history.csv` 同一行的 `z_cur` 按 `repr` 相等（1.200 s 应为 `0.19910258709046214`，1.202 s 应为 `0.3201112900505784`），`rc == rcur`，`zc == zcur`。
- **I3 真空核对：** 两个时刻 `part=tot` 的 `|curl|`、`|div|` ≤ 1e-2·`max(|dBZdR|, |dBZdZ|, |dBRdR|, |dBRdZ|)`。
- **I4 线性：** 两个时刻 `tot` 的 `BZ, BR` 和四个导数与 `act + ves` 相对差 ≤ 1e-8（打印只有 10 位有效数字）。

I0–I4 有一项不过：是实现出错，`git revert`，不判物理。R1、R2 不过同样处理，记下第一个不同的列和时刻。A0–A4 不重新判：I0 过了，结果与上一份记录逐条相同，照抄即可。

## 6. 要记的量

- 8 行 `exc`/`ex` 原样抄下。
- 两个时刻并列：`rc, zc` 与 `Raxis, Zaxis, Rgeo`；`tot` 的 `BZ, BR, n`；`act`、`ves` 各自的 `BZ, dBZdR`。
- 同一个 `tot` 在 `(5.88, 0)` 的 `BZ` 由 `bd` 行的 `Bz_act + Bz_ves` 得到（1.200 s 是 `−3.77475e-03` T），与 `rc` 处的 `BZ` 并列。

## 7. 下一份方案怎么用这些数（现在写定）

这一节只规定读法。本方案不改物理；下面任何一行指向的改动，都要另写方案。

**量：**

- **S（1.200 s）**：`S = |BZ_tot(r_c, z_c)| / B_v,req(r_c)`，`B_v,req(R) = 1e-7·Ip/R·[ln(8R/a) + β_p + l_i/2 − 3/2]`。`Ip`、`a`、`β_p`、`l_i` 只取上一轮 1.200 s 的 `bp` 行原值：`Ip = 73800`，`a = 1.568785375`，`β_p = 3.216516728`，`l_i = 0.9164815846`；`R = r_c`。另要求 `BZ_tot < 0`（往里拉的号），否则 S 记为负。1.202 s 没有 `bp` 行，不算 S。
- **n**：两个时刻 `tot` 的 `n`，以及 `act`、`ves` 各自的 `dBZdR` 占多少。
- **竖直**：两个时刻 `BR_tot` 的号（`> 0` 往 −Z 推，`< 0` 往 +Z 推）和 `dBRdZ`。

**背景数，不作依据：** 用同一公式在 (5.88 m, 0) 算，1.200 s 的 `|B_Z,ext| = 3.77475e-03` T，所需 `6.99776e-03` T，比值 0.539。它比上一轮小，是因为 `β_p` 从 1.996 升到 3.217（同样的压强，`Ip` 小了），真空室的 `Bz_ves` 也从 `2.460574e-02` 变成 `2.623031e-02`。`B_v,req` 里 `Ip·β_p` 一项随 `Ip` 下降反而变大，所以“再降 `Ip`”在这个公式里本来就走不通。这条只解释为什么不降 `Ip`，不拿它当改 `Ip` 的依据。

**读法表（几行可以同时成立，全部照实写；下一份方案先处理径向，再处理竖直）：**

| 结果 | 读法 | 下一份方案的方向 |
|---|---|---|
| I0–I4 不过 | 实现出错 | 查打印，不判物理 |
| `S ≥ 1.05`，且两个时刻 `0 < n < 1.5` | 在电流中心处外场够往里拉，径向也稳定。单点平衡在真正的中心也不是原因；问题在 1.200→1.202 s 的交接本身（1.200 s `Ip` 给定，1.202 s 交给回路，`Ip` 从 73 800 A 掉到 53 764.5 A） | 只打印交接前后两步回路方程里各项（导体电流变化、`Ip` 变化的来源）和 `r_c` 的变化，不改轨迹 |
| `S < 0.95` | 在实际的电流中心处外场不够往里拉。`r_c` 远离 5.88 m，外场在两点之间衰减 | 先打印 `z = z_c` 上从 5.88 m 到 `r_c` 的 `BZ_tot(R)` 与 `B_v,req(R)`，找出两者相等的 `R_eq`；再判是等离子体放的位置（击穿段画在哪里）还是外场形状的问题。不改线圈电流，不降 `Ip` |
| `0.95 ≤ S < 1.05` | 单点模型分不出来 | 打印电流加权的合力 `∫ j·B_Z,ext·2πR dA`、`∫ j·B_R,ext·2πR dA`，不再用单点 |
| 任一时刻 `n ≥ 1.5` | 外场在电流中心处径向不稳定，往外一偏就继续往外走，与 `Rmax` 一步贴上限制器相符 | 看 `act`、`ves` 哪一组的 `dBZdR` 主导。真空室主导：下一份只打印真空室电流在 1.200–1.202 s 的变化；主动线圈主导：对照 `scr_data.dat` 在 1.2 s 的线圈电流与 DINA 同一时刻的外场形状。不离开 `scr_data` |
| `n ≤ 0` | 竖直不稳定（拉长位形的常态），径向不是 `n` 的问题 | 归到竖直一行 |
| 任一时刻 `BR_tot < 0`（往 +Z 推） | +Z 跳变来自电流中心处的外场 `B_R`，不是 5.88 m 处的值（5.88 m 处 1.200 s 是 `+4.02e-04` T，往 −Z 推） | 竖直问题单独写方案：VS3 在 3.502 s 前是 1000 Ω，先只打印 VS3 在这一段的电流和电压，不加反馈 |
| 两个时刻 `BR_tot > 0`（往 −Z 推），但 `z_c` 仍 +Z 跳 | 外场不是 +Z 跳变的原因，跳变来自 `Ip` 给定→回路的交接 | 与第一行合并，只打印交接 |

不得写“`Ip` 还要再降”。

## 8. 记录

新写 `docs/cedes-iter-scenario-1a-center-record.md`，不改之前的记录。内容：P0 的 md5（含先算出的 `runs/s1a_scr130_ip738/history.csv` md5）和祖先关系；两次 pytest；R1、R2；运行命令；I0–I4；第 6 节的量；第 7 节的 S、n、`BR` 号，落在哪几行，原样用那几行的读法。A0–A4 照抄上一份记录并注明“轨迹相同，未重判”。

## 9. 不做的事

- 只加这个打印。不改 `Ip`（击穿末端仍 73 800 A，不在 1.200 s 之后给定 `Ip`），不改线性段起止时刻。
- 线圈不离开 `scr_data.dat`，不改 `--ptoke0-eu 1.60`，不去掉 `--bnd-motion`，不放宽 A0–A4，不打开 `--ip-schedule upstream`，不加虚拟场，不加 VS 反馈，不改 VS3 电阻。
- 不在其他时刻打印，不扩 `bd`、`bp` 行，不加 `history` 列。不改 15MA、ohmic 路径，不改 Fortran。不跑过 1.30 s，也不说这一轮离 66 s 更近了。
