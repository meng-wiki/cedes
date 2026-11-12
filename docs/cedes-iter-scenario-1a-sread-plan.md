---
cursor:
  subagentId: "bc-fa322ca1-bfd9-5ece-8f55-b4506eca4c9d"
---

# Scenario_1a：沿 `z = z_c` 打印外场 `B_Z,tot(R)` 与所需垂直场 `B_v,req(R)`，求 `R_eq`（1.200 s，只打印）

依据：`docs/cedes-iter-scenario-1a-center-plan.md` 第 7 节的读法表；`docs/cedes-iter-scenario-1a-center-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-center-343e`，提交 `542e5f31e0fc89fc1f13bf61bd0abf0d7195f888`）。

本文只是方案：不改求解器，不跑放电，不开 PR。目标仍是 Scenario_1a 电流驱动跑到 66 s。这一份是其中一轮，只加一个打印，轨迹不变，不会让轨迹离 66 s 更近。

## 0. 结论

- 上一轮的数：1.200 s 电流中心 `r_c = 6.155402655 m`、`z_c = 0.19910258709046214 m`，`B_Z,tot = −3.622099700e-03 T`，`S = 0.537`；两个时刻 `n_tot` 是 0.782、0.263；两个时刻 `B_R,tot > 0`（往 −Z 推），`z_c` 仍从 0.199 m 跳到 0.320 m。
- 读法表里成立的有两行：`S < 0.95`（径向），以及“两个时刻 `BR_tot > 0`，但 `z_c` 仍 +Z 跳”（竖直）。`n ≥ 1.5`、`n ≤ 0`、`BR_tot < 0`、`0.95 ≤ S < 1.05`、`S ≥ 1.05` 这几行都不成立。
- 表头写定“先处理径向，再处理竖直”。所以**这一轮只执行 `S < 0.95` 这一行**：在 1.200 s，沿 `z = z_c` 打印 `B_Z,tot(R)` 与 `B_v,req(R)`，从 5.88 m 到 `r_c`，找两者相等的 `R_eq`。竖直那一行（只打印交接）留到下一轮，不在这一轮合并。
- 这一行本身是一个打印，不是已签的物理改动。所以轨迹必须与上一轮逐字节相同：`history.csv` md5 仍是 `7cd92bab081d5897d657acf3bddd0091`。只到 1.30 s。
- 不降 `Ip`；击穿末端仍是 73 800 A；线圈仍取 `scr_data.dat`；`--ptoke0-eu 1.60`；只改 Python；15MA `history.csv` md5 必须仍是 `8cc7c2482366783476a9fc72c319ff50`。

## 1. 打印什么

**时刻：** 只在 1.200 s（`abs(t + dt − 1.2) ≤ 1e-9`）。1.202 s 没有 `bp` 行，`B_v,req` 没有定义，不打。

**线：** `z = z_c`，`z_c` 与 `r_c` 用 `current_center(em, geo.j)`，与上一轮 `exc` 行同一个值（同一个 `geo.j`）。

**公式（与上一份方案第 7 节完全相同，只把 `R` 当变量）：**

`B_v,req(R) = 1e-7·Ip/R·[ln(8R/a) + β_p + l_i/2 − 3/2]`

`Ip`、`a`、`β_p`、`l_i` 取这一步 `bp` 行用的同一组数（运行时由 `beta_parts(Ip, li, rho, ne, te, ni, ti, a, kappa)` 得到，与打印的 `bp` 行同源）。上一轮这组数是 `Ip = 73800`，`a = 1.568785375`，`β_p = 3.216516728`，`l_i = 0.9164815846`。`a`、`β_p`、`l_i` 不随 `R` 变。

**比值：** `ratio(R) = −B_Z,tot(R, z_c) / B_v,req(R)`。带号：`B_Z,tot < 0`（往里拉）时为正，与 S 的号约定相同。`ratio(r_c)` 就是 S。

**两段采样，同一个打印：**

1. **段 `seg`（表里写的范围）：** `R_k = 5.88 + 0.01·k`，`k = 0, 1, …`，直到 `R_k < r_c` 的最后一个，再补上 `R = r_c` 本身。上一轮约 29 个点。
2. **段 `chord`（同一条线在限制器内的全长）：** 从 `em.R[0]` 到 `em.R[-1]`，步长 0.01 m，只留 `(R, z_c)` 在 `em.limiter_R/limiter_Z` 多边形内的点（`matplotlib.path.Path.contains_point`，与 `surface_points` 同一种判法）。

为什么要第二段：读法表这一行要“找出 `R_eq`”，再判“是放的位置还是外场形状”。只看 5.88 m 到 `r_c`，若那里没有交点，就判不了。按上一轮的数估：`B_v,req` 在 5.88 m 是 `6.998e-03 T`、在 `r_c` 是 `6.740e-03 T`，局部按 `R^−0.82` 下降；`n_tot = 0.78`，`B_Z,tot` 按 `R^−0.78` 下降。两者几乎平行，`ratio` 在这一段大约从 0.54 变到 0.54。`R_eq` 很可能不在 `seg` 里。`chord` 只是同一条线、同一个公式的延长，不是第二个改动，也不改任何输入。

**每个点打印：** `B_Z,tot`、`B_Z,act`、`B_Z,ves`（按上一轮 `ext_lines` 的拆法：`tot` 全部导体，`act` 前 `em.n_active` 路，`ves` 其余），`B_v,req`，以及方括号里三项 `L = ln(8R/a)`、`β_p`、`l_i/2`（后两项是常数，只在头行打一次）。用 `field_grad_at` 的 `BZ`（同一种双三次样条）。

## 2. 代码改动（只改 Python）

**`cedes/dina/bdiag.py`：** 新增，只读，不写任何传入的数组。

1. `bv_req(R, Ip, a, beta_p, li) -> float`：上面的公式。`R ≤ 0` 或 `a ≤ 0` 返回 NaN。
2. `sread_lines(em, t, I, r_c, z_c, Ip, a, beta_p, li) -> list[str]`：

```
svh t=1.200 rc=… zc=… Ip=… a=… beta_p=… li=… nseg=… nchord=…
sv t=1.200 seg=seg R=… BZtot=… BZact=… BZves=… Bvreq=… L=… ratio=…
…（seg 每点一行，最后一行 R = rc）
sv t=1.200 seg=chord R=… （同上各键）
…（chord 每点一行）
sve t=1.200 seg=seg Req=… nreq=… ratio_lo=… ratio_hi=… ratio_max=… R_at_max=…
sve t=1.200 seg=chord Req=… nreq=… ratio_lo=… ratio_hi=… ratio_max=… R_at_max=… Rin=… Rout=…
```

   - 数值 `:.9e`，时刻 `:.3f`，`nseg`、`nchord`、`nreq` 是整数。
   - `Req`：`ratio − 1` 在相邻两点之间变号时，线性插值得到的 `R`。有多个时 `nreq` 记个数，`Req` 记最靠近 `r_c` 的那个；没有时 `Req=nan`、`nreq=0`。
   - `ratio_lo`、`ratio_hi` 是段两端的 `ratio`；`ratio_max`、`R_at_max` 是段内最大的 `ratio` 及其位置。`Rin`、`Rout` 是 `chord` 第一、最后一个点的 `R`。
   - 三组场用 `psi_conductors(em, piece)` 各算一次，然后在各点用 `field_grad_at(...)["BZ"]`。

**`cedes/dina/a_dina.py`：** 只在现有 1.200 s 的 `bp_line` 打印之后加：

```python
if bnd_motion and coil_drive == "scr" and abs(t + dt - 1.2) <= 1e-9:
    part = beta_parts(Ip, li, rho, charge.ne, te, charge.ni, ti, geo.a, geo.kappa)
    r_c, z_c = current_center(em, geo.j)
    for line in sread_lines(em, t + dt, I, r_c, z_c, part["Ip"], part["a"], part["beta_p"], part["li"]):
        print(line, flush=True)
```

- 导入改为 `from cedes.dina.bdiag import bd_line, beta_parts, bp_line, ext_lines, sread_lines`。
- 不加命令行参数，不加 `history` 列，不改 `summary.json`，不动 `bd`、`bp`、`exc`、`ex` 行。其他一行都不动。

**测试（`tests/dina/test_bdiag.py`，用已有的 `_grid()`，限制器是 `R ∈ [3.5, 8.5]`、`Z ∈ [−5, 5]`）：**

- `test_bv_req_formula`：给定一组数，与手算逐位相等；`R = 6.155402655`、上一轮那组数时等于 `6.739552513e-03`（相对 1e-9）。
- `test_sread_uniform_req`：造 `em`（`_grid()` 加 `G`、`n_active`），令 `ψ_tot = 0.5·B0·R²`、`B0 < 0` 取值使 `ratio(6.5) = 1`。`sread_lines(..., r_c = 7.0, z_c = 0.2, ...)`：`seg` 的 `Req` 与 6.5 差 ≤ 1e-3，`nreq = 1`；`seg` 最后一点 `R = 7.0`。
- `test_sread_no_req`：`B0` 取到 `ratio` 在全段 < 1，`Req=nan`、`nreq=0`，不抛异常。
- `test_sread_chord_inside_limiter`：`chord` 所有点都在 `[3.5, 8.5]`；`Rin`、`Rout` 与 3.5、8.5 差 ≤ 0.01。
- `test_sread_split_linear`：`BZtot` 与 `BZact + BZves` 相对差 ≤ 1e-10（用未取整的值）。
- `pytest tests/dina -q` 跑两次（不设 `DINA_ROOT`、设上）。上一轮是 76 passed 12 skipped 和 88 passed；这次应各多 5 个 passed。若数目不同，照实写，前提是旧测试全过、没有新的失败。

## 3. 起点与只读核对（P0）

- 实现分支从本方案的提交拉出（本方案只比 `542e5f31e0fc89fc1f13bf61bd0abf0d7195f888` 多这一份文档）。`git merge-base --is-ancestor 542e5f31 HEAD` 退出码 0；`git diff --stat 542e5f31 HEAD -- cedes tests tools` 为空。
- 改前 md5：`cedes/dina/a_dina.py` `a019c547641be33ee4be84dae4a5d4c8`，`cedes/dina/bdiag.py` `1469bd49904d9c016d49fa9abaab578a`，`tests/dina/test_bdiag.py` `df51c1487807346b5ce1e519b5b18541`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`。对不上就停。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`；`runs/s1a_scr130_bp/history.csv` md5 `7183e0ee72ecb35e7423d22a3c7e9fef`；`runs/s1a_scr130_center/history.csv` md5 `7cd92bab081d5897d657acf3bddd0091`。
- `runs/s1a_scr130_center.log` 必须还在。上一份记录没有写这个日志的 md5：**改代码之前**先算出来写进记录。不在就停，不重新生成。
- `DINA_ROOT` 不动，HEAD 照实记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。

## 4. 回归与运行（只到 1.30 s）

- **R1 15MA：** `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_sread --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`。
- **R2：** 不带 `--scr-breakdown-ip-end-A`，其余同下面的运行命令，输出 `runs/s1a_scr130_bp_r4`。`history.csv` md5 必须是 `7183e0ee72ecb35e7423d22a3c7e9fef`。它的日志会多出 `svh`/`sv`/`sve` 行，只记行数，不判读。
- **运行：** 与上一轮逐字相同，只换输出目录：

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --scr-breakdown-ip-end-A 73800 --bnd-motion --end 1.30 \
  --out runs/s1a_scr130_sread 2>&1 | tee runs/s1a_scr130_sread.log
```

线程环境照上一轮，所有运行在同一个 shell。

### 实现核对（I）

- **I0 轨迹不变：** `runs/s1a_scr130_sread/history.csv` md5 是 `7cd92bab081d5897d657acf3bddd0091`；`tools/csv_diff.py --key t_s --exact --strict-columns` 对 `runs/s1a_scr130_center/history.csv` 全 651 行退出码 0；`summary.json` 逐键相同。
- **I1 日志：** `^svh t=1.200` 恰好 1 行，`^sve t=1.200` 恰好 2 行，`^sv t=1.200 seg=seg` 行数等于 `nseg`，`seg=chord` 行数等于 `nchord`；没有别的时刻出现这三种前缀。去掉这些行后，日志与 `runs/s1a_scr130_center.log` 逐字节相同（含 `bd`、`bp`、`exc`、`ex` 行）。没有 Python 报错。
- **I2 与上一轮衔接：** `svh` 的 `rc`、`zc` 与上一轮 `exc t=1.200` 的打印字符串相同；`Ip`、`a`、`beta_p`、`li` 与 `bp t=1.200` 行的打印字符串相同。`seg` 最后一点 `R` 的字符串等于 `rc`，该点 `BZtot` 等于上一轮 `ex t=1.200 part=tot` 的 `BZ`（`−3.622099700e-03`），`BZact`、`BZves` 等于 `part=act`、`part=ves` 的 `BZ`，`ratio` 与 `0.537439198` 相对差 ≤ 1e-8。
- **I3 线性：** 每个点 `BZtot` 与 `BZact + BZves` 相对差 ≤ 1e-8（打印取整）。
- **I4 背景数衔接：** `seg` 第一点 `R = 5.88`。它在 `z = z_c` 不在 `z = 0`，所以不要求等于 `bd` 行的 `Bz_act + Bz_ves = −3.77475e-03`，只并列记下两者之差，差的相对值超过 0.1 时在记录里写明。

I0–I3 有一项不过：是实现出错，`git revert`，不判物理。R1、R2 不过同样处理，记下第一个不同的列和时刻。A0–A4 不重新判：I0 过了，照抄上一份记录并注明“轨迹相同，未重判”。

## 5. 要记的量

- `svh`、两行 `sve` 原样抄下；`sv` 行全部附在记录末尾。
- 一张表：`seg` 每 0.05 m 一行（加两端），列 `R, BZtot, BZact, BZves, Bvreq, ratio`。
- `chord` 的 `Rin, Rout, ratio_max, R_at_max, Req, nreq`；`R_at_max` 处 `BZact`、`BZves` 和 `Bvreq` 方括号三项各占多少。
- 1.200 s 的等离子体外缘 `Rmax`（`history.csv` 原值）与 `lim_R`，与 `R_eq`（若有）+ `a` 并列。

## 6. 下一份方案怎么用这些数（现在写定）

本方案不改物理；下面任何一行指向的改动，都要另写方案。几行可同时成立，全部照实写。径向这几行处理完，下一份再执行中心方案表里的竖直行（`BR_tot > 0` 但 `z_c` +Z 跳：只打印 `Ip` 给定→回路交接前后两步）。

| 结果 | 读法 | 下一份方案的方向 |
|---|---|---|
| I0–I3 不过 | 实现出错 | 查打印，不判物理 |
| `seg` 里有 `R_eq`（`nreq ≥ 1`） | 5.88 m 到 `r_c` 之间有外场够拉的位置，等离子体放在了它外侧 | 位置问题：只打印击穿段画等离子体的中心（`ptoke0`、画出的椭圆 `R0`）随时间的值，与 `R_eq` 对照。不改 `--ptoke0-eu`，不改线圈 |
| `seg` 没有，`chord` 里 `R_eq < 5.88` | 平衡位置在更内侧，等离子体放得太靠外 | 同上一行，位置问题，只打印 |
| `seg` 没有，`chord` 里 `R_eq > r_c` 且 `R_eq + a < lim_R`（外侧限制器） | 平衡位置在 `r_c` 外侧、仍在室内；等离子体往外走到那里本是“平衡”，贴限制器是因为 `R_eq` 太靠外 | 外场形状问题：只打印 `R_eq` 处 `BZact`、`BZves` 各自的值和真空室电流在击穿段的累积，看是哪一组把 `R_eq` 推外。不离开 `scr_data` |
| `chord` 有 `R_eq` 但 `R_eq + a ≥ lim_R`，或 `chord` 全段 `ratio_max < 0.95`（无 `R_eq`） | 限制器内没有可用的径向平衡：在 `z = z_c` 上任何位置外场都不够拉。不是位置问题，是外场大小/形状相对于这组 `Ip, β_p, l_i` 不够 | 先看 `R_at_max` 处的分解：若 `BZves` 抵消 `BZact` 的比例 > 0.8（上一轮在 `r_c` 是 0.876），下一份只打印真空室各路电流在 0–1.200 s 的来源（感应量随时间）；若方括号里 `β_p` 占一半以上（上一轮 3.217/5.62），下一份只打印 1.200 s 前 `p_avg` 的来源（`ne`、`Te`、`ni`、`Ti` 各自的体平均）。不降 `Ip`，不改线圈电流 |
| `chord` 全段 `0.95 ≤ ratio_max < 1.05` | 单点模型分不出来 | 打印电流加权的合力 `∫ j·B_Z,ext·2πR dA`，不再用单点 |

不得写“`Ip` 还要再降”。

## 7. 记录

新写 `docs/cedes-iter-scenario-1a-sread-record.md`，不改之前的记录。内容：P0 的 md5（含先算出的 `runs/s1a_scr130_center.log` md5）和祖先关系；两次 pytest；R1、R2；运行命令；I0–I4；第 5 节的量；落在第 6 节哪几行，原样用那几行的读法。A0–A4 照抄上一份记录并注明“轨迹相同，未重判”。

## 8. 不做的事

- 只加这个打印，只在 1.200 s。不执行竖直那一行（交接打印），不在别的时刻打印，不扩 `bd`、`bp`、`exc`、`ex` 行，不加 `history` 列。
- 不改 `Ip`（击穿末端仍 73 800 A，1.200 s 之后 `Ip` 由回路计算），不改线性段起止时刻。
- 线圈不离开 `scr_data.dat`，不改 `--ptoke0-eu 1.60`，不去掉 `--bnd-motion`，不放宽 A0–A4，不打开 `--ip-schedule upstream`，不加虚拟场，不加 VS 反馈，不改 VS3 电阻。
- 不改 15MA、ohmic 路径，不改 Fortran。不跑过 1.30 s，也不说这一轮离 66 s 更近了。
