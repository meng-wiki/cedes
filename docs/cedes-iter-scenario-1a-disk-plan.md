---
cursor:
  subagentId: "bc-a3be07a0-87b9-51e4-8791-40dfb0180ef7"
---

# CEDES ITER 纯 Python：Scenario_1a_2MA 电流驱动，击穿圆盘改为上游 1.60 m 的方案

对象：`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-impl-343e`，提交 `b368a06c5c269517f7f69b2eeb29b0405b90603d`。上一份诊断是 `docs/cedes-iter-scenario-1a-next-plan.md`（分支 `cursor/iter-scenario-1a-next-plan-0c71`）。

本文只是方案，不改求解器，不跑放电，不开 PR。

## 0. 结论

- **Meng 的决定：** `scr` 这条路的击穿圆盘半径可以改。唯一改动是取上游值 `eu = 160` cm，即 1.60 m，不再用写死的 0.50 m。
- **Ip 不给定。** 电流驱动只输入 11 路线圈电流（`scr_data.dat`），`Ip` 照旧由 CEDES 的等离子体回路算出来（`step_prescribed_coils`，磁链守恒）。不打开 `--ip-schedule upstream`，不加虚拟场，不开 `--bnd-motion`，不改回电压驱动。
- **怎么打开：** 命令行 `--coil-drive scr --ptoke0-eu 1.60`。没有场景文件里的值可读：上游的 `eu = 160` 写死在 `n_matlab_kav.f:2612`（`read_data_c`），不在场景目录里。`--ptoke0-eu` 的默认值仍是 0.50，15MA 和 ohmic 的默认路径不变。
- **不承诺会过。** ohmic 的 s1f（`runs/s1f_eu`）已经单独试过 1.60 m，几何仍失败：1.200 s 就贴上外侧限制器（`lim_R` = 8.363 m），1.25 s 缩到 a = 0.318 m、Rmin = 7.736 m。1a 上一轮 `runs/s1a_scr130` 在 1.204 s 的 `Rmin_m` = 6.717 m，也是缩到外侧限制器。本方案在 `scr` 上只做这一处改动，1.30 s 的结果按第 5 节对照 s1f 这个已知失败来读。

## 1. 起点与只读核对（P0）

- 从 `b368a06c5c269517f7f69b2eeb29b0405b90603d` 拉新分支，`git rev-parse HEAD` 必须对上。改前 md5：`cedes/dina/a_dina.py` `0069a4c2d88d4a06ebe0b25e33e969c1`，`cedes/dina/circuit.py` `fa14eb38a7a33da9efe0e3d7dff5bb01`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`。
- 上游行号只认临时克隆 `/tmp/dina-release-3.4-91f28d3`（`release/3.4` = `91f28d3`）。核对 `n_matlab_kav.f:2555`（`r0 = 588`）、`n_matlab_kav.f:2612`（`eu = 160.d0`）、`neqm.f:53–73`（`ptoke0` 在半径 `eu` 的圆盘里铺电流）。对不上就把“上游值 1.60 m”记为“未核”，并停在 P0，不改代码。
- `DINA_ROOT=/home/nkuai/data/workarea/DINA-IMAS-iter` 不动，HEAD 照记录写实际值（记录里是 `d68cd63`）。
- 场景目录沿用 `runs/scen1a_root`（`tools/scenario_overlay.py` 生成，41 个文件）。先对 `runs/scen1a_root/manifest.json` 做 md5，与上一轮一致才用；不一致就按记录里的命令重新生成，再比 md5。

## 2. 代码改动（只有 Python，只动 `scr` 分支）

### 2.1 求解器：一处

`cedes/dina/a_dina.py` 的 `run()` 里，`if coil_drive == "scr":` 这一段目前有：

```python
if float(ptoke0_eu_m) != 0.50:
    raise ValueError("coil_drive scr cannot be combined with a non-default --ptoke0-eu")
```

改成只接受两个值：0.50（上一轮，可以复现 `runs/s1a_scr130`）和 1.60（上游 `eu`）。其他值仍然报错：

```python
if float(ptoke0_eu_m) not in (0.50, 1.60):
    raise ValueError("coil_drive scr accepts --ptoke0-eu 0.50 or the upstream 1.60 only")
```

除此之外什么都不改：

- `R0, Z0, a0 = 5.88, 0.0, float(ptoke0_eu_m)`（`:701`）原样不动。半径就是从这里进入击穿段的。
- 椭圆支条件 `t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5`、`found.a > 0.3`、`_ellipse_zcur_live`、`equil_step`、`step_prescribed_coils`、`_lp`、电阻、VS3 和容器都不动。
- `scr` 与 `--ip-schedule upstream`、`--bnd-motion`、`--checkpoint`、`--restart` 的四条互斥原样保留。
- `main()` 和 `--ptoke0-eu` 的默认值 0.50 不动。`kmc` 分支完全不碰，所以 15MA（不传 `--ptoke0-eu`）和 ohmic 这两条路径的代码行为不变。
- history、`summary.json` 不加列、不加键。半径靠日志里那行 `plasma in 1.098s  R=5.880 a=1.600`，以及 1.100–1.198 s 的 `Rmin_m` = 4.28、`Rmax_m` = 7.48 来确认。

### 2.2 测试

- `tests/dina/test_coil_drive_scr.py` 的 `test_scr_rejects_each_forbidden_flag`：把 `{"ptoke0_eu_m": 1.60}` 换成 `{"ptoke0_eu_m": 1.00}`，这个值仍然必须报 `ValueError`。其余四项不动。
- 新加一个测试 `test_scr_accepts_upstream_disk`：`run(coil_drive="scr", ptoke0_eu_m=1.60, scenario="/no/such/scenario", t_end_s=0.0)` 可以抛异常（场景不存在），但异常信息里不能出现 `ptoke0-eu`。也就是说，互斥检查放行了，失败发生在后面读场景的时候。
- `tests/dina/test_ptoke0_eu.py` 不动。
- `pytest tests/dina -q`：先不设 `DINA_ROOT` 跑一次，再设上跑一次，两次都写进记录。上一轮设了 `DINA_ROOT` 是 70 passed，这次预期是 71 passed。

## 3. 回归（先过回归，再跑 1a）

- **15MA：** 照记录里的命令，不传 `--coil-drive`，不传 `--ptoke0-eu`：
  `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_disk --checkpoint 4.0 10.40 11.20`。
  `history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`。另外 `csv_diff --key t_s --exact --strict-columns` 对 `runs/s0_15_seed/history.csv` 退出码 0，`summary.json` 与种子逐键相同。
- **ohmic：** 把 `docs/cedes-iter-scenario-1a-record.md`“回归”一节里那条 ohmic 命令原样重跑，输出到 `runs/s1a_ohm130_disk`，对 `/home/nkuai/data/workarea/cedes-iter-dina-py-338e/runs/s1q_vf130/history.csv` 每列 `n_diff = 0`，`csv_diff` 退出码 0，651 行。这条命令走的是 `kmc`，是 ohmic 原有路径的回归，不属于本场景，也没有用到 `scr`。
- 任何一条不过就停，不跑 1a，先查改动是不是漏到了 `scr` 分支之外。

## 4. 1a 运行：只到 1.30 s

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --end 1.30 --out runs/s1a_scr130_eu160
python tools/scr_compare.py --history runs/s1a_scr130_eu160/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130_eu160/scr_compare.csv
```

只加了 `--ptoke0-eu 1.60`，其余参数和 `runs/s1a_scr130` 那次完全一样。不传 `--checkpoint`、`--restart`。不跑过 1.30 s：本方案里没有 3.60 s、6.00 s 或 66 s。

### 门槛（与上一份方案的 A0–A4 相同，不放宽）

- **A0** `stopped == "completed"`，`t_reached_s == 1.30`，651 行，`Ip_A` 无 NaN。
- **A1** 只用线圈电流驱动：每一行、每一路 `|I_c{k} − I_ref[k]| ≤ 1e-6` A·匝（`scr_compare.csv`）。
- **A2** 没有电压驱动：日志里没有 KMC 抽取输出；`Vff_*`、`Vfb_*`、`Vterm_*` 全为 0；`V_VS3` 全为 NaN；没有 `supply_sat_fraction`；`coil_drive` 是 `scr` 那条字符串。
- **A3** `Ip` 由回路算出：`Ip_A` 为正，1.10–1.30 s 单调不减；1.20 s 和 1.30 s 两个节点上 `|Ip_A − Ip_ref| / Ip_ref ≤ 0.20`（`Ip_ref` 分别是 100.0 kA、209.1 kA，`np.interp` 后乘 1e6）。
- **A4** 等离子体受约束、不漂：1.098 s 以后每一行 `confined = 1`，`0.3 < a_m < 2.5`，`Rmin_m ≥ 4.0`，`|z_cur| < 0.3 m`。`z_cur` 为 NaN 照旧算越界。

A3 或 A4 任一项不过：记下第一次越界的时刻和那一行，然后停。不调参数，不换输入，不加 VS 反馈，不做第二处改动。

### 要列出来的量（只列，不判）

- 日志里的 `plasma in` 那一行。1.100–1.198 s 的 `Rmin_m`、`Rmax_m`、`a_m`，应当只有 4.28、7.48、1.6 这一组值。
- 1.198–1.212 s 每一行：`t_s eq_mode a_m Rmin_m Rmax_m lim_R lim_Z Ip_A z_cur`。
- 1.10、1.15、1.20、1.25、1.30 s 这五个节点上，上一份方案第 155 行列的那些平衡量。

## 5. 1.30 s 结果怎么对照 s1f 这个已知失败来读

先说预期机制（从代码推出来，没有跑过）：a0 = 1.6 > 0.55，所以从 1.198 s 起步的那一步不再走椭圆支，1.200 s 直接进 `equil_step`（与 s1f 的 E2 一样）。上一轮那种“椭圆支按 a = 0.5 的 Lp 守恒、再收下 a = 1.31 的 `found`”的交接错配因此消失。交接前的 Lp 从 2.065×10⁻⁵ H 降到 1.205×10⁻⁵ H（li = 0.5，比值 1.713），由回路算出的 `Ip` 应当比上一轮高。

对 1.20 s 节点不乐观：s1f 的 1.198 s `Ip` 从 62.3 kA 翻到 124.7 kA，1.200 s 第一行 `free` 又跳到 158.2 kA。1a 上一轮 1.20 s 是 62.08 kA；只按电感比 1.713 估是约 106 kA；按 s1f 的 1.198 s 和 1.200 s 两个比例（2.0、2.49）估是 125–155 kA。20% 的上限是 120 kA，所以能不能过签不出来，偏向不过。1.30 s 的 `Ip_ref` 是 209.1 kA，s1f 在 1.3 s 只有 95.7 kA。两种可能都是 A3 不过。

读法按结果分五种：

| 结果 | 怎么读 | 下一步 |
|---|---|---|
| A0–A2 有一项不过 | 实现出错（线圈电流没钳住，或者漏进了电压驱动），与半径无关 | 查改动，不判物理 |
| A4 不过，且 1.200–1.212 s 里 `lim_R` ≈ 8.36 m、Rmin 往 ≥ 6.5 m 走（与 s1f 的 4.264 → 7.450 m 同一形态；上一轮 1.204 s 是 6.717 m） | 与 s1f 同一个已知失败：击穿圆半径不是往外侧限制器缩的唯一原因。换成线圈电流驱动也没有改变这一点 | 停在 1.30 s。下一份只写决定点交给 Meng，不在本方案里加第二处改动 |
| A4 不过，但等离子体没有往外缩（Rmin 一直 < 6.0 m，越界只因为 `z_cur`，或者 1.208 s 以后回到椭圆支时 `z_cur` 又记成 NaN） | 与 s1f 不同。1.60 m 圆盘在 `scr` 上解决了“往外缩”的问题，剩下的是竖直方向（VS3 在 3.502 s 前是 1000 Ω，等于开路），或者 `z_cur` 的记账问题 | 停。如果是 NaN，就照上一份第 5 节记为记账问题，不放宽 A4 |
| A4 过，只有 A3 不过 | 几何比 s1f 好，`Ip` 的大小仍不对 | 停。只列出 1.198–1.212 s 的 `Ip` 跳变，不调参数 |
| A0–A4 全过 | 本方案的门槛过了 | 只记录。跑 3.60 s 要另写一份方案，不在本方案里 |

附带注意一点（已知行为，不改）：1a 的 `t_tran2d_s` = 3.5。如果等离子体在 1.2–1.5 s 缩到 a ≤ 0.55 m、回到椭圆支，又收下新的 `found`，这一行的 `z_cur` 会是 NaN（s1f 在 1.208 s 就回到了椭圆支）。按 A4 这仍算越界。

## 6. 记录

新写 `docs/cedes-iter-scenario-1a-disk-record.md`，不改上一轮的 `docs/cedes-iter-scenario-1a-record.md`。内容：P0 的 md5 和行号核对；两次 pytest；两条回归；1a 的命令、`summary.json`、A0–A4 逐条结果；第 4 节要列的那些量；第 5 节落在哪一行。

## 7. 不做的事

- 不给定 `Ip`：不用 1.100–1.202 s 的上游 `Ip` 表，不打开 `--ip-schedule upstream`，不加虚拟场，不开 `--bnd-motion`。
- 不改回电压驱动，不构造 KMC，不加 VS 反馈，不换借来的输入。
- 不放开 `scr` 与 `--ip-schedule upstream`、`--bnd-motion`、`--checkpoint`、`--restart` 的互斥。`--ptoke0-eu` 也只放开 1.60 这一个值。
- 不改 15MA（md5 `8cc7c2482366783476a9fc72c319ff50`）和 ohmic 路径，不改 `--ptoke0-eu` 的默认值 0.50。
- 不跑过 1.30 s。不改 Fortran。不改 A0–A4。
