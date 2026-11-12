---
cursor:
  subagentId: "bc-b2599fb1-5757-5af5-a4ce-41191b3c2376"
---

# CEDES ITER 纯 Python：Scenario_1a_2MA 电流驱动，击穿段给定 Ip 直线的方案

依据：Meng 的规则 `docs/cedes-iter-scenario-1a-ip-rule.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-ip-rule-697e`，提交 `53db0bf`）。求解器：分支 `cursor/iter-scenario-1a-disk-343e`，提交 `10e76b10f03c37d2b4c8e0d706d2dab4a85ec453`。上一轮结果：`docs/cedes-iter-scenario-1a-disk-record.md`（`runs/s1a_scr130_eu160`）。

本文只是方案：不改求解器，不跑放电，不开 PR。

## 0. 结论

- **唯一改动：** 击穿段 1.098–1.200 s 内，`Ip` 按一条直线给定：1.098 s 为 0 A，1.200 s 为 `scr_data.dat` 在 1.200 s 的值 0.10 MA（`sc.ip_A(1.200)` = 1.0×10⁵ A）。表里 1.10–1.198 s 的中间 `Ip` 点不用。
- **起点取 1.098 s 的 0 A。** 表上 1.10 s 的 0.001 MA 不是起点。若改用它，直线最多移动 0.961 kA（在 1.100 s；1.15 s 处 0.48 kA，1.200 s 处为 0），不到 1 kA。本方案只用 1.098 s 的 0 A，不提供第二种选项。
- **1.200 s 之后由 CEDES 计算 `Ip`。** 从 1.202 s 那一步起回到 `step_prescribed_coils`（等离子体回路，磁链守恒）。爬升段不给定 `Ip`，不对整个放电打开 `--ip-schedule upstream`。
- **线圈电流照旧：** 每一步 11 路线圈电流都取自 `scr_data.dat`。`--ptoke0-eu 1.60` 保留。没有其他物理改动。
- **开关：** 新加命令行开关 `--scr-breakdown-ip`，只有和 `--coil-drive scr` 一起用才合法。默认关闭。不选这个场景时，15MA（`history.csv` md5 `8cc7c2482366783476a9fc72c319ff50`）和 ohmic 路径都不受影响。
- **已知失败，不回避：** ohmic s1h 把 `Ip` 钉在 101 kA，1.25 s 仍贴上外侧限制器（a = 0.280 m，Rmin = 7.812 m）。1.60 m 的 `scr` 运行 `runs/s1a_scr130_eu160` 也贴上了：1.200 s Rmax = lim_R = 8.363 m，1.202 s Rmin = 6.860 m。本方案仍然只加这条 `Ip` 直线。第 5 节写明结果重复这个失败时怎么读。门槛不过就停在 1.30 s，不跑到 66 s，门槛也不放宽。

## 1. 起点与只读核对（P0）

- `53db0bf` 是 `10e76b10` 的后代，只多了三份文档（`ip-rule`、`lessons`、`round-plan`）。实现分支从 `53db0bf` 拉出（如果本方案已提交，也可以从本方案的提交拉出），这样求解器提交和规则都在分支里。拉出后检查：
  - `git merge-base --is-ancestor 10e76b10f03c37d2b4c8e0d706d2dab4a85ec453 HEAD` 退出码为 0；
  - `git diff --stat 10e76b10 HEAD -- cedes tests tools` 输出为空；
  - 改前 md5：`cedes/dina/a_dina.py` `8dc7f84d4f9db5bb81903b8eb0512eec`，`cedes/dina/circuit.py` `fa14eb38a7a33da9efe0e3d7dff5bb01`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`。
  - 任何一项对不上，就停在 P0，不改代码。
- `DINA_ROOT=/home/nkuai/data/workarea/DINA-IMAS-iter` 不动，HEAD 照实际值记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。
- 场景目录沿用 `runs/scen1a_root`。`manifest.json` md5 必须是 `7a15e484203ea24d15ac3a68ebb60231`（41 个文件）。不一致就按原命令用 `tools/scenario_overlay.py` 重新生成，再比一次 md5。
- 读表核对：`load_scenario("runs/scen1a_root").ip_A(1.200)` 必须是 1.0×10⁵ A，`ip_A(1.10)` 是 1.0×10³ A。前者不对就停。

## 2. 代码改动（只改 Python，只动 `scr` 且开了开关的那条路）

### 2.1 `cedes/dina/circuit.py`：新加一个函数

现有 `step_prescribed_ip` 会用电路解出线圈电流，和 `scr` 不兼容（A1 会挂）。新加：

```python
def step_prescribed_coils_ip(M, resistance, I, voltage, dt, mutual, inductance,
                             Ip_new, psi_c_old, I_act_new, n_act: int = 11):
    """Breakdown step with the first ``n_act`` currents and ``Ip`` both given.

    Only the passive rows are solved. ``n_act=0`` is :func:`step_prescribed_ip`.
    """
```

- 若 `n_act == 0`，直接返回 `step_prescribed_ip(...)` 的结果。
- 其他情况：`i_new[:n_act] = I_act`；被动行解 `(M_pp + dt·diag(R_p)) i_p = psi_c_old[p] + dt·V[p] − M[p,:n_act]·I_act − mutual[p]·Ip_new`。
- 返回 `psi_c = M @ i_new + mutual * Ip_new`、`psi_p = L·Ip_new + mutual @ i_new`。所以 1.202 s 那一步交给 `step_prescribed_coils` 时，`psi_p_old` 和给定的 `Ip` 是一致的。
- 现有函数都不动。模块 docstring 加一句：`--scr-breakdown-ip` 在 1.098–1.200 s 用这个函数。

### 2.2 `cedes/dina/a_dina.py`

1. **直线：** 加一个模块级函数：

   ```python
   def _scr_breakdown_ip_A(t_new: float, ip_end_A: float) -> float | None:
       if t_new <= 1.098 + 1.0e-9 or t_new > 1.200 + 1.0e-9:
           return None
       return float(ip_end_A) * min((float(t_new) - 1.098) / 0.102, 1.0)
   ```

   2 ms 一步的节点上：1.100 s 是 1960.78 A，1.15 s 是 50.98 kA，1.198 s 是 98.04 kA，1.2000000000000002 s 取 `min(…, 1)`，正好是 1.0×10⁵ A；1.202 s 返回 `None`。1.098 s 那行已经记成真空，`Ip` = 0。`Ip = 1.0e3` 的初始圆盘只用来铺电流和算 `Mp`，原样保留。

2. **参数与互斥：** `run(..., scr_breakdown_ip: bool = False)`。放在现有的 `scr` 检查后面：
   - `scr_breakdown_ip and coil_drive != "scr"` → `ValueError("--scr-breakdown-ip requires --coil-drive scr")`；
   - `scr` 与 `--ip-schedule upstream`、`--bnd-motion`、`--checkpoint`、`--restart` 的四条互斥原样保留，`--ptoke0-eu` 仍然只接受 0.50 和 1.60。
   - `main()` 加 `p.add_argument("--scr-breakdown-ip", action="store_true")`，传入 `run`。
   - `ip_end_A = float(sc.ip_A(1.200)) if scr_breakdown_ip else None`，在 `load_scenario` 之后计算。

3. **步进（`t + dt < 1.2` 那个椭圆支，`:911–:940`）：**
   - `ip_given = _upstream_tpl_A(t + dt) if ip_schedule == "upstream" else (_scr_breakdown_ip_A(t + dt, ip_end_A) if scr_breakdown_ip else None)`。
   - `ip_given` 不为空且 `coil_drive == "scr"` 时，调用 `step_prescribed_coils_ip(..., ip_given, psi_c, I_act)`。`kmc` 的 `step_prescribed_ip` 分支原样不动。
   - `seed_prev = (trial, found, jg)` 加条件 `ip_schedule == "upstream"`。这样开关打开时，1.200 s 不走 `_upstream_seed`，也不走 `switch=True` 的 `VirtualField` 和 `I_hold`，不会带进虚拟场。ohmic（`kmc` 加 `upstream`）的行为不变。

4. **1.200 s 那一步（第一次进 `free` 支，`equil_step`）：** `ip_given` 仍是 1.0×10⁵ A，`switch=False`，`I_act` 是表值。`_one_equil` 的 `ip_fixed` 分支（`:161–:176`）改成：
   - `I_act is None`：原样用 `step_prescribed_ip` 和 `flux_residual`；
   - `I_act is not None`：用 `step_prescribed_coils_ip`，残差取 `flux_residual_passive(...)[0]`，`r_p = 0`。
   - `I_hold` 只在 `switch` 时设置，原样不动。

5. **从 1.202 s 起：** `_scr_breakdown_ip_A` 返回 `None`，所有步都回到原来的 `step_prescribed_coils`。椭圆支条件、`found.a > 0.3`、`_ellipse_zcur_live`、`equil_step` 的其余部分、`_lp`、电阻、VS3、容器都不动。

6. **记录：** `meta["coil_drive"]` 那串文字不改（`tools/scr_compare.py` 的 A2 按原字符串比对；从 1.202 s 起这串文字确实成立）。只有开关打开时才加一个键：`meta["ip_breakdown"] = {"t0_s": 1.098, "t1_s": 1.200, "ip0_A": 0.0, "ip1_A": ip_end_A, "source": "scr_data.dat Ip at 1.200 s"}`。开关关闭时 `summary.json` 不多键，`history.csv` 不加列。

### 2.3 测试（`tests/dina/test_coil_drive_scr.py`）

- `test_step_prescribed_coils_ip_holds_active_and_ip`：随机对称正定 `M`，返回值前 11 路等于 `I_act`，`Ip` 等于给定值，`flux_residual_passive(...)[0]` 的最大值 ≤ 1e-9（相对 `psi_c` 的量级）。
- `test_step_prescribed_coils_ip_n_act_zero_matches_step_prescribed_ip`：逐元素相等。
- `test_scr_breakdown_ip_line`：1.098 → `None`；1.100 → 1960.784 A（`ip_end_A = 1e5`）；1.15 → 50980.39 A；1.2000000000000002 → 1e5；1.202 → `None`；1.10–1.200 单调。
- `test_scr_breakdown_ip_requires_scr`：`run(scr_breakdown_ip=True, scenario="/no/such/scenario", t_end_s=0.0)` 报 `ValueError`，信息里有 `--scr-breakdown-ip`。
- `test_scr_breakdown_ip_still_rejects_upstream`：`coil_drive="scr", scr_breakdown_ip=True, ip_schedule="upstream"` 仍然报 `ValueError`。
- `test_main_parses_scr_breakdown_ip`：`main([])` 时默认为 `False`；`main(["--coil-drive", "scr", "--scr-breakdown-ip"])` 时为 `True`。
- 已有测试都不动。`pytest tests/dina -q` 跑两次：先不设 `DINA_ROOT`，再设上。上一轮分别是 59 passed 12 skipped 和 71 passed，这次两项都应只多出新加的测试，没有新的失败。

## 3. 回归（先过回归，再跑 1a；两条都不传 `--coil-drive`，也不传 `--scr-breakdown-ip`）

- **15MA：** `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_ipbd --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`（2551 行、135 列）。`csv_diff --key t_s --exact --strict-columns` 对 `/home/nkuai/data/workarea/cedes-iter-dina-py-338e/runs/s0_15_seed/history.csv` 退出码为 0，`summary.json` 与种子逐键相同（确认没有 `ip_breakdown` 键）。
- **ohmic：** `python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1a_ohm130_ipbd --checkpoint 1.21 1.30`。对 `/home/nkuai/data/workarea/cedes-iter-dina-py-338e/runs/s1q_vf130/history.csv` 每列 `n_diff = 0`，`csv_diff` 退出码为 0，651 行。日志里 1.200 s 那行 `seed` 仍要出现，用来确认 `seed_prev` 的新条件没有挡住 ohmic。
- 任何一条不过就停，不跑 1a，先查改动是不是漏到了开关之外。

## 4. 1a 首次运行：只到 1.30 s

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --end 1.30 --out runs/s1a_scr130_ipbd
python tools/scr_compare.py --history runs/s1a_scr130_ipbd/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130_ipbd/scr_compare.csv
```

和 `runs/s1a_scr130_eu160` 比，只多了 `--scr-breakdown-ip`。不传 `--checkpoint`、`--restart`。不跑过 1.30 s，本方案里没有 3.60 s、6.00 s 或 66 s。

### 实现核对（门槛之前先看，不过就是实现出错）

- `summary.json` 有 `ip_breakdown`，`ip1_A` = 1.0×10⁵。
- 1.100–1.200 s 每一行：`|Ip_A − _scr_breakdown_ip_A(t_s, 1e5)| ≤ 1e-6·1e5`。
- 1.202 s 那一行的 `Ip_A` 来自回路，不应再等于 1e5（等于的话说明给定漏过了 1.200 s）。
- 日志里没有 `seed 1.200s`。

### 门槛（0–1.30 s，与上一轮 A0–A4 相同，不放宽）

- **A0** `stopped == "completed"`，`t_reached_s == 1.30`，651 行，`Ip_A` 无 NaN。
- **A1 线圈一致：** 每一行、每一路 `|I_c{k} − I_ref[k]| ≤ 1e-6` A·匝（`scr_compare.csv`）。
- **A2 没有电压驱动：** 日志里没有 KMC 抽取输出；`Vff_*`、`Vfb_*`、`Vterm_*` 全为 0；`V_VS3` 全为 NaN；没有 `supply_sat_fraction`；`coil_drive` 是 `scr` 那串原文字。
- **A3 Ip：** 1.20 s、1.30 s 两个节点 `|Ip_A − Ip_ref| / Ip_ref ≤ 0.20`（`Ip_ref` 分别是 100.0 kA、209.1 kA）。`scr_compare.py` 原有的 `Ip_A` 为正、1.10–1.30 s 单调不减两条照旧检查。注意：1.20 s 的 `Ip` 是给定值，按构造必然过，这一项不带信息。真正检验回路的是 1.30 s（上一轮是 88.2 kA，相对差 0.578）和 1.200 s 之后的单调性。
- **A4 受约束：** 1.098 s 以后每一行 `confined = 1`，`0.3 < a_m < 2.5`，`Rmin_m ≥ 4.0`，`|z_cur| < 0.3 m`。`z_cur` 为 NaN 照旧算越界。

A3 或 A4 有一项不过：记下第一次越界的时刻和那一行，然后停在 1.30 s。不调参数，不换输入，不加 VS 反馈，不做第二处改动。

### 要列出来的量（只列，不判）

- 1.198–1.212 s 每一行：`t_s eq_mode a_m Rmin_m Rmax_m lim_R lim_Z Ip_A z_cur`，并和 `runs/s1a_scr130_eu160` 的同一张表并排放。
- 1.10、1.15、1.20、1.25、1.30 s 五个节点上，和上一轮记录同一组平衡量。
- 1.200 s 和 1.202 s 的 `Ip_A` 差。上一轮是 113.9 → 73.8 kA。

## 5. 结果怎么读（对照 s1h 和 1.60 m `scr` 这两个已知失败）

先说预期（从代码和记录推出来，没有跑过）：上一轮 1.198 s 的回路 `Ip` 是 121.9 kA，1.200 s 是 113.9 kA；这次分别是 98.0 kA 和 100.0 kA，线圈完全相同。上一轮在第一次 `free` 步（1.200 s）就已经 Rmax = lim_R，`Ip` 也只比这次高 14%。s1h 在 ohmic 上把 `Ip` 钉在 101 kA，1.25 s 仍然贴上。所以预期这次大概率重复同一个失败，本方案不承诺会过。

| 结果 | 怎么读 | 下一步 |
|---|---|---|
| 实现核对或 A0–A2 不过 | 实现出错（给定没生效、漏过了 1.200 s、线圈没钳住、带进了电压驱动或 seed），与物理无关 | 查改动，不判物理 |
| A4 不过，且 1.200–1.212 s `lim_R` ≈ 8.36 m、Rmin 往 ≥ 6.5 m 走 | **重复已知失败。** 三种击穿末端 `Ip` 都往外侧限制器缩：回路算出的 113.9 kA（1.60 m `scr`）、给定的 100 kA（本次）、钉住的 101 kA（ohmic s1h）。可见击穿段的 `Ip` 大小和形状不是原因，问题在 1.200 s 之后交给自由边界时，表上的线圈电流和这个 `Ip` 之间的径向平衡 | 停在 1.30 s。下一份只写决定点交给 Meng，本方案里不加第二处改动 |
| A4 不过，但没有往外缩（Rmin 一直 < 6.0 m；越界只因为 `z_cur`，或回到椭圆支后 `z_cur` 是 NaN） | 和已知失败不同：给定 `Ip` 的击穿段去掉了往外缩。剩下的是竖直方向（VS3 在 3.502 s 前是 1000 Ω，相当于开路），或者 `z_cur` 的记账问题 | 停。NaN 照旧记为记账问题，不放宽 A4 |
| A4 过，只有 A3 不过（1.30 s 偏低超过 20%，或者 1.202 s 以后下降） | 几何过了，回路算出的爬升段 `Ip` 仍然偏低 | 停。只列 1.200–1.212 s 的 `Ip` 变化，不调参数 |
| 实现核对和 A0–A4 全过 | 本方案的门槛过了 | 只记录。跑 3.60 s 要另写方案 |

附：1a 的 `t_tran2d_s` = 3.5。等离子体如果在 1.2–1.5 s 缩到 a ≤ 0.55 m、回到椭圆支，这一行的 `z_cur` 会是 NaN（上一轮从 1.206 s 起就是这样），按 A4 仍算越界。

## 6. 记录

新写 `docs/cedes-iter-scenario-1a-ip-record.md`，不改之前的记录。内容：P0 的 md5、祖先关系和读表核对；两次 pytest；两条回归；1a 命令、`summary.json`（包括 `ip_breakdown`）；实现核对；A0–A4 逐条；第 4 节要列的量；第 5 节落在哪一行。

## 7. 不做的事

- 1.200 s 之后不给定 `Ip`。不用表上 1.10–1.198 s 的中间 `Ip` 点，不用 1.10 s 的 0.001 MA 作起点，不打开 `--ip-schedule upstream`，不加虚拟场，不开 `--bnd-motion`。
- 不改回电压驱动，不构造 KMC，不加 VS 反馈，不换输入，不改 `--ptoke0-eu`（这次就用 1.60）。
- 不放开 `scr` 原有的四条互斥。`--scr-breakdown-ip` 只配 `--coil-drive scr` 使用。
- 不改 15MA（md5 `8cc7c2482366783476a9fc72c319ff50`）和 ohmic 路径，开关默认关闭。
- 不跑过 1.30 s，不跑到 66 s。不改 Fortran。不改 A0–A4。
