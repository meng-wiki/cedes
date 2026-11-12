---
cursor:
  subagentId: "bc-76e3d198-780d-5ba1-b10b-00c2a66ddbf6"
---

# Scenario_1a：击穿末端 `Ip` 改为 73 800 A（0–1.30 s）

依据：`docs/cedes-iter-scenario-1a-ipstar-plan.md` 第 5 节（事先写定的规则）、`docs/cedes-iter-scenario-1a-ipstar-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-ipstar-343e`，提交 `bfd9499892c05a52c0d513619163c0f998864c17`）。

本文只是方案：不改求解器，不跑放电，不开 PR。Meng 的目标是 Scenario_1a 电流驱动跑到 66 s，方法是“写方案、实现”一轮轮往下走。这一份是下一轮，不会到 66 s。

## 0. 结论

- 1.200 s 打印值：`β_p = 1.996315426`，`l_i = 0.9164815846`，`a = 1.657246811` m，`Ip = 1e5` A。`B_z,ext` 的号是往里拉的号（ipstar 方案第 1 节）。代进同一个公式，`Ip* = 73 825.7 A < 100 kA`。
- 按 ipstar 方案第 5 节，**唯一的改动是把击穿末端 `Ip` 设为 `Ip*` 向下取整到 100 A，即 `73800` A**：1.098 s 从 0 线性升到 1.200 s 的 73 800 A，1.202 s 起由回路计算。
- 线圈仍取 `scr_data.dat`，`--ptoke0-eu 1.60`，`--bnd-motion` 打印保留。只到 1.30 s，A0–A4 不变、不放宽。只改 Python。
- 本方案不再降 `Ip`。如果 1.202 s 仍贴外侧限制器，记录必须写“(5.88 m, 0) 处的单点 Shafranov 平衡不是原因”，不得写“`Ip` 还要再降”。

## 1. 算术（只用打印值）

`Ip* = |B_z,ext|·R / (1e-7·Λ)`，`Λ = ln(8R/a) + β_p + l_i/2 − 3/2`。

- `|B_z,ext| = |−3.000506e-02 + 2.460574e-02| = 5.399320e-03 T`，R = 5.88 m，`|B_z,ext|·R/1e-7 = 3.174800e5`
- a = `1.6572468111612122` m（打印的 `1.657246811` 与它在 9 位内一致），`ln(8R/a) = 3.345841`
- `Λ = 3.345841 + 1.996315426 + 0.9164815846/2 − 1.5 = 4.300397`
- `Ip* = 3.174800e5 / 4.300397 = 73 825.75 A`
- 向下取整到 100 A：**`ip_end_A = 73800.0` A**

核对：73 800 A 时所需 `B_v = 1e-7·73800/5.88·Λ = 5.3974e-03 T`，略小于实际的 `5.3993e-03 T`，也就是在这一点上外场略大于所需，往里拉。

## 2. 起点与只读核对（P0）

- 实现分支从本方案的提交拉出（它只比 `bfd9499892c05a52c0d513619163c0f998864c17` 多这一份文档）。`git merge-base --is-ancestor bfd9499 HEAD` 退出码 0；`git diff --stat bfd9499 HEAD -- cedes tests tools` 为空。
- 改前 md5：`cedes/dina/a_dina.py` `d70fad0b2bba1360709713a9d80e7ae2`，`cedes/dina/bdiag.py` `ef3eb9683f235d5955bf4152dee256aa`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`。对不上就停。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`；`runs/s1a_scr130_bp/history.csv` md5 `7183e0ee72ecb35e7423d22a3c7e9fef`（651 行、135 列），`runs/s1a_scr130_bp.log` 还在。不在就停，不重新生成。
- `DINA_ROOT` 不动，HEAD 照实记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。

## 3. 代码改动（只改 Python）

**`cedes/dina/a_dina.py`：**

1. `run()` 加关键字参数 `scr_breakdown_ip_end_A: float | None = None`；`main()` 加 `--scr-breakdown-ip-end-A`（`type=float`，默认 `None`），原样传进去。
2. 校验（放在已有的 `--scr-breakdown-ip requires --coil-drive scr` 之后）：给了这个值但没开 `scr_breakdown_ip`，报 `ValueError("--scr-breakdown-ip-end-A requires --scr-breakdown-ip")`；值不是有限正数，报错。`load_scenario` 之后，值大于 `sc.ip_A(1.200)` 也报错（本方案只往下设，不往上）。
3. 第 532 行改为：给了值就用 `ip_end_A = float(scr_breakdown_ip_end_A)`，否则仍是 `float(sc.ip_A(1.200))`。`_scr_breakdown_ip_A` 本身不改（1.098 s 起线性，1.200 s 那一步正好等于 `ip_end_A`，1.202 s 起返回 `None`）。
4. `meta["ip_breakdown"]`：`ip1_A` 照旧写 `ip_end_A`。给了值时 `source` 写 `"fixed end Ip from --scr-breakdown-ip-end-A"`，并加 `"scr_ip1_A": sc.ip_A(1.200)`；没给值时这个字典逐键不变。`meta["coil_drive"]` 那串文字不改（A2 按原字符串比对）。
5. `bd`、`bp` 打印不动，仍挂在 `--bnd-motion` 上。`history` 不加列。其他一行都不动。

不给新参数时，代码路径与 `bfd9499` 逐位相同（R2 检查）。

**测试（`tests/dina/test_coil_drive_scr.py`）：**

- `test_scr_breakdown_ip_line_738`：`ip_end = 73800.0`；`1.098` 返回 `None`；`1.100` ≈ `73800·0.002/0.102 = 1447.0588`（abs 5e-4）；`1.2000000000000002` 正好 `73800.0`；`1.202` 返回 `None`；51 个点单调不减。
- `test_scr_breakdown_ip_end_requires_switch`：只给 `scr_breakdown_ip_end_A=73800.0`、不开开关，`ValueError` 匹配 `--scr-breakdown-ip-end-A`。
- `test_main_parses_scr_breakdown_ip_end`：仿照 `test_main_parses_scr_breakdown_ip`，不给时 `None`，给 `73800` 时是 `73800.0`。
- `pytest tests/dina -q` 跑两次（不设 `DINA_ROOT`、设上）。上一轮是 68 passed 12 skipped 和 80 passed；这次应是 71 passed 12 skipped 和 83 passed（若新测试数不同，照实写，前提是旧测试全过、没有新的失败）。

## 4. 回归

- **R1 15MA：** `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_ip738 --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`。
- **R2 默认路径不变：** 用上一轮命令原样再跑一次，只换输出目录：

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --bnd-motion --end 1.30 --out runs/s1a_scr130_bp_r2 2>&1 | tee runs/s1a_scr130_bp_r2.log
```

  `history.csv` md5 必须是 `7183e0ee72ecb35e7423d22a3c7e9fef`，`summary.json` 和 `runs/s1a_scr130_bp/summary.json` 逐键相同。

- 线程环境照上一轮，所有运行在同一个 shell。R1 或 R2 不过就停，`git revert`，记下第一个不同的列和时刻。

## 5. 运行：只到 1.30 s

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --scr-breakdown-ip-end-A 73800 --bnd-motion --end 1.30 \
  --out runs/s1a_scr130_ip738 2>&1 | tee runs/s1a_scr130_ip738.log
python tools/scr_compare.py --history runs/s1a_scr130_ip738/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130_ip738/scr_compare.csv
```

与上一轮命令相比只多 `--scr-breakdown-ip-end-A 73800`，并换了输出目录。

### 实现核对（I）

- **I0 击穿前不变：** `t_s ≤ 1.098` 的各行与 `runs/s1a_scr130_bp/history.csv` 逐列相同（`csv_diff --key t_s --exact --strict-columns`，只取这些行）。
- **I1 给定段：** 1.100–1.200 s 每一行 `Ip_A = 73800·(t − 1.098)/0.102`，相对差 ≤ 1e-12；1.200 s 那一行（`t = 1.2000000000000002`）`Ip_A == 73800.0`。
- **I2 交给回路：** 1.202 s 那一行 `Ip_A ≠ 73800.0`（由回路算出），照实记录。
- **I3 记录：** `summary.json` 的 `ip_breakdown` 是 `{"t0_s": 1.098, "t1_s": 1.2, "ip0_A": 0.0, "ip1_A": 73800.0, "source": "fixed end Ip from --scr-breakdown-ip-end-A", "scr_ip1_A": 100000.0}`。
- **I4 打印：** `^bp t=` 只有 1 行，以 `bp t=1.200` 开头，`Ip=7.380000000e+04`；`^bd t=` 51 行。日志没有 Python 报错。

I0–I4 有一项不过：是实现出错，`git revert`，不判物理。

### 门槛 A0–A4（与上一轮相同，不放宽）

- **A0** `stopped == "completed"`，`t_reached_s == 1.30`，651 行，`Ip_A` 无 NaN。
- **A1** 每一行、每一路 `|I_c{k} − I_ref[k]| ≤ 1e-6` A·匝。
- **A2** 没有 KMC 抽取输出；`Vff_*`、`Vfb_*`、`Vterm_*` 全为 0；`V_VS3` 全为 NaN；没有 `supply_sat_fraction`；`coil_drive` 是 `scr` 原文字。
- **A3** 1.20 s、1.30 s 两个节点 `|Ip_A − Ip_ref| / Ip_ref ≤ 0.20`（`Ip_ref` = 100.0 kA、209.1 kA）；`Ip_A` 为正；1.10–1.30 s 单调不减。**注意：** 1.20 s 节点按构造是 `(100000 − 73800)/100000 = 0.262 > 0.20`，这一项必然不过。照实记为“按构造不过”，不放宽，也不因此改 `Ip`。A3 里带信息的是 1.30 s 的相对差和 1.202 s 之后的单调性。
- **A4** 1.098 s 以后每一行 `confined = 1`，`0.3 < a_m < 2.5`，`Rmin_m ≥ 4.0`，`|z_cur| < 0.3 m`；`z_cur` 为 NaN 算越界。

## 6. 要记的量

- `bp t=1.200` 和 `bd t=1.200` 两行原样抄下。
- 1.200–1.212 s 每一行：`Ip_A`、`eq_mode`、`a_m`、`Rmin_m`、`Rmax_m`、`lim_R`、`lim_Z`、`r_cur`、`z_cur`、`confined`。与 `runs/s1a_scr130_bp` 同一时刻并列。
- A4 第一次越界的那一行（若有）；1.30 s 的 `Ip_A` 和相对差。
- 新 `bp` 行的 `β_p` 会因为 `Ip` 变了而变（`B_p ∝ Ip`）。只照实抄下，不重算 `Ip*` 当作改 `Ip` 的依据。

## 7. 怎么判（现在写定）

“1.202 s 贴外侧限制器”的定义：1.202 s 那一行 `lim_R ≥ 8.30` m 且 `|Rmax_m − lim_R| ≤ 0.02` m（上一轮是 `lim_R = 8.3628`、`Rmax_m = 8.3708`）。

| 结果 | 读法 | 下一步 |
|---|---|---|
| I0–I4 或 A0–A2 不过 | 实现出错 | 查改动，不判物理 |
| 1.202 s 仍贴外侧限制器 | 按 1.200 s 打印的 `β_p`、`l_i` 把 `Ip` 降到单点平衡所需以下，仍贴外侧限制器。**(5.88 m, 0) 处的单点 Shafranov 平衡不是原因。** 问题在外场的位形：等离子体中心约在 6.7 m，不在 5.88 m；场的衰减指数；1.200→1.202 s 的 +Z 跳变，而 5.88 m 处的 `B_R,ext` 往 −Z 推。**不得写“`Ip` 还要再降”。** | 停在 1.30 s。下一份只打印外场在等离子体中心（`R_geo`, `Z_axis`）处的 `B_Z`、`B_R` 及径向梯度，只打印、不改轨迹 |
| A4 不过，但 1.202 s 没贴外侧限制器（越界只因 `z_cur`，或 `z_cur` 为 NaN） | 径向问题被 `Ip` 改动消掉，剩下竖直方向（VS3 在 3.502 s 前是 1000 Ω）或 `z_cur` 记账 | 停。NaN 照旧算越界，不放宽 A4 |
| A4 过，A3 只有 1.20 s 节点不过 | 几何过了；A3 的 1.20 s 是按构造不过 | 只记录。1.30 s 和单调性照实写。跑过 1.30 s 要另写方案 |
| A4 过，A3 另有不过（1.30 s 偏低超过 20%，或 1.202 s 后下降） | 几何过了，回路算出的爬升段 `Ip` 仍偏低 | 停。只列 1.200–1.212 s 的 `Ip` 变化，不调参数 |

## 8. 记录

新写 `docs/cedes-iter-scenario-1a-ip738-record.md`，不改之前的记录。内容：P0 的 md5 和祖先关系；两次 pytest；R1、R2；1a 命令和 `summary.json`（含 `ip_breakdown`）；I0–I4；A0–A4 逐条；第 6 节的量；第 7 节落在哪一行，原样用那一行的读法。

## 9. 不做的事

- 只改击穿末端 `Ip` 这一处。不再降 `Ip`，不在 1.200 s 之后给定 `Ip`，不改线性段的起止时刻。
- 线圈不离开 `scr_data.dat`，不改 `--ptoke0-eu 1.60`，不去掉 `--bnd-motion`，不放宽 A0–A4，不打开 `--ip-schedule upstream`，不加虚拟场，不加 VS 反馈。
- 不扩 `bd`、`bp` 打印。不改 15MA、ohmic 路径，不改 Fortran。不跑过 1.30 s，也不说这一轮离 66 s 更近了。
