---
cursor:
  subagentId: "bc-37fc9cae-e9a7-55e3-98cb-622da6d00076"
---

# Scenario_1a：让 `--bnd-motion` 能和 `--coil-drive scr` 一起用，只打印 `bd` 行（0–1.30 s）

依据：`docs/cedes-iter-scenario-1a-advice.md`。求解器：`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-ip-343e`，提交 `5bc32874edcb7f28f4fbd91f47d1a6c14aedf722`。上一轮记录：`docs/cedes-iter-scenario-1a-ip-record.md`（`runs/s1a_scr130_ipbd`）。

本文只是方案：不改求解器，不跑放电，不开 PR。

Meng 的目标是让 Scenario_1a 电流驱动的运行跑到 66 s，做法是“写方案、实现”一轮一轮做下去。这一份只是下一轮，不会到 66 s，也不会让 A3、A4 变成通过。它只把 1.200 s 时 (5.88 m, 0) 处线圈和真空室给的外场打印出来，给下一轮判断用。

## 0. 结论

- **唯一改动：** 放开 `a_dina.py` 里挡住 `scr` 用 `--bnd-motion` 的两道检查（第 516–517 行、第 530–531 行），只对 `scr` 放开。物理代码一行都不动。
- **轨迹必须不变：** 新运行 `runs/s1a_scr130_bd` 的 `history.csv` 和 `runs/s1a_scr130_ipbd/history.csv` 每一列都相同。不相同就撤回这个开关，不去解释差异。
- **不改的：** `Ip`（击穿段仍是 `--scr-breakdown-ip` 的直线，1.202 s 起回路计算）、11 路线圈电流（仍取自 `scr_data.dat`）、`--ptoke0-eu 1.60`、A0–A4。不打开 `--ip-schedule upstream`，不加虚拟场。
- **只到 1.30 s。** 这一轮 A3、A4 照旧不过，这是已知结果，不是这一轮要修的。
- 只改 Python。

## 1. 起点与只读核对（P0）

- 实现分支从 `5bc32874edcb7f28f4fbd91f47d1a6c14aedf722` 拉出（如果本方案已提交，就从本方案的提交拉出，它只比 `5bc3287` 多这一份文档）。检查：
  - `git merge-base --is-ancestor 5bc32874edcb7f28f4fbd91f47d1a6c14aedf722 HEAD` 退出码为 0；
  - `git diff --stat 5bc3287 HEAD -- cedes tests tools` 输出为空；
  - 改前 md5：`cedes/dina/a_dina.py` `13d72a8fb7f43130ea9487ca2bf61b9b`，`cedes/dina/bdiag.py` `b9030c28d82ee84c787c33f2a2a886e2`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`。
  - 任何一项对不上，就停在 P0，不改代码。
- 只读确认 `bnd_motion` 在 `a_dina.py` 里只出现在：参数（第 509 行）、两道检查（第 516–517、530–531 行）、`I_step0`（第 945 行）、`bd` 打印（第 1013–1014 行）、`main()`（第 1136、1147 行）。`grep -n bnd_motion cedes/dina/a_dina.py` 多出别的行就停。
- 只读确认 `bdiag.bd_line` 不写回任何东西：它只调用 `psi_conductors`、`field_at`、`mutual_plasma`、`surface_points`、`theta_mean`，都只读 `em` 和传入的数组，返回一串文字。
- `DINA_ROOT=/home/nkuai/data/workarea/DINA-IMAS-iter` 不动，HEAD 照实际值记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。
- `runs/scen1a_root/manifest.json` md5 必须是 `7a15e484203ea24d15ac3a68ebb60231`（41 个文件）。不一致就停，不重新生成：重新生成后就不能拿 `runs/s1a_scr130_ipbd` 当参照了。
- `runs/s1a_scr130_ipbd/history.csv` 必须还在，651 行、135 列。记下它的 md5，后面比对用。不在就停。

## 2. 代码改动（只改 Python）

### 2.1 `cedes/dina/a_dina.py`

1. 删掉 `scr` 块里的这两行（第 516–517 行）：

   ```python
   if bnd_motion:
       raise ValueError("coil_drive scr cannot be combined with --bnd-motion")
   ```

2. 第 530–531 行只对 `kmc` 保留：

   ```python
   if bnd_motion and coil_drive != "scr" and ip_schedule != "upstream":
       raise ValueError("bnd_motion requires ip_schedule='upstream' unless coil_drive is scr")
   ```

   `kmc` 下 `--bnd-motion` 仍然必须配 `--ip-schedule upstream`。

3. `scr` 块里其余四条检查（`--ip-schedule upstream`、`--ptoke0-eu` 只能是 0.50 或 1.60、`--checkpoint`、`--restart`）原样保留。`--scr-breakdown-ip` 的检查原样保留。

4. 其余都不动：第 945 行的 `I_step0`、第 1013–1014 行的打印（`vfield` 传 `None`，所以 `vf=0`）、`equil_step`、`meta`、`history` 的列。`summary.json` 不加键。

### 2.2 `cedes/dina/bdiag.py`

不改。模块 docstring 写的是“--bnd-motion 轨迹上的只打印诊断”，`scr` 下也成立。

### 2.3 测试

- `tests/dina/test_coil_drive_scr.py`：
  - `test_scr_rejects_each_forbidden_flag` 的参数表里去掉 `{"bnd_motion": True}`，其余四项不动。
  - 新加 `test_scr_accepts_bnd_motion`：`run(coil_drive="scr", ptoke0_eu_m=1.60, bnd_motion=True, scenario="/no/such/scenario", t_end_s=0.0)` 会因为场景路径报错，但错误信息里没有 `bnd-motion`、`bnd_motion`。写法照现有的 `test_scr_accepts_upstream_disk`。
  - 新加 `test_scr_bnd_motion_still_rejects_upstream`：`coil_drive="scr", bnd_motion=True, ip_schedule="upstream"` 仍然报 `ValueError`。
  - 新加 `test_main_parses_bnd_motion_with_scr`：照现有的 `test_main_parses_scr_breakdown_ip`，`main(["--coil-drive", "scr", "--scr-breakdown-ip", "--bnd-motion"])` 传给 `run` 的 `bnd_motion` 是 `True`、`coil_drive` 是 `"scr"`。
- `tests/dina/test_bdiag.py` 的 `test_bnd_motion_requires_upstream`（默认 `kmc`、`ip_schedule="circuit"`）不改，必须仍然过。
- `pytest tests/dina -q` 跑两次：先不设 `DINA_ROOT`，再设上。上一轮是 65 passed 12 skipped 和 77 passed。这次应是 67 passed 12 skipped 和 79 passed（去掉一个参数、加三个测试，净多 2 个），没有新的失败。

## 3. 回归（先过回归，再跑带 `bd` 的 1a）

- **R1 15MA：** 不传 `--coil-drive`，不传 `--bnd-motion`。`python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bd --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`（2551 行、135 列）。`summary.json` 与 `/home/nkuai/data/workarea/cedes-iter-dina-py-338e/runs/s0_15_seed/summary.json` 逐键相同。
- **R2 1a 不带开关：** 和上一轮一模一样的命令，只换输出目录：

  ```
  python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
    --scr-breakdown-ip --end 1.30 --out runs/s1a_scr130_nobd
  ```

  `csv_diff --key t_s --exact --strict-columns` 对 `runs/s1a_scr130_ipbd/history.csv` 退出码为 0，651 行，每列 `n_diff = 0`。日志里 `^bd t=` 是 0 行。这一条证明改动没有碰到不带开关的路径，也证明这台机器现在能逐位复现上一轮。R2 不过，就不跑第 4 节：这时差异和打印开关无关，先查环境（BLAS 线程数等），记下来就停。
- 线程环境照上一轮。R1、R2、第 4 节三次运行用同一个 shell 环境。
- 任何一条不过就停。

## 4. 带 `bd` 的 1a 运行：只到 1.30 s

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --bnd-motion --end 1.30 --out runs/s1a_scr130_bd 2>&1 | tee runs/s1a_scr130_bd.log
python tools/scr_compare.py --history runs/s1a_scr130_bd/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130_bd/scr_compare.csv
```

和 `runs/s1a_scr130_ipbd` 只差一个 `--bnd-motion`。不传 `--checkpoint`、`--restart`，不跑过 1.30 s。

### 门槛（全部是“没改物理”的证据）

- **B0 轨迹不变：** `csv_diff --key t_s --exact --strict-columns runs/s1a_scr130_bd/history.csv runs/s1a_scr130_ipbd/history.csv` 退出码为 0，651 行、135 列，每列 `n_diff = 0`，最大绝对差为 0。两份 md5 相同。`summary.json` 与 `runs/s1a_scr130_ipbd/summary.json` 逐键相同（包括 `ip_breakdown`、`coil_drive` 那串文字、`stopped = completed`、`t_reached_s = 1.3`）。
- **B1 15MA：** R1 的 md5 是 `8cc7c2482366783476a9fc72c319ff50`。
- **B2 bd 行：** `grep -c '^bd t=' runs/s1a_scr130_bd.log` 是 51（1.200–1.300 s，每 2 ms 一行）。每一行都有 `vf=0`，`Bz_vf=0.000000e+00`、`BR_vf=0.000000e+00`。第一行以 `bd t=1.200 mode=free` 开头。
- **B3 运行没有被打印打断：** 日志里没有 Python 报错。`bd_line` 在 `free` 步会调用 `surface_points`；如果它在 `scr` 的几何上抛异常，运行会停，这时 B0 自然也不过。

B0 不过（哪怕只有一列、一个时刻不同），或 B3 不过：**撤回第 2 节的改动**（`git revert` 这次提交），记下第一个不同的列和时刻、或者异常的完整回溯，然后停。不去改 `bd_line` 让它变成“对”的，不换打印位置，不做第二处改动。

B2 不过而 B0 过：打印没生效，查第 2 节的检查有没有改对，不判物理。

### 要记下来的量（只记，不判）

从 `bd t=1.200` 那一行原样抄下全部字段，并算出：

- `B_z,ext = Bz_act + Bz_ves`
- `B_R,ext = BR_act + BR_ves`
- `Ives`

四个分量 `Bz_act`、`Bz_ves`、`BR_act`、`BR_ves` 都按原样的有效数字和正负号写。同时抄下 history 里 1.200 s 那一行的 `Ip_A`、`a_m`、`Rmin_m`、`Rmax_m`、`z_cur`，与上一轮记录核对相同。

再列 1.202 s 那一行 `bd` 的同四个分量和 `Ives`，并列 51 行里 `Bz_act+Bz_ves`、`BR_act+BR_ves` 的完整时间序列（放附表，不解读）。

`bd` 行里的符号约定照 `field_at`：`B_Z = (1/R)∂ψ/∂R`，`B_R = −(1/R)∂ψ/∂Z`，`ψ = R A_φ`。这一轮不判哪个号是“往里拉”，那要结合 `Ip` 的号和 cedes 的 `ψ` 约定，放到下一份方案里。

## 5. 这一轮之后

这一轮只交出 1.200 s 的 `B_z,ext`、`B_R,ext`、`Ives`。按 advice 第 3 节，下一份方案（只写，不跑）用 `B_v(Ip) = μ0·Ip/(4πR)·(ln(8R/a) + β_p + l_i/2 − 3/2) = |B_z,ext|`（R = 5.88 m，a = 1.6 m，`l_i` = 0.917）解 `Ip*`，并先说明 `β_p` 从哪里算。然后：

- `B_z,ext` 的号是往里拉的号，并且 `Ip* < 100 kA`：下一次单独改的一处是击穿末端 `Ip = Ip*`，其余不动。
- 号不对，或者 `Ip* ≥ 100 kA`：改小 `Ip` 不是对的杠杆，写下结论，不跑。
- `B_R,ext` 往 +Z 推且和 `Ip` 无关：单靠改小 `Ip` 过不了 A4（1.202 s `z_cur = 0.330` m），单独记下。

这些判断都不在本轮做。本轮之后仍停在 1.30 s，离 66 s 还有很多轮。

## 6. 记录

新写 `docs/cedes-iter-scenario-1a-bd-record.md`，不改之前的记录。内容：P0 的 md5 和祖先关系；两次 pytest；R1、R2；第 4 节命令、B0–B3 逐条；1.200 s 那一行 `bd` 原文和三个量；1.202 s 那一行；51 行附表。若撤回，记下撤回的提交和原因。

## 7. 不做的事

- 不改 `Ip`、线圈电流、`--ptoke0-eu`、A0–A4。不打开 `--ip-schedule upstream`，不加虚拟场，不改回电压驱动，不加 VS 反馈，不换输入。
- 不改 `bdiag.py`，不扩打印（不加梯度、不换参考点）。
- 不放开 `scr` 的其余四条互斥。`kmc` 下 `--bnd-motion` 仍要求 `--ip-schedule upstream`。
- 不改 15MA 和 ohmic 路径。不改 Fortran。
- 不跑过 1.30 s，不跑到 66 s，不说这一轮离 66 s 更近了。
