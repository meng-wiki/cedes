---
cursor:
  subagentId: "bc-eca7542d-9d5e-5f0f-8e10-56adec033d8f"
---

# Scenario_1a 在 1.200 s 贴外侧限制器：下一步建议

这份只是建议。没有改求解器，没有跑放电，没有开 PR。代码看的是 `meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-cause-69ae` 的 `9bb4eea`。依据是 `docs/cedes-iter-scenario-1a-cause.md` 和 `docs/cedes-iter-scenario-1a-handover-why.md`。

## 建议

**下一步只做一件事：重跑一次已有的 1a 0–1.30 s 运行，只多打一行 `bd`，把 1.200 s 时 (5.88 m, 0) 处线圈和真空室给出的 `B_z,ext`、`B_R,ext` 记下来。这不是物理改动，轨迹应当逐位不变。**

**不要做的：** 不换一个更小的击穿末端 `Ip` 去跑。记录里给不出更小值的大小，所以这里不写数。也不要加大 `Ip`，不要在 1.200 s 之后给定 `Ip`，不要让线圈离开 `scr_data.dat`，不要放宽 A0–A4，不要把几处改动打成一个包。

## 会打印这两个量的运行

打印的代码已经在：`cedes/dina/bdiag.py` 的 `bd_line` 用 `field_at` 在 `R_REF = 5.88`、`Z_REF = 0.0` 处，分别算线圈（`Bz_act`、`BR_act`）和真空室（`Bz_ves`、`BR_ves`）的场，并给出 `Ives`。`a_dina.py` 第 1013–1014 行在 1.200–1.300 s 每步打一行，虚拟场参数传 `None`。`bnd_motion` 在 `a_dina.py` 里只出现在这处打印和第 945 行的 `I_step0` 上，`I_step0` 也只给这处打印用。S1z 已经核过，打开开关不改轨迹：`runs/s1z_on130` 和 `runs/s1z_off130` 每列 `n_diff = 0`（`docs/iter-dina-py-75ma-ohmic-s1/说明.md`）。

现在 `scr` 下打不出来，因为有两道检查：`a_dina.py` 第 516–517 行（`coil_drive scr cannot be combined with --bnd-motion`）和第 530–531 行（`bnd_motion requires ip_schedule='upstream'`）。这两道检查在 S1u 时是必要的，因为当时 `--bnd-motion` 还挂着衰减和 `ptor` 项；S1z 退回以后它只剩打印。所以前置的改动只有一处：让 `scr` 也能用这个只打印的开关，物理代码一行都不动。这件事本文不做。

运行和 `docs/cedes-iter-scenario-1a-ip-record.md` 的 1a 命令一样，只多一个开关：

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --bnd-motion --end 1.30 --out runs/s1a_scr130_bd
```

用下面几条核对它不是物理改动：

- `runs/s1a_scr130_bd/history.csv` 与 `runs/s1a_scr130_ipbd/history.csv` 每列 `n_diff = 0`，651 行。
- 15MA 回归不传 `--bnd-motion`，`history.csv` md5 仍是 `8cc7c2482366783476a9fc72c319ff50`。
- 日志 `^bd t=` 是 51 行，每行 `vf=0`。第一行是 `bd t=1.200 mode=free`。

要记下的是 1.200 s 那一行的：`B_z,ext = Bz_act + Bz_ves`，`B_R,ext = BR_act + BR_ves`，以及 `Ives`。`l_i` 在 1.2–1.3 s 冻在 0.917。`a_dina.py` 里没有找到 `β_p` 的 history 列，1.200 s 的 `β_p` 要从同一行另外算，记录里没有现成的数。

已经提交的 `bd` 行来自 7.5MA 欧姆（KMC 电压、另一套线圈、`--ip-schedule upstream`），不能拿来代替 1a 的值。

## 拿到两个量以后怎么判

这一步只是判断，不跑放电。

- 令 `B_v(Ip) = μ0·Ip/(4πR)·(ln(8R/a) + β_p + l_i/2 − 3/2) = |B_z,ext|`，R = 5.88 m，a = 1.6 m，就能解出一个 `Ip*`。只有当 `B_z,ext` 的号是把等离子体往里拉的号，并且 `Ip* < 100 kA` 时，Meng 的“改小”规则才有了带号、带大小的依据。这时下一次单独改的一处就是击穿末端 `Ip = Ip*`，其余不动。
- 如果 `B_z,ext` 的号不对，或者 `Ip* ≥ 100 kA`，那么改小 `Ip` 不是对的那根杠杆。这时就把这个结论写下来，不跑。
- `B_R,ext` 的号决定 1.200 s 那一步竖直方向往哪边推。1.200 s 时 `z_cur = 0.223` m，1.202 s 是 0.330 m，A4 就失败在这里。如果 `B_R,ext` 往 +Z 推，而且这个推力和 `Ip` 无关，那么单靠改小 `Ip` 过不了 A4，要单独记下来。单点的 `B_R,ext` 看不出 `B_R = 0` 的那个位置；需要那个位置时，要另外打一个梯度，本文不扩这个打印。

## 15MA

15MA 在这一窗不设门槛，它的第一次交接同样贴外侧限制器（见 `docs/cedes-iter-scenario-1a-handover-why.md` 第 0、2 节）。这一步不碰 15MA，只用它的 md5 证明代码路径没变。
