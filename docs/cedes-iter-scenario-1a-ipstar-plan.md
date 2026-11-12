---
cursor:
  subagentId: "bc-145b8fe3-79e6-5411-86c6-05e6511ae6aa"
---

# Scenario_1a：用 1.200 s 外场算 `Ip*`，下一轮只打印 1.200 s 的 `β_p`（0–1.30 s）

依据：`docs/cedes-iter-scenario-1a-advice.md`（判断规则）、`docs/cedes-iter-scenario-1a-bd-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-bd-343e`，提交 `8a3a6945555fc7fa547ef2e7bd488e3914f9ac46`）。

本文只是方案：不改求解器，不跑放电，不开 PR。Meng 的目标是 Scenario_1a 电流驱动跑到 66 s，方法是“写方案、实现”一轮轮往下走。这一份是下一轮，不会到 66 s。

## 0. 结论

- `B_z,ext` 的号是往里拉的号（第 1 节）。
- 按 Meng 给的输入（R = 5.88 m，a 取 1.200 s 那一行，`β_p` 记录里没有、取 0），`Ip* = 137.8 kA`（`l_i = 0.917`）或 `151.5 kA`（`l_i = 0.5`）。**两者都 ≥ 100 kA，所以这一轮不改 `Ip`。**
- 但这个 `Ip*` 自相矛盾：取 `β_p = 0` 时，100 kA 所需的竖直场只有 `3.92e-3` T，而实际 `|B_z,ext| = 5.40e-3` T，等离子体应当被往里推，可记录里它是贴到外侧限制器上的。`β_p` 是唯一缺的项，它一旦超过 0.870，`Ip*` 就落到 100 kA 以下。按记录里 1.200 s 的 `Te0`、`ne0` 粗估，只算电子的 `β_p` 约 1.33，对应 `Ip*` 约 87 kA。粗估用到了假设的剖面，不能当记录。
- **下一轮只做一件事：在 1.200 s 打一行 `bp`，打印求解器自己算出的 `β_p` 和 `l_i`。轨迹必须逐位不变。** 只到 1.30 s，旧门槛照旧，只改 Python。
- 第 5 节把再下一轮怎么判事先写定：把打印出来的 `β_p`、`l_i` 代进同一个公式；`Ip* < 100 kA` 就把击穿末端 `Ip` 设为 `Ip*`，否则不改 `Ip`。到时候不需要 Meng 选数。

## 1. 号：`B_z,ext` 往里拉

cedes 的约定是 `ψ = R A_φ`、`Δ*ψ = −μ0 R j`（`machine.solve_gs`），`B_Z = (1/R)∂ψ/∂R`，`B_R = −(1/R)∂ψ/∂Z`（`bdiag.field_at`、`machine.br_bz`），用的是右手系 (R, φ, Z)。`Ip_A = 100000.0 > 0`，也就是 `j_φ > 0`。

径向力是 `F_R = j_φ·B_Z`（因为 φ̂ × ẑ = R̂）。`B_z,ext = −5.399320e-03 T < 0`，所以 `F_R < 0`，方向朝里。代码里自己的平衡式也是同一个号：`ptoke.limited_position` 的 `breq = −μ0·Ip/(4πR)·(ln(8R/a) + β_p + l_i/2 − 3/2)`，`Ip > 0` 时所需的 `B_Z` 是负的。

竖直方向：`F_Z = −j_φ·B_R`。`B_R,ext = +4.140954e-04 T`，所以在 (5.88 m, 0) 这一点上外场把等离子体往 −Z 推，不是往 +Z。1.200→1.202 s `z_cur` 从 0.223 m 到 0.330 m 的那一跳，不能用 5.88 m 处的 `B_R,ext` 解释。这里只记下这一点，不在本轮处理。

## 2. 算术

`μ0/(4π) = 1e-7`。`B_v(Ip) = 1e-7·Ip/R·Λ`，`Λ = ln(8R/a) + β_p + l_i/2 − 3/2`。由 `B_v(Ip*) = |B_z,ext|` 得 `Ip* = |B_z,ext|·R / (1e-7·Λ)`。

- `|B_z,ext| = |−3.000506e-02 + 2.460574e-02| = 5.399320e-03 T`
- R = 5.88 m，a = `1.6572468111612122` m（1.200 s 那一行的 `a_m`）
- `8R/a = 47.04 / 1.6572468 = 28.38443`，`ln(8R/a) = 3.345841`
- `|B_z,ext|·R / 1e-7 = 5.399320e-03 × 5.88 / 1e-7 = 3.174800e5`

**`l_i` 取哪个：** Meng 的规则是“`l_i = 0.5`，除非 advice 写了别的值”。advice 写了：“`l_i` 在 1.2–1.3 s 冻在 0.917”。所以主值用 0.917，0.5 并列放出来。

| `l_i` | `β_p` | Λ | `Ip*` | 100 kA 所需 `B_v` |
|---|---|---:|---:|---:|
| 0.917 | 0 | 3.345841 + 0.4585 − 1.5 = 2.304341 | 3.174800e5 / 2.304341 = **137 775 A** | 3.919e-3 T |
| 0.5 | 0 | 3.345841 + 0.25 − 1.5 = 2.095841 | 3.174800e5 / 2.095841 = **151 481 A** | 3.564e-3 T |

要让 `Ip* < 100 kA`，需要 Λ > 3.174800，也就是 `β_p` > 0.870460（`l_i = 0.917`）或 > 1.078960（`l_i = 0.5`）。

**`β_p` 的粗估（不是记录，只用来说明这个项决定结论）：** 1.200 s 那一行 `Te0_eV = 513.98`，`ne0_m3 = 3.0687e18`，`kappa = 0.6368`。假设击穿段代码里的剖面形状（`te = 25 + (Te0 − 25)(1 − ρ²)`，密度 `∝ 1 − 0.5ρ²`），体平均 `⟨n_e T_e⟩ = 222.5 eV × ne0`，`⟨p_e⟩ = 109.4 Pa`。周长 `L = 2πa·√((1+κ²)/2) = 8.729 m`，`B̄_p = μ0·Ip/L = 1.440e-2 T`，`B̄_p²/(2μ0) = 82.5 Pa`。只算电子，`β_p ≈ 1.33`；离子只会让它更大。代进去 `Ip* ≈ 87.4 kA`（`l_i = 0.917`）或 `92.8 kA`（`l_i = 0.5`）。这时 100 kA 所需的 `B_v = 6.18e-3 T`，大于实际的 5.40e-3 T，等离子体被往外推，和贴外侧限制器的记录一致。

所以：按 Meng 指定的输入，`Ip* ≥ 100 kA`，这一轮不降 `Ip`。真正决定结论的是 `β_p`，而记录里没有它。缺的就是这一个量，下一轮把它打印出来。

## 3. 下一轮：只打印 1.200 s 的 `β_p`、`l_i`

### 3.1 起点与只读核对（P0）

- 实现分支从本方案的提交拉出（它只比 `8a3a6945555fc7fa547ef2e7bd488e3914f9ac46` 多这一份文档）。`git merge-base --is-ancestor 8a3a694 HEAD` 退出码为 0；`git diff --stat 8a3a694 HEAD -- cedes tests tools` 为空。
- 改前 md5：`cedes/dina/a_dina.py` `771529160c0f32b49fc479d313fbc995`，`cedes/dina/bdiag.py` `b9030c28d82ee84c787c33f2a2a886e2`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`。对不上就停。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`；`runs/s1a_scr130_bd/history.csv` 和 `runs/s1a_scr130_bd.log` 都还在（history md5 `7183e0ee72ecb35e7423d22a3c7e9fef`，651 行、135 列）。不在就停，不重新生成。
- `DINA_ROOT` 不动，HEAD 照实际值记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。

### 3.2 代码改动（只改 Python，只加打印）

**`cedes/dina/bdiag.py`：** 新加一个只读函数 `bp_line(t, Ip, li, rho, ne, te, ni, ti, a, kappa) -> str`：

- `p_avg = E_CHARGE · volume_average(ne·te + ni·ti, np.diff(rho**2))`（Pa）。`shell_dV` 里的 R、κ、a 在体平均里会约掉，所以权重用 `diff(ρ²)` 就和求解器的 `volume_average(…, dV)` 一样。被平均的量和 `a_dina.py` 里的 `thermal` 是同一个（`ne·te + ni·ti`）。
- `L = 2π·a·√((1+κ²)/2)`，`Bp = μ0·|Ip|/L`，`beta_p = 2μ0·p_avg/Bp²`。
- 返回一行：`bp t=1.200 Ip=… li=… a=… kappa=… p_avg=… L=… Bp=… beta_p=… pe_avg=… pi_avg=…`。`pe_avg`、`pi_avg` 是电子、离子两部分，方便和第 2 节的粗估对账。数都用 `.9e`。
- 只读传入的数组，不改它们。

**`cedes/dina/a_dina.py`：** 在已有的 `bd` 打印旁边（第 1011–1012 行之后）加：

```python
if bnd_motion and abs(t + dt - 1.2) <= 1e-9:
    print(bp_line(t + dt, Ip, li, rho, charge.ne, te, charge.ni, ti, geo.a, geo.kappa), flush=True)
```

- `li` 就是这一步传给 `equil_step` 的那个（第 894 行算出来的）。`charge`、`te`、`ti` 是这一步输运块结尾的值。`geo.a`、`geo.kappa` 是这一步平衡之后的值，也就是 history 里 1.200 s 那一行的 `a_m`、`kappa`。
- 只挂在已有的 `--bnd-motion` 上，不加命令行参数，`summary.json` 不加键，`history` 不加列。其他一行都不动。

**测试：**

- `tests/dina/test_bdiag.py` 加 `test_bp_line_parabolic`：取 `rho = linspace(0,1,101)`，`te = 25 + 489(1−ρ²)`，`ne = 3e18(1−0.5ρ²)`，`ni = 0`，`ti = 0`，`Ip = 1e5`，`a = 1.657`，`kappa = 0.637`。按 `volume_average` 的梯形规则手算出 `beta_p`，相对差 < 1e-12。另外核对两件事：Ip 换号 `beta_p` 不变，传入的数组没有被改。
- `pytest tests/dina -q` 跑两次（不设 `DINA_ROOT`、设上）。上一轮是 67 passed 12 skipped 和 79 passed，这次应是 68 passed 12 skipped 和 80 passed。没有新的失败。

### 3.3 回归

- **R1 15MA：** `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bp --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`。
- 线程环境照上一轮，三次运行用同一个 shell。任何一条不过就停。

### 3.4 运行：只到 1.30 s

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --bnd-motion --end 1.30 --out runs/s1a_scr130_bp 2>&1 | tee runs/s1a_scr130_bp.log
python tools/scr_compare.py --history runs/s1a_scr130_bp/history.csv \
  --scr runs/scen1a_root/dat/scr_data.dat --out runs/s1a_scr130_bp/scr_compare.csv
```

命令和 `runs/s1a_scr130_bd` 一字不差，只换输出目录。`Ip` 仍是从 1.098 s 的 0 线性升到 1.200 s 的 `sc.ip_A(1.200)` = 100 kA，1.202 s 起由回路算；线圈仍取 `scr_data.dat`；`--ptoke0-eu 1.60`。

**门槛（都是“没改物理”的证据）：**

- **P0 轨迹不变：** `csv_diff --key t_s --exact --strict-columns runs/s1a_scr130_bp/history.csv runs/s1a_scr130_bd/history.csv` 退出码 0，651 行，每列 `n_diff = 0`，md5 都是 `7183e0ee72ecb35e7423d22a3c7e9fef`。`summary.json` 逐键相同。
- **P1 15MA：** R1 md5 如上。
- **P2 打印：** `grep -c '^bp t=' runs/s1a_scr130_bp.log` 是 1，以 `bp t=1.200` 开头，`beta_p` 有限且 > 0。`^bd t=` 那 51 行和 `runs/s1a_scr130_bd.log` 的逐行相同。
- **P3：** 日志没有 Python 报错。
- 旧门槛 A0–A4 照跑照记：A0–A2 应当仍过，A3、A4 应当仍是上一轮的已知失败（1.202 s `Ip = 62620.58` A；第一次越界在 `t = 1.2020000000000002`，`z_cur = 0.3302824843851131`）。这一轮不修它们，也不放宽。

P0 或 P3 不过就 `git revert` 这次提交，记下第一个不同的列和时刻（或完整回溯），然后停。不去改公式让它“对”。

### 3.5 要记的量

把 `bp t=1.200` 那一行原样抄下来，然后用第 2 节的同一个公式算 `Ip*`：R = 5.88 m，a = `1.6572468111612122` m，`|B_z,ext| = 5.399320e-03` T，`β_p` 和 `l_i` 都取打印值。如果打印的 `l_i` 不是 0.917，就照实写，以打印值为准，并说明 advice 里的 0.917 跟这次不符。

## 4. 不做的事

- 不改 `Ip`（击穿末端仍是 100 kA），不在 1.200 s 之后给定 `Ip`，线圈不离开 `scr_data.dat`，不改 `--ptoke0-eu`，不放宽 A0–A4，不打开 `--ip-schedule upstream`，不加虚拟场，不加 VS 反馈。
- 不扩 `bd` 打印（不加梯度，不换参考点），不打别的时刻的 `bp`。
- 不改 15MA、ohmic 路径，不改 Fortran。不跑过 1.30 s，也不说这一轮离 66 s 更近了。

## 5. 再下一轮怎么判（现在写定，到时不用 Meng 选数）

用打印出来的 `β_p`、`l_i` 算 `Ip*`：

- **`Ip* < 100 kA`：** 下一份方案里唯一的改动，是把击穿末端设为 `Ip*`，向下取整到 100 A。也就是 `_scr_breakdown_ip_A` 的 `ip_end_A` 不再取 `sc.ip_A(1.200)`，改取这个数。仍是从 1.098 s 的 0 线性上升，1.200 s 之后仍由回路算，线圈仍取 `scr_data`，ptoke0 仍是 1.60 m，只到 1.30 s，旧门槛不动。
  - 如果改完 1.202 s 仍然贴外侧限制器（A3、A4 照旧失败，`Rmax` 仍落在约 8.37 m），就说明 (5.88 m, 0) 处的单点 Shafranov 平衡不是贴外侧限制器的原因：问题在外场的位形（等离子体中心约在 6.7 m，不在 5.88 m；场的衰减指数；1.200→1.202 s 的 +Z 跳变，而 5.88 m 处的 `B_R,ext` 是往 −Z 推的）。不能读成“`Ip` 还要再降”。那时下一步是打印外场在等离子体中心处的值和梯度，不能再降一次 `Ip`。
- **`Ip* ≥ 100 kA`（打印出的 `β_p` 低于第 2 节的阈值）：** 降 `Ip` 不是对的杠杆，`Ip` 不动。100 kA 时外场就已经够把等离子体往里推，贴外侧限制器要从别处找原因。下一步只打印外场在等离子体中心 (`R_geo`, `Z_axis`) 处的 `B_Z`、`B_R` 及其径向梯度，仍是只打印、不改轨迹。
