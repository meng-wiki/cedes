---
cursor:
  subagentId: "bc-7caa1369-6c8d-574e-a721-71776d46f4e4"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十五份方案（S1k：1.200 s 切换那一步不放宽容差）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `5d72f77`（`5d72f7707f8e21855f1d518224c3a21149e27989`）。求解器代码是 `f40da50`，`5d72f77` 只加了说明，下文 CEDES 行号对两者都成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾「1.200–1.210 s 只读表（S1j）」一节为准。上游是公开 DINA-IMAS `release/3.4` 的 `91f28d3`，只读。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。只做一处改动（§2），用 `ip_schedule == "upstream"` 和「这是切换那一步」两个条件一起门控，15MA 0–11.5 s 原有各列逐位相同。不延长给定电流，不回退 1.60 m 击穿圆，不改 χ、不改 zhib，不把线圈电流钉住，不放宽任何门槛。history、检查点、`summary.json` 不加列不加键。不进 4–10 s。不合并，不开 PR。

## 0. 结论

### 0.1 核对说明里的两件事

两件都和说明 S1j 一节的 A、T 表一致。

1. **容差对实际变化。** `runs/s1h_ip` 1.200 s：n = 43，eps = 6.4716；这一步线圈电流的相对变化 3.65×10⁻⁴，小半径 0.0744，Ip 0.0198。1.202 s：n = 38，eps = 0.852，`da_rel` = 0.0518。1.204 s：n = 40，eps = 1.918，`da_rel` = 0.1345，`dIp_rel` = 0.1416。接受时的 eps 是这一步小半径相对变化的 87、16、14 倍。`runs/s1i_seed` 这几步没有 n、`dpsi`、`dI`，只知 n ≤ 43、eps ≤ 6.47。
2. **抛物型圆盘对均匀圆盘。** `runs/s1i_seed` 的 `f_li` 在 1.200、1.202、1.204 s 是 0.103、0.106、0.096。`lam_p − lam_u` 每行都是 0.20824。一步几何变化的 |`dlam_u`|：`h` 0.038、0.090，`i` 0.062、0.208。`i` 1.204 s 的 0.208205 和 0.20824 只差 3.6×10⁻⁵，当作相等。`Bv` 是 Shafranov 式子要的场，不是线圈加真空室给的场，给的场没有记录。

### 0.2 选哪一件

选第 1 件：外迭代容差。理由三条。

- **第 1 件的数是同一个量自己比自己。** eps 和这一步的相对变化都是相对量，都来自 `runs/s1h_ip` 已记下的数。结论不依赖没记下的东西：1.200–1.204 s 接受时的判据比这一步本身的变化大一到两个量级，这一步走多远，判据管不到。
- **第 2 件分不开。** 0.20824 和 |`dlam_u`| 比的是「要的场」的两个系数。给的场没有记录，所以说不出抛物型让平衡往里还是往外，也说不出差多少毫特斯拉。`i` 1.204 s 两数相等，那一行连大小也分不出。
- **上游只在切换那一步和 CEDES 不同。** 见 §0.3。

### 0.3 上游的容差在哪几行

上游 `t < tt_kavin` 由 `n_matlab_kav.f` 的 `equil` 走（文件第 2 行注释）。1.2 s 的 `tt_kavin` 是 1.3 s，1.200–1.210 s 都在这一段。

- **切换那一步**（给定段结束，`if(tt.gt.t_end-0.5d0*tay)` 置 `i_en2=1`，`:642`）：`1 continue`（`:838`）后每次只调 `call ptoke1()`（`:849`），循环条件是 `if(it1.ne.0.and.niter.lt.200)go to 1`（`:872`）。这个循环里不改 `eps2`，最多 200 次。`eps2` 是 `read_data_c` 里写死的 `eps2=1.d-5`（`:2529`）。之后按新 ψ 重算 pp、pff，再走一次 `niter.lt.100` 的循环（`:942, :957`），同样不改 `eps2`。
- **之后每个时间步**：每步先 `eps2=eps20`（`:1491`），循环 `2005` 里 `call ptoke1()`（`:1541`）、`call gen()`（`:1573`），`if(int_tok.gt.5)eps2=eps2*2.d0`（`:1601`），`if(it1.ne.0) go to 2005`（`:1629`）。上游这里比 CEDES 放得更快：第 43 次 `ptoke1` 用的 eps2 是 1e-5 × 2³⁷ ≈ 1.4×10⁶，CEDES 是 6.47。
- `t > tt_kavin` 走 `n_matlab_kav2.f`：`if(int_2005.gt.10)eps2=eps2*1.5`（`:1742`）、`if(int_2005.gt.50)go to 6666`（`:1745`）。CEDES 的 ×1.5、第 10 次以后、50 次上限是从这里来的。
- 判据：`ptoke1` 里 `call psi_pl(al1,f,errm)`、`if(errm.gt.eps2)it1=1`（`neq0_sep_lim_32.f:194, 196`），`err=abs(U(kk)-PSPL(kk))/(abs(PSPL(kk))+1.e-3)`（`:3058`）。只看 ψ，不看线圈电流。

**CEDES**（`a_dina.py`）：`_one_equil` 每一步都是 `eps = 1.0e-5`（`:118`）、`for k in range(50)`（`:122`）、`if k >= 10: eps *= 1.5`（`:123-124`），判据 `dpsi < eps and dI < eps`（`:156`），50 次不收敛就抛异常（`:159`）。1.200 s 切换那一步和后面的时间步走同一套。

所以容差上 CEDES 和上游的不同只有一处：**上游切换那一步 eps2 固定 1e-5、最多 200 次（`n_matlab_kav.f:849, 872, 2529`），CEDES 在这一步也按 ×1.5 放宽，在 eps = 6.47 时收下（`a_dina.py:122-124`）。** 1.202 s 以后的时间步上游放得比 CEDES 还松，改那里就是放宽门槛，不做。

### 0.4 这一处在 1.200 s 的读法

`runs/s1h_ip` 1.200 s 在 n = 43、eps = 6.47 时收下，说明 n = 42 那次 eps = 4.31 时没过。这一步线圈电流的相对变化是 3.65×10⁻⁴，所以那次没过的是 `dpsi ≥ 4.31`（推断，`dI` 没有记录）。也就是说，到第 42 次，ψ 的逐点相对变化还在 O(1)。eps 固定以后有两种结果，本片都接受：

- 200 次内 `dpsi < 1e-5` 且 `dI < 1e-5`：1.200 s 收下的是收敛解，再看 G2、F3、F4。
- 200 次不收敛：`equil_step` 换自由拓扑再试一次，还不收敛就抛异常，放电停在 1.200 s。§2.1 的逐次日志给出这一步每次的 `dpsi`、`dI`，就是 S1j 表缺的那两项。不加第二处改动，不改成到 200 次就收下。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出）。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
for l in 642 849 872 942 957 1491 1541 1601 1629 2529; do printf "kav:%s|" $l; sed -n "${l}p" $U/src/scenario/n_matlab_kav.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
for l in 1742 1745; do printf "kav2:%s|" $l; sed -n "${l}p" $U/src/scenario/n_matlab_kav2.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
for l in 194 196 3058; do printf "neq0:%s|" $l; sed -n "${l}p" $U/src/scenario/neq0_sep_lim_32.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
git rev-parse HEAD HEAD~1
git diff --stat f40da50 HEAD -- cedes tests tools
sed -n '115,124p;156,159p;163,164p;184,189p;642p;786p;807p;821,836p' cedes/dina/a_dina.py
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`HEAD~1` 是 `5d72f7707f8e21855f1d518224c3a21149e27989`。`git diff --stat` 没有输出。
- **P0b**：上游十五行去掉首尾空白后依次是 `if(tt.gt.t_end-0.5d0*tay)then`、`call ptoke1()`、`if(it1.ne.0.and.niter.lt.200)go to 1`、`call ptoke1()`、`if(it1.ne.0.and.niter.lt.100)go to 2`、`eps2=eps20`、`call ptoke1()`、`if(int_tok.gt.5)eps2=eps2*2.d0`、`if(it1.ne.0) go to 2005`、`eps2=1.d-5`、`if(int_2005.gt.10)eps2=eps2*1.5`、`if(int_2005.gt.50)go to 6666`、`call psi_pl(al1,f,errm)`、`if(errm.gt.eps2)it1=1`、`err=abs(U(kk)-PSPL(kk))/(abs(PSPL(kk))+1.e-3)`。
- **P0c**：CEDES 打印里能看到 `eps = 1.0e-5`、`for k in range(50):`、`if k >= 10:`、`eps *= 1.5`、`if k >= 1 and dpsi < eps and dI < eps:`、`raise RuntimeError(f"equilibrium outer iteration did not converge (last eps {eps:.3e})")`、`def equil_step(`、`_one_equil(` 的调用、`seed_prev = None`、`ip_given = _upstream_tpl_A(t + dt) if ip_schedule == "upstream" else None`、`seed_prev = (trial, found, jg)`、`eq_mode = "free"`、`if ip_given is not None and seed_prev is not None:`、`equil_step(` 的调用。

任何一条不对就停，写出对不上的行，不改代码。

## 2. 改动：切换那一步 eps 固定 1e-5、最多 200 次

只这一件事。行号是 `f40da50` 的。

### 2.1 `cedes/dina/a_dina.py`

- `_one_equil`（`:115`）加关键字参数 `switch=False`，放在 `ip_fixed=None` 之后：
  - `:122` 改成 `for k in range(200 if switch else 50):`。
  - `:123` 改成 `if k >= 10 and not switch:`。
  - `switch` 为真时，每次算完 `dpsi`、`dI`、`n_outer` 后打一行 `print(f"switch k={n_outer} dpsi={dpsi:.3e} dI={dI:.3e} eps={eps:.1e}", flush=True)`，放在 `:156` 的判断之前。
  - 上面一行注释写出处：上游切换那次 `ptoke1` 循环不改 `eps2`（1e-5），最多 200 次（`n_matlab_kav.f:849, 872, 2529`）；之后的时间步才放宽（`:1601`）。
  - `switch=False` 时每一行的行为和现在相同：循环上限 50、×1.5、判据、异常文字都不变。
- `equil_step`（`:163`）加关键字参数 `switch=False`，放在 `ip_fixed=None` 之后，原样传给 `:186` 的 `_one_equil(...)`。两次 `attempt` 都传。
- `run` 的自由边界支（`:821` 起）：在 `if ip_given is not None and seed_prev is not None:`（`:822`）之前加 `switch = ip_given is not None and seed_prev is not None`。`:833` 的 `equil_step(...)` 调用末尾加 `switch=switch`。其余不改。
- 其余都不动：`_upstream_seed` 和 `seed_prev` 的存取、`:788` 的分支条件、`:808` 的 `found.a > 0.3`、`_paint_ellipse` 和 `jprof`（仍是抛物型）、`picard_update` 的混合系数（`ptoke.py:465-466`）、`dpsi` 的 `span`（`:149`）、判据里的 `dI`、`step_prescribed_ip`（每次外迭代仍解电路，不把线圈固定）、1.202 s 以后的 ×1.5、`drive`、KMC、VS、杂质、热导、`update_zhib`。

15MA 不传 `--ip-schedule`，`ip_given` 是 `None`，`seed_prev` 一直是 `None`，`switch` 一直是假，新代码一行不走。ohmic 只有 1.200 s 那一步 `switch` 为真（`seed_prev` 在 `:824` 就清掉）。

`tests/dina/test_no_forcing.py` 会扫 `a_dina.py` 的文本：不要写出含 `integ` 的字，不要出现 `I[:11] = ...coils_Aturns`。

### 2.2 测试

`tests/dina/test_ip_schedule.py` 加一项：

- (f) 用 `inspect.signature` 读 `a_dina._one_equil` 和 `a_dina.equil_step`，`switch` 参数都在，默认值都是 `False`。

改前在本方案提交上跑 `pytest tests/dina -q`，应是 51 项全绿；改后 52 项全绿。有不过的就停，不跑放电。

## 3. 回归和重跑

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_switch --checkpoint 4.0 10.40 11.20 | tee runs/s0_15_switch.log
python tools/csv_diff.py runs/s0_15_seed/history.csv runs/s0_15_switch/history.csv --key t_s --exact --strict-columns
grep -c '^switch' runs/s0_15_switch.log
```

必须：退出码 0，2551 行，表头相同（135 列），每一列最大绝对差 0。`zhib_final` 仍是 0.45，`stopped` 是 `completed`。`grep -c` 是 0，log 里也没有 `seed` 行。不传 `--ip-schedule`，不传 `--ptoke0-eu`。任何一条不成立就停，写出第一处有差的行和列。

### 3.2 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1k_switch --checkpoint 1.30 2.20 4.0 | tee runs/s1k_switch.log
grep -n '^seed\|^switch' runs/s1k_switch.log
python tools/csv_diff.py runs/s1i_seed/history.csv runs/s1k_switch/history.csv --key t_s --exact --strict-columns --tmax 1.199
python tools/ramp_compare.py runs/s1k_switch/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1k_switch/history.csv --t1 1.1
```

然后把 S1j 方案 §2 的脚本（`docs/cedes-iter-py-75ma-ohmic-s1j-plan.md:72-200`）改三处再打一次：`RUNS = {"i": "runs/s1i_seed/history.csv", "k": "runs/s1k_switch/history.csv"}`；两处 `for k in ("h", "i")` 换成 `("i", "k")`；T 表那一段整段不打（1.202 s 以后的 n 仍无记录，1.200 s 的 n 从 `switch` 行读）。检查点仍读 `runs/s1i_seed/checkpoint_1.30.pkl`（li 是同一个）。

### 3.3 预测（逐条写「对」或「不对」）

- **F0**：t ≤ 1.199 s 每一行每一列和 `runs/s1i_seed` 相同。不对就停，是改动漏到了 1.200 s 以前。
- **F1**：1.100–1.198 s 的 `Ip_A` 是 1000 + 2000(k − 1)，1.200、1.202 s 是 101000，绝对差 ≤ 1e-6 A。不对就停。
- **G1**：log 里恰好一行 `seed 1.200s`，不是 `none`；`switch` 行全在这一行之后、下一个时间步之前；`switch` 行里 eps 全是 `1.0e-05`。`switch` 行出现在别的时刻就停，是门控错了。
- **G0**（主判据之一）：1.200 s 这一步收敛：最后一行 `switch` 的 `k` ≤ 200，`dpsi` < 1e-5，`dI` < 1e-5，history 里有 1.2000000000000002 s 那一行，`eq_mode` 是 `free`。不对就按 §3.4 停，照填 §3.5 能填的。
- **F2**（报告）：1.198–1.212 s 的 A 表两轮并列（`i` 和 `k`）。1.200 s 的 n、最后的 `dpsi`、`dI` 从 `switch` 行抄。全部 `switch` 行原样贴；超过 60 行时贴前 10 行、每第 10 行和最后 10 行，全量放 `runs/s1k_switch.log`。
- **G2**（判，不停）：1.200 → 1.202 s 的 Rmax 增量 ≤ 0.05 m。`runs/s1i_seed` 是 +0.334 m，`runs/s1h_ip` 是 +0.186 m。
- **F3**（主判据之二）：1.202 → 1.204 s 和 1.204 → 1.206 s 两步的 |ΔIp| 都 ≤ 0.02 MA。`runs/s1i_seed` 是 0.012621、0.029804 MA。
- **F4**（主判据之三）：1.25 s 和 1.50 s 两行都满足 a ≥ 0.8 m 且 Rmin ≤ 6.5 m。`runs/s1i_seed` 是 a = 0.300156 m、Rmin = 7.771745 m 和 a = 0.300475 m、Rmin = 7.761888 m。
- **F5**（报告）：B1、B2、B3 和 `runs/s1i_seed` 并列。B1 写「过（给定，101 kA，不作证据）」。
- **F6**（报告）：B4，1.5000000000000002 s 的 `eq_mode`。`:788` 没动。
- **F7**（报告）：1.3 s 十一路线圈相对 `scr_data` 的偏差，和 `runs/s1i_seed` 并列。
- **F8**（报告）：4.0 s 的 τ_E/τ_oh 和四个拆分数，zhib 最小、最大及时刻，`zeff_mean` 在 2.0、3.0、4.0 s。R12 不作预测，照实填。

G2、F3、F4 的方向本片不作推断。1.202 s 以后的步仍按 ×1.5 放宽，F4 看的 1.25 s、1.50 s 还受 `:788`、`:808` 的冻结支管，这两处本片不动。

### 3.4 停止条件

- §1 有不对：停，不改代码。
- `pytest` 有不过：停，不跑放电。
- §3.1 任何一条不成立：停。
- F0、F1、G1 不对：停，查改动。
- 1.200 s 抛 `equilibrium outer iteration did not converge (last eps 1.000e-05)`：停。写出两次 `attempt` 的 `switch` 行（按 F2 的贴法）、`seed` 行、异常文字、history 最后三行的 `t_s,eq_mode,Ip_A,a_m,Rmin_m,Rmax_m,lim_R,z_cur`。写一句：「切换那一步 eps 固定 1e-5 时 200 次不收敛，`dpsi`、`dI` 的走势见上。」不改成 200 次就收下，不放回 ×1.5，不加第二处改动。本片记「完成：停在 t = 1.200 s」。
- 别的时刻抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`、`no plasma current on the previous surfaces`）：停。写出 t、异常文字、最后三行同上各列。本片记「完成：停在 t = …」。
- 跑到 4.0 s：B1–B4、R1–R14 按 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 全部重填，一个都不改。
- G2、F3、F4 有不对：照写，这一片不再加改动。

### 3.5 报告项（不作门槛）

- §1 的打印，§0.1、§0.3 的对照，原样贴进说明。
- `runs/s1i_seed` 和 `runs/s1k_switch` 的 A 表、B 表并列；`switch` 行按 F2 的贴法。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 照抄（F0 保证相同）。E_loop 在 1.200 s 单独写出（`runs/s1i_seed` 是 −920.99 V/m）。
- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A,zeff_mean`，和 `runs/s1i_seed` 同一时刻并列。
- `summary.json` 的 `n_outer_max`、`n_outer_median`，和 `runs/s1i_seed` 的 43、18.0 并列。

## 4. 完成的定义

- §1 P0a–P0c 都对。
- `pytest tests/dina -q` 52 项全绿；15MA 0–11.5 s 每一列 0 差，log 没有 `switch` 行；ohmic F0、F1、G1 成立。
- `runs/s1k_switch` 跑到 4.0 s，或按 §3.4 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「1.200 s 切换那一步不放宽容差（S1k）」。内容：§1 的打印，§3.1 回归，G0–G2、F0–F8，§3.4 的结局，§3.5 的报告项和 B/R 表。原有各节不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做

- 圆盘电流的形状：上游 `ptoke0` 均匀（`neqm.f:53, 72-73`），CEDES 抛物型（`a_dina.py:581, 800`）；自由边界的 `j_of_rho` 和电路 Lp 的 li。S1j 的数分不开这一件。
- 1.202 s 以后时间步的容差（上游 `n_matlab_kav.f:1601` 比 CEDES 松），以及 `t > tt_kavin` 的容差。
- 上游切换循环里不调 `gen()`、线圈不动（`n_matlab_kav.f:838-872`）；CEDES 每次外迭代仍解电路。上游切换后按新 ψ 重算 pp、pff 再迭代一轮（`:918-957`）。判据里上游只看 ψ、分母是 `abs(PSPL)+1.e-3`，CEDES 还看 `dI`、分母是 `|psi_pl| + 1e-3·max|psi_pl|`。
- 到 200 次就收下（上游 `:872` 落空后照样往下走）：那是放宽门槛。
- 给 history 加 `n_outer`、`dpsi`、`dI`、`Bv` 列，记线圈加真空室实际给的竖直场。
- 延长给定电流、改时间表、1.60 m 击穿圆回退、`:788` 的分支、`:808` 的 `found.a > 0.3`、`picard_update` 的混合系数。
- 15MA 传 `--ip-schedule upstream`。
- 改 χ、zhib，把线圈电流钉到 `scr_data`，VS3/VS4，重调增益，拟合电导，ECCD，C++/Fortran，libdina，R12，放宽门槛。
- 4–10 s 不开始。
