---
cursor:
  subagentId: "bc-e4388b85-eb52-552f-b1f3-9a02d7cdad06"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十九份方案（S1o：1.200 s 切换外迭代里冻结线圈和真空室电流）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `0a1fb18`（`0a1fb18e31e806f1fc723da85095c3cdb4d6fece`，S1n 只写了说明）。代码与 `4ce5242` 相同：`cedes/dina/a_dina.py` md5 `b573ad6781cc3709622431ca1fbcb0a1`，`circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`ptoke.py` `f52754c66ef24bf96a092da7f4f21c21`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的 S1k、S1m、S1n 三节为准。上游是公开 DINA-IMAS `release/3.4` 的 `91f28d3`（`91f28d3a7a62abd267f8bd87d2c892b2962ac338`），只读；`src/scenario/n_matlab_kav.f` md5 `e7589740e877572911a33560025f0d3d`，`src/scenario/neq0_sep_lim_32.f` md5 `0e221e70fce2df2090c578f72dd88761`。下面的上游行号都在这个提交上用 `sed`/`awk` 逐行看过。`ref_simulator` 里的 fork 不是这个提交，不用它的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。§1–§4 是实施者下一步要做的。

## 约束

Meng 在 S1n 列出的四条里选了第 1 条：**只在 1.200 s 切换那一次外迭代里，线圈电流不动。** 其余三条（混合 0.5、圆盘电流均匀、`dpsi` 改成上游量法）都不放开。

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。只在 `ip_schedule == "upstream"` 并且切换种子在用的那一步生效，也就是现有的 `switch` 为真（`a_dina.py:849` `switch = ip_given is not None and seed_prev is not None`）。默认路径不动：15MA 0–11.5 s 的 history 各列逐位相同，md5 仍是 `8cc7c2482366783476a9fc72c319ff50`。ohmic 照旧 `--ptoke0-eu 1.60 --ip-schedule upstream`。

不做：在第 200 次收下；放回 eps ×1.5；改 Picard 混合（`ptoke.py:465-466`）；圆盘改均匀电流；把 `dpsi` 改成混合前的残差；加 `e_sep`；在这一次外迭代以外钉线圈；重调任何参数；放宽任何门槛。只在 `cursor/iter-dina-py-338e` 上提交，不开 PR，不合并。

## 0. 依据

### 0.1 上游切换循环里，线圈和真空室电流都不动

上游 1.200 s 切换走的是 `n_matlab_kav.f` 的这一段：`:642-655` 在 `tt > t_end-0.5*tay` 时 `go to 1001`，`:690-692` 是切换那一步的 `ksteps`/`tpl`，`:838` `1 continue`，`:846` `niter=niter+1`，`:849` `call ptoke1()`，`:872` `if(it1.ne.0.and.niter.lt.200)go to 1`。`eps2=1.d-5` 在 `:2529`（`read_data_c`，`:2326` 起）。

| 上游 | 做什么 | 线圈 `pf(k)` | 真空室 `tcam(k)` |
|---|---|---|---|
| `n_matlab_kav.f:611` `if(i_gen.eq.0)call gen()` | 电路推进。只在切换之前的时间步里走到；`:690` 到 `:872` 之间没有 `gen`/`gen_pf` | 这里最后一次被写 | 这里最后一次被写 |
| `:690-849` 之间的调用：`ppx_pffx_tab`、`lim_mesh`、`ves_pind`、`brz_vec_r`、（`i_con=3` 时）`s_zpp`/`shape_rpp`/`shape_udd` | 准备 | 不写 | 不写 |
| `neq0_sep_lim_32.f:96` `call psi_tot()`；`:2690-2698` `psext0=psext0+PF(K)*FLUXARR(kk,K)`、`pscam=pscam+tcam(K)*vesarr(kk,K)` | 每次 `ptoke1` 用当前 `pf`、`tcam` 重算外场 | 只读 | 只读 |
| `:194-196` `call psi_pl(al1,f,errm)`；`it1=0`；`if(errm.gt.eps2)it1=1` | 收敛判据 | — | — |
| `:3058` `err=abs(U(kk)-PSPL(kk))/(abs(PSPL(kk))+1.e-3)` | `errm` 只量等离子体自身通量 `pspl` 的相对变化 | 不在判据里 | 不在判据里 |

整个源码树里改 `pf` 的只有 `br_bz_new`（`:247`，写在 `:420-443`）、`br_bz`（`:462`，写在 `:641, 647`）、`brad_pf`（`:1032`，写在 `:1161, 1166`）；改 `tcam` 的在循环路径上只有 `brz.f` 的 `br_bz_ves_c`（`:296`，写在 `:499, 502`）。它们在 `psi_tot` 里分别挂在 `kzref=1, krref=4`（`:2826-2835`）、`kzref=3`（`:2866-2868`）、`kzref=1, krref=2`（`:2814-2824`）三支下。这三组取值都是在切换循环之后才设的（`n_matlab_kav.f:1178-1179`、`:1847-1848`）。循环入口的取值只可能是 `read_data_c` 的 `kzref=1, krref=1`（`:2561-2562`），或某处清成的 `0, 0`（`:1005-1006` 在循环之后）。两种取值都不会走到上面三支。

**所以上游这一循环里线圈电流和真空室电流都固定，不只是线圈。** 判据只看 ψ（`errm`），不看电流。CEDES 的 `I` 是同一个向量，前 12 个是有源导体（`machine.py:227` `n_active=12`，第 12 个是 VS3），后面是真空室无源元件（`R_pass=res[12:]`）。本片整个 `I` 一起冻结，有源和无源都不动。

### 0.2 冻结在哪一刻

上游循环用的 `pf`、`tcam` 是切换前最后一次 `gen` 给出的，那时等离子体还是 ptoke0 的电流。CEDES 里 1.200 s 这一步本身既推电路又求平衡，对应的做法是：

- 第 1 次外迭代（`k = 0`）照现在一样调 `step_prescribed_ip`。这时的 `Mp` 来自种子的 `geo.j`，也就是 1.198 s 椭圆支的 `jg`（`_upstream_seed`，`a_dina.py:424-432`，`found.j = jg`）。这一次的结果就是上游最后一次 `gen` 的对应物。
- `k ≥ 1` 不再解电路，`I_new` 一直用 `k = 0` 那次的结果，`Ip_new` 是给定的 `ip_fixed`。

冻结在 `snap[0]`（1.198 s 的 `I`）不对：那样整整少一步电压驱动，`psi_c` 的通量平衡就断了。

`equil_step` 的第二次 attempt 从 `snap` 重新开始，`_one_equil` 里的冻结量是局部变量，所以第二次 attempt 同样是先解一次再冻结。

### 0.3 线圈不动以后，哪个残差决定收下

收下的判据是 **`dpsi < 1e-5`**，就是现有那一行 `dpsi`（`a_dina.py:155-156`，`psi_pl` 的相对变化，分母 `|psi_pl| + 1e-3·max|psi_pl|`），定义一字不改，对应上游 `errm`。

- `dI`（`:157`）的定义也不改。`k ≥ 1` 时 `I_new` 就是上一轮的 `I`，`dI` 恰好是 0.0，判据 `k >= 1 and dpsi < eps and dI < eps`（`:182`）实际上只剩 `dpsi`。打印里从 `switch k=2` 起 `dI=0.000e+00`。
- `Ip` 是给定值，不参与判断。
- `resid`（`:142-146`，`flux_residual` 对 `psi_c` 的相对误差）照算，但只是记录。线圈不动而 `Mp` 每轮随 `geo.j` 变，`resid` 在这一步不再是 1e-15 量级，会进 history 的 `resid` 和 `summary.json` 的 `flux_resid_max`（`:878, 933`）。它不当门槛，也不为了它改任何东西。
- `equil_step` 末尾 `:232-235` 用最后的 `Mp` 重算 `psi_c`、`psi_p`，交给 1.202 s 的电路。这几行不动，线圈在下一步才感到新的等离子体，和上游下一次 `gen` 一样。

### 0.4 为什么 15MA 不变

`switch` 只在 `ip_given is not None` 时才可能为真，15MA 不传 `--ip-schedule`，`ip_given` 一直是 None，`switch` 一直是假。新代码全部挂在 `switch` 下，`switch` 为假时每一行执行的都是原来的语句，运算顺序不变。

### 0.5 本片对结果不作预测

S1m 的记录里 `dI` 从第 3 次起就在 1e-6 附近，线圈只通过 `Mp` 感到等离子体，而且感得很弱。S1m 判的是平滑模（P），不是单元闪烁。冻结线圈去掉的只是这条弱耦合，可能压住这个模，也可能几乎不起作用。所以本片只跑短程、看 `dpsi` 能不能落到 1e-5 以下，**不提前写结论**。

### 0.6 读上游时看到、但本片不碰的差别

- `kzref=1, krref=1` 时，`psi_tot` 的 `:2775-2798` 会给 ψ 加 `brad*(y(j)-zref)+bvert*x(i)**2/(2*rref)`，再调 `br_bz_rus_kav`（`:6436`）。后者按 `(rref, zref)` 处的场更新 `brad`、`bvert`（`:6543-6544`），再加一次（`:6570-6571`）。`rref`、`zref` 在循环前取成磁轴（`n_matlab_kav.f:798-799`）。这是一个只改 ψ 的虚拟均匀场，不动 `pf`、`tcam`，CEDES 里没有它（`grep -rn 'brad\|bvert\|kzref' cedes` 无输出）。循环入口时它是否真在起作用，要看 `kzref`/`krref` 那一刻的值，静态读不出来（`read_data_c` 置 1/1，但 `n_matlab_kav3.f:363-364` 等处也会清零，调用链没追完）。只记下，不做。
- 上游在 `:872` 之后、`:938-957` 还有第二个 `ptoke1` 循环（`niter.lt.100`）。CEDES 没有对应物，本片不加。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出 `91f28d3`）。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
git rev-parse HEAD HEAD~1
git diff --stat 4ce5242 HEAD -- cedes tests tools
md5sum $U/src/scenario/n_matlab_kav.f $U/src/scenario/neq0_sep_lim_32.f cedes/dina/a_dina.py
sed -n '611p;849p;872p;2529p;2561,2562p' $U/src/scenario/n_matlab_kav.f
awk 'NR>=690 && NR<=872 && /call (gen|gen_pf)\(/' $U/src/scenario/n_matlab_kav.f | wc -l
sed -n '96p;194,196p;2691p;2697p;3058p' $U/src/scenario/neq0_sep_lim_32.f
sed -n '119p;124,126p;138,147p;155,157p;182,185p;232,235p;849p' cedes/dina/a_dina.py
grep -c '^switch' runs/s1m_switch.log
grep -E '^switch k=(1|2|3|200) ' runs/s1m_switch.log | head -n 4
md5sum runs/s0_15_seed/history.csv runs/s0_15_swloc/history.csv runs/s1m_switch/history.csv
pytest tests/dina -q 2>&1 | tail -n 1
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`HEAD~1` 是 `0a1fb18e31e806f1fc723da85095c3cdb4d6fece`。`git diff --stat` 没有输出。三个 md5 依次是 `e7589740e877572911a33560025f0d3d`、`0e221e70fce2df2090c578f72dd88761`、`b573ad6781cc3709622431ca1fbcb0a1`。
- **P0b**：`n_matlab_kav.f` 依次是 `if(i_gen.eq.0)call gen()`、`call ptoke1()`、`if(it1.ne.0.and.niter.lt.200)go to 1`、`eps2=1.d-5`、`kzref=1`、`krref=1`。`wc -l` 是 0（`:690-872` 里没有 `call gen(`/`call gen_pf(`）。`neq0_sep_lim_32.f` 依次是 `call psi_tot()`、`call psi_pl(al1,f,errm)`、`it1=0`、`if(errm.gt.eps2)it1=1`、`psext0=psext0+PF(K)*FLUXARR(kk,K)`、`pscam=pscam+tcam(K)*vesarr(kk,K)`、`err=abs(U(kk)-PSPL(kk))/(abs(PSPL(kk))+1.e-3)`。
- **P0c**：`a_dina.py` 依次是 `eps = 1.0e-5`；`for k in range(200 if switch else 50):` 和 `eps *= 1.5` 那两行；`else:` 分支调 `step_prescribed_ip` 并算 `rc`、`r_p = 0.0`、`scale`、`resid`；`span`、`dpsi`、`dI` 三行；判据、`else:`、`raise RuntimeError(...)`；`lp`、`Mp`、`psi_c`、`psi_p` 四行；`switch = ip_given is not None and seed_prev is not None`。
- **P0d**：`^switch` 是 400 行。四行依次是 `switch k=1 dpsi=1.046e+01 dI=3.653e-04 eps=1.0e-05`、`switch k=2 dpsi=6.865e+00 dI=3.153e-05 eps=1.0e-05`、`switch k=3 dpsi=1.492e+00 dI=2.244e-06 eps=1.0e-05`、`switch k=200 dpsi=3.302e-01 dI=2.909e-06 eps=1.0e-05`（两次 attempt 各一组，`head` 只取第一组的前三行和第一次出现的第 200 行）。`runs/s1m_switch.log` 不在就跳过这一条并写明，不重跑。
- **P0e**：两份 15MA `history.csv` 的 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`runs/s1m_switch/history.csv` 是 `9ad980f2eb5aa8c6ce117f889518d1d4`。`pytest` 是 `52 passed`。

任何一条不对就停，写出对不上的行，不改代码。

## 2. 改动（只改 `cedes/dina/a_dina.py` 的 `_one_equil`，加一项测试）

### 2.1 `_one_equil`

1. 在 `mask_prev = None`（`:123`）后面加一行 `I_hold = None`。
2. 把 `else:` 分支（`:138-147`）里的 `step_prescribed_ip` 调用包一层，其余各行不动：

   ```python
        else:
            if I_hold is None:
                I_new, Ip_new, _pc, _pp = step_prescribed_ip(
                    em.M, resistance, I, V, dt, Mp, lp, float(ip_fixed), psi_c,
                )
            else:
                I_new, Ip_new = I_hold, float(ip_fixed)
            rc, _rp = flux_residual(
                em.M, resistance, I_new, V, dt, Mp, lp, rp, Ip_new, ibs, psi_c, psi_p,
            )
            r_p = 0.0
            scale = max(float(np.max(np.abs(psi_c))), 1.0)
            resid = float(np.max(np.abs(rc))) / scale
            if switch and I_hold is None:
                # 上游切换那次 ptoke1 循环里不调 gen，psi_tot 只读 pf、tcam（n_matlab_kav.f:611, 838-872；neq0_sep_lim_32.f:2691, 2697）。
                I_hold = np.array(I_new, copy=True)
   ```

   `I_hold` 只在 `switch` 为真时被赋值，所以 `switch` 为假时 `I_hold` 一直是 None，执行的就是原来那次 `step_prescribed_ip`。`ip_fixed is None` 那一支（`:129-137`，`step_with_plasma`）一行不动。`switch` 为真时 `ip_fixed` 一定不是 None（`:849`），所以不必在那一支里加冻结。

3. 其余不动：`lp`、`Mp` 每轮照算（`Mp` 还要进 `flux_residual`）；`span`、`dpsi`、`dI`、`psi_pl_prev`、判据、`eps`、`range(200 if switch else 50)`、`for…else` 的 `RuntimeError`、`switch`/`swloc` 两行打印、`picard_update`、`_paint`、`core_mask`、`boundary_geometry`、`equil_step` 的两次 attempt 和 `:232-235`。

`tests/dina/test_no_forcing.py` 扫 `a_dina.py` 的文本：新代码和注释里不要出现含 `integ` 的字，不要出现 `I[:11] =`。

### 2.2 测试

在 `tests/dina/test_ip_schedule.py` 末尾加一项 `test_switch_holds_conductor_currents`。用 `monkeypatch` 把 `a_dina` 命名空间里的 `step_prescribed_ip`、`step_with_plasma`、`flux_residual`、`mutual_plasma`、`picard_update`、`core_mask` 换成桩：

- `step_prescribed_ip` 计数，每次返回不同的 `I`（比如 `I + 1`），`Ip` 原样返回；
- `picard_update` 记下每次收到的 `I_cond`，返回的 `psi_pl` 第 5 次以后不再变，使 `dpsi` 在第 5 次后为 0；
- `em`、`geo` 用 `types.SimpleNamespace`，只给 `_one_equil` 读到的字段（`M`、`R`、`Z`、`inside`、`psi_b`、`R_axis`、`Z_axis`、`z_lo`、`z_hi`、`lim_R`、`lim_Z`、`R_geo`、`a`、`j`）。

断言：`switch=True, ip_fixed=1.0e5` 时 `step_prescribed_ip` 只调 1 次，`picard_update` 收到的 `I_cond` 每次都和第 1 次逐元相等，函数正常返回，返回的 `I` 等于第 1 次的结果。`switch=False, ip_fixed=1.0e5` 时每轮都调 `step_prescribed_ip`：桩每次都改 `I`，`dI` 降不下来，第 50 次抛 `RuntimeError`，计数是 50。`switch=True` 而 `psi_pl` 一直在变时，第 200 次照样抛 `RuntimeError`。改后 `pytest tests/dina -q` 是 `53 passed`。有不过的就停，不跑放电。

## 3. 回归和短跑

OpenBLAS 照前几片限制为 1 个线程。

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_hold --checkpoint 4.0 10.40 11.20 | tee runs/s0_15_hold.log
python tools/csv_diff.py runs/s0_15_seed/history.csv runs/s0_15_hold/history.csv --key t_s --exact --strict-columns
md5sum runs/s0_15_seed/history.csv runs/s0_15_hold/history.csv
grep -c '^switch\|^swloc\|^seed' runs/s0_15_hold.log
```

- **H1**：`csv_diff` 退出码 0，2551 行，135 列，每列最大绝对差 0；两份 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`summary.json` 的 `zhib_final` 0.45、`stopped` 是 `completed`、`flux_resid_max` 与 `runs/s0_15_seed/summary.json` 相同；`grep -c` 是 0。不传 `--ip-schedule`、`--ptoke0-eu`。不成立就停，把 §2.1 整段退回，写出第一处有差的行和列，不跑 ohmic。

### 3.2 ohmic：只跑过切换那一步

```bash
python -m cedes.dina --end 1.21 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1o_hold | tee runs/s1o_hold.log
diff <(grep -m1 '^switch' runs/s1m_switch.log) <(grep -m1 '^switch' runs/s1o_hold.log); echo "first_switch_diff $?"
diff <(grep -m1 '^swloc' runs/s1m_switch.log) <(grep -m1 '^swloc' runs/s1o_hold.log); echo "first_swloc_diff $?"
diff <(head -n 601 runs/s1m_switch/history.csv) <(head -n 601 runs/s1o_hold/history.csv); echo "pre_switch_diff $?"
grep -c '^switch' runs/s1o_hold.log
grep '^switch' runs/s1o_hold.log | awk '{split($3,a,"="); split($4,b,"="); if (b[2]+0 != 0) nz++; if (min=="" || a[2]+0 < min) {min=a[2]+0; at=$2}} END {print "dI_nonzero", nz+0, "dpsi_min", min, at}'
grep '^switch' runs/s1o_hold.log | tail -n 5
grep -n '^seed\|^stopped' runs/s1o_hold.log
tail -n 3 runs/s1o_hold/history.csv | cut -d, -f1
```

`--end 1.21` 只是为了在这一步收下时多看几步，不改别的参数。不加 attempt、不加次数、不捕获异常。

- **H2（两边一样的部分）**：`first_switch_diff 0`、`first_swloc_diff 0`：`k = 0` 走的还是原来那次 `step_prescribed_ip`，第一行 `switch` 仍是 `switch k=1 dpsi=1.046e+01 dI=3.653e-04 eps=1.0e-05`。`pre_switch_diff 0`：表头和 1.1980000000000002 s 以前 600 行逐字节相同。不成立说明改动漏到了冻结以外，停，退回 §2.1。
- **H3（确实冻结了）**：`dI_nonzero` 每次 attempt 只有 1（`k=1` 那行），也就是总数等于 attempt 数（1 或 2）。从每次 attempt 的 `switch k=2` 起 `dI=0.000e+00`。
- **H4（主判据）**：1.200 s 这一步收下，当且仅当某一次 attempt 的最后一行 `switch` 的 `dpsi < 1e-5`，并且 `k ≤ 200`。这时 history 里有 1.2000000000000002 s 那一行，`eq_mode` 是 `free`。
- **H5（不收未收敛的步）**：如果两次 attempt 都在第 200 次时 `dpsi ≥ 1e-5`，必须恰好一行 `stopped: RuntimeError: equilibrium outer iteration did not converge (last eps 1.000e-05)`，history 最后一行 `t_s` 是 `1.1980000000000002`，没有 1.200 s 那一行。收下了一个 `dpsi ≥ 1e-5` 的步，或者停的原因不是这一句，都算 H5 不对：停，退回 §2.1，写出那几行。

## 4. 结局

只有两种，按哪一种写，就照哪一种写进说明。

- **A：H4 对，这一步收下了。** 记：在哪次 attempt、第几次收下；收下那一行 `switch` 原样；那一步的 `resid`（history 的 `resid` 列）和 `summary.json` 的 `flux_resid_max`，写明这是线圈冻结带来的、不是门槛；`seed`、`stopped` 两行；1.202–1.21 s 各行的 `t_s`、`Ip_A`、`a_m`、`Rmin_m`、`Rmax_m`、`n_outer` 原样抄，**不判** G2/F3/F4，不往 4.0 s 跑。1.202 s 以后如果有某一步停了，原样记下停的原因，不处理。
- **B：H5 那一支，这一步仍没收下。** 记：两次 attempt 的 `dpsi` 最小值和它在第几次，最后五行 `switch` 原样，是否仍有 S1m 那样的长期平台（第 100–200 次的 `dpsi` 最小、最大）。写一句「线圈和真空室冻结后 `dpsi` 仍未落到 1e-5 以下，这条约束单独放开不够」。§2.1 的改动留在分支上（`switch` 为假时不起作用，H1 已证明），不再加第二处改动，不重画图。

## 5. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加「1.200 s 切换外迭代冻结线圈和真空室电流（S1o）」。原有各节不删不改。依次是：

1. 结论一句，按 §4 的 A 或 B。
2. §1 的全部打印和 P0a–P0e 的判定。
3. §0.1 的表和「线圈、真空室都不动；判据只看 ψ」那段，原样。
4. §2.1 的 diff（`git diff 0a1fb18 HEAD -- cedes tests`），`pytest` 改前改后两行。
5. §3.1、§3.2 的全部打印，H1–H5 逐条判定。
6. §4 那一支的记录项。
7. §0.6 两条，原样，不加新推断。

## 6. 完成的定义

- P0a–P0e 都对，或在第一条不对处停下并写明。
- `cedes/dina/a_dina.py` 只改了 §2.1 那几行，`tests/dina/test_ip_schedule.py` 只加了 §2.2 那一项；`cedes/` 其它文件、`tools/` 没有改动。`pytest tests/dina -q` 是 `53 passed`。
- H1、H2、H3 都对；H4 和 H5 恰好一个成立。
- 提交 `cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`。不提交 `runs/`，不开 PR，不合并。

## 7. 不在这一片做

- 在第 200 次收下，放回 ×1.5，改 `eps`，加次数或 attempt，换初值。
- 改 Picard 混合，圆盘改均匀电流，把 `dpsi` 改成混合前的残差（上游 `:3058` 那种量法），加 `e_sep`。
- 在 1.200 s 那一次外迭代以外冻结或钉线圈，把线圈电流钉到 `scr_data`，动 VS3/VS4、KMC 增益。
- 加上游 `brad`/`bvert` 虚拟场（§0.6 第一条），加上游第二个 `ptoke1` 循环（§0.6 第二条）。
- 为了 `resid`/`flux_resid_max` 改任何东西，放宽任何门槛，重调任何参数。
- 1.21 s 以后，4–10 s，判 G2/F3/F4，重画图，给 history 加列，C++/Fortran，libdina。
