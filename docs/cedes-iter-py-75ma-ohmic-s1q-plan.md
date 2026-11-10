---
cursor:
  subagentId: "bc-56ac5d7a-c702-5e12-a4e2-4facc5f3d3d5"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十一份方案（S1q：放回 S1p 的虚拟均匀场，H4 改用裸梯度作分母）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `8fc6cb6`（`8fc6cb688a54dde568310f8c868830898bdedcdb`，S1p：记下 `g_ratio_max` 大于 1e-8 并退回 `brad`/`bvert`）。代码和 `da224fe` 相同：`cedes/dina/a_dina.py` md5 `90487ae786651ce88b6ebf6d4c63caf8`，`ptoke.py` `f52754c66ef24bf96a092da7f4f21c21`；S1o 的导体冻结在树里，`cedes/` 里没有 `brad`/`bvert`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的 S1p 一节为准，上游行号沿用 `docs/cedes-iter-py-75ma-ohmic-s1p-plan.md` §0（`91f28d3`，`/tmp/dina-91f28d3`），本文不重新追。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。§1–§5 是实施者下一步要做的。

## 约束

S1p 的结果（说明 S1p 一节）：加了场以后第 1 次 attempt 在第 85 次收下，`switch k=85 dpsi=9.394e-06 dI=0.000e+00 eps=1.0e-05`；H1–H3 对；H4 不对，`g_ratio_max`（`g4/g0`）是 `3.34291e-05`，在 `k=82`（`g0=1.044e-09`，`g4=3.490e-14`）；`g4/g0 > 1e-8` 的 56 行里 `g4` 一直在 1e-14 上下，`g0` 从 `3.615e-06`（`k=28`）降到 `7.417e-10`（`k=85`）。收下时 `swvf end Raxis=5.8777->5.8714 Zaxis=-0.0000->0.0293 a=1.596->1.583`。15MA md5 `8cc7c2482366783476a9fc72c319ff50`。代码因为 H4 不对被退回。

本片只回答一件事：H4 那个不等式量的是场，还是两个舍入量级的梯度相除。§0 的结论是后者，场做到了上游 `br_bz_rus_kav` 做的事，所以本文写实施步骤：把 S1p 的场原样放回，只在 H4 上换判据。保留冻结，`dpsi` 的定义不动，不在第 200 次收下。只写 Python，挂在 `switch` 下，15MA 路径逐字节不变。不加第二个 `ptoke1` 循环。Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 仍然关着，本文不把它们写成要做的改动。

不做：§7 那些。只在 `cursor/iter-dina-py-338e` 上提交，不开 PR，不合并。

## 0. 依据

### 0.1 `g0` 量的是这一次 Picard 的增量，不是场要抵消的梯度

S1p 的 `null_at_ref` 在 `picard_update` 末尾对 `psi_next` 调用（S1p 方案 §2.1）。`psi_next = 0.67·psi + 0.33·(psi_cond + V + mix)`，其中传进来的 `psi` 是上一次已经钉过的总 ψ，`psi_ext` 里也带着累计到第 k−1 次的 `V`。所以进 `null_at_ref` 时 `psi_next` 已经含有整份 `V`，`g0 = |∇psi_next(5.88, 0)|` 只是这一次外迭代让参考点梯度挪了多少。外迭代收敛时它跟着 `dpsi` 一起趋于 0：

| k | `dpsi` | `g0` |
|---|---|---|
| 81 | `1.519e-05` | `1.168e-09` |
| 82 | `1.347e-05` | `1.044e-09` |
| 84 | `1.059e-05` | `8.318e-10` |
| 85 | `9.394e-06` | `7.417e-10` |

相邻两次的比值：`dpsi` 是 0.887、0.887，`g0` 是 0.894、0.892。`brad` 从 `k=70` 起前 7 位不变（`-5.953897e-03`…`-5.953899e-03`），也说明每次只补 1e-9 量级的增量。

### 0.2 `g4` 是舍入

`dv = −d_z·(Z − z_ref) − d_r·R²/(2 r_ref)`，Z 的一次项和 R 的二次项。`RectBivariateSpline(kx=3, ky=3, s=0)` 是插值样条，对 3 次以内的多项式精确，并且对数据是线性的。所以第 1 遍以后，`(psi + dv)` 在参考点的样条导数等于 `psi` 的样条导数加上 `dv` 的解析导数，抵消后只剩样条求值的舍入。网格 `R = linspace(3, 9, 49)`、`Z = linspace(−6, 6, 97)`（`machine.py:166-167`），`dR = dZ = 0.125` m。舍入量级 `ε·|ψ|/h`；用 seed 行的 `psi_b=12.2936` 作 `|ψ|` 的量级，是 `2.22e-16 × 12.29 / 0.125 = 2.2e-14`。S1p 打印的 `g4` 在 `4.497e-15`（`k=48`）到 `7.956e-14`（`k=28`）之间，就是这个量级，并且 `g0` 降了约 4900 倍时 `g4` 没有跟着降。

所以 `g4/g0` 是「舍入地板 / 收敛中的增量」。`g4 ≈ 3e-14` 时，`g0` 一低于约 3e-6 比值就过 1e-8，正是 `k=28` 起的 56 行（`k=32`、`k=33` 不在表里，那两行的 `g0` 在 `k=34` 的 `3.277e-06` 以前，比较大）。这个不等式量的是外迭代收敛到哪一步，不是场有没有把梯度抵消掉。S1p 方案 §3.2 H4 写的理由（「三次样条对线性和 `R²` 项是精确的，第一遍以后梯度只剩舍入」）本身是对的；错在分母，「只剩舍入」应当和场要抵消的梯度比，不是和这一次的增量比。

### 0.3 场做到了上游做的事

上游 `br_bz_rus_kav`（`neq0_sep_lim_32.f:6531-6589`）每次 `ptoke1` 在 `(rref, zref)` 处用 `boxd` 取总 ψ 的梯度，用 `brad_p=-psi_z`、`bvert_p=-psi_r` 抵消，共 4 遍，结果是该点梯度为 0，到样条舍入为止。要判断 CEDES 做到了没有，应当把 `g4` 和场抵消掉的那份梯度相比，也就是不含 `V` 的 ψ（等离子体加导体）在参考点的梯度，下面记作 `gb`。钉过以后 `∇(ψ_bare + V)(ref) = g4 ≈ 0`，而 `∇V(ref) = (bvert, brad)`（`R²/(2 r_ref)` 在 `R = r_ref` 处的 R 导数是 1），所以 `gb ≈ hypot(brad, bvert)`。

用说明 S1p 一节已有的 56 行（另外 `k=84`、`k=85` 两行也在里面）离线算 `g4 / hypot(brad, bvert)`：最大 `1.32067e-11`（`k=28`），最小 `7.44206e-13`（`k=48`）。`hypot(brad, bvert)` 在 `6.024e-03`–`6.043e-03` 之间，不随 `k` 收敛到 0。也就是说，每一行剩下的参考点梯度都比场抵消掉的梯度小 11 个量级以上。`Raxis=5.8777`、`Zaxis=-0.0000` 在这 56 行里不变。场做到了上游做的事，H4 不对是判据的问题。

`Raxis` 是 5.8777 不是 5.88：`magnetic_axis`（`ptoke.py:153-183`）是 0.125 m 网格上的 3×3 二次拟合加一步牛顿，差 2.3 mm，是网格上 0.018 格，属于估计子的精度，不是梯度没有抵消。本片不拿它作门槛，只记。

`k=1`–`27`、`k=32`、`k=33` 不在说明里。它们在旧判据下通过，`g4 ≤ 1e-8·g0`，但 `k=1` 的 `g0` 可能很大，换成 `gb` 作分母以后是否仍小于 1e-8 没有直接证据。§1 先从 `runs/s1p_vf.log` 只读算一遍；日志不在，就交给 §3.2 的新 H4。

### 0.4 新判据

H4 换成下面这些（每一行 `swvf k=` 都算），`g0` 仍然打印，不进门槛：

- `gb` 是有限正数，并且 `gb ≥ 1e-6`。`gb` 是等离子体加导体在 (5.88 m, 0) 的梯度，由物理决定，S1p 里约 `6.0e-03`。这一条保证分母本身不是舍入量级，否则下一条测不出东西。
- `g4 ≤ 1e-8 · gb`。S1p 实测最大是 `1.3e-11`，留了约 750 倍的余量；舍入地板和 `gb` 之比约 `2.2e-14 / 6e-3 ≈ 4e-12`。
- `|gb − hypot(brad, bvert)| ≤ 1e-5 · gb`。按打印的 7 位有效数字比；这一条核对打印出来的 `brad`、`bvert` 就是抵消 `gb` 的那份场。

不抵消时这组判据一定不过：完全没加 `dv`，`g4 = gb`，比值是 1；只抵消一个分量，比值至少是另一个分量除以 `gb`（`bvert/gb ≈ 0.17`）；符号反了，比值是 2 左右。`g0` 降到 1e-9 甚至更低时，分母 `gb` 不变，判据不受影响。

### 0.5 放回的就是 S1p 那份

S1p 的改动没有提交过，只在说明 S1p 一节「改动」里有完整 diff（`ptoke.py` 加 `VirtualField`、`picard_update` 加 `vfield`；`a_dina.py` 改 import 和 `_one_equil`；`tests/dina/test_ip_schedule.py`）。本片把它原样取出来打上，再加 §2.2 的两处：`VirtualField` 多存一个 `gb`，`swvf k=` 行末尾多打一个 `gb=`。`gb` 只多做一次样条求值，不改 ψ、`brad`、`bvert`、`dv` 的任何一个数，所以 `switch`、`swloc`、history 应当和 `runs/s1p_vf` 逐字节相同（§3.2 H2b）。

### 0.6 本片不碰的

- 1.202 s 以后上游是否保留、衰减还是清掉这个场（S1p 方案 §0.5）；本片照 S1p，只在切换这一步加，收下以后减掉。
- 第二个 `ptoke1` 循环（S1p 方案 §0.4）。
- 1.202–1.21 s 的 `a` 从 `1.583` 降到 `0.918`、`Ip_A` 从 `101000` 降到 `86760`、`Rmax_m` 从 `7.271` 降到 `5.938`、`Rmin_m` 停在 `4.10`。这是 S1p 那次未入库的运行；本片只复现并记，不解释，不处理。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。不重跑任何放电。

```bash
git rev-parse HEAD~1
git diff --stat da224fe HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py
grep -c 'VirtualField\|vfield\|brad' cedes/dina/a_dina.py cedes/dina/ptoke.py tests/dina/test_ip_schedule.py
sed -n '166,167p' cedes/dina/machine.py
md5sum runs/s0_15_seed/history.csv
pytest tests/dina -q 2>&1 | tail -n 1
grep -c '^swvf k=' runs/s1p_vf.log
grep '^swvf k=' runs/s1p_vf.log | awk '{for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]+0} h=sqrt(v["brad"]^2+v["bvert"]^2); r=v["g4"]/h; if(r>rm){rm=r; at=$2}; if(n==0||h<hm)hm=h; n++} END {print "g4_over_field_max", rm, at, "field_min", hm, "rows", n}'
grep '^swvf k=' runs/s1p_vf.log | awk '{split($5,a,"="); split($6,b,"="); if (b[2]/a[2] > r) r=b[2]/a[2]} END {print "g_ratio_max", r}'
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：`HEAD~1` 是 `8fc6cb688a54dde568310f8c868830898bdedcdb`。`git diff --stat` 没有输出。两个 md5 依次是 `90487ae786651ce88b6ebf6d4c63caf8`、`f52754c66ef24bf96a092da7f4f21c21`。三个 `grep -c` 都是 0。`machine.py` 两行是 `R = np.linspace(3.0, 9.0, nR)`、`Z = np.linspace(-6.0, 6.0, nZ)`（`nR=49`、`nZ=97`）。15MA md5 `8cc7c2482366783476a9fc72c319ff50`。`pytest` 是 `53 passed`。
- **P0b（S1p 日志，只读）**：`swvf k=` 是 85 行；`g_ratio_max 3.34291e-05`；`g4_over_field_max` 不大于 `1e-8`，`field_min` 不小于 `1e-6`，`rows 85`。如果最大值就在说明已有的 56 行里，它是 `1.32067e-11 k=28`。

P0a 任何一条不对就停，写出对不上的行，不改代码。**P0b 的 `g4_over_field_max > 1e-8` 或 `field_min < 1e-6` 也停**：那说明在说明里没记的某一行场没有把梯度抵消掉，§0.3 的结论不成立；写出那一行原样，不改代码，不往下做。`runs/s1p_vf.log` 不在就跳过 P0b 并写明，照常往下做，由 §3.2 的 H4 来判。

## 2. 改动

### 2.1 打回 S1p 的 diff

```bash
awk '/^## 1\.200 s 切换外迭代加上游虚拟均匀场（S1p）/{s=1} s&&/^```diff$/{d=1;next} d&&/^```$/{exit} d' \
  docs/iter-dina-py-75ma-ohmic-s1/说明.md > /tmp/s1p_vf.diff
git apply --check /tmp/s1p_vf.diff && git apply /tmp/s1p_vf.diff
git diff --stat
pytest tests/dina -q 2>&1 | tail -n 1
```

预测：`--check` 没有输出；`git diff --stat` 只有 `cedes/dina/a_dina.py`、`cedes/dina/ptoke.py`、`tests/dina/test_ip_schedule.py` 三个文件；`pytest` 是 `55 passed`（和 S1p 改后一样）。`--check` 报错就停，不手工拼，写出报错原样。

### 2.2 在 S1p 的 diff 上加 `gb`

1. `ptoke.py` 的 `VirtualField.__init__` 末尾加 `self.gb = 0.0`；类 docstring 不改。
2. `null_at_ref` 开头、`dv = np.zeros_like(psi)` 前面加一行：

   ```python
           self.gb = float(np.hypot(*self._grad(em, psi - self.psi)))
   ```

   此时 `self.psi` 还是到第 k−1 次为止累计的 `V`，`psi - self.psi` 就是等离子体加导体，`gb` 就是 §0.3 的那份梯度。其余各行不动，4 遍、`g0`、`g4`、`self.psi` 的更新顺序都不变。
3. `a_dina.py` 的 `swvf k=` 那一句 f-string 末尾，在 `Zaxis={float(geo.Z_axis):.4f}` 后面加 ` gb={vfield.gb:.6e}`。前 8 个字段的格式不动（S1p 的 awk 按 `$5`、`$6` 取 `g0`、`g4`）。`swvf end` 那一行不动。

其余不动：冻结（`I_hold`）、`span`、`dpsi`、`dI`、判据、`eps`、`range(200 if switch else 50)`、`raise RuntimeError(...)`、`equil_step` 的两次 attempt。新代码和注释里不要出现含 `integ` 的字，不要出现 `I[:11] =`。

### 2.3 测试（`tests/dina/test_ip_schedule.py`）

1. S1p 的测试桩 `VirtualField` 类加属性 `gb = 0.0`（`a_dina` 的打印要读）。
2. `test_virtual_field_nulls_gradient`：把 `assert vf.g4 <= 1e-8 * vf.g0` 换成下面几条，其余断言保留：
   - `assert vf.gb > 0 and abs(vf.gb - vf.g0) <= 1e-12 * vf.gb`（第一次调用时 `V` 是 0，两者相同）；
   - `assert vf.g4 <= 1e-8 * vf.gb`；
   - `assert abs(vf.gb - np.hypot(vf.brad, vf.bvert)) <= 1e-8 * vf.gb`；
   - 不抵消就不过：`assert np.hypot(*vf._grad(em, psi)) / vf.gb > 1e-8`；
   - 已经钉过的 ψ 再调一次（`g0` 是舍入，S1p 旧判据会误报的情形）：`gb1 = vf.gb`，`vf.null_at_ref(em, psi + dv)`，然后 `assert vf.g0 <= 1e-10 * gb1`、`assert abs(vf.gb - gb1) <= 1e-8 * gb1`、`assert vf.g4 <= 1e-8 * vf.gb`。
   写本文时在别处用同一段 `VirtualField`（加了 `gb`，scipy 1.18.1）离线算过这个 ψ：第一次调用 `gb = g0 = 0.76942`，`g4/gb = 7.1e-15`，`|gb − hypot|/gb = 3.8e-15`，不抵消时比值是 1.0；第二次调用 `g0/gb1 = 9.3e-15`，`|gb − gb1|/gb1 = 1.0e-15`，`g4/gb = 5.3e-15`，而旧判据 `g4/g0 = 0.57`。新断言都过，旧断言在第二次调用上不过，就是 S1p 的情形。
3. `test_picard_update_vfield_keeps_plasma_flux` 不改。

改后 `pytest tests/dina -q` 是 `55 passed`。有不过的就停，不跑放电。

## 3. 回归和短跑

OpenBLAS、MKL、NUMEXPR、VECLIB、OMP 照前几片限制为 1 个线程。

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_vfq --checkpoint 4.0 10.40 11.20 | tee runs/s0_15_vfq.log
python tools/csv_diff.py runs/s0_15_seed/history.csv runs/s0_15_vfq/history.csv --key t_s --exact --strict-columns
md5sum runs/s0_15_seed/history.csv runs/s0_15_vfq/history.csv
grep -c '^switch\|^swloc\|^swvf\|^seed' runs/s0_15_vfq.log
```

- **H1**：同 S1p H1。`csv_diff` 退出码 0，2551 行，135 列，每列最大绝对差 0；两份 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`summary.json` 的 `zhib_final` 0.45、`stopped` 是 `completed`、`flux_resid_max` 与 `runs/s0_15_seed/summary.json` 相同；`grep -c` 是 0。不传 `--ip-schedule`、`--ptoke0-eu`。不成立就停，把 §2 整段退回，写出第一处有差的行和列，不跑 ohmic。

### 3.2 ohmic：跑到 1.21 s

```bash
python -m cedes.dina --end 1.21 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1q_vf | tee runs/s1q_vf.log
diff <(head -n 601 runs/s1o_hold/history.csv) <(head -n 601 runs/s1q_vf/history.csv); echo "pre_switch_diff $?"
diff <(grep '^switch\|^swloc\|^seed\|^stopped' runs/s1p_vf.log) <(grep '^switch\|^swloc\|^seed\|^stopped' runs/s1q_vf.log); echo "s1p_log_diff $?"
diff <(grep '^swvf' runs/s1p_vf.log) <(grep '^swvf' runs/s1q_vf.log | sed 's/ gb=[^ ]*$//'); echo "s1p_swvf_diff $?"
cmp runs/s1p_vf/history.csv runs/s1q_vf/history.csv; echo "s1p_history_cmp $?"
grep -c '^switch' runs/s1q_vf.log
grep -c '^swvf k=' runs/s1q_vf.log
grep '^switch' runs/s1q_vf.log | awk '{split($3,a,"="); split($4,b,"="); if (b[2]+0 != 0) nz++; if (min=="" || a[2]+0 < min) {min=a[2]+0; at=$2}} END {print "dI_nonzero", nz+0, "dpsi_min", min, at}'
grep '^swvf k=' runs/s1q_vf.log | grep -ciE 'nan|inf'
grep '^swvf k=' runs/s1q_vf.log | awk '{for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]+0} gb=v["gb"]; h=sqrt(v["brad"]^2+v["bvert"]^2); if (!(gb>0)) bad++; else {r=v["g4"]/gb; if(r>rm){rm=r; at=$2}; d=(gb>h?gb-h:h-gb)/gb; if(d>dm){dm=d; atd=$2}}; if(n==0||gb<gm)gm=gb; n++} END {print "g4_over_gb_max", rm+0, at, "gb_field_reldiff_max", dm+0, atd, "gb_min", gm, "gb_nonpos", bad+0, "rows", n}'
grep '^swvf k=' runs/s1q_vf.log | awk '{split($5,a,"="); split($6,b,"="); if (a[2]+0 > 0 && b[2]/a[2] > r) r=b[2]/a[2]} END {print "g_ratio_max", r+0}'
grep '^switch' runs/s1q_vf.log | tail -n 5
grep '^swvf' runs/s1q_vf.log | tail -n 3
grep -n '^seed\|^stopped' runs/s1q_vf.log
cut -d, -f1 runs/s1q_vf/history.csv | tail -n 6
```

不加 attempt、不加次数、不捕获异常。`runs/s1p_vf*` 不在就跳过带 `s1p_` 的三条并写明。

- **H2（两边一样的部分）**：`pre_switch_diff 0`；第一行 `switch` 仍是 `switch k=1 dpsi=1.046e+01 dI=3.653e-04 eps=1.0e-05`。不成立就停，退回 §2。
- **H2b（复现 S1p）**：`s1p_log_diff 0`、`s1p_swvf_diff 0`、`s1p_history_cmp 0`（§0.5：`gb` 不改任何数）。不成立就停，写出第一处差别，退回 §2，不往下判。
- **H3（冻结还在）**：`dI_nonzero` 等于 attempt 数，预测是 1。
- **H4（新判据，§0.4）**：`swvf k=` 行数等于 `^switch` 行数；`nan|inf` 计数是 0；`gb_nonpos 0`；`gb_min ≥ 1e-6`；`g4_over_gb_max ≤ 1e-8`；`gb_field_reldiff_max ≤ 1e-5`。预测：`g4_over_gb_max` 在 1e-11 量级（若与 P0b 一致，就是同一个数、同一行）。旧的 `g_ratio_max` 只抄下，预测仍是 `3.34291e-05`，不作门槛。H4 任何一条不成立就停，退回 §2，写出那几行原样，按 §4 的 D 写。
- **H5（主判据）**：1.200 s 这一步收下，当且仅当某一次 attempt 的最后一行 `switch` 的 `dpsi < 1e-5` 并且 `k ≤ 200`。预测是第 1 次 attempt、`switch k=85 dpsi=9.394e-06 dI=0.000e+00 eps=1.0e-05`；有一行 `swvf end Raxis=5.8777->5.8714 Zaxis=-0.0000->0.0293 a=1.596->1.583`；history 里 1.2000000000000002 s 那一行 `eq_mode` 是 `free`；最后一行 `t_s` 是 `1.21`。
- **H6（不收未收敛的步）**：同 S1p H6。两次 attempt 都在第 200 次时 `dpsi ≥ 1e-5`，必须恰好一行 `stopped: RuntimeError: equilibrium outer iteration did not converge (last eps 1.000e-05)`，history 最后一行 `t_s` 是 `1.1980000000000002`。收下了一个 `dpsi ≥ 1e-5` 的步算 H6 不对：停，退回 §2。
- 停的原因如果是别的 `RuntimeError`（`free-boundary equilibrium left the vessel`、`... without the virtual field`、`no plasma current on the previous surfaces`），原样记下，按 §4 的 C 写，不处理。

### 3.3 只在 H4 和 H5 都对时：继续到 1.30 s

H1、H2、H2b（或已写明跳过）、H3、H4、H5 都对，才跑这一段；否则不跑。代码不再改。

```bash
python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1q_vf130 | tee runs/s1q_vf130.log
diff <(head -n 607 runs/s1q_vf/history.csv) <(head -n 607 runs/s1q_vf130/history.csv); echo "to_121_diff $?"
diff <(grep '^switch\|^swloc\|^swvf' runs/s1q_vf.log) <(grep '^switch\|^swloc\|^swvf' runs/s1q_vf130.log); echo "switch_log_diff $?"
grep -n '^seed\|^stopped' runs/s1q_vf130.log
python - <<'EOF'
import csv
rows = list(csv.DictReader(open("runs/s1q_vf130/history.csv")))
for r in rows:
    if float(r["t_s"]) > 1.199:
        print(r["t_s"], r["Ip_A"], r["a_m"], r["Rmin_m"], r["Rmax_m"], r["eq_mode"], r["confined"])
EOF
```

停在 1.30 s 的理由：上游 ohmic 的 `tt_kavin` 是 1.3 s（`codeparam_dina.xml:4`），`a_dina.f:416-418` 在 `tt ≤ tt_kavin` 时每步调 `equil`，本片和前几片追过的只是这一支；1.3 s 以后上游改走 `equil2`/`equil3`，它们自己写 `kzref`/`krref`（`n_matlab_kav2.f` 19 行、`n_matlab_kav3.f:363-364`），没有读过，CEDES 也没有对应物。

- **H7**：`to_121_diff 0`（表头加到 1.21 s 的 606 行和 3.2 相同），`switch_log_diff 0`。不成立就停，写出第一处差别，不判后面的行。
- **H8**：只记，不判。1.212–1.30 s 每一行的 `t_s`、`Ip_A`、`a_m`、`Rmin_m`、`Rmax_m`、`eq_mode`、`confined` 原样抄；跑到 1.30 s 就写「到 1.30 s」，中途停了就抄 `stopped` 那一行和停之前最后一行 history，不处理，不重跑，不加 attempt。不判 G2/F3/F4，不往 1.30 s 以后跑。

## 4. 结局

按哪一种写，就照哪一种写进说明。

- **A：H4、H5 对，这一步收下了。** 记：在哪次 attempt、第几次收下；收下那一行 `switch`、对应的 `swvf`（带 `gb`）、`swvf end` 原样；`summary.json` 的 `flux_resid_max`（导体冻结带来的，不是门槛）；`seed`、`stopped` 两行；1.200–1.21 s 的 `t_s`、`Ip_A`、`a_m`、`Rmin_m`、`Rmax_m`、`eq_mode`；§3.3 的 H7、H8。改动留在分支上。
- **B：H4 对，H6 那一支，这一步没收下。** 和 H2b 矛盾（S1p 同样的数在第 85 次收下了），只会在 H2b 跳过时出现。记：两次 attempt 的 `dpsi` 最小值和它在第几次，最后五行 `switch`、最后三行 `swvf` 原样。改动留在分支上，不跑 §3.3。
- **C：停在别的 `RuntimeError`。** 记：那一行原样，停在第几次 attempt、第几次外迭代，之前最后五行 `switch` 和最后三行 `swvf`。改动留在分支上，不跑 §3.3。
- **D：H4 不对。** 场在某一行没有把参考点梯度抵消到 `gb` 的 1e-8 以内，§0.3 的结论不成立。§2 整段退回，写出不过的那几行原样，不跑 §3.3，不再加改动。

## 5. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加「1.200 s 切换外迭代放回虚拟均匀场，H4 用裸梯度作分母（S1q）」。原有各节不删不改，S1p 一节里「H4 不对」那句不改，在新一节里写更正。依次是：

1. 结论一句，按 §4 的 A、B、C 或 D。
2. 更正：S1p 的 H4 用 `g0` 作分母，`g0` 是这一次外迭代的增量、随 `dpsi` 收敛到 0，`g4` 是舍入；S1p 的 H4 不对不说明场错了。§0.1 的表和 §0.2、§0.3 的数原样写。
3. §1 的全部打印和 P0a、P0b 的判定。
4. §2 的 diff（`git diff 8fc6cb6 HEAD -- cedes tests`），`pytest` 改前改后两行。
5. §3.1、§3.2（和 §3.3，如果跑了）的全部打印，H1–H8 逐条判定。
6. §4 那一支的记录项。
7. §0.6 原样，不加新推断。

## 6. 完成的定义

- P0a、P0b 都对（或 P0b 写明跳过），或在第一条不对处停下并写明。
- `cedes/dina/ptoke.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py` 相对 `8fc6cb6` 的改动就是 S1p 那份 diff 加 §2.2、§2.3 那几行；`cedes/` 其它文件、`tools/` 没有改动。`pytest tests/dina -q` 是 `55 passed`。
- H1、H2、H2b（或写明跳过）、H3 都对；A、B、C、D 恰好一个成立；A 时 §3.3 跑过，H7 判了，H8 记了。
- 提交 `cedes/dina/ptoke.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`。D 时只提交说明。不提交 `runs/`，不开 PR，不合并。

## 7. 不在这一片做

- 在第 200 次收下，放回 ×1.5，改 `eps`，加次数或 attempt，换初值。
- 改 Picard 混合或 `0.33` 欠松弛，圆盘改均匀电流，把 `dpsi` 改成混合前的残差，加 `e_sep`。
- 加上游第二个 `ptoke1` 循环和它前面的 p′、FF′ 重算。
- 在 1.200 s 以后保留、衰减或清零虚拟场，在切换以外的任何一步加它，在 `k=0` 铺电流之前先钉一次，换参考点，按 `Raxis` 调参考点或网格。
- 去掉或放宽冻结，在这一次外迭代以外冻结或钉导体，动 VS3/VS4、KMC 增益。
- 解释或处理 1.202 s 以后 `a`、`Ip_A`、`Rmax_m` 的下降。
- 为了 `resid`/`flux_resid_max` 改任何东西，放宽任何别的门槛，重调任何参数。
- 1.30 s 以后，4–10 s，判 G2/F3/F4，重画图，给 history 加列，C++/Fortran，libdina。
